import json
import logging
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence

from omegaconf import DictConfig, OmegaConf
import hydra

from ruleforge.core.constants import RUN_CONFIG_FNAME
from ruleforge.core.provenance import require_checkout
from ruleforge.launch.programs import REPO_ROOT, hydra_launch_places, hydra_places, run_program
from ruleforge.optimize import WandbLogger, seed_paths
from ruleforge.optimize.continuation import (CONFIG_KEY as CONTINUE_KEY, Continued, check_engines, refuse_overlap,
                                             state_to_continue)
from ruleforge.optimize.judging import shares_engine, validated
from ruleforge.optimize.api import RUN_RECORD_FNAME, claim_run_dir
from ruleforge.tasks.spec import build_task_spec
from ruleforge.optimize.trainer import RuleAmendmentTrainer, check_run_inputs
from ruleforge.judges.backend import ModelBackend
from ruleforge.judges.batch_api import config_confirms_spend, spend_confirmed
from ruleforge.optimize.job_logging import ensure_job_logging
from ruleforge.judges.models import cleanup_vllm

if TYPE_CHECKING:  # named by an annotation alone
    from ruleforge.optimize.trainer import RunInputs

logger = logging.getLogger(__name__)

CONFIG_NAME = "config"


def stop_engines(*backends: "ModelBackend | None") -> None:
    """Stop each distinct backend's vLLM engine; the first failure is raised once every other was tried."""
    distinct: list[ModelBackend] = []
    for backend in backends:
        if backend is not None and all(backend is not seen for seen in distinct):
            distinct.append(backend)
    failure: BaseException | None = None
    for backend in distinct:
        if backend.llm is not None:
            try:
                cleanup_vllm(backend.llm)
            except (Exception, SystemExit) as error:
                failure = failure or error
    if failure is not None:
        raise failure


def _refuse_unused_agent_seed(cfg: DictConfig, overrides: Sequence[str]) -> None:
    """Refuse a seed named for the agents that a shared engine would not run at (a sweep over it would repeat one seed).
    """
    named = any(override.lstrip("+~").startswith("agent_model.seed=") for override in overrides)
    if named and shares_engine(cfg) and cfg.agent_model.seed != cfg.judge_model.seed:
        raise ValueError(f"agent_model.seed={cfg.agent_model.seed} is not the seed this run would use: the agents share "
                         f"the judge's engine, which runs at judge_model.seed={cfg.judge_model.seed}. Set the judge's "
                         "seed (a seed sweep sweeps judge_model.seed)")


def _model_record(model: Mapping[str, Any]) -> dict[str, Any]:
    return {"model_type": model["model_type"], "model_name": model["model_name"], "options": dict(model)}


def run_record(config_map: Mapping[str, Any], *, shared: bool) -> dict[str, Any]:
    """Return what a run records of its engines: under a shared engine the judge's settings are the agents' too, and
    `agent_settings_not_used` holds the agent config's values that differ."""
    judge, agent = config_map["judge_model"], config_map["agent_model"]
    not_used = {key: agent.get(key) for key in sorted(set(judge) | set(agent)) if agent.get(key) != judge.get(key)}
    return {"judge": _model_record(judge), "agent": "judge" if shared else _model_record(agent),
            "agent_settings_not_used": not_used if shared else {}}


def _continuation_source(cfg: DictConfig) -> Optional[Path]:
    """Return the absolute path `cfg` gives as the run to continue (`+continue_from`), a relative one read from the
    directory the command was given in; None when it gives none. Whether a run is there is not checked."""
    if cfg.get(CONTINUE_KEY) is None:
        return None
    return Path(os.path.abspath(hydra.utils.to_absolute_path(str(cfg[CONTINUE_KEY]))))


def _check_engines(cfg: DictConfig, continued: Path) -> None:
    """Raise ValueError when a run under `cfg` names other engines than the run at `continued` recorded, or that
    run holds no record of its engines (`continuation.check_engines`)."""
    check_engines(continued, run_record(OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True),
                                        shared=shares_engine(cfg)))


def _check_continued(cfg: DictConfig, output_dir: Path
                     ) -> "tuple[Optional[RunInputs], Optional[Path], Optional[Continued]]":
    """Check the run's inputs, whether or not it continues a run, and return what the check read of the files the
    run is given (`check_run_inputs`), the directory of the run `cfg` continues and what the run takes up of that
    run (`state_to_continue`: how it stood when its last complete episode ended, and the shared edits the run holds
    from then on); the last two are None when it continues none. Raises ValueError for a run that cannot continue
    the one it names into `output_dir`, or that names other engines than that run's
    (`ruleforge.optimize.continuation`)."""
    inputs = check_run_inputs(cfg, Path(cfg.rule_amendment.initial_rule_set_path))
    continued = _continuation_source(cfg)
    if continued is None:
        return inputs, None, None
    taken_up = state_to_continue(continued, cfg, inputs.rewards.weights, output_dir, natural=inputs.natural,
                                 shared=inputs.shared)
    _check_engines(cfg, continued)
    return inputs, continued, taken_up


def _refuse_sweep(mode: Any) -> None:
    """Raise ValueError for a job of a Hydra sweep (`mode`: hydra.mode) that continues a run: a sweep writes its
    own directory and master config, and can give a job its run to continue, outside what `check_job` sees."""
    if getattr(mode, "name", mode) == "MULTIRUN":
        raise ValueError(f"{CONTINUE_KEY} is given to a Hydra sweep (hydra.mode=MULTIRUN): a run is continued by a "
                         "command of its own. Give each run to continue its own command; `ruleforge jobs launch` "
                         "with --axis makes one per member")


def check_job(cfg: DictConfig, *, workdir: Optional[str] = None) -> None:
    """Check a job that continues a run before Hydra makes anything for it. Raises ValueError when the job is one
    of a sweep (`_refuse_sweep`); when a place the job writes is in or around that run's directory (its resolved
    output directory, the directory and files of its saved configs, its log files and Hydra's own, and W&B's
    directory); and when the job cannot continue that run (`_check_continued`). With `workdir` (hydra.job.chdir: the
    job reads its relative paths from a directory of its own), the places and the engines are checked here, and the
    inputs and that run's state only once the job runs, as `run` checks every job again. Returns without a check
    when `cfg` continues no run, and when the output directory did not resolve, which the caller raises."""
    continued = _continuation_source(cfg)
    if continued is None:
        return
    job = hydra.core.hydra_config.HydraConfig.instance().cfg
    _refuse_sweep(OmegaConf.select(job, "hydra.mode"))
    output = OmegaConf.select(job, "hydra.runtime.output_dir")
    if output is None:  # a directory that did not resolve: the caller raises why once this returns
        return
    places = [*hydra_places(job, output), *hydra_launch_places(job, sweep=False)]
    wandb_dir = OmegaConf.select(cfg, "wandb.dir")
    if wandb_dir is not None:
        places.append((str(wandb_dir) if workdir is None else os.path.join(workdir, str(wandb_dir)),
                       "W&B's directory (wandb.dir)"))
    for place, what in places:
        refuse_overlap(continued, place, what)
    if workdir is None:
        _check_continued(cfg, Path(output))
    else:
        _check_engines(cfg, continued)


def has_continue_override(arguments: Sequence[str]) -> bool:
    """Return whether one of a command line's overrides sets the key `continue_from`, with or without `+` before
    it. What it sets the key to is not checked."""
    return any(argument.lstrip("+").split("=", 1)[0] == CONTINUE_KEY for argument in arguments)


def run(cfg: DictConfig):
    """Run one seed in Hydra's run directory; with `+continue_from=<run directory>`, as the continuation of the run
    there (`ruleforge.optimize.continuation`), whose complete episodes it copies and runs on from."""
    import wandb

    require_checkout(REPO_ROOT)
    config_map = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)

    run_name = cfg.run_name
    job_name = hydra.core.hydra_config.HydraConfig.get().job.name

    match hydra.core.hydra_config.HydraConfig.get().mode.name:
        case "RUN":
            logger.info("Running in regular mode")
            # a launch fan-out member's index is hydra.job.num
            job_num = OmegaConf.select(hydra.core.hydra_config.HydraConfig.get(), "job.num", default=0)
        case "MULTIRUN":
            logger.info("Running in multirun mode")
            job_num = hydra.core.hydra_config.HydraConfig.get().job.num
        case _:
            raise ValueError(
                f"Unknown hydra mode: {hydra.core.hydra_config.HydraConfig.get().mode}"
            )

    judge_backend = agent_backend = None
    try:
        output_dir = Path(hydra.core.hydra_config.HydraConfig.get().runtime.output_dir)
        overrides = hydra.core.hydra_config.HydraConfig.get().overrides.task
        if _continuation_source(cfg) is not None:
            # `main` checks a job before Hydra makes anything only for a command line that names the run
            _refuse_sweep(hydra.core.hydra_config.HydraConfig.get().mode)
            if not has_continue_override(overrides):
                raise ValueError(f"{CONTINUE_KEY} is set by a config file, not on the command line. Move it to the "
                                 f"command line as +{CONTINUE_KEY}=<run directory>: only there is each job checked "
                                 "before Hydra writes anything")
        # here too, as `check_job` did before Hydra made the directory: before it is claimed and an engine starts
        checked_inputs, continued, checked_state = _check_continued(cfg, output_dir)
        confirmed = config_confirms_spend(cfg)
        task_spec = build_task_spec(cfg=cfg)
        task_spec.check_new_run()
        shared = shares_engine(cfg)
        _refuse_unused_agent_seed(cfg, overrides)
        record = run_record(config_map, shared=shared)
        if continued is not None:
            record["continued_from"] = str(continued)
        record_dir = claim_run_dir(output_dir)
        # the config as it was resolved when the run started, which the one Hydra saves holds unresolved and a later
        # start in this directory writes over: a run that continues this one compares its settings with these
        for name, written in ((RUN_RECORD_FNAME, record), (RUN_CONFIG_FNAME, config_map)):
            (record_dir / name).write_text(json.dumps(written, indent=1, sort_keys=True, default=str) + "\n",
                                           encoding="utf-8")
        if record["agent_settings_not_used"]:
            logger.warning("The agents share the judge's engine (seed %s); agent_model's other values are not used: %s",
                           cfg.judge_model.seed, record["agent_settings_not_used"])
        with wandb.init(
            entity=config_map["wandb"]["entity"],
            project=config_map["wandb"]["project"],
            config=config_map,
            group=config_map["wandb"]["group"],
            name=f"{run_name}-{job_num}",
            job_type=job_name,
            dir=config_map["wandb"]["dir"],
            settings=wandb.Settings(init_timeout=180),
        ):
            logger.info("Initializing trainer")
            judge_backend = ModelBackend(cfg.judge_model)
            agent_backend = judge_backend if shared else ModelBackend(cfg.agent_model)
            judge = validated(judge_backend)
            agent = judge if agent_backend is judge_backend else validated(agent_backend)
            trainer = RuleAmendmentTrainer(
                cfg,
                task=task_spec,
                judge=judge,
                agent=agent,
                rules=Path(cfg.rule_amendment.initial_rule_set_path),
                seeds=seed_paths(cfg.scenario_generation),
                output_dir=output_dir,
                logger=WandbLogger(),
                continue_from=continued,
                checked_state=checked_state,
                checked_inputs=checked_inputs,
            )
            logger.info("Trainer initialized")
            # model stacks can reset logging while they start
            ensure_job_logging(out_dir=output_dir, cfg=cfg)
            with spend_confirmed() if confirmed else nullcontext():
                trainer.train()
    except Exception as e:
        logger.exception(f"The run failed: {e}")
        raise
    finally:
        # no `return` here: it would discard the exception in flight and the job would read as succeeded
        if judge_backend is None:
            logger.warning("No backend was built, skipping cleanup")
        else:
            stop_engines(judge_backend, agent_backend)


def main() -> None:
    """Run `run` under Hydra from the checkout's top."""
    # the check of every job before Hydra makes anything, for a command that continues a run: it is what keeps
    # Hydra from writing in that run's directory. Other commands are launched as they were
    run_program(run, CONFIG_NAME, check=check_job if has_continue_override(sys.argv[1:]) else None)


if __name__ == "__main__":
    main()
