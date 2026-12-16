from __future__ import annotations

import functools
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
from shutil import copyfile
from omegaconf import DictConfig

from ruleforge.optimize.accumulation import Deduplication, GenerationRounds
from ruleforge.optimize.agents.prime import PrimeAgentRuleAmendment, PrimeAgentSettings
from ruleforge.optimize.agents.psrl_rule_amendment import PSRLRuleAmendment
from ruleforge.optimize.agents.psrl_scenario_generation import PSRLScenarioGeneration
from ruleforge.optimize.agents.rlm import CLMSettings, RLMRuleAmendment, RLMScenarioGeneration
from ruleforge.core.constants import INCUMBENT_DIRNAME, INCUMBENT_INDEX, OPTIMAL_RULE_SET_FNAME, OPTIMAL_SCENARIO_SET_FNAME, PRIOR_FNAME, POSTERIOR_SAMPLE_FNAME, BATCH_RESULTS_FNAME, REWARD_ALL_FNAME, REWARD_OPTIMAL_FNAME, ACCUMULATED_SCENARIO_SET_FNAME, PATCH_ERROR_FNAME, PATCH_FNAME, POOLED_SCENARIO_SET_FNAME, PRIOR_TRACE_FNAME, POSTERIOR_SAMPLING_TRACE_FNAME, RUN_END_FNAME, RUN_RECORD_DIR, SCREEN_FNAME
from ruleforge.core.files import write_json_sidecar
from ruleforge.optimize.continuation import Continued, RunState, copy_episodes, scored_directories, state_to_continue
from ruleforge.optimize.duplicates import record_repeat, repeat_reason, repeated_candidates
from ruleforge.optimize.judge_tool import AmenderJudgeTool, GeneratorJudgeTool, tool_directory
from ruleforge.optimize.natural import NaturalScenarios
from ruleforge.optimize.run_artifacts import recorded_shared_edit
from ruleforge.optimize.shared_edits import SharedEdits, write_candidate
from ruleforge.optimize.screening import finalists, gate_rejected
from ruleforge.optimize.envs.rule_amendment_env import RuleAmendmentEnv
from ruleforge.optimize.envs.scenario_generation_env import ScenarioGenerationEnv
from ruleforge.optimize.config import SEED_PATH_KEYS, seed_paths
from ruleforge.optimize.loggers import NullLogger, RunLogger
from ruleforge.optimize.metrics.intent import IntentScoringError
from ruleforge.optimize.scoring import RewardSettings
from ruleforge.optimize.skips import ScenarioSkips
from ruleforge.optimize.patches import patched_rule_set
from ruleforge.rulesets.rules import duplicate_rule_id_refusal, round_trip_refusal
from ruleforge.tasks.spec import BaseTaskSpec, build_task_spec, config_snapshot
from ruleforge.optimize.job_logging import log_with_header
from ruleforge.rulesets.rules import (
    build_rule_set_string_from_file,
    save_rule_set_as_jsonl,
)
from ruleforge.core.files import process_jsonl_file
from ruleforge.optimize.input_output import (
    save_string_to_file,
    save_data_to_jsonl,
)
from ruleforge.tasks.history import (
    RATrajectory,
    RewardDict,
    SGSingleExperience,
    SGTrajectory,
    format_shared_edit_sources,
    intent_gate,
)

if TYPE_CHECKING:
    from ruleforge.optimize.judging import ValidatedJudge

logger = logging.getLogger(__name__)

def _check_inputs(config: DictConfig, task: BaseTaskSpec, rules: Path, seeds: Mapping[str, Path]) -> None:
    built, current = task.built_from, config_snapshot(config)
    if built != current:
        differing = sorted(key for key in set(built) | set(current) if built.get(key) != current.get(key))
        raise ValueError(f"the trainer's task spec was built from another config than the trainer's ({differing} "
                         "differ), or the config changed since: build the task spec from the trainer's config")
    if task.initial_rule_set_path is None:
        raise ValueError(f"the trainer's task spec ({type(task).__name__}) reads no initial ruleset, which the "
                         "intent penalty compares every revision with: run a built-in task's spec")
    configured_rules = Path(config.rule_amendment.initial_rule_set_path)
    configured_seeds = seed_paths(config.scenario_generation)
    roles = {key: role for role, key in SEED_PATH_KEYS.items()}
    held_rules = Path(task.initial_rule_set_path)
    held_seeds = {roles[key]: Path(path) for key, path in task.seed_scenario_paths().items()}
    named_by_config = rules == configured_rules and dict(seeds) == configured_seeds
    read_by_task = rules == held_rules and all(seeds.get(role) == path for role, path in held_seeds.items())
    if not (named_by_config and read_by_task):
        raise ValueError(
            f"the trainer is handed rules {rules} and seeds {dict(seeds)}; its config names {configured_rules} and "
            f"{configured_seeds}, its task spec reads {held_rules} and {held_seeds}: hand it the files both read")


def _refuse_duplicate_ids(rule_ids: List[str], holder: str) -> None:
    refusal = duplicate_rule_id_refusal(rule_ids, holder)
    if refusal is not None:
        raise ValueError(refusal)


def _refuse_changed_rules(rules: List[Dict[str, Any]], holder: str) -> None:
    refusal = round_trip_refusal(rules, holder, exact_ids=False)
    if refusal is not None:
        raise ValueError(refusal)


@dataclass(frozen=True)
class RunInputs:
    """What `check_run_inputs` read of a run's config and of the files it is given beside its rules and seeds: the
    reward settings, the natural scenarios and the shared edits (each None when the run names no such file). Each
    file is read once, there: the run scores on, tries and records what is held here. A run that continues another
    is checked against that run by it (`continuation.state_to_continue`): the natural scenarios are compared with
    that run's, and the shared edits, which are the file's as it was read, are put under the rows of the files that
    run was given. A run holds its shared edits by the episode that first reads them."""

    rewards: RewardSettings
    natural: Optional[NaturalScenarios] = None
    shared: Optional[SharedEdits] = None


def check_run_inputs(config: DictConfig, rules: Path, fields: Optional[Sequence[str]] = None) -> RunInputs:
    """Check what the trainer refuses before it needs a judge (the initial ruleset's ids and text, the amender's
    termination window, an editable context without the REPL amender or with a budget out of its range, the reward
    settings, the file of natural scenarios when one is named, which must hold scenarios the task can read, and the
    file of shared edits when one is named, which must be one a run can read with the edits of runs that started
    from this ruleset) and return the reward settings with the two files as they were read (`RunInputs`). `fields`
    are the fields the run's task reads of a scenario; without them they are those of the task `config` names."""
    for section in ("rule_amendment", "scenario_generation"):
        # the window slices the reward history, which takes an integer
        given = config[section].termination_episodes
        if type(given) is not int:
            raise ValueError(f"{section}.termination_episodes={given!r}: it must be an integer")
    window = config.rule_amendment.termination_episodes
    if window < 2:
        raise ValueError(f"rule_amendment.termination_episodes={window}: the amender stops on a strict decrease over "
                         "this window, which takes at least 2 episodes")
    initial_rules = list(process_jsonl_file(rules))
    holder = f"the initial ruleset {rules}"
    _refuse_duplicate_ids([str(row.get("id", "")) for row in initial_rules], holder)
    _refuse_changed_rules(initial_rules, holder)
    for section in ("rule_amendment", "scenario_generation"):
        CLMSettings.from_config(config[section], section)
    if config.rule_amendment.get("prime_agent", False):
        if config.rule_amendment.get("rlm", False):
            raise ValueError("rule_amendment.prime_agent and rule_amendment.rlm each sample the candidate patches: "
                             "set one")
        PrimeAgentSettings.from_config(config.rule_amendment)
    rewards = RewardSettings.from_config(config)
    natural: Optional[NaturalScenarios] = None
    shared: Optional[SharedEdits] = None
    if rewards.natural_scenario_path is not None:
        if fields is None:
            fields = build_task_spec(cfg=config).task.scenario_fields
        natural = NaturalScenarios.read(rewards.natural_scenario_path, fields)
    if rewards.shared_edits_path is not None:
        shared = SharedEdits.read(rewards.shared_edits_path)
        shared.check_start(rules)
    return RunInputs(rewards=rewards, natural=natural, shared=shared)


def _refuse_changed_files(checked: RunInputs, read: RunInputs) -> None:
    """Raise ValueError when a file the run is given (its natural scenarios, its shared edits) does not hold the
    bytes it held when the run's caller checked it, before the run's directory was claimed and a judge started:
    `checked` is what that check read and `read` what the trainer read, which the run uses and records."""
    for key, before, now in (("natural_scenario_path", checked.natural, read.natural),
                             ("shared_edits_path", checked.shared, read.shared)):
        then, found = (None if held is None else held.sha256 for held in (before, now))
        if then != found:
            raise ValueError(f"rule_amendment.{key}: the file no longer holds what it did when this run was "
                             f"checked (SHA-256 {then} then, {found} now). Wait until the file is no longer "
                             "written, then start the run again with a new output directory")


class RuleAmendmentTrainer:
    """The episode loop over the judges, task spec and inputs it is handed. `config` is the run's settings as a composed
    Hydra config; `rules` and `seeds` must be the files `config` names and `task` was built from. Episodes are written
    under `output_dir`. With `continue_from`, the directory of an earlier run under the same settings, the run takes
    that run's complete episodes for its own and runs the episodes after them (`continuation.state_to_continue` says
    which run can be continued; it is asked here, before a model is called, and a run it refuses raises ValueError).
    `checked_state` is what the caller's own check read of that run before it claimed `output_dir` and started an
    engine (`continuation.Continued`: the run's state, and the shared edits this run holds with the rows that run
    tried): when the run reads otherwise here, ValueError is raised. `checked_inputs` is what that check read of the
    files the run is given (`check_run_inputs`): the trainer reads them once more, for itself, and a file that holds
    other bytes by then is refused (ValueError), so what was checked is what the run scores on, tries and records."""

    def __init__(
        self,
        config: DictConfig,
        *,
        task: BaseTaskSpec,
        judge: "ValidatedJudge",
        agent: "ValidatedJudge",
        rules: Path,
        seeds: Mapping[str, Path],
        output_dir: Path,
        logger: RunLogger | None = None,
        continue_from: Path | None = None,
        checked_state: Continued | None = None,
        checked_inputs: RunInputs | None = None,
    ):
        self.cfg = config
        self.output_dir = Path(output_dir)
        logging.getLogger(__name__).info(f"Working directory : {Path.cwd()}")
        logging.getLogger(__name__).info(f"Output directory  : {self.output_dir}")

        self.ra_cfg = config.rule_amendment
        self.sg_cfg = config.scenario_generation

        self.initial_rule_set_path = Path(rules)
        self.seeds = {role: Path(path) for role, path in seeds.items()}
        _check_inputs(config, task, self.initial_rule_set_path, self.seeds)
        # the natural scenarios and the shared edits are read here, once: the run that is continued is checked
        # against what was read, and what was read is what the run scores on, tries and records
        inputs = check_run_inputs(config, self.initial_rule_set_path, task.task.scenario_fields)
        if checked_inputs is not None:
            _refuse_changed_files(checked_inputs, inputs)
        rewards = inputs.rewards
        #: The run this one continues, as it stood when the last episode taken from it ended; None for a run from
        #: episode 0.
        self.continues: Optional[tuple[Path, RunState]] = None
        if continue_from is not None:
            # the file's edits under the rows the run it continues recorded, first read by the episode after those
            # taken from that run, and the rows that run tried
            continued = state_to_continue(Path(continue_from), config, rewards.weights, self.output_dir,
                                          natural=inputs.natural, shared=inputs.shared)
            if checked_state is not None and continued != checked_state:
                raise ValueError(f"{continue_from} no longer reads as it did when this run was checked to continue "
                                 "it. Wait until that run is no longer written, then retry with a new output "
                                 "directory")
            self.continues = Path(continue_from), continued.state
            shared, tried = continued.shared, set(continued.tried)
        else:
            # the file's edits as a run from episode 0 holds them: read first by episode 1, none of them tried
            shared, tried = (None if inputs.shared is None else inputs.shared.first_read_at(1)), set()

        self.judge = judge
        self.agent = agent
        self.task_spec = task
        self.rewards = rewards
        #: The scenarios every rule-amendment step scores beside the accumulated ones; None for a run with none.
        self.natural: Optional[NaturalScenarios] = inputs.natural
        #: The edits other runs kept, of which each rule-amendment step tries one as an extra candidate; None for a
        #: run given none. `shared_tried` holds the rows the run has tried: for a run that continues another, those
        #: that run's steps tried under any file it was given, so that the steps to come try the others.
        self.shared: Optional[SharedEdits] = shared
        self.shared_tried: set[int] = tried
        self.run_logger: RunLogger = logger if logger is not None else NullLogger()

        # the scenarios the amender found exhausted, which neither agent's panel judges again
        skips = self.skips = ScenarioSkips(self.output_dir) if rewards.skip_exhausted_scenarios else None
        self.ra_env = RuleAmendmentEnv(
            task_spec=self.task_spec,
            ra_cfg=self.ra_cfg,
            backend=self.judge,
            rewards=self.rewards,
            skips=skips,
        )
        self.sg_env = ScenarioGenerationEnv(
            task_spec=self.task_spec,
            sg_cfg=self.sg_cfg,
            backend=self.judge,
            rewards=self.rewards,
            skips=skips,
        )

        # with rule_amendment.rlm on, each candidate patch is sampled as a Recursive Language Model; with
        # rule_amendment.prime_agent, written by Prime Agent, whose sessions keep their state under the run's directory
        if self.ra_cfg.get("prime_agent", False):
            amender = functools.partial(PrimeAgentRuleAmendment, output_dir=self.output_dir)
        else:
            amender = RLMRuleAmendment if self.ra_cfg.get("rlm", False) else PSRLRuleAmendment
        self.ra_psrl = amender(
            task_spec=self.task_spec,
            ra_cfg=self.ra_cfg,
            backend=self.agent,
            weights=self.rewards.weights,
        )
        # the edits other runs kept, which the amender's sampling prompts list after its prior
        self.ra_psrl.shared_edits = self.shared
        # with scenario_generation.rlm on, each batch is written in a sandboxed REPL
        generator = RLMScenarioGeneration if self.sg_cfg.get("rlm", False) else PSRLScenarioGeneration
        self.sg_psrl = generator(
            task_spec=self.task_spec,
            sg_cfg=self.sg_cfg,
            backend=self.agent,
        )

        self.accumulated_optimal_scenarios: List[SGSingleExperience] = []
        self.curr_ra_avg_entropy_reward: float = -1.0
        self.episode_num: int = 0
        self.max_episodes = int(self.cfg.max_episodes)
        self.optimal_rule_set_path: Path | None = None
        #: The episodes whose rule-amendment step scored no candidate, so that its ruleset stood unopposed.
        self.unopposed_episodes: List[int] = []
        self.stopped_by: tuple[str, ...] = ()

    def _confirm_spend(self) -> None:
        """Refuse a run whose judge or agent bills each call it makes, unless the spend is confirmed; a batch judge is
        asked at each batch it creates instead."""
        from ruleforge.judges.batch_api import require_spend_confirmation

        for backend in (self.judge, self.agent):
            capabilities = backend.judge.capabilities
            if capabilities.billed_per_call:
                require_spend_confirmation()
        if self.ra_psrl.sessions_billed:
            require_spend_confirmation()

    def _log_usage(self) -> None:
        """Log what each billed model reported using, so far."""
        for role, backend in {"judge": self.judge, "agent": self.agent}.items():
            if backend.judge.capabilities.spends_money and (role == "judge" or backend is not self.judge):
                usage = backend.judge.usage
                logger.info("Episode %d: the %s (%s) has reported %d calls, %d input and %d output tokens so far",
                            self.episode_num, role, backend.model_name, usage.calls, usage.prompt_tokens,
                            usage.completion_tokens)

    def train(self):
        """Run the episodes, and end what the amender serves for them when they end, however they do."""
        try:
            self._train()
            # how the run ended, beside its record of how it began: an episode whose ruleset stood unopposed tried
            # nothing
            write_json_sidecar(self.output_dir / RUN_RECORD_DIR / RUN_END_FNAME, {
                "last_episode": self.episode_num, "stopped_by": list(self.stopped_by),
                "unopposed_episodes": self.unopposed_episodes})
        except BaseException:
            self._log_usage()  # what a run that failed had used
            raise
        finally:
            # a Prime Agent amender's relay holds a provider's key and answers the run's token
            self.ra_psrl.close()

    def _train(self):
        self._confirm_spend()
        logger.info("Starting training")
        if self.natural is not None:
            # before any judging: a run that continues this one scores on this file, by its digest
            self.natural.write_record(self.output_dir)
            logger.info("Every rule-amendment step also scores on the %d natural scenarios of %s (SHA-256 %s)",
                        len(self.natural.rows), self.natural.path, self.natural.sha256)
        if self.shared is not None:
            # before any judging: a run that continues this one tries the edits that this one did not, under the
            # rows recorded here
            self.shared.write_record(self.output_dir)
            if len(self.shared):
                logger.info("From episode %d the amender is shown the %d edits of %s (SHA-256 %s), and each "
                            "rule-amendment step tries one on its ruleset as an extra candidate",
                            self.shared.files[-1]["first_episode"], len(self.shared), self.shared.path,
                            self.shared.sha256)
            else:
                logger.info("%s (SHA-256 %s) holds no edit: the amender is shown none, and no rule-amendment step "
                            "has an extra candidate", self.shared.path, self.shared.sha256)
            if len(self.shared.files) > 1:
                logger.info("It is file %d of shared edits the run was given: an edit an earlier file held keeps "
                            "its row, one tried under an earlier file is not tried again, and the %d edits this "
                            "file lacks are retired", len(self.shared.files), len(self.shared.retired))
        if self.continues is None:
            self.episode_num = 0
            optimal_rule_set_path, sg_terminated, ra_terminated = self.handle_episode_zero()
            if self.terminate_training(ra_terminated, sg_terminated):
                return
        else:
            # where a run is taken up neither agent's stop rule holds: `state_to_continue` refused one where it does
            optimal_rule_set_path, sg_terminated = self._take_up(*self.continues), False

        for episode in range(self.episode_num + 1, self.max_episodes + 1):
            self.episode_num = episode
            log_with_header(f"Episode {self.episode_num}")
            episode_dir, sg_dir, ra_dir = self._create_episode_dirs(episode_num=self.episode_num)

            threshold = float(self.sg_cfg.trigger_threshold)
            if self.curr_ra_avg_entropy_reward > threshold:
                logger.info(f"Avg entropy reward ({self.curr_ra_avg_entropy_reward:.4f}) > threshold ({threshold}). Generating new scenarios.")
                self.sg_env.reset(rule_set_path=optimal_rule_set_path, episode_num=self.episode_num)
                sg_terminated = self.sg_step(sg_dir=sg_dir)
            else:
                logger.info(f"Avg entropy reward ({self.curr_ra_avg_entropy_reward:.4f}) <= threshold ({threshold}). Skipping scenario generation.")
            accumulated_scenario_path = self._save_accumulated_scenario_set(episode_dir=episode_dir)

            self.ra_env.reset(scenario_set_path=self._step_scenario_set(episode_dir, accumulated_scenario_path),
                              episode_num=self.episode_num)
            self.curr_ra_avg_entropy_reward, optimal_rule_set_path, ra_terminated = self.ra_step(ra_dir=ra_dir, prev_rule_set_path=optimal_rule_set_path)

            if self.terminate_training(ra_terminated, sg_terminated):
                return


    def sg_step(self, sg_dir: Path) -> bool:
        """Run one scenario-generation episode, accumulating batches until the target count or the iteration cap (with
        ``second_round`` on, a step short of the target after that cap runs as many batches again); return whether the
        generator stops."""
        log_with_header(f"Scenario Generation Episode {self.episode_num}")

        high_entropy_scenarios: List[SGSingleExperience] = []
        all_generated_scenarios: List[SGSingleExperience] = []
        batch_idx = 0
        target = int(self.sg_cfg.target_num_scenarios)
        entropy_threshold = float(self.sg_cfg.entropy_threshold)
        max_iters = int(self.sg_cfg.max_accumulation_iterations)

        log_with_header(f"Scenario set iterative generation for episode {self.episode_num} (target: {target} scenarios, threshold: {entropy_threshold})")
        # with deduplication on, a scenario the accumulated set holds, or the step selected already, is passed over
        dedupe = Deduplication.over(self.accumulated_optimal_scenarios, self.rewards.dedupe_accumulated_scenarios)
        # with second_round on, a second round runs only when the first falls short; both are recorded
        rounds = (GenerationRounds.over(self.accumulated_optimal_scenarios, entropy_threshold, target)
                  if self.rewards.second_round else None)
        # with show_step_candidates on, the prompt lists every scenario the step's batches wrote, both rounds'
        step_candidates: List[Dict[str, Any]] = []

        for round_number in range(1, 3 if rounds is not None else 2):
            if round_number > 1:
                logger.info(f"Round {round_number - 1}: {len(high_entropy_scenarios)}/{target} above threshold after "
                            f"{max_iters} batches. Generating round {round_number}.")
            first_batch, first_scored = batch_idx, len(all_generated_scenarios)
            while len(high_entropy_scenarios) < target and batch_idx - first_batch < max_iters:
                logger.info(
                    f"Batch {batch_idx}: {len(high_entropy_scenarios)}/{target} high-entropy scenarios collected, generating more..."
                )

                batch_dir = self._create_batch_dir(sg_dir, batch_idx)

                reward = self._generate_and_evaluate_scenario_batch(
                    batch_dir=batch_dir,
                    already_generated_scenarios=list(step_candidates) if self.rewards.show_step_candidates
                    else [s["scenario"] for s in high_entropy_scenarios],
                    batch=batch_idx,
                )
                if self.rewards.show_step_candidates:
                    step_candidates.extend(process_jsonl_file(batch_dir / POSTERIOR_SAMPLE_FNAME))
                # per-batch rewards only: averages are taken after accumulation
                scenarios_with_rewards: List[SGSingleExperience] = reward["per_scenario_rewards"]

                all_generated_scenarios.extend(scenarios_with_rewards)
                # a scenario skipped since (this batch's or a later one's judgment of it ran out) is never selected
                high_entropy_scenarios = self._unskipped(high_entropy_scenarios)

                high_entropy = [
                    s for s in self._unskipped(scenarios_with_rewards)
                    if s["entropy_reward"] >= entropy_threshold
                ]
                high_entropy.sort(key=lambda x: x["entropy_reward"], reverse=True)

                logger.info(f"Batch {batch_idx}: {len(high_entropy)}/{len(scenarios_with_rewards)} passed entropy threshold ({entropy_threshold})")

                dedupe.take(high_entropy, high_entropy_scenarios, target)

                save_data_to_jsonl(
                    {
                        "batch_idx": batch_idx,
                        "total_generated": len(scenarios_with_rewards),
                        "passed_threshold": len(high_entropy),
                        "high_entropy_total": len(high_entropy_scenarios),
                        "entropy_threshold": entropy_threshold,
                    },
                    batch_dir / BATCH_RESULTS_FNAME,
                )
                batch_idx += 1
            if rounds is not None:
                scored = all_generated_scenarios[first_scored:]
                rounds.add(range(first_batch, batch_idx), scored, self._unskipped(scored), len(high_entropy_scenarios))
            if len(high_entropy_scenarios) >= target:
                break

        # fallback: top-N by entropy
        if len(high_entropy_scenarios) < target:
            logger.warning(f"Reached max iterations ({batch_idx}) with only {len(high_entropy_scenarios)}/{target} above threshold. Falling back to top {target} by entropy.")
            if not all_generated_scenarios:
                raise RuntimeError(f"Failed to generate any scenarios after {batch_idx} batches.")
            all_generated_scenarios.sort(key=lambda x: x["entropy_reward"], reverse=True)
            # a new pass over the whole pool makes the selection, so only its passed-over scenarios are recorded
            dedupe.dropped.clear()
            high_entropy_scenarios = []
            dedupe.take(self._unskipped(all_generated_scenarios), high_entropy_scenarios, target)
            logger.info(f"Selected top {len(high_entropy_scenarios)} scenarios by entropy reward")

        log_with_header(f"Iterative generation complete: {len(high_entropy_scenarios)} scenarios in {batch_idx} batches")
        if dedupe.enabled:
            dedupe.record(sg_dir, high_entropy_scenarios, target)
        if rounds is not None:
            rounds.record(sg_dir, high_entropy_scenarios)

        out_path = sg_dir / OPTIMAL_SCENARIO_SET_FNAME
        scenario_set = [s["scenario"] for s in high_entropy_scenarios]
        save_data_to_jsonl(scenario_set, out_path)

        def _create_scenario_set_log_dict(scenarios: List[SGSingleExperience], num_batches: int) -> Dict[str, Any]:
            def _get_average(key: str, scenarios: List[SGSingleExperience]) -> float:
                return float(np.mean([s[key] for s in scenarios])) if scenarios else 0.0
            return {
                "average_entropy_reward": _get_average("entropy_reward", scenarios),
                "average_effective_reward": _get_average("effective_reward", scenarios),
                "average_penalty": _get_average("penalty", scenarios),
                "num_batches": num_batches,
                "scenario_count": len(scenarios),
                "scenario_list": list(scenarios),
            }

        out_path_optimal = sg_dir / REWARD_OPTIMAL_FNAME
        optimal_scenarios_dict = _create_scenario_set_log_dict(high_entropy_scenarios, batch_idx)
        save_data_to_jsonl(optimal_scenarios_dict, out_path_optimal)

        out_path_all = sg_dir / REWARD_ALL_FNAME
        all_scenarios_dict = _create_scenario_set_log_dict(all_generated_scenarios, batch_idx)
        save_data_to_jsonl(all_scenarios_dict, out_path_all)

        self.run_logger.log(
            {
                "optimal_scenarios": optimal_scenarios_dict,
                "all_scenarios": all_scenarios_dict,
            },
            step=self.episode_num,
        )

        trajectory = SGTrajectory(
            state=self.sg_env.get_obs(),
            accumulated_scenarios=high_entropy_scenarios,
            all_generated=all_generated_scenarios,
            reward=optimal_scenarios_dict["average_effective_reward"],
        )
        self.sg_psrl.update_history(trajectory)

        self.sg_env.update_optimal_reward(optimal_scenarios_dict["average_effective_reward"])
        terminated = self.sg_env.check_termination()

        logger.info(f"Scenario set posterior update for episode {self.episode_num}")
        posterior = self.sg_psrl.posterior_update(trace_path=sg_dir / PRIOR_TRACE_FNAME)
        out_path = sg_dir / PRIOR_FNAME
        save_data_to_jsonl({"prior": posterior}, out_path)
        logger.info(f"Posterior saved to {out_path}")
        logger.debug(f"Posterior: {posterior}")

        self.accumulated_optimal_scenarios.extend(high_entropy_scenarios)
        logger.info(
            f"Added {len(high_entropy_scenarios)} scenarios from episode {self.episode_num}. "
            f"Total accumulated: {len(self.accumulated_optimal_scenarios)}"
        )

        return terminated

    def _unskipped(self, scenarios: List[SGSingleExperience]) -> List[SGSingleExperience]:
        """Return `scenarios` less those the run skips; the list itself when it skips none."""
        return scenarios if self.sg_env.skips is None else self.sg_env.skips.kept(scenarios)

    def _generate_and_evaluate_scenario_batch(
        self,
        batch_dir: Path,
        already_generated_scenarios: List[Dict[str, Any]],
        batch: int,
    ) -> RewardDict:
        scenario_set_path = batch_dir / POSTERIOR_SAMPLE_FNAME

        tool = {}
        if self.rewards.sg_judge_tool:
            tool["judge_tool"] = GeneratorJudgeTool(
                self.sg_env, names=list(self.task_spec.scenario_block_pattern.groupindex),
                directory=tool_directory(batch_dir), budget=self.rewards.sg_judge_tool_budget, batch=batch)
        sampled_scenarios_str = self.sg_psrl.posterior_sampling(
            current_rule_set=self.sg_env.get_obs(),
            already_generated_scenarios=already_generated_scenarios,
            trace_path=batch_dir / POSTERIOR_SAMPLING_TRACE_FNAME,
            **tool,
        )
        self.sg_psrl.save_batch(sampled_scenarios_str, scenario_set_path)
        logger.info(f"Scenarios posterior sample saved to {scenario_set_path}")
        
        return self.sg_env.get_reward(scenario_set_path=scenario_set_path, output_dir=batch_dir, batch=batch)

    def ra_step(self, ra_dir: Path, prev_rule_set_path: Path) -> tuple[float, Path, bool]:
        """Run one rule-amendment episode; return (average entropy reward, optimal ruleset path, terminated)."""
        log_with_header(f"Rule Amendment Episode {self.episode_num}")

        logger.info(f"Rule set posterior sampling for episode {self.episode_num}")

        tool = {}
        if self.rewards.judge_tool:
            previous = build_rule_set_string_from_file(prev_rule_set_path)
            tool["judge_tool"] = AmenderJudgeTool(
                self.ra_env, apply=lambda patch: self.ra_psrl.patched(previous, patch),
                directory=tool_directory(ra_dir), budget=self.rewards.judge_tool_budget,
                dev_size=self.rewards.judge_tool_dev_size, seed=self.judge.seed,
                weights=self.rewards.weights, fields=self.task_spec.task.scenario_fields)
        posterior_samples = self.ra_psrl.posterior_sampling(
            prev_rule_set_path=prev_rule_set_path,
            trace_path=ra_dir / POSTERIOR_SAMPLING_TRACE_FNAME,
            **tool,
        )
        ruleset_dirs: Dict[int, Path] = {}
        for i, patch in enumerate(posterior_samples):
            ruleset_dir = self._create_batch_dir(ra_dir, i)
            posterior_patch_path = ruleset_dir / PATCH_FNAME
            save_string_to_file(patch, posterior_patch_path, overwrite=True)
            logger.info(f"Patch saved to {posterior_patch_path}")

            try:
                new_rule_set = self._patched_rule_set(prev_rule_set_path, posterior_patch_path,
                                                      unfinished=self.ra_psrl.unfinished_samples.get(i))
            except ValueError as error:
                # one bad sample of the n does not end the run
                logger.warning(f"Skipping candidate {i}: {error}")
                save_string_to_file(str(error), ruleset_dir / PATCH_ERROR_FNAME, overwrite=True)
                continue
            save_rule_set_as_jsonl(new_rule_set, ruleset_dir / POSTERIOR_SAMPLE_FNAME)
            logger.debug(f"Rule set {i} saved to {ruleset_dir}. New rule set: {new_rule_set}")

            ruleset_dirs[i] = ruleset_dir
        self._add_shared_candidate(ra_dir, len(posterior_samples), prev_rule_set_path, ruleset_dirs)

        optimal_reward_dict, optimal_rule_set_path, terminated = self._evaluate_rule_sets_and_update_history(
            ra_dir=ra_dir, rule_set_dirs=ruleset_dirs, previous=(len(posterior_samples), prev_rule_set_path),
            incumbent=prev_rule_set_path if self.rewards.score_incumbent else None)

        logger.info(f"Rule amendment posterior update for episode {self.episode_num}")
        posterior = self.ra_psrl.posterior_update(trace_path=ra_dir / PRIOR_TRACE_FNAME)
        out_path = ra_dir / PRIOR_FNAME
        save_data_to_jsonl({"prior": posterior}, out_path)
        logger.info(f"Posterior saved to {out_path}")
        logger.debug(f"Posterior: {posterior}")

        return optimal_reward_dict["entropy_reward"], optimal_rule_set_path, terminated

    def _add_shared_candidate(self, ra_dir: Path, index: int, standing: Path, rule_set_dirs: dict[int, Path]) -> None:
        """For a run given the edits other runs kept, add the step's extra candidate to `rule_set_dirs` under
        `index`, the sample index after the amender's own: the ruleset at `standing` (the one the step revises) with
        the first shared edit the run has not tried that changes it (`SharedEdits.next_candidate`). Its directory
        holds its ruleset and what made it (`write_candidate`), and the row counts as tried from here on, whatever
        becomes of the candidate: it is scored, screened, compared with the duplicates and held to the intent gate
        as any candidate is. An edit whose ruleset no run keeps is recorded as a candidate whose patch failed, and
        the step has no extra candidate. Nothing is added when no untried edit changes the ruleset."""
        if self.shared is None:
            return
        candidate = self.shared.next_candidate(standing, self.shared_tried)
        if candidate is None:
            logger.info("Episode %d: no shared edit is left that the run has not tried and that changes its "
                        "ruleset, so the step has no extra candidate", self.episode_num)
            return
        directory = ra_dir / f"sample_{index}"
        self.shared_tried.add(candidate.edit["row"])
        made = (f"the current ruleset with shared edit {candidate.edit['row']}, the edit to {candidate.edit['rule']} "
                f"that {format_shared_edit_sources(candidate.edit['sources'])} kept")
        if not write_candidate(directory, candidate):
            logger.warning(f"Skipping candidate {index}, {made}: {candidate.refusal}")
            return
        rule_set_dirs[index] = directory
        logger.info("Episode %d: candidate %d is %s%s%s", self.episode_num, index, made,
                    f" (edits {list(candidate.held)} are passed over: the ruleset holds them)" if candidate.held
                    else "",
                    f" (edits {list(candidate.taken)} are passed over: each adds a rule under an identity the "
                    "ruleset holds with a text of its own)" if candidate.taken else "")

    def _patched_rule_set(self, prev_rule_set_path: Path, patch_path: Path, *, unfinished: str | None) -> str:
        return patched_rule_set(self.ra_psrl, prev_rule_set_path, patch_path, unfinished=unfinished)

    def _score_candidates(self, rule_set_dirs: Mapping[int, Path], *, scenario_set_path: Path | None = None,
                          resume: bool = False) -> tuple[Dict[int, RewardDict], List[str]]:
        """Return the rewards of the candidates that could be scored, and the errors of those that could not: on the
        step's set, or on `scenario_set_path` (a part of it); with `resume`, each was scored in its directory on the
        set's first scenarios before, and those judgments stand."""
        reward_map: Dict[int, RewardDict] = {}
        errors: List[str] = []
        # named only when set: a step that screens nothing calls the environment as before
        part = {} if scenario_set_path is None else {"scenario_set_path": scenario_set_path}
        resumed = {"resume": True} if resume else {}
        for idx, rule_set_dir in rule_set_dirs.items():
            rule_set_path = rule_set_dir / POSTERIOR_SAMPLE_FNAME
            try:
                reward_map[idx] = self.ra_env.get_reward(rule_set_path=rule_set_path, output_dir=rule_set_dir,
                                                         candidate=idx, **part, **resumed)
            except IntentScoringError as error:
                logger.warning(f"Skipping candidate {idx}: {error}")
                save_string_to_file(str(error), rule_set_dir / PATCH_ERROR_FNAME, overwrite=True)
                errors.append(str(error))
        return reward_map, errors

    def _score_screened(self, ra_dir: Path, rule_set_dirs: Mapping[int, Path]
                        ) -> tuple[Dict[int, RewardDict], List[str], List[int]]:
        """Score the step's candidates as `_score_candidates` does, screened when the run screens and the step is
        large enough (`Screening.applies`): every candidate is scored on the dev subset of the step's set, compared
        there as the step's rewards are, and only the best go on to the whole set, their dev judgments standing. The
        step's set is then read with its dev subset first (`SCREENED_SCENARIO_SET_FNAME`), by the incumbent too, and
        `SCREEN_FNAME` records the subset, each candidate's reward on it and which went on. A candidate that fails
        the run's intent gate on the dev subset does not go on, whatever it scored there: it is logged and recorded
        in `SCREEN_FNAME`. Return the rewards, the errors, and the candidates the gate turned away at the screen:
        they were scored, so their step did not stand unopposed, and are in no reward_all.jsonl."""
        screening = self.rewards.screening
        skipped = frozenset() if self.ra_env.skips is None else frozenset(self.ra_env.skips.skipped)
        plan = None if screening is None else screening.plan(
            self.ra_env.scenario_set_path, ra_dir, candidates=len(rule_set_dirs), seed=self.judge.seed,
            skipped=skipped)
        if plan is None:
            return (*self._score_candidates(rule_set_dirs), [])
        self.ra_env.scenario_set_path = plan.ordered_path
        screened, errors = self._score_candidates(rule_set_dirs, scenario_set_path=plan.dev_path)
        screened = self.ra_env.compared(screened, rule_set_dirs)
        chosen = finalists(screened, screening.top_k)
        rejected = gate_rejected(screened)
        self._log_gate_rejections(screened, rejected)
        logger.info("Episode %d: screened %d candidates on %d scenarios; %s go on to the %d of the step's set",
                    self.episode_num, len(screened), len(plan.dev_ids), chosen, plan.judged)
        write_json_sidecar(ra_dir / SCREEN_FNAME, plan.record(screened, chosen))
        reward_map, later = self._score_candidates({index: rule_set_dirs[index] for index in sorted(chosen)},
                                                   resume=True)
        return reward_map, errors + later, rejected

    def _log_gate_rejections(self, rewards: Mapping[int, RewardDict], rejected: List[int]) -> None:
        for index in rejected:
            gate = intent_gate(rewards[index])
            logger.info("Episode %d: candidate %d fails the intent gate (worst rule score %.2f, rejected at %g or "
                        "above%s) and cannot be kept; its effective reward was %.4f", self.episode_num, index,
                        gate["worst"], gate["threshold"], "" if gate["mean"] is not None else "; a rule was deleted",
                        rewards[index]["effective_reward"])

    def _eligible(self, reward_map: Mapping[int, RewardDict]) -> Dict[int, RewardDict]:
        """Return the step's scored rulesets that may be kept: all of them without an intent gate, else those that
        passed it. The ruleset that stands when no candidate replaces it (the incumbent; in episode 0 the starting
        ruleset) must be one of them: it passed when it was kept and a run keeps its scores, so a failure here is no
        candidate's and the episode fails (RuntimeError) rather than keep a ruleset the gate turns away."""
        rejected = gate_rejected(reward_map)
        standing = INCUMBENT_INDEX if INCUMBENT_INDEX in reward_map else None
        if rejected and (standing in rejected or len(rejected) == len(reward_map)):
            failed = standing if standing in rejected else rejected[0]
            gate = intent_gate(reward_map[failed])
            raise RuntimeError(
                f"episode {self.episode_num}: the ruleset that stands when no candidate replaces it "
                f"({'the incumbent' if failed == INCUMBENT_INDEX else f'candidate {failed}'}) fails the intent gate "
                f"(worst rule score {gate['worst']:g}, rejected at {gate['threshold']:g} or above), so the step has "
                "no ruleset to keep. A kept ruleset passed the gate and its scores are kept for the run: the "
                "starting ruleset's own scores are over the gate, or the run's kept scores were lost")
        self._log_gate_rejections(reward_map, rejected)
        return {index: reward for index, reward in reward_map.items() if index not in rejected}

    def _drop_repeated(self, rule_set_dirs: dict[int, Path], standing: Path | None) -> None:
        """Take out of `rule_set_dirs` each candidate, whatever made it, whose ruleset is the same as the step's
        `standing` ruleset or as an earlier candidate's (`repeated_candidates`): no judge is asked about it, and its
        directory records which ruleset it repeats and why it has no reward (`record_repeat`)."""
        for index, repeats in repeated_candidates(rule_set_dirs, standing).items():
            record_repeat(rule_set_dirs.pop(index), repeats)
            logger.info("Episode %d: candidate %d is not scored: %s", self.episode_num, index, repeat_reason(repeats))

    def _score_incumbent(self, incumbent_dir: Path) -> RewardDict:
        """Return the incumbent's reward on the step's set. It is scored once: its scoring writes its panel outputs
        before the intent rubric, which already retries its own greedy call. No other reward stands in for it (one from
        an earlier episode is on another set), so when it is not scored the episode fails before any candidate is
        compared, kept or recorded."""
        scored, failed = self._score_candidates({INCUMBENT_INDEX: incumbent_dir})
        if scored:
            return scored[INCUMBENT_INDEX]
        raise RuntimeError(f"episode {self.episode_num}: the incumbent could not be scored, so no candidate can be "
                           f"compared with it on the same set: {failed[-1]}")

    def _evaluate_rule_sets_and_update_history(
        self,
        ra_dir: Path,
        rule_set_dirs: dict[int, Path],
        previous: tuple[int, Path] | None = None,
        incumbent: Path | None = None,
    ) -> tuple[RewardDict, Path, bool]:
        """Score the candidates and keep the best; with no candidate left, `previous` (its sample index and ruleset)
        stands, scored on this episode's scenarios. An `incumbent` ruleset is scored after them, as candidate
        `INCUMBENT_INDEX` in its own directory, and stays unless a candidate scores higher; the episode fails when it
        cannot be scored (`_score_incumbent`). Under an intent gate a candidate that fails it is scored and recorded
        as any other, and is not among those the best is chosen from (`_eligible`): when every candidate fails, the
        incumbent stays, and the step is not one whose ruleset stood unopposed. With
        `rule_amendment.dedupe_candidates`, a candidate whose ruleset the step's standing ruleset or an earlier
        candidate already is, is not scored (`_drop_repeated`); a step all of whose candidates repeat is unopposed.
        When the ruleset kept was the step's extra candidate, its trajectory holds the shared edit that made it."""
        logger.info(f"Rule set evaluation for episode {self.episode_num}")
        if self.rewards.dedupe_candidates:
            # the ruleset the step revises is its incumbent, which a run that leaves repeats unscored scores
            # (`RewardSettings.from_config`); episode 0 revises none
            self._drop_repeated(rule_set_dirs, incumbent)
        reward_map, errors, screen_rejected = self._score_screened(ra_dir, rule_set_dirs)
        # a step that compares nothing: its ruleset stands whatever the agent's sessions did, once it is scored (the
        # incumbent, alone in the step's reward_all.jsonl; without one, `previous` under its sample index). A
        # candidate the screen scored and the intent gate turned away was compared
        unopposed = not reward_map and not screen_rejected and (incumbent is not None or previous is not None)

        if incumbent is not None:
            rule_set_dirs[INCUMBENT_INDEX] = ra_dir / INCUMBENT_DIRNAME
            rule_set_dirs[INCUMBENT_INDEX].mkdir(parents=True, exist_ok=True)
            copyfile(incumbent, rule_set_dirs[INCUMBENT_INDEX] / POSTERIOR_SAMPLE_FNAME)
            reward_map[INCUMBENT_INDEX] = self._score_incumbent(rule_set_dirs[INCUMBENT_INDEX])
        elif not reward_map and previous is not None:
            index, previous_path = previous
            rule_set_dirs[index] = self._create_batch_dir(ra_dir, index)
            copyfile(previous_path, rule_set_dirs[index] / POSTERIOR_SAMPLE_FNAME)
            reward_map, errors = self._score_candidates({index: rule_set_dirs[index]})
        if not reward_map:
            raise ValueError(f"no candidate of episode {self.episode_num} could be scored: {errors[-1]}")
        if unopposed:
            self.unopposed_episodes.append(self.episode_num)
            logger.warning(f"Episode {self.episode_num}: no candidate was scored (each failed to apply, could not "
                           "be scored, or repeated a ruleset of the step), so the current ruleset stands unopposed "
                           f"({len(self.unopposed_episodes)} of the run's rule-amendment steps so far: episodes "
                           f"{self.unopposed_episodes})")
        reward_map = self.ra_env.compared(reward_map, rule_set_dirs)

        save_data_to_jsonl(reward_map, ra_dir / REWARD_ALL_FNAME)

        for idx, reward_dict in reward_map.items():
            self.run_logger.log({"rule_set_idx": idx, "reward": reward_dict}, step=self.episode_num)

        optimal_idx = self.ra_psrl.choose_optimal_rule_set(reward_map=self._eligible(reward_map),
                                                           keep=INCUMBENT_INDEX)
        if INCUMBENT_INDEX in reward_map:
            logger.info("Episode %d: %s (incumbent's effective reward %.4f)", self.episode_num,
                        "the incumbent stays" if optimal_idx == INCUMBENT_INDEX else f"candidate {optimal_idx} replaces it",
                        reward_map[INCUMBENT_INDEX]["effective_reward"])
        optimal_posterior_path = rule_set_dirs[optimal_idx] / POSTERIOR_SAMPLE_FNAME
        optimal_rule_set_path = ra_dir / OPTIMAL_RULE_SET_FNAME
        copyfile(optimal_posterior_path, optimal_rule_set_path)
        self.optimal_rule_set_path = optimal_rule_set_path
        optimal_reward_dict: RewardDict = reward_map[optimal_idx]
        save_data_to_jsonl(
            {
                "optimal_rule_set_index": optimal_idx,
                "reward": optimal_reward_dict,
            },
            ra_dir / REWARD_OPTIMAL_FNAME,
        )

        trajectory = RATrajectory(
            action=build_rule_set_string_from_file(optimal_rule_set_path),
            reward=optimal_reward_dict,
        )
        if self.rewards.weights.inconsistency_feedback:
            trajectory["inconsistency"] = self.ra_env.inconsistency_feedback(optimal_idx)
        shared_edit = recorded_shared_edit(rule_set_dirs[optimal_idx])
        if shared_edit is not None:
            # the kept ruleset was the step's extra candidate: the history says which run's edit made it
            trajectory["shared_edit"] = shared_edit
        self.ra_psrl.update_history(trajectory)

        self.ra_env.update_optimal_reward(optimal_reward_dict["effective_reward"])

        terminated = self.ra_env.check_termination()
        return optimal_reward_dict, optimal_rule_set_path, terminated

    def _take_up(self, source: Path, state: RunState) -> Path:
        """Take the run at `source` up where it stood as `state`: copy its episodes up to the last of them into this
        run's directory, which is all the episodes to come read of it, and give both agents, both environments and
        the trainer what they held when that episode ended. Return the ruleset the next episode revises."""
        last = state.last_episode
        copy_episodes(source, self.output_dir, state, self.rewards.weights)
        self.episode_num = last
        self.ra_env.restore(state.ra_rewards)
        self.sg_env.restore(state.sg_rewards)
        self.ra_psrl.restore(state.ra_history, state.ra_prior)
        self.sg_psrl.restore(state.sg_history, state.sg_prior, batches=state.batches)
        if self.skips is not None:
            self.skips.take_up(state.skipped)
        if self.ra_env.intent is not None:
            # the scores that run kept: a text it scored is not judged again, and scores as it did there
            self.ra_env.intent.restore(scored_directories(self.output_dir, last))
        term = self.ra_env.inconsistency
        if term is not None and term.run_cache:
            # the single-rule verdicts that run kept: a prompt it judged is not judged again, and reads as it did there
            term.restore(scored_directories(self.output_dir, last))
        self.accumulated_optimal_scenarios = state.accumulated
        self.curr_ra_avg_entropy_reward = state.entropy_reward
        self.unopposed_episodes = list(state.unopposed_episodes)
        self.optimal_rule_set_path = (self.output_dir / f"episode_{last}" / "rule_amendment"
                                      / OPTIMAL_RULE_SET_FNAME)
        log_with_header(f"Continuing {source} after its episode {last}: {len(self.accumulated_optimal_scenarios)} "
                        f"accumulated scenarios, {len(state.skipped)} skipped")
        return self.optimal_rule_set_path

    def handle_episode_zero(self) -> tuple[Path, bool, bool]:
        """Generate the initial scenarios and evaluate the initial ruleset; return (optimal ruleset path, sg_terminated,
        ra_terminated)."""
        episode_zero_dir, sg_dir, ra_dir, ruleset_dir, rule_set_path = self._initialize_episode_zero_dirs()
        log_with_header("Initial scenario generation")

        self.sg_env.reset(rule_set_path=rule_set_path, episode_num=self.episode_num)
        sg_terminated = self.sg_step(sg_dir=sg_dir)

        accumulated_scenario_path = self._save_accumulated_scenario_set(episode_dir=episode_zero_dir)

        log_with_header("Initial rule set evaluation")
        self.ra_env.reset(scenario_set_path=self._step_scenario_set(episode_zero_dir, accumulated_scenario_path),
                          episode_num=self.episode_num)

        # episode 0 has one candidate: the initial ruleset
        rule_set_dirs: dict[int, Path] = {0: ruleset_dir}

        optimal_reward_dict, optimal_rule_set_path, ra_terminated = self._evaluate_rule_sets_and_update_history(ra_dir=ra_dir, rule_set_dirs=rule_set_dirs)
        logger.info(f"Initial rule set reward dict:\n\t{optimal_reward_dict}")

        self.curr_ra_avg_entropy_reward = optimal_reward_dict["entropy_reward"]

        return optimal_rule_set_path, sg_terminated, ra_terminated

    def terminate_training(self, ra_terminated: bool, sg_terminated: bool) -> bool:
        self._log_usage()
        if ra_terminated or sg_terminated:
            log_with_header(f"Episode {self.episode_num} terminated (RA={ra_terminated}, SG={sg_terminated})")
            self.stopped_by = tuple(
                name for name, fired in (("rule_amendment", ra_terminated), ("scenario_generation", sg_terminated))
                if fired
            )
            return True
        if self.episode_num >= self.max_episodes:
            log_with_header(f"Episode {self.episode_num} terminated (reached max_episodes ({self.max_episodes}))")
            self.stopped_by = ("max_episodes",)
            return True
        return False

    def _initialize_episode_zero_dirs(self) -> tuple[Path, Path, Path, Path, Path]:
        episode_zero_dir, sg_dir, ra_dir = self._create_episode_dirs(episode_num=0)
        rule_set_string = build_rule_set_string_from_file(self.initial_rule_set_path)

        ruleset_dir = self._create_batch_dir(ra_dir, 0)
        rule_set_path = ruleset_dir / POSTERIOR_SAMPLE_FNAME
        save_rule_set_as_jsonl(rule_set_string, rule_set_path)

        sg_prior_path = sg_dir / PRIOR_FNAME
        save_data_to_jsonl({"prior": self.task_spec.get_sg_prior()}, sg_prior_path)
        logger.info(f"Scenario generation prior saved to {sg_prior_path}")

        ra_prior_path = ra_dir / PRIOR_FNAME
        save_data_to_jsonl({"prior": self.task_spec.get_ra_prior(self.rewards.weights)}, ra_prior_path)
        logger.info(f"Rule amendment prior saved to {ra_prior_path}")

        return episode_zero_dir, sg_dir, ra_dir, ruleset_dir, rule_set_path

    def _create_episode_dirs(self, episode_num: int) -> tuple[Path, Path, Path]:
        episode_dir = self.output_dir / f"episode_{episode_num}"
        episode_dir.mkdir(parents=True, exist_ok=True)
        sg_dir = episode_dir / "scenario_generation"
        sg_dir.mkdir(parents=True, exist_ok=True)
        ra_dir = episode_dir / "rule_amendment"
        ra_dir.mkdir(parents=True, exist_ok=True)
        return episode_dir, sg_dir, ra_dir

    def _create_batch_dir(self, parent_dir: Path, batch_idx: int) -> Path:
        batch_dir = parent_dir / f"sample_{batch_idx}"
        batch_dir.mkdir(parents=True, exist_ok=True)
        return batch_dir

    def _step_scenario_set(self, episode_dir: Path, accumulated_path: Path) -> Path:
        """Return the scenarios the episode's rule-amendment step scores on: the accumulated set at
        `accumulated_path`; for a run with natural scenarios, that set and then the natural scenarios it does not
        hold (`NaturalScenarios.pooled`), written beside it as `POOLED_SCENARIO_SET_FNAME`. The accumulated set, in
        the run and in its file, is left as it is."""
        if self.natural is None:
            return accumulated_path
        accumulated = [experience["scenario"] for experience in self.accumulated_optimal_scenarios]
        pooled = self.natural.pooled(accumulated)
        pooled_path = episode_dir / POOLED_SCENARIO_SET_FNAME
        save_data_to_jsonl(pooled, pooled_path)
        logger.info("Episode %d: the rule-amendment step scores on %d scenarios, %d accumulated and %d natural",
                    self.episode_num, len(pooled), len(accumulated), len(pooled) - len(accumulated))
        return pooled_path

    def _save_accumulated_scenario_set(self, episode_dir: Path) -> Path:
        accumulated_path = episode_dir / ACCUMULATED_SCENARIO_SET_FNAME
        accumulated_scenario_set = [experience["scenario"] for experience in self.accumulated_optimal_scenarios]
        if not accumulated_path.exists():
            save_data_to_jsonl(accumulated_scenario_set, accumulated_path)
            logger.info(f"Saved {len(accumulated_scenario_set)} accumulated scenarios to {accumulated_path}")
        else:
            logger.info(f"Accumulated scenarios already saved to {accumulated_path}")
        return accumulated_path
