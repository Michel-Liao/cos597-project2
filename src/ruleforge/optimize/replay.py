from __future__ import annotations

import argparse
import dataclasses
from contextlib import nullcontext
import functools
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple

from omegaconf import DictConfig

from ruleforge.core.artifacts import write_text_atomically
from ruleforge.core.constants import (
    OPTIMAL_RULE_SET_FNAME,
    PATCH_ERROR_FNAME,
    PATCH_FNAME,
    POSTERIOR_SAMPLE_FNAME,
    POSTERIOR_SAMPLING_TRACE_FNAME,
    PRIOR_FNAME,
)
from ruleforge.optimize.agents.psrl_rule_amendment import PSRLRuleAmendment
from ruleforge.optimize.agents.rlm import RLMRuleAmendment
from ruleforge.optimize.agents.rlm.prompts import first_prompt
from ruleforge.optimize.input_output import save_string_to_file
from ruleforge.optimize.patches import patched_rule_set
from ruleforge.optimize.run_artifacts import (candidate_dir, read_json, recorded_feedback, recorded_ra_trajectory,
                                              run_config, unfinished_copy)
from ruleforge.optimize.scoring import RewardSettings
from ruleforge.optimize.shared_edits import recorded_shared_edits, tried_rows
from ruleforge.core.files import process_jsonl_file
from ruleforge.rulesets.rules import build_rule_set_string_from_file, parse_rule_set_text, save_rule_set_as_jsonl
from ruleforge.tasks.history import RewardWeights
from ruleforge.tasks.spec import BaseTaskSpec, build_task_spec

if TYPE_CHECKING:
    from ruleforge.judges.backend import ModelBackend
    from ruleforge.optimize.judging import ValidatedJudge

#: The amenders `--sample` runs.
ARMS = ("plain", "rlm")
#: What `--sample` writes beside the samples.
SUMMARY_FNAME = "replay_summary.json"


def amender_at(run_dir: Path, episode: int, task_spec: BaseTaskSpec, weights: RewardWeights, *,
               amender: Callable[..., PSRLRuleAmendment] = PSRLRuleAmendment,
               backend: Optional["ValidatedJudge"] = None) -> tuple[PSRLRuleAmendment, Path]:
    """Return a run's rule amender (an `amender`, calling `backend`) as it stood when episode ``episode`` (1 or later)
    began, rebuilt from the run's artifacts under ``weights``, and the ruleset it revises. Its history holds episodes 0
    to ``episode - 1``: each chosen ruleset and its reward, and with the term's feedback on, that candidate's term; its
    prior is the one episode ``episode - 1`` wrote. A run that was given the edits other runs kept
    (`rule_amendment.shared_edits_path`) recorded them, and from the first episode whose step read them the amender
    holds them, as it did then: the edits of the newest file the run had been given by that episode
    (`SharedEdits.at`). Raises ValueError when the run's record of its shared edits is damaged, when it is missing
    and the run was given some (`recorded_shared_edits`: ``task_spec``'s config names a file, or an earlier episode
    tried an edit), and when an extra candidate of an earlier episode is no edit of the file the record says its
    step read (`tried_rows`): the edits the amender was shown could not be told."""
    if episode < 1:
        raise ValueError(f"episode {episode}: the amender first samples in episode 1")
    agent = amender(task_spec, task_spec.ra_cfg, backend, weights=weights)
    previous = Path(run_dir) / f"episode_{episode - 1}" / "rule_amendment"
    agent.restore([recorded_ra_trajectory(Path(run_dir) / f"episode_{number}" / "rule_amendment", weights)
                   for number in range(episode)], read_json(previous / PRIOR_FNAME)["prior"])
    named = task_spec.ra_cfg.get("shared_edits_path")
    shared = recorded_shared_edits(run_dir, named=None if named is None else str(named), last=episode - 1)
    if shared is not None:
        # for its refusals: a record whose files do not fit the earlier episodes' extra candidates is not rebuilt from
        tried_rows(run_dir, episode - 1, shared)
        agent.shared_edits = shared.at(episode)
    return agent, previous / OPTIMAL_RULE_SET_FNAME


def sampling_prompt(run_dir: Path, episode: int, task_spec: BaseTaskSpec, weights: RewardWeights) -> Dict[str, str]:
    """Return the posterior-sampling prompt a run's amender is given in episode ``episode`` under ``weights``, rebuilt
    from the run's artifacts (``amender_at``)."""
    agent, previous = amender_at(run_dir, episode, task_spec, weights)
    return agent.posterior_sampling_prompt(previous)


def rlm_prompt(run_dir: Path, episode: int, task_spec: BaseTaskSpec, weights: RewardWeights) -> Tuple[str, int]:
    """Return the REPL amender's first root prompt in episode ``episode``, rendered, and the size of its REPL's
    variables as JSON, rebuilt from the run's artifacts (``amender_at``); no model code runs."""
    agent, previous = amender_at(run_dir, episode, task_spec, weights,
                                 amender=functools.partial(RLMRuleAmendment, preflight=False))
    system_prompt, user_prompt, context = agent.root_prompt(previous)
    return render(first_prompt(system_prompt, user_prompt, agent.settings)), len(json.dumps(context))


def start_agent(config: DictConfig) -> Tuple["ValidatedJudge", "ModelBackend"]:
    """Start the engine a run's agents called and return it as they called it, and the backend to close: the Hydra
    program's engine-sharing rule and retry budget (`shares_engine`, `validated`)."""
    from ruleforge.judges.backend import ModelBackend
    from ruleforge.judges.batch_api import require_spend_confirmation
    from ruleforge.optimize.judging import shares_engine, validated

    if config.get("judge_model") is None:
        raise ValueError("the run's config names no model (a run launched by the Hydra program records its judge's): "
                         "--sample cannot start its agent")
    backend = ModelBackend(config.judge_model if shares_engine(config) else config.agent_model)
    if backend.capabilities.billed_per_call:
        try:
            require_spend_confirmation()
        except BaseException:
            backend.close()
            raise
    return validated(backend), backend


def sample_episode(run_dir: Path, episode: int, *, arm: str, out: Path, backend: "ValidatedJudge",
                   weights: Optional[RewardWeights] = None) -> Dict[str, Any]:
    """Sample episode ``episode``'s candidate patches again with the plain amender or the REPL one (`arm`) from the
    run's rebuilt state, writing into ``out`` (new, or empty) what the trainer writes before scoring: each sample's
    patch and its ruleset or why it is refused, and the sampling's traces. Nothing is scored. Return the summary it
    writes to `SUMMARY_FNAME`: the valid samples, the unfinished ones, the wall time, what the amender was told under
    `weights` (the term's feedback, the instruction against rules about verdicts), the rules each valid patch changes
    and, with the term's feedback, the rules most often read yes on the revised ruleset's inconsistent scenarios (do the
    patches touch them?); for the REPL arm also its trace row's caps fired, turn timings and sessions."""
    if arm not in ARMS:
        raise ValueError(f"--sample {arm!r}: one of {list(ARMS)}")
    out = Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"{out} exists and is not an empty directory")
    out.mkdir(parents=True, exist_ok=True)
    config = run_config(run_dir)
    weights = weights or RewardSettings.from_config(config).weights
    agent, previous = amender_at(run_dir, episode, build_task_spec(config), weights,
                                 amender=RLMRuleAmendment if arm == "rlm" else PSRLRuleAmendment, backend=backend)
    started = time.monotonic()
    patches = agent.posterior_sampling(previous, trace_path=out / POSTERIOR_SAMPLING_TRACE_FNAME)
    wall = time.monotonic() - started
    valid, changed = [], {}
    before = dict(parse_rule_set_text(build_rule_set_string_from_file(previous)))
    for index, patch in enumerate(patches):
        sample_dir = out / f"sample_{index}"
        save_string_to_file(patch, sample_dir / PATCH_FNAME, overwrite=True)
        try:
            ruleset = patched_rule_set(agent, previous, sample_dir / PATCH_FNAME,
                                       unfinished=agent.unfinished_samples.get(index))
        except ValueError as error:
            save_string_to_file(str(error), sample_dir / PATCH_ERROR_FNAME, overwrite=True)
            continue
        save_rule_set_as_jsonl(ruleset, sample_dir / POSTERIOR_SAMPLE_FNAME)
        valid.append(index)
        after = dict(parse_rule_set_text(build_rule_set_string_from_file(sample_dir / POSTERIOR_SAMPLE_FNAME)))
        changed[str(index)] = sorted(rule for rule in {*before, *after} if before.get(rule) != after.get(rule))
    feedback = agent.history[-1].get("inconsistency") if weights.inconsistency_feedback and agent.history else None
    summary = {"run_dir": str(run_dir), "episode": episode, "arm": arm, "samples": len(patches), "valid": valid,
               "unfinished": {str(index): reason for index, reason in agent.unfinished_samples.items()},
               "wall_seconds": round(wall, 3), "inconsistency_feedback": weights.inconsistency_feedback,
               "no_verdict_rules": weights.no_verdict_rules, "changed_rules": changed,
               "implicated_rules": None if feedback is None else [list(item) for item in feedback["yes_rules"][:5]]}
    if arm == "rlm":
        rlm = next(process_jsonl_file(out / POSTERIOR_SAMPLING_TRACE_FNAME))["rlm"]
        summary["rlm"] = {key: rlm[key] for key in ("caps_fired", "turns", "samples")}
    write_text_atomically(out / SUMMARY_FNAME, json.dumps(summary, indent=1) + "\n")
    return summary


def render(prompt: Dict[str, str]) -> str:
    """Return a prompt as one text: its system prompt, then its user prompt, each under a header."""
    return f"=== system_prompt ===\n{prompt['system_prompt']}\n\n=== user_prompt ===\n{prompt['user_prompt']}\n"


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Write the posterior-sampling prompt a run's rule amender is given in an episode, rebuilt from "
                    "the run's artifacts (read only); with --sample, sample the episode's patches again instead.")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--episode", type=int, nargs="+", required=True,
                        help="1 or later; --sample takes several")
    parser.add_argument("--feedback", action="store_true",
                        help="render with the inconsistency term's feedback on (rule_amendment.inconsistency_feedback)")
    parser.add_argument("--no-verdict-rules", action="store_true",
                        help="render with the instruction against rules about verdicts on "
                             "(rule_amendment.no_verdict_rules)")
    arm = parser.add_mutually_exclusive_group()
    arm.add_argument("--rlm", action="store_true",
                     help="write the REPL amender's first root prompt instead, and the size of its REPL's variables")
    arm.add_argument("--sample", choices=ARMS, nargs="+",
                     help="start the run's agent engine once and sample each episode's patches with the plain or the "
                          "REPL amender (or both, in the order given) into --out, a new directory (with more than one "
                          "episode or arm, into --out/ep<episode>/<arm>); nothing is scored")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--yes-spend", action="store_true",
                        help="let --sample call an agent model that bills each call")
    args = parser.parse_args(argv)
    if not args.sample and len(args.episode) != 1:
        parser.error("a prompt is written for one --episode")
    unfinished = unfinished_copy(args.run_dir)
    if unfinished is not None:
        parser.error(f"{args.run_dir} {unfinished}: its episodes are not a run's to replay. Replay the original "
                     "run, or a run that finished copying")
    config = run_config(args.run_dir)
    weights = RewardSettings.from_config(config).weights
    if args.feedback:
        weights = dataclasses.replace(weights, inconsistency_feedback=True)
    if args.no_verdict_rules:
        weights = dataclasses.replace(weights, no_verdict_rules=True)
    if args.sample:
        pairs = [(episode, arm) for episode in args.episode for arm in args.sample]
        from ruleforge.judges.batch_api import spend_confirmed

        # around the sampling too: a batch judge asks at each batch it creates
        with spend_confirmed() if args.yes_spend else nullcontext():
            backend, judge = start_agent(config)
            try:
                for episode, arm in pairs:
                    out = args.out if len(pairs) == 1 else args.out / f"ep{episode}" / arm
                    summary = sample_episode(args.run_dir, episode, arm=arm, out=out, backend=backend,
                                             weights=weights)
                    print(json.dumps(summary), flush=True)
            finally:
                judge.close()
        return
    episode = args.episode[0]
    if args.rlm:
        text, size = rlm_prompt(args.run_dir, episode, build_task_spec(config), weights)
        write_text_atomically(args.out, text)
        print(f"{args.out}: {len(text)} characters; the REPL's variables: {size} characters of JSON")
        return
    text = render(sampling_prompt(args.run_dir, episode, build_task_spec(config), weights))
    write_text_atomically(args.out, text)
    print(f"{args.out}: {len(text)} characters")


__all__ = ["ARMS", "SUMMARY_FNAME", "amender_at", "candidate_dir", "main", "recorded_feedback", "render", "rlm_prompt",
           "run_config", "sample_episode", "sampling_prompt", "start_agent"]


if __name__ == "__main__":
    main()
