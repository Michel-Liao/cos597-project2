from __future__ import annotations

import dataclasses
import json
import logging
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from omegaconf import DictConfig

from ruleforge.core.artifacts import write_text_atomically
from ruleforge.core.constants import OPTIMAL_RULE_SET_FNAME, PRIME_AGENT_DIRNAME
from ruleforge.judges.batch_api import ProviderRefused
from ruleforge.optimize.agents.prime.relay import RELAYED, KeyRelay, provider_key
from ruleforge.optimize.agents.prime.runner import (EVENTS_FNAME, WORK_DIRNAME, SessionResult, patch_of, preflight,
                                                    refinement, run_sessions, usage)
from ruleforge.optimize.agents.prime.settings import PrimeAgentSettings
from ruleforge.optimize.agents.prime.workspace import (DATA_DIRNAME, GATE, OUTCOME_DATA_DIRNAME, TASK_FNAME,
                                                       outcome_text, task_text, write_data, write_workspace)
from ruleforge.optimize.agents.psrl_rule_amendment import PSRLRuleAmendment
from ruleforge.optimize.agents.rlm.context import build_context, candidates_summary, summary
from ruleforge.optimize.input_output import save_data_to_jsonl
from ruleforge.optimize.patches import apply_patch, checked_rule_set
from ruleforge.optimize.shared_edits import files_hold
from ruleforge.rulesets.rules import build_rule_set_string_from_file
from ruleforge.tasks.history import RATrajectory, RewardWeights
from ruleforge.tasks.spec import BaseTaskSpec

if TYPE_CHECKING:
    from ruleforge.optimize.judging import ValidatedJudge

logger = logging.getLogger(__name__)

#: The file a refining run is told its episode's outcome in, in its session's working directory.
OUTCOME_FNAME = "outcome.md"
#: The prompt that has Prime Agent refine what every later session of the run starts with.
REFINE = "/refine --global"


class PrimeAgentRuleAmendment(PSRLRuleAmendment):
    """The rule amender with each candidate patch written by Prime Agent (Karten et al., arXiv:2608.23552), a
    general self-improving agent, run headless against an OpenAI-compatible endpoint or a provider of its catalog:
    `best_of_n` sessions at once, each in a working directory holding the task and the REPL amender's evidence as JSON
    files. Its sessions share the run's agent directory, which holds what Prime Agent keeps between sessions; after
    an episode's scoring each session is told the outcome and refines that state, in place of the plain prior update,
    and the prior is not rewritten. The model is the endpoint's or the provider's, not the run's agent engine. A
    provider's sessions reach it through a relay the amender serves from its first step until `close`
    (`relay.KeyRelay`), which keeps the provider's key: a session holds a token made for its step's sessions in its
    place. It refuses to start where the release holds no binary or the sandbox does not hold (`preflight`), or where a
    provider's key is unset, and it ends the run (`ProviderRefused`) once the provider has answered a session as it
    would every further call: a rejected key, a spent quota, a model it does not serve."""

    def __init__(self, task_spec: BaseTaskSpec, ra_cfg: DictConfig, backend: "ValidatedJudge", *,
                 weights: RewardWeights, output_dir: Path) -> None:
        super().__init__(task_spec, ra_cfg, backend, weights=weights)
        self.settings = PrimeAgentSettings.from_config(ra_cfg)
        self.screened = bool(ra_cfg.get("screen_size", 0))
        self.agent_dir = Path(output_dir) / PRIME_AGENT_DIRNAME
        if self.sessions_billed:
            provider_key(self.settings.provider, os.environ)  # unset: refused now, not at the first step
        preflight(self.settings, self.agent_dir)
        #: Between the sessions and a billed provider, from the first step that runs sessions until `close`.
        self.relay: Optional[KeyRelay] = None
        # every trajectory with its per-scenario readings, as the REPL amender holds them
        self.full_history: List[RATrajectory] = []
        # the last step's sessions, by index: where each ran and how it ended
        self.directories: Dict[int, Path] = {}
        self.results: Dict[int, SessionResult] = {}

    def update_history(self, trajectory: RATrajectory) -> None:
        self.full_history.append(trajectory)
        super().update_history(trajectory)

    @property
    def sessions_billed(self) -> bool:
        return not self.settings.served_here

    def sessions(self, *args: Any, **named: Any) -> Dict[int, SessionResult]:
        """Run sessions (`run_sessions`) in the run's agent directory. A billed provider's sessions are given a token
        as its key, never the key: one made for them, which the relay answers while they run and not after."""
        if self.relay is None:
            return run_sessions(*args, agent_dir=self.agent_dir, **named)
        try:
            return run_sessions(*args, agent_dir=self.agent_dir, **named,
                                credentials={RELAYED[self.settings.provider][0]: self.relay.renew()})
        finally:
            self.relay.revoke()

    def close(self) -> None:
        """End the relay, if one was started: nothing is answered from here on."""
        if self.relay is not None:
            self.relay.close()
            self.relay = None

    def prepare_agent_dir(self) -> None:
        """Start the relay of a billed provider if none runs, and write the run's agent directory: Prime Agent's
        provider and model (anew each time: they are the run's, and a relay's address is this process's), and, where
        it holds none, its settings with no telemetry, which Prime Agent keeps from there. Each is written as a new
        file put in its place, so a link a session left under its name is replaced, not followed."""
        if self.sessions_billed and self.relay is None:
            self.relay = KeyRelay.of(self.settings.provider, self.settings.model, os.environ)
        models = self.settings.models(None if self.relay is None else self.relay.base_url)
        write_text_atomically(self.agent_dir / "models.json", json.dumps(models, indent=1) + "\n")
        if not (self.agent_dir / "settings.json").exists():
            write_text_atomically(self.agent_dir / "settings.json",
                                  json.dumps(self.settings.agent_settings(), indent=1) + "\n")

    def end_if_refused(self) -> None:
        """End the run (`ProviderRefused`) when the provider answered a session as it would every further call. Asked
        once a step's sessions are traced, so the trace holds what they did and used."""
        if self.relay is not None and self.relay.refusal is not None:
            raise ProviderRefused(f"{self.settings.provider} refused a Prime Agent session's call to "
                                  f"{self.settings.model}: {self.relay.refusal}")

    def gate(self, previous_rule_set: str):
        """Return the check a session's patch must pass: the trainer's, and it must change a rule."""
        def refusal(patch: str) -> Optional[str]:
            try:
                patched = checked_rule_set(apply_patch(previous_rule_set, patch, self.search_and_replace),
                                           "the patch")
            except ValueError as error:
                return str(error)
            return "the patch changes no rule" if patched == previous_rule_set else None

        return refusal

    def posterior_sampling(self, prev_rule_set_path: Path, trace_path: Optional[Path] = None) -> List[str]:
        """Return `best_of_n` candidate patches, one per Prime Agent session: the patch its working directory holds
        when the trainer accepts it, else what it holds (or nothing) with `unfinished_samples` saying why. The
        sessions run under `trace_path`'s directory; without one nothing can run."""
        if trace_path is None:
            raise ValueError("the Prime Agent amender runs its sessions under the directory of its trace: pass "
                             "trace_path")
        previous = build_rule_set_string_from_file(prev_rule_set_path)
        context = build_context(self.full_history, prev_rule_set_path, self.weights,
                                self.task_spec.task.scenario_fields)
        if self.shared_edits is not None:
            # the edits other runs kept: listed in the task after the prior, and held as a file beside the evidence
            self.shared_edits.hold_in(context)
        prior = self.knowledge(files_hold(DATA_DIRNAME))
        task = task_text(self.weights, self.task_spec.get_ra_environment_description(self.weights), previous,
                         prior, summary(context, self.full_history, self.weights), self.screened)
        self.prepare_agent_dir()
        root = Path(trace_path).parent / PRIME_AGENT_DIRNAME
        self.directories = {index: root / f"session_{index}" for index in range(int(self.ra_cfg.best_of_n))}
        for directory in self.directories.values():
            write_workspace(directory / WORK_DIRNAME, task, context)
        gate = self.gate(previous)
        command = self.settings.command([f"@{TASK_FNAME}"], gate=GATE)
        self.results = self.sessions(self.settings, {index: command for index in self.directories},
                                     self.directories, gate=gate)
        answers, self.unfinished_samples = [], {}
        for index, directory in self.directories.items():
            patch = patch_of(directory)
            refusal = "wrote no patch" if patch is None else gate(patch)
            if refusal is not None:
                self.unfinished_samples[index] = f"ended without an accepted patch: {refusal}"
            answers.append(patch or "")
        sessions = [{"index": index, "exit_code": result.exit_code, "wall_s": round(result.wall_s, 3),
                     "session_id": result.session_id, "checks": result.checks,
                     "usage": usage(self.directories[index] / EVENTS_FNAME)}
                    for index, result in sorted(self.results.items())]
        save_data_to_jsonl({
            "call": "posterior_sampling", "prompt": {"system_prompt": "", "user_prompt": task}, "result": answers,
            "unfinished": self.unfinished_samples,
            "prime_agent": {"settings": self.settings.record(), "command": command, "sessions": sessions}},
            Path(trace_path))
        logger.info(f"Prime Agent sampling: {len(answers) - len(self.unfinished_samples)} of {len(answers)} sessions "
                    "wrote an accepted patch")
        log_usage("sampling", sessions)
        self.end_if_refused()
        return answers

    def posterior_update(self, trace_path: Optional[Path] = None) -> str:
        """Have Prime Agent refine what it keeps between sessions, and return the prior unchanged. Each session
        that can be resumed is told the episode's outcome, given the scored evidence (`OUTCOME_DATA_DIRNAME`) and
        asked to refine, one after another, each with an equal share of what is left of
        `prime_agent_step_wall_seconds`. The trace says of each what its stream says of it (`refinement`: the model
        decides whether to refine, and the exit code is 0 either way) or why it was not resumed. With
        `prime_agent_refine` off, or without `trace_path`, nothing runs."""
        if not self.settings.refine or trace_path is None:
            return self.prior
        chosen = Path(trace_path).parent / OPTIMAL_RULE_SET_FNAME
        context = build_context(self.full_history, chosen, self.weights, self.task_spec.task.scenario_fields)
        rows = {row["index"]: row for row in context["candidates"]}
        rewards = candidates_summary(context)
        refined: List[Dict[str, Any]] = []
        resumable_remaining = sum(result.session_id is not None for result in self.results.values())
        started = time.monotonic()
        try:
            for index, result in sorted(self.results.items()):
                if result.session_id is None:
                    refined.append({"index": index, "skipped": "its run named no session to resume"})
                    continue
                remaining_seconds = self.settings.step_wall_seconds - (time.monotonic() - started)
                session_seconds = remaining_seconds / resumable_remaining
                resumable_remaining -= 1
                if session_seconds <= 0:
                    refined.append({"index": index, "skipped": "the step's wall budget was spent"})
                    continue
                row = rows.get(index)
                told = ("It was not scored." if row is None or not row["scored"]
                        else f"Its total reward is {row['reward']['effective']}"
                             f"{', and the episode kept it' if row['chosen'] else ''}.")
                work = self.directories[index] / WORK_DIRNAME
                write_data(work / OUTCOME_DATA_DIRNAME, context)
                # as a new file put in its place: a link the session left under the name is not written through
                write_text_atomically(work / OUTCOME_FNAME, outcome_text(index, told, rewards))
                command = self.settings.command([f"@{OUTCOME_FNAME}", REFINE], resume=result.session_id)
                directory = self.directories[index].with_name(f"{self.directories[index].name}_refine")
                directory.mkdir(parents=True, exist_ok=True)
                # Prime Agent resumes a session only from the directory it ran in, under that directory's own path:
                # the refining run works there, and only its streams go to a directory of its own
                ended = self.sessions(dataclasses.replace(self.settings, step_wall_seconds=session_seconds),
                                      {index: command}, {index: directory}, work_directories={index: work},
                                      gate=lambda patch: "the episode is over")[index]
                refined.append({"index": index, "exit_code": ended.exit_code, "wall_s": round(ended.wall_s, 3),
                                **refinement(directory / EVENTS_FNAME), "usage": usage(directory / EVENTS_FNAME)})
                self.end_if_refused()  # the sessions left would be refused as this one was
        finally:
            # an update a session's launch stops still records the sessions before it, and the rest as not reached
            reached = {row["index"] for row in refined}
            refined += [{"index": index, "skipped": "the update stopped before its refining run ended"}
                        for index in sorted(self.results) if index not in reached]
            save_data_to_jsonl({"call": "posterior_update", "result": [self.prior],
                                "prime_agent": {"refined": refined}}, Path(trace_path))
            log_usage("refining", refined)
        completed = sum(row.get("completed", False) for row in refined)
        logger.log(logging.INFO if completed == len(refined) else logging.WARNING,
                   f"Prime Agent refining: {completed} of {len(refined)} sessions refined what Prime Agent keeps")
        return self.prior


def log_usage(step: str, rows: List[Dict[str, Any]]) -> None:
    """Log the tokens the answers of a step's sessions reported using, from the trace's rows of those that ran."""
    used = [row["usage"] for row in rows if "usage" in row]
    logger.info("Prime Agent %s: the sessions' answers used %d input and %d output tokens", step,
                sum(row["input_tokens"] + row["cached_input_tokens"] for row in used),
                sum(row["output_tokens"] for row in used))


__all__ = ["OUTCOME_FNAME", "PrimeAgentRuleAmendment", "REFINE"]
