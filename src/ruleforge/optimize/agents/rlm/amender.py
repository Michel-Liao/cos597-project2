from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from omegaconf import DictConfig

from ruleforge.core.constants import OPTIMAL_RULE_SET_FNAME, RLM_TRACE_FNAME
from ruleforge.optimize.agents.psrl_rule_amendment import PSRLRuleAmendment
from ruleforge.optimize.agents.rlm.context import build_context, candidates_summary, summary
from ruleforge.optimize.agents.rlm.loop import Gate
from ruleforge.optimize.agents.rlm.prompts import (clm_user_prompt, first_prompt, inventory, notebook_system_prompt,
                                                   root_system_prompt, root_user_prompt)
from ruleforge.optimize.agents.rlm.sandbox import ProcessTransport
from ruleforge.optimize.agents.rlm.session import ReplAgent
from ruleforge.optimize.agents.rlm.settings import RULE_AMENDMENT, RLMSettings
from ruleforge.optimize.input_output import save_data_to_jsonl
from ruleforge.optimize.patches import apply_patch, checked_rule_set
from ruleforge.optimize.shared_edits import REPL_HOLDS
from ruleforge.rulesets.rules import build_rule_set_string_from_file
from ruleforge.tasks.history import RATrajectory, RewardWeights
from ruleforge.tasks.spec import BaseTaskSpec

if TYPE_CHECKING:
    from ruleforge.optimize.judge_tool import AmenderJudgeTool
    from ruleforge.optimize.judging import ValidatedJudge

logger = logging.getLogger(__name__)


class RLMRuleAmendment(ReplAgent, PSRLRuleAmendment):
    """The rule amender with each candidate patch sampled as a Recursive Language Model: `best_of_n` independent
    sessions in a sandboxed Python REPL holding the structured history and the last episode's candidates, with
    sub-calls to the same model. Its prior update is the plain amender's. With `rule_amendment.clm`, a session's
    prompt after the system prompt is its own to edit, and the prior is a notebook that a REPL session rewrites after
    each episode's scoring in place of the plain update. A step sampled with a `judge_tool` gives its sessions
    `judge`. It refuses to start where the sandbox does not hold."""

    def __init__(self, task_spec: BaseTaskSpec, ra_cfg: DictConfig, backend: "ValidatedJudge", *,
                 weights: RewardWeights, preflight: bool = True) -> None:
        """`preflight` False skips the sandbox's check, for an amender that only renders its prompts."""
        super().__init__(task_spec, ra_cfg, backend, weights=weights)
        # every trajectory with its per-scenario readings, which the plain history keeps for the latest one only
        self.full_history: List[RATrajectory] = []
        # whether the run screens its candidates, which the REPL's `candidates` then show
        self.screened = bool(ra_cfg.get("screen_size", 0))
        self.configure_repl(ra_cfg, RULE_AMENDMENT, preflight=preflight)

    def update_history(self, trajectory: RATrajectory) -> None:
        self.full_history.append(trajectory)
        super().update_history(trajectory)

    def patched(self, previous_rule_set: str, patch: str) -> str:
        """Return the ruleset `patch` makes of `previous_rule_set`, as the trainer keeps it; one its checks refuse
        (it holds no block that applies, or the ruleset it makes does not read back as written, holds no rule or a
        duplicate id) raises ValueError."""
        return checked_rule_set(apply_patch(previous_rule_set, patch, self.search_and_replace), "the patch")

    def gate(self, previous_rule_set: str) -> Gate:
        """Return the check a patch must pass to be submitted: the trainer's (`patched`), and it must change a rule."""
        def refusal(patch: str) -> Optional[str]:
            try:
                patched = self.patched(previous_rule_set, patch)
            except ValueError as error:
                return str(error)
            return "the patch changes no rule" if patched == previous_rule_set else None

        return refusal

    def root_prompt(self, prev_rule_set_path: Path, judge_tool: Optional["AmenderJudgeTool"] = None
                    ) -> Tuple[str, str, Dict[str, Any]]:
        """Return the root turns' system prompt, the start of their user prompt, and the REPL's variables, for a
        revision of the ruleset at `prev_rule_set_path`; with a judging tool, the variables hold its scenarios too,
        and for a run given the edits other runs kept, the edits (`shared_edits`), which the prompt lists after the
        prior."""
        context = build_context(self.full_history, prev_rule_set_path, self.weights,
                                self.task_spec.task.scenario_fields)
        if self.shared_edits is not None:
            self.shared_edits.hold_in(context)
        budget = None
        if judge_tool is not None:
            added = judge_tool.variables()
            context["scenarios"] = {**added["scenarios"], **context["scenarios"]}
            context["judgeable"] = added["judgeable"]
            context["dev_subset"] = added["dev_subset"]
            budget = judge_tool.per_session
        system_prompt = root_system_prompt(self.weights, self.settings,
                                           self.task_spec.get_ra_environment_description(self.weights), self.clm,
                                           budget, self.screened)
        rule_set = build_rule_set_string_from_file(prev_rule_set_path)
        rewards = summary(context, self.full_history, self.weights)
        if self.clm is None:
            prior = self.knowledge(REPL_HOLDS)
            return system_prompt, root_user_prompt(rule_set, prior, rewards, inventory(context)), context
        user_prompt = clm_user_prompt(self.knowledge(REPL_HOLDS), len(self.history), rule_set, rewards,
                                      inventory(context))
        return system_prompt, user_prompt, context

    def posterior_sampling(self, prev_rule_set_path: Path, trace_path: Optional[Path] = None, *,
                           judge_tool: Optional["AmenderJudgeTool"] = None) -> List[str]:
        """Return `best_of_n` candidate patches, one per REPL session: the patch it submitted, else the last one its
        checks accepted (handed in as it ended), else its last refused draft (or nothing) with `unfinished_samples`
        saying why. The step's trace row keeps the plain amender's shape; every
        model call, cell and check goes to `RLM_TRACE_FNAME` beside it. With `judge_tool`, the sessions have `judge`."""
        previous = build_rule_set_string_from_file(prev_rule_set_path)
        system_prompt, user_prompt, context = self.root_prompt(prev_rule_set_path, judge_tool)
        best_of_n = int(self.ra_cfg.best_of_n)
        sampler, samples = self.run_sessions(
            best_of_n, system_prompt, user_prompt, context, gate=self.gate(previous), episode=len(self.history),
            trace=None if trace_path is None else Path(trace_path).with_name(RLM_TRACE_FNAME), judge=judge_tool)
        answers = [state.patch if state.patch is not None else state.last_draft for state in samples]
        self.unfinished_samples = {state.index: state.unfinished for state in samples if state.unfinished is not None}
        self.sessions = []
        for state in samples:
            self.note_session(state.index, state)
        if trace_path is not None:
            first = sampler.first_prompt or first_prompt(system_prompt, user_prompt, self.settings)
            save_data_to_jsonl(self.sampling_row(first, answers, samples, sampler, self.unfinished_samples),
                               Path(trace_path))
        if self.unfinished_samples:
            # a session that ends without one adds no candidate: a step all of whose sessions do keeps its ruleset
            logger.warning(f"REPL posterior sampling: {len(self.unfinished_samples)} of {best_of_n} sessions add no "
                           "candidate: " + "; ".join(f"session {index} {reason}" for index, reason
                                                     in sorted(self.unfinished_samples.items())))
        if not any(state.answered for state in samples):
            raise ValueError("No output from posterior_sampling generation in RA agent")
        handed_in = sum(state.handed_in is not None for state in samples)
        logger.info(f"REPL posterior sampling: {len(answers) - len(self.unfinished_samples)} of {best_of_n} sessions "
                    f"add a candidate, {handed_in} of them the last patch its checks accepted, handed in as it ended")
        return answers

    def posterior_update(self, trace_path: Optional[Path] = None) -> str:
        """Rewrite the prior and return it. With an editable context the prior is the notebook, and one REPL session
        over the episode whose directory holds `trace_path` rewrites it (`ReplAgent.rewrite_notebook`)."""
        if self.clm is None:
            return super().posterior_update(trace_path)
        if trace_path is None:
            raise ValueError("the notebook's session reads the episode's candidates from the directory of its trace: "
                             "pass trace_path")
        chosen = Path(trace_path).parent / OPTIMAL_RULE_SET_FNAME
        context = build_context(self.full_history, chosen, self.weights, self.task_spec.task.scenario_fields)
        context["sessions"] = self.sessions
        system_prompt = notebook_system_prompt(self.weights, self.notebook_settings(), self.clm,
                                               self.task_spec.get_ra_environment_description(self.weights),
                                               self.screened)
        episode = len(self.history) - 1
        user_prompt = clm_user_prompt(self.prior, episode, build_rule_set_string_from_file(chosen),
                                      summary(context, self.full_history, self.weights), inventory(context),
                                      candidates=candidates_summary(context))
        return self.rewrite_notebook(system_prompt, user_prompt, context, episode=episode, trace_path=Path(trace_path))


__all__ = ["ProcessTransport", "RLMRuleAmendment", "RLMSettings"]
