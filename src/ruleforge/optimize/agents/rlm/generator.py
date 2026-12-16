from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence

from omegaconf import DictConfig

from ruleforge.core.artifacts import compute_scenario_id
from ruleforge.core.constants import RLM_TRACE_FNAME
from ruleforge.optimize.agents.psrl_scenario_generation import PSRLScenarioGeneration
from ruleforge.optimize.agents.rlm.context import rules_of
from ruleforge.optimize.agents.rlm.generator_prompts import (GENERATOR_NOTEBOOK_SESSION, SCENARIO_SESSION,
                                                             generator_inventory, generator_notebook_system_prompt,
                                                             generator_system_prompt, generator_user_prompt)
from ruleforge.optimize.agents.rlm.loop import Gate
from ruleforge.optimize.agents.rlm.prompts import first_prompt
from ruleforge.optimize.agents.rlm.session import ReplAgent
from ruleforge.optimize.input_output import save_data_to_jsonl, submitted_scenarios
from ruleforge.optimize.judge_tool import JudgeTool
from ruleforge.tasks.history import SGTrajectory
from ruleforge.tasks.spec import BaseTaskSpec

if TYPE_CHECKING:
    from ruleforge.optimize.judging import ValidatedJudge

logger = logging.getLogger(__name__)

#: The config section the generator's REPL settings are read from, as its refusals name it.
SECTION = "scenario_generation"


def scenario_gate(names: Sequence[str], per_batch: int, fields: Sequence[str]) -> Gate:
    """Return the check the scenarios a session hands in must pass (`submitted_scenarios` reads them): between one and
    `per_batch` of them, each with text in every one of the task's `fields`."""
    def refusal(text: str) -> Optional[str]:
        try:
            rows = submitted_scenarios(text, names)
        except ValueError as error:
            return str(error)
        if not rows:
            return "no scenario in the Output Format was read from the text"
        if len(rows) > per_batch:
            return f"the text holds {len(rows)} scenarios; a batch holds at most {per_batch}"
        for number, row in enumerate(rows, 1):
            empty = [name for name in fields if not row.get(name)]
            if empty:
                return f"scenario {number} has no {' or '.join(empty)}"
        return None

    return refusal


def generator_context(rule_set: str, history: Sequence[SGTrajectory], already: Sequence[Dict[str, Any]],
                      pattern: re.Pattern) -> Dict[str, Any]:
    """Return the REPL's variables of a generator's session: the rule set, every trajectory's scenarios with their
    entropy rewards and whether the episode kept them, the scenarios the step generated already, each scenario's
    text, and the task's scenario format (which the worker's `read_scenarios` reads with)."""
    scenarios: Dict[str, Dict[str, Any]] = {}

    def held(scenario: Dict[str, Any]) -> str:
        scenario_id = compute_scenario_id(scenario)
        scenarios.setdefault(scenario_id, dict(scenario))
        return scenario_id

    rows = []
    for index, trajectory in enumerate(history):
        kept = {compute_scenario_id(item["scenario"]) for item in trajectory["accumulated_scenarios"]}
        generated = [{"id": held(item["scenario"]), "entropy_reward": item["entropy_reward"]}
                     for item in trajectory["all_generated"]]
        rows.append({"index": index, "reward": trajectory["reward"],
                     "generated": [{**row, "kept": row["id"] in kept} for row in generated]})
    return {"rules": rules_of(rule_set), "history": rows, "already_generated": [held(row) for row in already],
            "scenarios": scenarios, "scenario_format": {"pattern": pattern.pattern, "flags": pattern.flags}}


def generator_summary(context: Dict[str, Any]) -> str:
    """Return the root prompt's line on each trajectory: its reward and how many scenarios it generated and kept."""
    return "".join(
        f"Trajectory {row['index']}: average reward {row['reward']} over the "
        f"{sum(1 for item in row['generated'] if item['kept'])} scenarios kept of {len(row['generated'])} generated\n"
        for row in context["history"])


class RLMScenarioGeneration(ReplAgent, PSRLScenarioGeneration):
    """The scenario generator with each batch written in a sandboxed Python REPL: one session per batch, over the rule
    set, every trajectory's scenarios with the judges' disagreement on each, and the scenarios the step generated
    already, with sub-calls to the same model. It hands in a text of scenarios in the task's format, which its REPL
    reads; a batch is the scenarios read, as JSON. Its prior update is the plain generator's. With `scenario_generation.clm`,
    a session's prompt after the system prompt is its own to edit, and the prior is a notebook that a REPL session
    rewrites after each episode's scoring. A batch sampled with a `judge_tool` gives its session `judge`. It refuses
    to start where the sandbox does not hold."""

    def __init__(self, task_spec: BaseTaskSpec, sg_cfg: DictConfig, backend: "ValidatedJudge", *,
                 preflight: bool = True) -> None:
        """`preflight` False skips the sandbox's check, for a generator that only renders its prompts."""
        super().__init__(task_spec, sg_cfg, backend)
        # each batch's seeds are a stream of their own: batches of one episode are sampled at the same history
        self.batches = 0
        self.configure_repl(sg_cfg, SECTION, preflight=preflight)

    @property
    def per_batch(self) -> int:
        return int(self.sg_cfg.num_scenarios_per_batch)

    def restore(self, history: Sequence[SGTrajectory], prior: str, *, batches: int) -> None:
        """Take up a run as the plain generator does; this generator's batches are counted, not drawn."""
        super().restore(history, prior, batches=batches)
        # the next batch's seeds follow the last one's stream
        self.batches = batches

    def root_prompt(self, current_rule_set: str, already_generated_scenarios: List[Dict[str, Any]],
                    judge_tool: Optional[JudgeTool] = None) -> tuple[str, str, Dict[str, Any]]:
        """Return a batch's root turns' system prompt, the start of their user prompt and the REPL's variables. The
        system prompt ends with the plain generator's, which draws its seed-file examples as a plain batch does; the
        scenarios generated already are in the REPL, not in the prompt."""
        context = generator_context(current_rule_set, self.history, already_generated_scenarios,
                                    self.task_spec.scenario_block_pattern)
        instructions = self.task_spec.build_sg_posterior_sampling_system_prompt(
            already_generated_scenarios=[], history=self.history, rng=self.example_rng)
        budget = None if judge_tool is None else judge_tool.per_session
        system_prompt = generator_system_prompt(self.settings, instructions, self.per_batch, self.clm, budget)
        user_prompt = generator_user_prompt(
            current_rule_set, self.prior, generator_summary(context), generator_inventory(context),
            episode=None if self.clm is None else len(self.history))
        return system_prompt, user_prompt, context

    def posterior_sampling(self, current_rule_set: str, already_generated_scenarios: List[Dict[str, Any]],
                           trace_path: Optional[Path] = None, *, judge_tool: Optional[JudgeTool] = None) -> str:
        """Return one batch of scenarios as JSON (`save_batch` writes them): those its REPL session submitted, else
        those of the last text its checks accepted; "" for a session that ended with neither. The batch's trace row
        keeps the plain generator's shape; every model call, cell and check goes to `RLM_TRACE_FNAME` beside it."""
        system_prompt, user_prompt, context = self.root_prompt(current_rule_set, already_generated_scenarios,
                                                               judge_tool)
        gate = scenario_gate(list(self.task_spec.scenario_block_pattern.groupindex), self.per_batch,
                             self.task_spec.task.scenario_fields)
        batch, self.batches = self.batches, self.batches + 1
        sampler, [state] = self.run_sessions(
            1, system_prompt, user_prompt, context, gate=gate, episode=len(self.history),
            trace=None if trace_path is None else Path(trace_path).with_name(RLM_TRACE_FNAME),
            kind=SCENARIO_SESSION, stream=f"batch{batch}-", judge=judge_tool)
        # a session is its step's batch: the notebook's session reads the step's
        self.note_session(len(self.sessions), state)
        if trace_path is not None:
            first = sampler.first_prompt or first_prompt(system_prompt, user_prompt, self.settings, SCENARIO_SESSION)
            unfinished = {} if state.unfinished is None else {0: state.unfinished}
            save_data_to_jsonl(self.sampling_row(first, [state.patch or ""], [state], sampler, unfinished),
                               Path(trace_path))
        if not state.answered:
            raise ValueError("No output from posterior_sampling generation in SG agent")
        if state.patch is None:
            logger.warning(f"A scenario batch's session {state.unfinished}; reading no scenarios from it")
            return ""
        return state.patch

    def save_batch(self, sampled: str, path: Path) -> None:
        """Write the scenarios a sampled batch holds to `path`, one JSON row each."""
        rows = json.loads(sampled) if sampled else []
        save_data_to_jsonl(rows, path)
        logger.info(f"Saved {len(rows)} scenarios to {path}")

    def posterior_update(self, trace_path: Optional[Path] = None) -> str:
        """Rewrite the prior and return it. With an editable context the prior is the notebook, and one REPL session
        over the step that just ended rewrites it (`ReplAgent.rewrite_notebook`); the step's sessions are then
        forgotten."""
        if self.clm is None:
            return super().posterior_update(trace_path)
        if trace_path is None:
            raise ValueError("the notebook's session writes its trace beside the step's: pass trace_path")
        latest = self.history[-1]
        context = generator_context(latest["state"], self.history, [], self.task_spec.scenario_block_pattern)
        context["sessions"] = self.sessions
        system_prompt = generator_notebook_system_prompt(self.notebook_settings(), self.clm,
                                                         self.task_spec.get_sg_environment_description())
        episode = len(self.history) - 1
        outcome = (f"Generated {len(latest['all_generated'])} scenarios in {len(self.sessions)} sessions and kept "
                   f"{len(latest['accumulated_scenarios'])}; their average reward is {latest['reward']}\n")
        user_prompt = generator_user_prompt(latest["state"], self.prior, generator_summary(context),
                                            generator_inventory(context), episode=episode, outcome=outcome)
        notebook = self.rewrite_notebook(system_prompt, user_prompt, context, episode=episode,
                                         trace_path=Path(trace_path), kind=GENERATOR_NOTEBOOK_SESSION)
        self.sessions = []
        return notebook


__all__ = ["RLMScenarioGeneration", "SECTION", "generator_context", "generator_summary", "scenario_gate"]
