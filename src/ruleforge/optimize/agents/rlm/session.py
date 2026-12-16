from __future__ import annotations

import dataclasses
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from ruleforge.core.constants import NOTEBOOK_TRACE_FNAME, RLM_TRACE_FNAME
from ruleforge.optimize.agents.rlm.loop import ANSWERS_PER_TURN, Gate, JudgeModel, RLMSampler, RLMTrace, Sample
from ruleforge.optimize.agents.rlm.prompts import NOTEBOOK_SESSION, PATCH_SESSION, SessionKind, first_prompt
from ruleforge.optimize.agents.rlm.sandbox import ProcessTransport, Transport, preflight
from ruleforge.optimize.agents.rlm.settings import CLMSettings, RLMSettings
from ruleforge.optimize.input_output import save_data_to_jsonl
from ruleforge.optimize.judge_tool import JudgeTool

if TYPE_CHECKING:
    from ruleforge.optimize.judging import ValidatedJudge

logger = logging.getLogger(__name__)


class ReplAgent:
    """What the agents that work in a sandboxed REPL share: their caps (`settings`), the budgets of an editable
    context (`clm`, None without one), the sandbox, a step's sessions and the notebook's session. An agent class lists
    it beside its plain agent, whose `backend` and `prior` it reads."""

    backend: "ValidatedJudge"
    prior: str
    settings: RLMSettings
    clm: Optional[CLMSettings]
    #: The sessions the notebook's session reads (`session_note`), since the notebook was last rewritten.
    sessions: List[Dict[str, Any]]

    def configure_repl(self, cfg: Any, section: str, *, preflight: bool) -> None:
        """Read the agent's caps and its editable context's budgets from its `section` of the run's config, and
        refuse to go on where the sandbox does not hold unless `preflight` is off."""
        self.settings = RLMSettings.from_config(cfg, section)
        self.clm = CLMSettings.from_config(cfg, section)
        self.sessions = []
        if preflight:
            self.check_sandbox()

    def note_session(self, index: int, state: Sample) -> None:
        """Keep a session for the notebook's session to read, with an editable context: its index, its outcome and
        its context as it left it."""
        if self.clm is not None:
            self.sessions.append({"index": index, "outcome": state.record()["outcome"], "context": state.context})

    def transport(self) -> Transport:
        """Return the REPLs of one step: worker processes in their namespaces."""
        return ProcessTransport(self.settings.limits())

    def check_sandbox(self) -> None:
        """Refuse to build the agent where the sandbox does not hold (`preflight`)."""
        preflight(self.transport())

    def run_sessions(self, n: int, system_prompt: str, user_prompt: str, context: Dict[str, Any], *, gate: Gate,
                     episode: int, trace: Optional[Path], kind: SessionKind = PATCH_SESSION, stream: str = "",
                     settings: Optional[RLMSettings] = None, judge: Optional[JudgeTool] = None,
                     ) -> Tuple[RLMSampler, List[Sample]]:
        """Run `n` sessions of `kind` over `context` and return their sampler and the sessions; every model call,
        cell and check is written to `trace` (None: not written)."""
        sampler = RLMSampler(JudgeModel(self.backend), settings or self.settings, episode=episode,
                             base_seed=self.backend.seed, gate=gate, transport=self.transport(),
                             trace=RLMTrace(trace), clm=self.clm, kind=kind, stream=stream, judge=judge)
        return sampler, sampler.run(n, system_prompt, user_prompt, context)

    def sampler_record(self, trace: str, sampler: RLMSampler, samples: List[Sample]) -> Dict[str, Any]:
        """Return what a step's trace row records of its REPL sessions: the caps, the answers a turn may take (a
        constant of the harness, not a setting), which caps fired, the turns' timings and each session's outcome;
        with an editable context also its budgets and each session's edits and final size,
        and with a judging tool each session's calls and judgments."""
        record = {"trace": trace, "episode": sampler.episode, "settings": sampler.settings.record(),
                  "answers_per_turn": ANSWERS_PER_TURN, "caps_fired": sampler.caps_fired, "turns": sampler.turns,
                  "samples": [state.record() for state in samples]}
        if sampler.judge_tool is not None:
            record["judge"] = sampler.judge_tool.record()
        if self.clm is not None:
            record["clm"] = {"settings": self.clm.record(),
                             "samples": [{"index": state.index, "context_edits": state.context_edits,
                                          "context_chars": len(state.context)} for state in samples]}
        return record

    def sampling_row(self, first: Dict[str, str], answers: List[str], samples: List[Sample], sampler: RLMSampler,
                     unfinished: Dict[int, str]) -> Dict[str, Any]:
        """Return a step's posterior-sampling trace row in the plain agents' shape: the first root prompt, the
        answers (a session's submitted or handed-in draft, else its last refused one), one attempt whose candidate i
        holds session i's last root answer as `raw_response` (which a handed-in draft is not taken from) and its
        answer as `completion`, and the sessions' records."""
        prompt_tokens, limit = self.backend.prompt_size(first)
        candidates = [{
            "raw_response": (state.last_outcome.raw_response or "") if state.last_outcome is not None else "",
            "completion": answer,
            "finish_reason": state.last_outcome.finish_reason if state.last_outcome is not None else None,
            "accepted": True, "result_index": state.index, "seed": state.last_seed,
        } for state, answer in zip(samples, answers)]
        return {"call": "posterior_sampling", "prompt": first, "prompt_tokens": prompt_tokens,
                "prompt_token_limit": limit, "result": answers, "selected_attempt": 0,
                "attempts": [{"attempt": 0, "seed": None, "candidates": candidates}], "unfinished": unfinished,
                "rlm": self.sampler_record(RLM_TRACE_FNAME, sampler, samples)}

    def notebook_gate(self) -> Gate:
        """Return the check a notebook must pass to be kept: it holds text, within `clm_notebook_max_tokens`."""
        def refusal(notebook: str) -> Optional[str]:
            if not notebook.strip():
                return "the notebook is empty"
            tokens, _ = self.backend.prompt_size({"system_prompt": "", "user_prompt": notebook})
            estimated = tokens is None
            if estimated:
                tokens = -(-len(notebook) // 4)
            if tokens > self.clm.notebook_max_tokens:
                return (f"the notebook has {'about ' if estimated else ''}{tokens} tokens; it may hold at most "
                        f"{self.clm.notebook_max_tokens}: set `context` to a shorter one")
            return None

        return refusal

    def rewrite_notebook(self, system_prompt: str, user_prompt: str, context: Dict[str, Any], *, episode: int,
                         trace_path: Path, kind: SessionKind = NOTEBOOK_SESSION) -> str:
        """Run the session that rewrites the notebook (the agent's `prior`) and return the notebook it leaves: the one
        the session finished with, or the old one when it ended without. `system_prompt` is written for
        `notebook_settings()`, and `kind` is the agent's notebook's. The call's trace row, in the plain update's shape,
        goes to `trace_path`; every model call, cell and context edit to `NOTEBOOK_TRACE_FNAME` beside it. Its calls
        draw their seeds from a stream named after the kind's role, so each agent's notebook has its own."""
        settings = self.notebook_settings()
        sampler, [state] = self.run_sessions(
            1, system_prompt, user_prompt, context, gate=self.notebook_gate(), episode=episode,
            trace=Path(trace_path).with_name(NOTEBOOK_TRACE_FNAME), kind=kind, stream=f"{kind.role}-",
            settings=settings)
        if state.patch is None:
            logger.warning(f"The notebook's session {state.unfinished}; keeping the notebook as it was")
        else:
            self.prior = state.patch
        first = sampler.first_prompt or first_prompt(system_prompt, user_prompt, settings, kind)
        prompt_tokens, limit = self.backend.prompt_size(first)
        save_data_to_jsonl({"call": "posterior_update", "prompt": first, "prompt_tokens": prompt_tokens,
                            "prompt_token_limit": limit, "result": [self.prior], "kept": state.patch is not None,
                            "unfinished": {} if state.unfinished is None else {0: state.unfinished},
                            "rlm": self.sampler_record(NOTEBOOK_TRACE_FNAME, sampler, [state])}, Path(trace_path))
        return self.prior

    def notebook_settings(self) -> RLMSettings:
        """Return the caps of the notebook's session: the agent's, with the notebook's turns."""
        return dataclasses.replace(self.settings, max_root_turns=self.clm.notebook_max_root_turns)


__all__ = ["ReplAgent"]
