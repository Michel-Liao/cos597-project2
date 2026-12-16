from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

from ruleforge.judges.backend import GenerationOutcome
from ruleforge.optimize.agents.rlm.prompts import (PATCH_SESSION, SessionKind, context_line, render_turn, sub_answer,
                                                   turn_header)
from ruleforge.optimize.agents.rlm.sandbox import (REPL_ENDED, STEP_BUDGET_REASON, STEP_WALL, Requests, Transport,
                                                   TurnCells, run_cells)
from ruleforge.optimize.agents.rlm.settings import CLMSettings, RLMSettings
from ruleforge.optimize.agents.traces import unfinished_reason
from ruleforge.optimize.judge_tool import JudgeTool
from ruleforge.optimize.judging import transport_wait

logger = logging.getLogger(__name__)

#: A root answer's code: each ```repl``` (or ```python, ```py) block, in order.
CODE_BLOCK = re.compile(r"```(?:repl|python|py)[ \t]*\n(.*?)```", re.DOTALL)
#: Any fenced block, run or not.
ANY_BLOCK = re.compile(r"```[^\n`]*\n.*?```", re.DOTALL)
#: Blocks of one answer that run; the rest are noted as not run.
MAX_BLOCKS_PER_TURN = 4
#: Answers a turn may take. One of which nothing ran (it held no code block, only blank lines and comments in its
#: blocks, or could not be used as text) is asked again in the same turn, shown what it wrote and told so; the turn's
#: last such answer counts as the turn.
ANSWERS_PER_TURN = 3
#: What an unfinished sample's reason starts with, unless its turns ran out; the trainer's refusal reads "the ruleset
#: patch <path> ended because ...".
ENDED = "ended because"
#: The cap that ends a session whose editable context stays over its budget.
CONTEXT_BUDGET = "clm_context_max_tokens"


def _blank_or_comments(block: str) -> bool:
    """Return whether every line of a block is blank or a comment, by the line ends and the whitespace of Python's
    source (a form feed ends no line and a no-break space indents none). A block that holds a null is left to the
    REPL, which shows its error."""
    lines = (line.lstrip(" \t\f") for line in re.split(r"\r\n|\r|\n", block))
    return "\0" not in block and all(not line or line.startswith("#") for line in lines)


def call_seed(base: int, episode: int, sample: int, kind: str, number: int) -> int:
    """Return the seed of one call of the amender's REPL sampling, derived from the judge's seed, the episode, the
    sample, the kind of call (root, sub or repl) and its number within the sample: no two calls share one, and an
    episode's seeds differ from the last one's."""
    digest = hashlib.sha256(f"ruleforge-rlm|{base}|ep{episode}|s{sample}|{kind}{number}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def _ask_field(ask: int) -> Dict[str, int]:
    """Return what a root call's trace rows say of which answer of its turn it is: nothing of a turn's first."""
    return {"ask": ask} if ask > 1 else {}


#: Told of each attempt at a prompt that failed in transport and is asked again: the prompt's index, the attempt's
#: number (from 1) and its outcome.
Retried = Callable[[int, int, GenerationOutcome], None]


class Model(Protocol):
    """The engine the root turns and the sub-calls go to."""

    strip_thinking_model: Optional[str]

    def generate(self, prompts: List[Dict[str, str]], *, temperature: float, max_new_tokens: int, seeds: List[int],
                 expired: Callable[[], bool], retried: Retried) -> List[Optional[GenerationOutcome]]:
        """Answer each prompt; a prompt asked again is told to `retried`, and none is asked, first or again, once
        `expired` (a prompt never asked is None)."""

    def prompt_size(self, prompt: Dict[str, str]) -> Tuple[Optional[int], Optional[int]]:
        """Return a prompt's token count and the length the model refuses (None where unknown)."""


class JudgeModel:
    """The amender's judge as the REPL sampling calls it: a seed and a cap per call, and a prompt whose call failed in
    transport (a block that failed fails every prompt of it) asked again at its seed, up to the judge's `num_tries`
    attempts in all; each attempt asked again is told to `retried`. The step's deadline (`expired`) is checked right
    before every call, the first and each retry: once it passed nothing is asked, and the prompts never asked are None.
    An answer, however unfinished, is never asked again. A judge billed per call is a provider's over a network, whose
    fault may last longer than attempts sent one right after another: before each further attempt it is given a wait
    that doubles (`judging.transport_wait`), slept a second at a time so that it ends with the step's deadline
    (`sleep` stands in for it)."""

    def __init__(self, backend: Any, sleep: Callable[[float], None] = time.sleep) -> None:
        self.backend = backend
        self.strip_thinking_model = backend.strip_thinking_model
        self.sleep = sleep
        self.waits = getattr(getattr(backend.judge, "capabilities", None), "billed_per_call", False)

    def generate(self, prompts: List[Dict[str, str]], *, temperature: float, max_new_tokens: int, seeds: List[int],
                 expired: Callable[[], bool], retried: Retried) -> List[Optional[GenerationOutcome]]:
        outcomes: List[Optional[GenerationOutcome]] = [None] * len(prompts)
        left = list(range(len(prompts)))
        tries = int(self.backend.num_tries)
        for attempt in range(1, tries + 1):
            # at the call's boundary: what ran since the last check (the prompts' preparation, a retry's trace row)
            # may have used the rest of the budget
            if expired():
                if attempt > 1:
                    logger.warning(f"REPL sampling: the step's wall budget ran out, so none is asked again of the "
                                   f"{len(left)} prompts that failed in transport")
                return outcomes
            found = self.backend.judge.generate_once([prompts[index] for index in left], temperature=temperature,
                                                     max_new_tokens=max_new_tokens,
                                                     seeds=[seeds[index] for index in left])
            for index, outcome in zip(left, found):
                outcomes[index] = outcome
            left = [index for index in left if outcomes[index].error is not None]
            if not left:
                return outcomes
            logger.warning(f"REPL sampling: {len(left)} of {len(prompts)} prompts failed in transport in attempt "
                           f"{attempt} of {tries}")
            if attempt < tries and not expired():
                for index in left:
                    retried(index, attempt, outcomes[index])
                if self.waits:
                    for _ in range(int(transport_wait(attempt))):
                        if expired():
                            break
                        self.sleep(1.0)
        return outcomes

    def prompt_size(self, prompt: Dict[str, str]) -> Tuple[Optional[int], Optional[int]]:
        return self.backend.prompt_size(prompt)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class RLMTrace:
    """The REPL sampling's events, one JSON row each, in order, written as they happen (None: not written). A system
    prompt is written in full once and then by digest; a root turn's user prompt after the sample's first as what it
    adds to the sample's previous one."""

    def __init__(self, path: Optional[Path]) -> None:
        self.path = path
        self.systems: set = set()
        self.previous_user: Dict[int, str] = {}
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("", encoding="utf-8")

    def write(self, row: Dict[str, Any]) -> None:
        if self.path is not None:
            # text the worker sent is made encodable on arrival (sandbox.clean); the error handler is a second guard
            with self.path.open("a", encoding="utf-8", errors="backslashreplace") as handle:
                handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    def prompt_fields(self, sample: int, kind: str, prompt: Dict[str, str]) -> Dict[str, Any]:
        """Return a call's prompt as its row stores it."""
        system, user = prompt["system_prompt"], prompt["user_prompt"]
        fields: Dict[str, Any] = {"system_prompt_sha256": _digest(system), "user_prompt_sha256": _digest(user)}
        if fields["system_prompt_sha256"] not in self.systems:
            self.systems.add(fields["system_prompt_sha256"])
            fields["system_prompt"] = system
        previous = self.previous_user.get(sample) if kind == "root" else None
        if previous is not None and user.startswith(previous):
            fields.update(user_prompt_extends=_digest(previous), user_prompt_tail=user[len(previous):])
        else:
            fields["user_prompt"] = user
        if kind == "root":
            self.previous_user[sample] = user
        return fields


@dataclass
class Sample:
    """One sample's session: its turns, its sub-calls, its accepted patch or why it is unfinished, and what its last
    root turn answered. `checked` is the last draft its checks accepted, which a session that ends without its answer
    hands in (`handed_in` then holds why it ended), and `asked_again` counts the answers it gave to a turn asked
    again. With an editable context, `context` is its prompt after the system prompt as it now stands,
    `context_edits` how often its cells changed it and `over_budget` whether its last turn was told to shorten it."""

    index: int
    transcript: str = ""
    context: str = ""
    context_edits: int = 0
    over_budget: bool = False
    header: str = ""
    shown_answer: str = ""
    turns: int = 0
    sub_calls: int = 0
    sub_rounds: int = 0
    sub_refusals: int = 0
    patch: Optional[str] = None
    last_draft: str = ""
    checked: Optional[str] = None
    handed_in: Optional[str] = None
    asked_again: int = 0
    unfinished: Optional[str] = None
    cap: Optional[str] = None
    last_outcome: Optional[GenerationOutcome] = None
    last_seed: Optional[int] = None
    answered: bool = False
    cells: int = 0
    timed_out_cells: int = 0
    unrun_answers: int = 0
    wall_s: float = 0.0

    @property
    def open(self) -> bool:
        return self.patch is None and self.unfinished is None

    def end(self, reason: str, cap: str) -> None:
        """End an open session unfinished, recording why and which cap (if any) ended it."""
        if self.open:
            self.unfinished, self.cap = reason, cap

    def record(self) -> Dict[str, Any]:
        """Return the sample's outcome as the step's trace row records it: `submitted` (its `submit` was accepted),
        `handed_in` (it ended without one and its last checked draft was taken) or `unfinished`, with why it ended."""
        outcome = "unfinished" if self.patch is None else "submitted" if self.handed_in is None else "handed_in"
        return {"index": self.index, "outcome": outcome, "reason": self.unfinished or self.handed_in, "cap": self.cap,
                "turns": self.turns, "sub_calls": self.sub_calls, "sub_refusals": self.sub_refusals,
                "cells": self.cells, "timed_out_cells": self.timed_out_cells, "unrun_answers": self.unrun_answers,
                "wall_s": round(self.wall_s, 3), **({"asked_again": self.asked_again} if self.asked_again else {})}


Gate = Callable[[str], Optional[str]]


class RLMSampler(Requests):
    """`n` independent REPL sessions of one rule-amendment step, advanced in lockstep: each turn's root prompts go
    to the model in one call, the turn's cells run at once, and their sub-calls are answered together round by
    round. The step's wall budget is checked at the start of each turn, right before each model call's every attempt
    (`expired`), after each call, before any cell starts and while cells run, so it cuts every open session at the
    same point: a call in flight finishes, but nothing after it runs, and the cut is recorded in `caps_fired`.
    Before it does, a turn whose start leaves less of the budget than the longest turn so far took is announced as
    the last. `turns` records each turn's wall times: its root call, its cells and each sub-call round. The sessions
    are of one `kind` (what their answer is and which role their workers play), and their calls' seeds of one
    `stream`. With `clm`, each session's prompt after the system prompt is its own to edit (`Sample.context`): its
    cells read and assign the REPL variable `context`, each turn is appended to what they left, each turn's header
    states its size, and a session still over `clm.context_max_tokens` after a turn told to shorten it ends. With
    `judge`, the sessions' cells have a judging tool: a round's admitted drafts are judged one session after another,
    in session order, after the round's sub-calls are answered, and each turn records its judging rounds
    (`judge_rounds`). A turn takes up to `ANSWERS_PER_TURN` answers of a session: one of which nothing ran is put
    to it with a note and asked again, and counts as no turn (`asked_again`, a turn's and a session's), unless the
    step is short of time (`_short_of_time`), when the turn's cells run without waiting on another answer. A block
    that repeats the one before it runs once. A session that ends without its answer, whatever ended it, hands in
    the last draft its checks accepted (`handed_in`), and is unfinished only without one."""

    def __init__(self, model: Model, settings: RLMSettings, *, episode: int, base_seed: int, gate: Gate,
                 transport: Transport, trace: RLMTrace, clock: Callable[[], float] = time.monotonic,
                 clm: Optional[CLMSettings] = None, kind: SessionKind = PATCH_SESSION, stream: str = "",
                 judge: Optional[JudgeTool] = None) -> None:
        self.model = model
        self.settings = settings
        self.clm = clm
        self.kind = kind
        self.stream = stream
        self.judge_tool = judge
        self.episode = episode
        self.base_seed = base_seed
        self.gate_patch = gate
        self.transport = transport
        self.trace = trace
        self.clock = clock
        self.samples: Dict[int, Sample] = {}
        self.turn = 0
        #: The first root prompt a session was sent (None: none was).
        self.first_prompt: Optional[Dict[str, str]] = None
        self.caps_fired: List[str] = []
        self.turns: List[Dict[str, Any]] = []
        self.started = 0.0
        self.deadline = float("inf")
        #: The wall time the step's judgings took: the step's budget leaves it out (`_budget_clock`).
        self.judging_s = 0.0
        # the rows of a turn's patch checks and refused sub-calls, by session: written after its cells, in session
        # order, so that the trace's order does not depend on which REPL answered first
        self.pending: Dict[int, List[Dict[str, Any]]] = {}
        # the token counts of each session's admitted sub-call prompts, for their trace rows
        self.admitted: Dict[int, List[int]] = {}

    def seed(self, sample: int, kind: str, number: int) -> int:
        return call_seed(self.base_seed, self.episode, sample, f"{self.stream}{kind}", number)

    def _budget_clock(self) -> float:
        """Return the time the step's budget counts: the clock's, less what the step's rounds of judging took. A
        session's judgings are capped by its budget of scenarios, so a session waiting on one loses none of the step's
        time, and the deadline never passes while a round is judged."""
        return self.clock() - self.judging_s

    def _expired(self) -> bool:
        return self._budget_clock() >= self.deadline

    def _retried(self, calls: List[Tuple[int, str, int, int]], ask: int = 1) -> Retried:
        """Return what writes an attempt that is asked again as its trace row, `calls` holding each prompt's sample,
        kind, number and seed, and `ask` which answer of a root turn the prompts are for."""
        def write(index: int, attempt: int, outcome: GenerationOutcome) -> None:
            sample, kind, number, seed = calls[index]
            self.trace.write({"event": "call_attempt", "sample": sample, "kind": kind, "k": number, "turn": self.turn,
                              **_ask_field(ask), "seed": seed, "attempt": attempt, "raw_response": outcome.raw_response,
                              "text": outcome.text, "finish_reason": outcome.finish_reason, "error": outcome.error})

        return write

    # Requests the cells make

    def _tokens(self, prompt: Dict[str, str]) -> Tuple[int, bool, Optional[int]]:
        """Return a prompt's token count, whether it is an estimate (a judge with no count: a quarter of its
        characters, rounded up) and the model's limit."""
        tokens, limit = self.model.prompt_size(prompt)
        if tokens is None:
            return -(-len(prompt["user_prompt"] + prompt["system_prompt"]) // 4), True, limit
        return tokens, False, limit

    def admit(self, sample: int, prompts: Sequence[str]) -> Optional[str]:
        state = self.samples[sample]
        left = self.settings.max_sub_calls - state.sub_calls
        refusal = None
        counts: List[int] = []
        if not state.open:
            refusal = "this session already ended (its patch was accepted); nothing was sent"
        elif state.sub_rounds >= self.settings.max_sub_rounds_per_turn:
            refusal = (f"this turn's cells already made {state.sub_rounds} sub-call rounds, the cap; ask related "
                       "questions together with llm_query_batched; nothing was sent")
            self._fired("sub_rounds")
        elif len(prompts) > left:
            refusal = f"sub-call budget: {left} left, {len(prompts)} asked; nothing was sent"
            self._fired("sub_calls")
        else:
            for number, prompt in enumerate(prompts):
                tokens, estimated, limit = self._tokens({"system_prompt": self.kind.sub_system,
                                                         "user_prompt": prompt})
                counts.append(tokens)
                cap = self.settings.sub_prompt_max_tokens
                if limit is not None:
                    cap = min(cap, limit - self.settings.sub_max_new_tokens)
                if tokens > cap:
                    refusal = (f"sub-call prompt {number} has {'about ' if estimated else ''}{tokens} tokens; the cap "
                               f"is {cap}; nothing was sent")
                    self._fired("sub_prompt_max_tokens")
                    break
        if refusal is not None:
            state.sub_refusals += 1
            self.pending.setdefault(sample, []).append({"event": "sub_refused", "sample": sample, "turn": self.turn,
                                                        "prompts": len(prompts), "reason": refusal})
            return refusal
        state.sub_calls += len(prompts)
        state.sub_rounds += 1
        self.admitted[sample] = counts
        return None

    def answer(self, batch: Dict[int, List[str]]) -> Dict[int, List[str]]:
        prompts, seeds, owners = [], [], []
        for sample in sorted(batch):
            state = self.samples[sample]
            first = state.sub_calls - len(batch[sample])
            for offset, (prompt, tokens) in enumerate(zip(batch[sample], self.admitted.pop(sample))):
                prompts.append({"system_prompt": self.kind.sub_system, "user_prompt": prompt})
                seeds.append(self.seed(sample, "sub", first + offset))
                owners.append((sample, first + offset, tokens))
        began = self.clock()
        outcomes = self.model.generate(prompts, temperature=float(self.settings.sub_temperature),
                                       max_new_tokens=self.settings.sub_max_new_tokens, seeds=seeds,
                                       expired=self._expired,
                                       retried=self._retried([(sample, "sub", number, seed) for (sample, number, _),
                                                              seed in zip(owners, seeds)]))
        # a sub-call round is a turn's (`run` records the turn before its cells start)
        self.turns[-1]["sub_rounds"].append({"prompts": len(prompts), "wall_s": round(self.clock() - began, 3)})
        answers: Dict[int, List[str]] = {sample: [] for sample in batch}
        for prompt, seed, (sample, number, tokens), outcome in zip(prompts, seeds, owners, outcomes):
            if outcome is None:
                # not asked: the step's deadline passed first, and `run_cells` stops at it
                continue
            reason = self._unfinished(outcome)
            if reason == "finished on length":
                self._fired("sub_max_new_tokens")
            answers[sample].append(sub_answer(outcome.text, reason, self.settings.sub_max_new_tokens))
            self._write_call(sample, "sub", number, seed, float(self.settings.sub_temperature),
                             self.settings.sub_max_new_tokens, prompt, outcome, reason, tokens)
        return answers

    def admit_judging(self, sample: int, draft: str, scenarios: Optional[List[str]]) -> Optional[str]:
        state = self.samples[sample]
        if not state.open:
            refusal = "this session already ended (its patch was accepted); nothing was judged"
        elif self.judge_tool is None:
            refusal = super().admit_judging(sample, draft, scenarios)
        else:
            refusal = self.judge_tool.admit(sample, draft, scenarios)
        if refusal is not None:
            self.pending.setdefault(sample, []).append({
                "event": "judge_refused", "sample": sample, "turn": self.turn, "draft": draft,
                "scenarios": scenarios, "reason": refusal})
        return refusal

    def judge(self, batch: Dict[int, Tuple[str, Optional[List[str]]]]) -> Dict[int, Dict[str, Any]]:
        began = self.clock()
        results: Dict[int, Dict[str, Any]] = {}
        try:
            for sample in sorted(batch):
                draft, scenarios = batch[sample]
                started = self.clock()
                results[sample] = self.judge_tool.judge(sample)
                self.trace.write({"event": "judge", "sample": sample, "turn": self.turn, "draft": draft,
                                  "scenarios": scenarios, "result": results[sample],
                                  "wall_s": round(self.clock() - started, 3)})
        finally:
            # the whole round, the rows it writes between two drafts too: the budget leaves out what `_last_turn` does
            took = self.clock() - began
            self.judging_s += took
        self.turns[-1].setdefault("judge_rounds", []).append({
            "drafts": len(batch), "judged": len(results), "wall_s": round(took, 3)})
        return results

    def gate(self, sample: int, op: str, patch: str) -> Dict[str, Any]:
        state = self.samples[sample]
        # the first accepted patch ends the session: what its cell does after it (it may catch the end) is refused
        refusal = ("this session already ended with its accepted patch; nothing more is taken" if not state.open
                   else self.gate_patch(patch))
        if state.open and op == "check" and refusal is None and not self.kind.notebook:
            # a notebook is kept by its `finish()` alone: its session's REPL has no check to hand in from
            state.checked = patch
        if state.open and op == "submit" and refusal is None:
            state.patch = patch
        elif state.open and (op == "submit" or refusal is None):
            # its last draft: a refused submit, or a patch the checks accepted
            state.last_draft = patch
        self.pending.setdefault(sample, []).append({"event": "gate", "sample": sample, "turn": self.turn, "op": op,
                                                    "patch": patch, "accepted": refusal is None, "message": refusal})
        return {"accepted": refusal is None,
                "message": "accepted: the trainer's checks pass" if refusal is None else refusal}

    # Root turns

    def _unfinished(self, outcome: GenerationOutcome) -> Optional[str]:
        if outcome.error is not None:
            return f"failed in transport: {outcome.error}"
        if not outcome.text:
            return unfinished_reason("", outcome.finish_reason) or "returned no answer"
        return unfinished_reason(outcome.text, outcome.finish_reason,
                                 strip_thinking_model=self.model.strip_thinking_model)

    def _write_call(self, sample: int, kind: str, number: int, seed: int, temperature: float, max_new_tokens: int,
                    prompt: Dict[str, str], outcome: GenerationOutcome, reason: Optional[str],
                    prompt_tokens: Optional[int], ask: int = 1) -> None:
        """Write a call's row; a root turn's answer after its first (`ask` above 1) says which it is."""
        self.trace.write({"event": "call", "sample": sample, "kind": kind, "k": number, "turn": self.turn,
                          **_ask_field(ask),
                          "seed": seed, "temperature": temperature, "max_new_tokens": max_new_tokens,
                          **self.trace.prompt_fields(sample, kind, prompt), "prompt_tokens": prompt_tokens,
                          "raw_response": outcome.raw_response, "text": outcome.text, "reasoning": outcome.reasoning,
                          "output_chars": len(outcome.raw_response or ""), "finish_reason": outcome.finish_reason,
                          "error": outcome.error, "unfinished": reason})

    def _short_of_time(self, deadline: float, answering: float = 0.0) -> bool:
        """Return whether the step's budget has less left than the longest finished turn took of it (its judgings left
        out) or than `answering`, the time the root calls of the turn under way have taken. It is an estimate of
        whether another call would outlast the step, not a bound: a call may take longer than any before it."""
        longest = max((turn["wall_s"] - sum(judged["wall_s"] for judged in turn.get("judge_rounds", ()))
                       for turn in self.turns if "wall_s" in turn), default=0.0)
        return deadline - self._budget_clock() < max(longest, answering)

    def _last_turn(self, deadline: float) -> bool:
        """Return whether this turn is the sessions' last: the turn cap's, or one that starts short of time."""
        return self.turn == self.settings.max_root_turns or self._short_of_time(deadline)

    def _context_header(self, system_prompt: str, state: Sample, again: bool = False) -> Optional[str]:
        """Return the line of this turn's header on a session's editable context, or None for a session it ends: one
        whose context is over its budget for a second turn running. A turn asked `again` is told the size and does
        not end the session, since none of the turn's code ran yet; a turn any of whose headers told the session to
        shorten its context is one told to."""
        tokens, estimated, _ = self._tokens({"system_prompt": system_prompt, "user_prompt": state.context})
        over = tokens > self.clm.context_max_tokens
        if again:
            state.over_budget = state.over_budget or over
            return context_line(tokens, estimated, self.clm)
        if over and state.over_budget:
            state.end(f"{ENDED} its context has {'about ' if estimated else ''}{tokens} tokens at turn {self.turn}, "
                      f"over its budget of {self.clm.context_max_tokens}, after a turn told to shorten it",
                      CONTEXT_BUDGET)
            self._fired(CONTEXT_BUDGET)
            return None
        state.over_budget = over
        return context_line(tokens, estimated, self.clm)

    def _root_prompts(self, system_prompt: str, user_prompt: str, live: List[Sample], last: bool, ask: int = 1
                      ) -> List[Tuple[Sample, Dict[str, str], Optional[int]]]:
        """Return each live sample's root prompt of this turn with its token count, ending the samples whose prompt and
        output cap the model's window cannot hold and, with an editable context, those over its budget twice running.
        `ask` is the answer of the turn the prompts are for: above 1, the turn asked again."""
        found = []
        for state in live:
            state.header = turn_header(self.turn, self.settings, last=last, kind=self.kind, again=ask > 1)
            if self.clm is not None:
                size = self._context_header(system_prompt, state, again=ask > 1)
                if size is None:
                    continue
                state.header += size
            held = user_prompt + state.transcript if self.clm is None else state.context
            prompt = {"system_prompt": system_prompt, "user_prompt": held + state.header}
            if self.first_prompt is None:
                self.first_prompt = prompt
            tokens, limit = self.model.prompt_size(prompt)
            if tokens is not None and limit is not None and tokens + self.settings.root_max_new_tokens > limit:
                state.end(f"{ENDED} its turn-{self.turn} prompt has {tokens} tokens, which with its "
                          f"{self.settings.root_max_new_tokens} output tokens the model's {limit} cannot hold",
                          "window")
                self._fired("window")
                continue
            found.append((state, prompt, tokens))
        return found

    def _fired(self, cap: str) -> None:
        if cap not in self.caps_fired:
            self.caps_fired.append(cap)

    def _cut(self, live: Sequence[Sample]) -> None:
        for state in live:
            state.end(f"{ENDED} {STEP_BUDGET_REASON}", STEP_WALL)
        self._fired(STEP_WALL)

    def run(self, n: int, system_prompt: str, user_prompt: str, context: Dict[str, Any]) -> List[Sample]:
        """Run `n` sessions over `context` and return them by index."""
        self.started, self.judging_s = self.clock(), 0.0
        deadline = self.deadline = self.started + float(self.settings.step_wall_seconds)
        self.samples = {index: Sample(index, context=user_prompt if self.clm is not None else "")
                        for index in range(n)}
        # an amender's worker is told no role, as before there were others
        role = {} if self.kind is PATCH_SESSION else {"role": self.kind.role}
        if self.judge_tool is not None:
            role["judge"] = True
        try:
            failed = self.transport.start({index: {
                "op": "init", "context": context, "seed": self.seed(index, "repl", 0),
                "shown_chars": self.settings.max_stdout_chars, "stored_chars": self.settings.stored_stdout_chars,
                **role} for index in self.samples})
            for index, reason in failed.items():
                self.samples[index].end(f"{ENDED} {reason}", REPL_ENDED)
            for self.turn in range(1, self.settings.max_root_turns + 1):
                live = [state for state in self.samples.values() if state.open]
                if not live:
                    break
                if self._expired():
                    self._cut(live)
                    break
                began, last = self.clock(), self._last_turn(deadline)
                self.turns.append({"turn": self.turn, "sessions": len(live), "announced_last": last, "sub_rounds": []})
                self._root_turn(system_prompt, user_prompt, live, deadline, last)
                self.turns[-1]["wall_s"] = round(self.clock() - began, 3)
            for state in self.samples.values():
                if state.open:
                    self._fired("turns")
                state.end(f"used its {self.settings.max_root_turns} turns without {self.kind.unanswered}", "turns")
                self._hand_in(state)
        finally:
            self.transport.close()
            self._stamp()
        return [self.samples[index] for index in range(n)]

    def _stamp(self) -> None:
        """Record the wall time of each session that just ended."""
        for state in self.samples.values():
            if not state.open and not state.wall_s:
                state.wall_s = self.clock() - self.started

    def _hand_in(self, state: Sample) -> None:
        """Give a session that ended without its answer the last draft its checks accepted as its answer: what ended
        it (its turns, the step's time, its REPL) stopped it short of `submit`, not of a draft that passes."""
        if state.patch is None and state.checked is not None:
            state.patch, state.handed_in, state.unfinished = state.checked, state.unfinished, None
            self.trace.write({"event": "handed_in", "sample": state.index, "turn": state.turns, "patch": state.patch,
                              "reason": state.handed_in, "cap": state.cap})

    def _root_turn(self, system_prompt: str, user_prompt: str, live: List[Sample], deadline: float,
                   last: bool) -> None:
        first = asked = self._root_prompts(system_prompt, user_prompt, live, last)
        if not asked:
            return
        began = self.clock()
        cells: Dict[int, List[str]] = {}
        notes: Dict[int, List[str]] = {}
        for ask in range(1, ANSWERS_PER_TURN + 1):
            if not self._answers(asked, ask, cells, notes):
                # a call finished past the step's deadline: it is recorded, and nothing after it runs
                self.turns[-1]["root_wall_s"] = round(self.clock() - began, 3)
                self._cut([state for state, _, _ in first])
                self._stamp()
                return
            idle = [state for state, _, _ in asked if state.open and cells.get(state.index) == []]
            if not idle or ask == ANSWERS_PER_TURN or self._short_of_time(deadline, self.clock() - began):
                # short of time, another answer could outlast the step and cost the other sessions their cells
                break
            for state in idle:
                del cells[state.index]
                self._ask_again(state, notes.pop(state.index))
            asked = self._root_prompts(system_prompt, user_prompt, idle, last, ask + 1)
            if not asked:
                break
        self.turns[-1]["root_wall_s"] = round(self.clock() - began, 3)
        began = self.clock()
        # in session order, whichever answer of the turn a session's blocks came from: cells start in that order
        cells = {index: cells[index] for index in sorted(cells)}
        contexts = None if self.clm is None else {index: self.samples[index].context for index in cells}
        ran = run_cells(self.transport, cells, self, cell_wall_seconds=float(self.settings.cell_wall_seconds),
                        step_deadline=deadline, shown_chars=self.settings.max_stdout_chars,
                        stored_chars=self.settings.stored_stdout_chars, clock=self._budget_clock,
                        contexts=contexts) if cells else {}
        self.turns[-1]["cells_wall_s"] = round(self.clock() - began, 3)
        for index, turn in ran.items():
            if contexts is not None:
                self.samples[index].context = contexts[index]
            self._after_cells(self.samples[index], turn, notes[index])
        self._stamp()

    def _answers(self, asked: List[Tuple[Sample, Dict[str, str], Optional[int]]], ask: int,
                 cells: Dict[int, List[str]], notes: Dict[int, List[str]]) -> bool:
        """Put a turn's prompts to the model (`ask`: their answer of the turn, from 1) and record each session's
        blocks to run and the notes on what does not: an answer that cannot be used as text runs none, a block that
        repeats the one before it runs once, and no more than `MAX_BLOCKS_PER_TURN` run. Return False when the call
        ended past the step's deadline."""
        kind = "root" if ask == 1 else f"root-again{ask - 1}-"
        seeds = [self.seed(state.index, kind, self.turn - 1) for state, _, _ in asked]
        outcomes = self.model.generate([prompt for _, prompt, _ in asked],
                                       temperature=float(self.settings.root_temperature),
                                       max_new_tokens=self.settings.root_max_new_tokens, seeds=seeds,
                                       expired=self._expired,
                                       retried=self._retried([(state.index, "root", self.turn - 1, seed)
                                                              for (state, _, _), seed in zip(asked, seeds)], ask))
        expired = self._expired()
        for (state, prompt, tokens), seed, outcome in zip(asked, seeds, outcomes):
            if outcome is None:
                # not asked: the step's deadline passed while the prompts were prepared
                continue
            state.turns, state.last_outcome, state.last_seed = self.turn, outcome, seed
            if ask > 1:
                state.asked_again += 1
                self.turns[-1]["asked_again"] = self.turns[-1].get("asked_again", 0) + 1
            state.answered = state.answered or bool(outcome.text or outcome.raw_response)
            state.sub_rounds = 0
            reason = self._unfinished(outcome)
            self._write_call(state.index, "root", self.turn - 1, seed, float(self.settings.root_temperature),
                             self.settings.root_max_new_tokens, prompt, outcome, reason, tokens, ask)
            if expired:
                continue
            if outcome.error is not None:
                # the judge's retries are spent (JudgeModel)
                state.end(f"{ENDED} its turn-{self.turn} answer {reason}", "root_answer")
                continue
            if reason is not None:
                # an answer of which nothing ran: the session goes on while it has turns
                if reason == "finished on length":
                    self._fired("root_max_new_tokens")
                state.unrun_answers += 1
                state.shown_answer = f"(not shown: it {reason})"
                cells[state.index] = []
                notes[state.index] = [f"your answer {reason}, so none of its code ran; write a shorter answer"]
                continue
            state.shown_answer = outcome.text
            found = CODE_BLOCK.findall(outcome.text)
            # a hosted model's answer can hold one block several times over, as it sent it
            blocks = [block for number, block in enumerate(found) if number == 0 or block != found[number - 1]]
            unrun, repeated = len(ANY_BLOCK.findall(outcome.text)) - len(found), len(found) - len(blocks)
            idle = []
            if not blocks:
                idle = ["no ```repl``` block in your answer, so nothing ran"]
            elif all(map(_blank_or_comments, blocks)):
                # a plan written as comments runs nothing, as one written as prose does; beside a block of code,
                # such a block runs, so an answer's blocks stay numbered as it wrote them
                idle, blocks, repeated = ["your code blocks hold only comments or blank lines, so nothing ran"], [], 0
            notes[state.index] = idle + (
                [f"{unrun} fenced blocks not tagged repl, python or py did not run"] if unrun > 0 else []) + (
                [f"{repeated} blocks repeated the block before them and did not run again"] if repeated else []) + (
                [f"only the first {MAX_BLOCKS_PER_TURN} blocks of an answer run; {len(blocks) - MAX_BLOCKS_PER_TURN} "
                 "did not"] if len(blocks) > MAX_BLOCKS_PER_TURN else [])
            cells[state.index] = blocks[:MAX_BLOCKS_PER_TURN]
        return not expired

    def _ask_again(self, state: Sample, notes: List[str]) -> None:
        """Put an answer of which nothing ran to its session as a turn that did not count, before it is asked again."""
        self._shown(state, render_turn(state.header, state.shown_answer, [], notes + [
            "this answer is not counted as a turn"]))

    def _shown(self, state: Sample, rendered: str) -> None:
        """Add a rendered answer to what a session's next prompt holds."""
        state.transcript += rendered
        if self.clm is not None:
            # a context its cells rewrote need not end its last line
            state.context += rendered if not state.context or state.context.endswith("\n") else f"\n{rendered}"

    def _after_cells(self, state: Sample, turn: TurnCells, notes: List[str]) -> None:
        for row in self.pending.pop(state.index, []):
            self.trace.write(row)
        edits = dict(turn.edits)
        for number, result in enumerate(turn.results, 1):
            state.cells += 1
            state.timed_out_cells += result.timed_out
            self.trace.write({"event": "cell", "sample": state.index, "turn": self.turn, "block": number,
                              **result.record()})
            if number in edits:
                state.context_edits += 1
                self.trace.write({"event": "context_edit", "sample": state.index, "turn": self.turn, "block": number,
                                  "chars": len(edits[number]), "context": edits[number]})
        if turn.ended is not None:
            # the cell its REPL's end cut, if one was running, and the blocks that never started
            self.trace.write({"event": "cell_interrupted", "sample": state.index, "turn": self.turn,
                              "block": len(turn.results) + 1,
                              "code": turn.interrupted.code if turn.interrupted else None,
                              "wall_s": turn.interrupted.wall_s if turn.interrupted else None,
                              "reason": turn.ended, "cap": turn.cap, "unstarted_blocks": turn.unstarted})
        if turn.cap == STEP_WALL:
            self._cut([state])
        elif turn.ended is not None:
            state.end(f"{ENDED} {turn.ended}", turn.cap)
            if turn.cap != REPL_ENDED:
                self._fired(turn.cap)
        self._shown(state, render_turn(state.header, state.shown_answer, turn.results, notes))


__all__ = ["ANSWERS_PER_TURN", "ANY_BLOCK", "CODE_BLOCK", "CONTEXT_BUDGET", "ENDED", "JudgeModel",
           "MAX_BLOCKS_PER_TURN", "Model", "RLMSampler", "RLMTrace", "Sample", "call_seed"]
