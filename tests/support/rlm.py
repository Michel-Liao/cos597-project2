from __future__ import annotations

import contextlib
import io
import json
import queue
import re
import shutil
import subprocess
import sys
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from ruleforge.judges.backend import GenerationOutcome
from ruleforge.optimize.agents.rlm import worker
from ruleforge.optimize.agents.rlm.prompts import (ASKED_AGAIN, CODE_ONLY, NOTEBOOK_HEADER, ROOT_HEADER,
                                                   SUB_SYSTEM_PROMPT)
from ruleforge.optimize.agents.rlm.sandbox import (INTERPRETER_FLAGS, ISOLATION, WORKER, ProcessTransport, Transport,
                                                   interpreter)
from tests.support.scripted import CLARIFIED, RuleForgeScript

_TURN = re.compile(r"## Turn (\d+) of (\d+)(?:, asked again)?(?::[^\n]*)?\n"
                   rf"(?:{re.escape(CODE_ONLY)}|{re.escape(ASKED_AGAIN)}|Call `submit`|Set `context`)")


@lru_cache(maxsize=1)
def unshare_refusal() -> Optional[str]:
    """Return why the sandbox's namespaces cannot be made here (None: they can)."""
    if shutil.which("unshare") is None:
        return "no unshare binary"
    done = subprocess.run([*ISOLATION, "true"], capture_output=True, text=True)
    if done.returncode != 0:
        return f"unshare cannot make a user, network and mount namespace here: {done.stderr.strip()}"
    return None


class PlainProcessTransport(ProcessTransport):
    """The worker processes without their namespaces: the protocol, the limits and the audit hook as in a run, for
    machines without user namespaces. Test-only: a run never starts a worker so."""

    def command(self, scratch: str) -> List[str]:
        return [interpreter(), *INTERPRETER_FLAGS, str(WORKER), "serve", scratch, json.dumps(self.limits.worker())]


class ScriptProcessTransport(ProcessTransport):
    """Workers replaced by a Python script, to drive the transport's own refusals."""

    def __init__(self, script: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.script = script

    def command(self, scratch: str) -> List[str]:
        return [interpreter(), "-c", self.script]


class _Target(threading.local):
    out: Optional[io.TextIOBase] = None


_TARGET = _Target()


class _ThreadStream(io.TextIOBase):
    """Writes to the calling thread's capture when it has one, else to `fallback`."""

    def __init__(self, fallback: Any) -> None:
        self.fallback = fallback

    def writable(self) -> bool:
        return True

    def write(self, text: str) -> int:
        return (_TARGET.out or self.fallback).write(text)


@contextlib.contextmanager
def thread_capture(out: worker.CappedText) -> Iterator[None]:
    previous, _TARGET.out = _TARGET.out, out
    try:
        yield
    finally:
        _TARGET.out = previous


class ThreadTransport(Transport):
    """The test-only in-process fake: each REPL is the worker's own protocol loop (`worker.serve`) in a thread, with no
    process, limit, audit hook or CPU timer; a thread's printed output is its own, but the `random` module is shared, so
    a session's draws are not its own. A killed REPL's thread is left to end at its next message."""

    def __init__(self) -> None:
        self.events: "queue.Queue[Tuple[int, Any]]" = queue.Queue()
        self.inboxes: Dict[int, "queue.Queue[Any]"] = {}
        self.ended: Dict[int, str] = {}
        self.stdout = sys.stdout
        sys.stdout = _ThreadStream(sys.stdout)
        self.closed = False
        self.sent: List[Tuple[int, Dict[str, Any]]] = []

    def _serve(self, sample: int, inbox: "queue.Queue[Any]") -> None:
        try:
            worker.serve(inbox.get, lambda message: self.events.put((sample, message)), cpu_seconds=None,
                         capture=thread_capture)
            self.events.put((sample, "its REPL exited"))
        except BaseException as error:
            self.events.put((sample, f"its REPL failed: {error!r}"))

    def start(self, inits: Dict[int, Dict[str, Any]]) -> Dict[int, str]:
        for sample, init in inits.items():
            self.inboxes[sample] = queue.Queue()
            threading.Thread(target=self._serve, args=(sample, self.inboxes[sample]), daemon=True).start()
            self.inboxes[sample].put(json.loads(json.dumps(init)))
        failed: Dict[int, str] = {}
        waiting = set(inits)
        while waiting:
            sample, message = self.events.get(timeout=30)
            if isinstance(message, str):
                failed[sample] = message
            waiting.discard(sample)
        return failed

    def send(self, sample: int, message: Dict[str, Any]) -> Optional[str]:
        if sample in self.ended:
            return self.ended[sample]
        self.sent.append((sample, message))
        self.inboxes[sample].put(json.loads(json.dumps(message)))
        return None

    def wait(self, timeout: Optional[float]) -> List[Tuple[int, Any]]:
        found = []
        try:
            found.append(self.events.get(timeout=timeout if timeout else 30))
            while True:
                found.append(self.events.get_nowait())
        except queue.Empty:
            pass
        kept = []
        for sample, message in found:
            if sample in self.ended:
                continue
            if isinstance(message, str):
                self.ended[sample] = message
            kept.append((sample, message))
        return kept

    def kill(self, sample: int) -> None:
        self.ended.setdefault(sample, "its REPL was killed")
        self.inboxes[sample].put(None)

    def close(self) -> None:
        for sample in self.inboxes:
            self.kill(sample)
        if not self.closed:
            sys.stdout, self.closed = self.stdout, True


def outcome(text: Optional[str], finish_reason: Optional[str] = "stop", *, raw: Optional[str] = None,
            error: Optional[str] = None) -> GenerationOutcome:
    return GenerationOutcome(text=text, raw_response=raw if raw is not None else text, finish_reason=finish_reason,
                             error=error)


class ScriptedModel:
    """A model answering each prompt with `answer(kind, sample_turn_or_sub, prompt)`; every call is recorded."""

    def __init__(self, answer: Callable[[Dict[str, str], int], GenerationOutcome], *,
                 sizes: Optional[Callable[[Dict[str, str]], Tuple[Optional[int], Optional[int]]]] = None,
                 strip_thinking_model: Optional[str] = None) -> None:
        self.answer = answer
        self.sizes = sizes or (lambda prompt: (None, None))
        self.strip_thinking_model = strip_thinking_model
        self.calls: List[Dict[str, Any]] = []

    def generate(self, prompts: List[Dict[str, str]], *, temperature: float, max_new_tokens: int, seeds: List[int],
                 expired: Callable[[], bool], retried: Callable[[int, int, GenerationOutcome], None]
                 ) -> List[GenerationOutcome]:
        self.calls.append({"prompts": prompts, "temperature": temperature, "max_new_tokens": max_new_tokens,
                           "seeds": seeds})
        return [self.answer(prompt, seed) for prompt, seed in zip(prompts, seeds)]

    def prompt_size(self, prompt: Dict[str, str]) -> Tuple[Optional[int], Optional[int]]:
        return self.sizes(prompt)


def is_root(prompt: Dict[str, str]) -> bool:
    return prompt["system_prompt"].startswith((ROOT_HEADER, NOTEBOOK_HEADER))


def turn_of(user_prompt: str) -> int:
    return int(_TURN.findall(user_prompt)[-1][0])


def repl(*blocks: str, prose: str = "Plan: compute, then patch.") -> str:
    return prose + "".join(f"\n```repl\n{block}\n```" for block in blocks)


class RecordedModel:
    """A model answering from a recorded RLM trace, by seed: replaying a step's recorded outputs. A prompt that differs
    from the recorded one (by digest) is refused."""

    def __init__(self, trace: Path, strip_thinking_model: Optional[str] = None) -> None:
        self.rows = {row["seed"]: row for row in map(json.loads, trace.read_text().splitlines())
                     if row["event"] == "call"}
        self.strip_thinking_model = strip_thinking_model

    def generate(self, prompts: List[Dict[str, str]], *, temperature: float, max_new_tokens: int, seeds: List[int],
                 expired: Callable[[], bool], retried: Callable[[int, int, GenerationOutcome], None]
                 ) -> List[GenerationOutcome]:
        found = []
        for prompt, seed in zip(prompts, seeds):
            row = self.rows[seed]
            assert worker_digest(prompt["user_prompt"]) == row["user_prompt_sha256"]
            found.append(GenerationOutcome(text=row["text"], raw_response=row["raw_response"],
                                           finish_reason=row["finish_reason"], error=row["error"]))
        return found

    def prompt_size(self, prompt: Dict[str, str]) -> Tuple[Optional[int], Optional[int]]:
        return None, None


def worker_digest(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


#: The rule each RLM sample clarifies in the scripted runs: sample 0 never submits, the others clarify Rule j.
SAMPLE_RULES = {1: "Rule 2", 2: "Rule 3", 3: "Rule 1", 4: "Rule 2"}
#: What a scripted session with an editable context notes in it, and how the scripted notebook starts.
NOTE, NOTEBOOK = "note: the evidence is read", "Notebook of episode"


class RLMScript(RuleForgeScript):
    """`RuleForgeScript`'s run with the REPL amender's root turns and sub-calls answered too. In turn 1 each session
    reads the evidence and asks one sub-call; in turn 2 it submits a draft the gate refuses, then a patch clarifying
    `SAMPLE_RULES[sample]`; session 0 never submits. A root call's session is read from the episode's calls so far,
    which holds while every session is open or only session 0 is (runs of at most 3 turns). A session with an editable
    context also writes `NOTE` into it in turn 1. The notebook's session reads the sessions in turn 1 and from turn 2
    keeps a notebook starting with `NOTEBOOK` that names the episode and the sessions' outcomes."""

    def __init__(self, *, sessions: int = 2, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.sessions = sessions
        self.positions: Dict[int, int] = {}

    @staticmethod
    def kind(system_prompt: str) -> str:
        if system_prompt.startswith(ROOT_HEADER):
            return "rlm_root"
        if system_prompt.startswith(NOTEBOOK_HEADER):
            return "rlm_notebook"
        if system_prompt == SUB_SYSTEM_PROMPT:
            return "rlm_sub"
        return RuleForgeScript.kind(system_prompt)

    def _rlm_root(self, index: int, system_prompt: str, user_prompt: str) -> str:
        turn = turn_of(user_prompt)
        # the episode is the number of trajectories the prompt reports; a session is its place in the episode's calls
        episode = len(re.findall(r"^Trajectory \d+:", user_prompt, re.MULTILINE))
        position = self.positions[episode] = self.positions.get(episode, -1) + 1
        sample = position % self.sessions
        if turn == 1:
            noted = ([f"context = context.replace('# Session\\n', '# Session\\n{NOTE}\\n')"]
                     if "# Your Context\n" in system_prompt else [])
            return repl("print(yes_counts())\nprint(len(history), len(candidates), sorted(rules)[:3])",
                        "print(llm_query('What do these rules share? ' + ', '.join(rules)))", *noted)
        if sample == 0:
            return repl("print('still reading')")
        rule = SAMPLE_RULES[sample]
        return repl("print(check_patch('no block here'))\nsubmit('no block either')",
                    f"submit(make_patch({{{rule!r}: rules[{rule!r}] + ' {CLARIFIED}'}}))")

    def _rlm_sub(self, index: int, system_prompt: str, user_prompt: str) -> str:
        return f"They are rules ({index})."

    def _rlm_notebook(self, index: int, system_prompt: str, user_prompt: str) -> str:
        if turn_of(user_prompt) == 1:
            return repl(f"print([(row['index'], row['outcome'], {NOTE!r} in row['context']) for row in sessions])")
        return repl("outcomes = ', '.join(row['outcome'] for row in sessions)\n"
                    f"context = f'{NOTEBOOK} {{len(history) - 1}}: sessions {{outcomes}}'\nfinish()")


def strip_timings(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Rows without their wall and CPU seconds (every `*wall_s` and `*cpu_s` key), which differ from run to run."""
    def clean(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: clean(item) for key, item in value.items() if not key.endswith(("wall_s", "cpu_s"))}
        if isinstance(value, list):
            return [clean(item) for item in value]
        return value

    return [clean(row) for row in rows]
