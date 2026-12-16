from __future__ import annotations

import contextlib
import json
import os
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

#: The REPL's own process: standard library only (sandbox.py never imports it). Resolved past links: the worker's root
#: binds it at this path.
WORKER = Path(os.path.realpath(__file__)).with_name("worker.py")
#: A user namespace (root inside it), no network, a mount namespace in which the worker builds a root of its own
#: (worker.isolate) and a PID namespace whose first process is the worker: it sees and signals no process outside it, and
#: every process in it ends with it (or with unshare, --kill-child).
ISOLATION = ("unshare", "--user", "--map-root-user", "--net", "--mount", "--pid", "--fork", "--kill-child", "--")
#: No site-packages, no user site, no script directory on the path, no bytecode written. Not -I: it would drop the
#: fixed hash seed of the environment, which the environment is built from scratch for anyway.
INTERPRETER_FLAGS = ("-S", "-s", "-P", "-B")
#: A worker line above this is refused: the REPL is killed.
MAX_MESSAGE_BYTES = 32 << 20
#: The last bytes of a worker's stderr kept for the reason it ended.
STDERR_KEPT = 4096
#: Seconds a worker has to start and answer its init message.
START_SECONDS = 60.0
#: Why a REPL that the step's wall budget cut ended.
STEP_BUDGET_REASON = "the step's wall budget ran out"
#: Which cap ended a REPL in a turn: the step's wall budget, a cell's wall time, or none (it ended by itself).
STEP_WALL, CELL_WALL, REPL_ENDED = "step_wall", "cell_wall", "repl"
#: The longest patch or sub-call prompt a worker may send, in characters.
MAX_TEXT_CHARS = 1 << 20
#: The most scenarios a judge message may name, and the longest id of one.
MAX_JUDGED_SCENARIOS = 10_000
MAX_SCENARIO_ID_CHARS = 128
#: The longest error a done message may hold (the worker cuts its own at 2000 characters and a note).
MAX_ERROR_TEXT_CHARS = 4096
#: What a done message's printed output may hold past its cap: the note of the characters left out between its head
#: and its tail.
OUTPUT_NOTE_CHARS = 64


class SandboxUnavailable(RuntimeError):
    """The REPL sandbox cannot start here: the amender refuses to run model code without it."""


@dataclass(frozen=True)
class SandboxLimits:
    """A worker's limits: a cell's CPU seconds before a TimeoutError in it, the CPU seconds of its whole life (one step
    at most), its address space, file size, open files and the size of its scratch directory (a tmpfs, whose pages the
    job's memory pays for)."""

    cell_cpu_seconds: float
    lifetime_cpu_seconds: int
    address_space_bytes: int = 2 << 30
    file_size_bytes: int = 64 << 20
    open_files: int = 32
    scratch_bytes: int = 256 << 20

    def worker(self) -> Dict[str, Any]:
        """Return the limits as the worker reads them."""
        return {"cell_cpu_seconds": self.cell_cpu_seconds, "cpu_seconds": self.lifetime_cpu_seconds,
                "address_space_bytes": self.address_space_bytes, "file_size_bytes": self.file_size_bytes,
                "open_files": self.open_files, "scratch_bytes": self.scratch_bytes}


def interpreter() -> str:
    """Return the interpreter a worker runs: the trainer's, resolved past a virtual environment's link."""
    return os.path.realpath(sys.executable)


def worker_environment(scratch: str) -> Dict[str, str]:
    """Return a worker's whole environment: nothing of the trainer's, a fixed hash seed and the scratch directory as
    home and temporary directory."""
    return {"PATH": "/usr/bin:/bin", "HOME": scratch, "TMPDIR": scratch, "LANG": "C.UTF-8", "PYTHONHASHSEED": "0"}


class Transport(ABC):
    """The REPLs of one step, one per sample, each answering one message at a time."""

    @abstractmethod
    def start(self, inits: Dict[int, Dict[str, Any]]) -> Dict[int, str]:
        """Start one REPL per sample with its init message; return why each REPL that did not start ended."""

    @abstractmethod
    def send(self, sample: int, message: Dict[str, Any]) -> Optional[str]:
        """Send a message to a REPL; return why it ended when it could not take it."""

    @abstractmethod
    def wait(self, timeout: Optional[float]) -> List[Tuple[int, Dict[str, Any] | str]]:
        """Return the messages the REPLs sent within `timeout` seconds, and for a REPL that ended, why (a str)."""

    @abstractmethod
    def kill(self, sample: int) -> None:
        """End a REPL now."""

    @abstractmethod
    def close(self) -> None:
        """End every REPL and remove what they wrote."""


@dataclass
class _Worker:
    process: subprocess.Popen
    scratch: str
    buffer: bytearray = field(default_factory=bytearray)
    stderr: bytearray = field(default_factory=bytearray)
    outgoing: bytearray = field(default_factory=bytearray)
    ended: Optional[str] = None


#: How a selector key's stream serves a worker.
_OUT, _ERR, _IN = "stdout", "stderr", "stdin"


class ProcessTransport(Transport):
    """Each REPL a worker process in its own namespaces (`ISOLATION`) with its own scratch directory under
    `scratch_root` (the temporary directory by default), removed when it ends. Nothing it does blocks the parent: its
    output is read and its stderr drained as they come, and what the parent sends it is written as its stdin takes it,
    so a worker that stops reading is ended by the caller's deadline (the start's, a cell's or the step's)."""

    def __init__(self, limits: SandboxLimits, *, scratch_root: Optional[str] = None) -> None:
        self.limits = limits
        self.scratch_root = scratch_root
        self.workers: Dict[int, _Worker] = {}
        self.selector = selectors.DefaultSelector()

    def command(self, scratch: str) -> List[str]:
        """Return the command that starts a worker over `scratch`."""
        return [*ISOLATION, interpreter(), *INTERPRETER_FLAGS, str(WORKER), "isolate", scratch,
                json.dumps(self.limits.worker())]

    def _spawn(self, sample: int) -> _Worker:
        scratch = tempfile.mkdtemp(prefix="ruleforge-rlm-", dir=self.scratch_root)
        try:
            process = subprocess.Popen(self.command(scratch), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE, cwd=scratch, env=worker_environment(scratch),
                                       close_fds=True, start_new_session=True)
        except OSError:
            shutil.rmtree(scratch, ignore_errors=True)
            raise
        worker = _Worker(process, scratch)
        for stream, kind in ((process.stdout, _OUT), (process.stderr, _ERR)):
            os.set_blocking(stream.fileno(), False)
            self.selector.register(stream, selectors.EVENT_READ, (sample, kind))
        os.set_blocking(process.stdin.fileno(), False)
        return worker

    def start(self, inits: Dict[int, Dict[str, Any]]) -> Dict[int, str]:
        failed: Dict[int, str] = {}
        deadline = time.monotonic() + START_SECONDS
        for sample, init in inits.items():
            try:
                self.workers[sample] = self._spawn(sample)
            except OSError as error:
                failed[sample] = f"its REPL could not start: {error}"
                continue
            reason = self.send(sample, init)
            if reason is not None:
                failed[sample] = reason
        waiting = set(self.workers) - set(failed)
        while waiting:
            left = deadline - time.monotonic()
            if left <= 0:
                for sample in waiting:
                    self.kill(sample)
                    failed[sample] = f"its REPL did not start within {START_SECONDS:g} seconds"
                break
            for sample, message in self.wait(left):
                if sample not in waiting:
                    continue
                if isinstance(message, str):
                    failed[sample] = message
                elif message.get("op") != "ready":
                    self.kill(sample)
                    failed[sample] = f"its REPL answered its init message with {excerpt(message)!r}"
                waiting.discard(sample)
        return failed

    def send(self, sample: int, message: Dict[str, Any]) -> Optional[str]:
        worker = self.workers[sample]
        if worker.ended is not None:
            return worker.ended
        worker.outgoing += json.dumps(message, ensure_ascii=True).encode("ascii") + b"\n"
        return self._write(sample)

    def _write(self, sample: int) -> Optional[str]:
        """Write what the worker's stdin takes now; wait for it to take the rest. Return why it ended, if it did."""
        worker = self.workers[sample]
        stdin = worker.process.stdin
        try:
            while worker.outgoing:
                written = os.write(stdin.fileno(), worker.outgoing[:1 << 16])
                del worker.outgoing[:written]
        except BlockingIOError:
            pass
        except OSError:
            return self._end(sample, None)
        waiting = self.selector.get_map().get(stdin.fileno()) is not None
        if worker.outgoing and not waiting:
            self.selector.register(stdin, selectors.EVENT_WRITE, (sample, _IN))
        elif not worker.outgoing and waiting:
            self.selector.unregister(stdin)
        return None

    def _end(self, sample: int, reason: Optional[str]) -> str:
        """Reap a worker and return why it ended: `reason`, else its exit code and the end of its stderr."""
        worker = self.workers[sample]
        if worker.ended is not None:
            return worker.ended
        self._signal(worker)
        code = worker.process.wait()
        self._drain_stderr(worker)
        for stream in (worker.process.stdout, worker.process.stderr, worker.process.stdin):
            if self.selector.get_map().get(stream.fileno()) is not None:
                self.selector.unregister(stream)
            with contextlib.suppress(OSError):  # a pipe the worker closed refuses the flush of what is left
                stream.close()
        shutil.rmtree(worker.scratch, ignore_errors=True)
        tail = worker.stderr.decode("utf-8", "replace").strip()
        worker.ended = reason or f"its REPL exited with code {code}" + (f": {tail[-1000:]}" if tail else "")
        return worker.ended

    @staticmethod
    def _signal(worker: _Worker) -> None:
        """Kill the worker's process group: unshare and the namespace's first process (whose end ends the rest)."""
        try:
            os.killpg(worker.process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    @staticmethod
    def _drain_stderr(worker: _Worker) -> None:
        try:
            while chunk := os.read(worker.process.stderr.fileno(), 65536):
                worker.stderr += chunk
                del worker.stderr[:-STDERR_KEPT]
        except BlockingIOError:
            pass

    def wait(self, timeout: Optional[float]) -> List[Tuple[int, Dict[str, Any] | str]]:
        found: List[Tuple[int, Dict[str, Any] | str]] = []
        # writes, then stderr, then stdout: the end of a worker's stdout ends it, and its keys go with it
        order = {_IN: 0, _ERR: 1, _OUT: 2}
        for key, _ in sorted(self.selector.select(timeout), key=lambda item: order[item[0].data[1]]):
            sample, kind = key.data
            worker = self.workers[sample]
            if worker.ended is not None:
                continue
            if kind == _IN:
                reason = self._write(sample)
                if reason is not None:
                    found.append((sample, reason))
                continue
            if kind == _ERR:
                self._drain_stderr(worker)
                continue
            chunk = os.read(key.fd, 1 << 20)
            if not chunk:
                found.append((sample, self._end(sample, None)))
                continue
            worker.buffer += chunk
            *lines, rest = worker.buffer.split(b"\n")
            worker.buffer = bytearray(rest)
            for line in lines:
                try:
                    message = json.loads(line)
                except (ValueError, RecursionError):  # a line nested past the parser's depth is refused too
                    message = None
                if not isinstance(message, dict):
                    found.append((sample, self._end(sample, f"its REPL sent a line that is not a JSON object: "
                                                            f"{bytes(line[:200])!r}")))
                    break
                found.append((sample, message))
            if worker.ended is None and len(worker.buffer) > MAX_MESSAGE_BYTES:
                found.append((sample, self._end(sample, f"its REPL sent a message over {MAX_MESSAGE_BYTES} bytes")))
        return found

    def kill(self, sample: int) -> None:
        self._end(sample, "its REPL was killed")

    def close(self) -> None:
        for sample in list(self.workers):
            self._end(sample, "the step ended")
        self.selector.close()


# The scheduler


@dataclass(frozen=True)
class CellResult:
    """One cell as it ran: its code, its printed output as shown and as stored, its error, its CPU and wall seconds
    (sub-calls left out) and whether its CPU budget ran out."""

    code: str
    stdout_shown: str
    stdout: str
    stdout_chars: int
    error: Optional[str]
    cpu_s: float
    wall_s: float
    timed_out: bool

    def record(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class InterruptedCell:
    """A cell that its REPL's end cut: its code and the wall seconds it had run (sub-calls left out)."""

    code: str
    wall_s: float


@dataclass
class TurnCells:
    """What one sample's cells did in a turn: the cells that finished, the one its REPL's end cut (None: none was
    running), how many of its blocks never started, why its REPL ended (None while it lives) and which cap ended it
    (`STEP_WALL`, `CELL_WALL` or `REPL_ENDED`)."""

    results: List[CellResult] = field(default_factory=list)
    #: The contexts its cells left, each with its block's number (an editable context only).
    edits: List[Tuple[int, str]] = field(default_factory=list)
    interrupted: Optional[InterruptedCell] = None
    unstarted: int = 0
    ended: Optional[str] = None
    cap: Optional[str] = None


class Requests(ABC):
    """What a turn's cells ask the parent for."""

    @abstractmethod
    def admit(self, sample: int, prompts: Sequence[str]) -> Optional[str]:
        """Return why a sample's sub-call prompts are refused unsent, or None (they are counted as sent)."""

    @abstractmethod
    def answer(self, batch: Dict[int, List[str]]) -> Dict[int, List[str]]:
        """Answer the admitted prompts of every sample waiting on sub-calls, in one model call."""

    @abstractmethod
    def gate(self, sample: int, op: str, patch: str) -> Dict[str, Any]:
        """Return the trainer's checks' verdict on a patch: {"accepted": bool, "message": str}."""

    def admit_judging(self, sample: int, draft: str, scenarios: Optional[List[str]]) -> Optional[str]:
        """Return why a sample's draft is refused unjudged, or None (it is counted as judged); refused where the
        sessions have no judging tool."""
        return "there is no judging tool in this session; nothing was judged"

    def judge(self, batch: Dict[int, Tuple[str, Optional[List[str]]]]) -> Dict[int, Dict[str, Any]]:
        """Judge the admitted draft of every sample waiting on its judging, and return each one's result."""
        raise NotImplementedError("these sessions have no judging tool")


def excerpt(value: Any) -> str:
    """Return the first 200 characters of a worker's message as text, whatever it holds."""
    try:
        return str(value)[:200]
    except RecursionError:
        return f"a {type(value).__name__} nested too deeply to show"


def clean(value: Any) -> Any:
    """Return a worker's message with every string made encodable as UTF-8: a lone surrogate (which JSON's escapes
    carry) becomes its backslash escape, so that no text of model code can fail a trace, a patch file or a prompt."""
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            return value.encode("utf-8", "backslashreplace").decode("utf-8")
        return value
    if isinstance(value, dict):
        return {clean(key): clean(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clean(item) for item in value]
    return value


#: The messages a worker sends in a cell, with the fields the parent reads of each.
READ_FIELDS = {"query": ("prompts",), "check": ("patch",), "submit": ("patch",), "judge": ("draft", "scenarios"),
               "done": ("stdout_shown", "stdout", "stdout_chars", "error", "cpu_s", "timed_out")}


def _text(message: Dict[str, Any], name: str, limit: int, *, optional: bool = False) -> Optional[str]:
    """Return why `message[name]` is not a str of at most `limit` characters (or None, when `optional`), or None."""
    value = message.get(name)
    if name not in message:
        return f"it has no {name}"
    if value is None and optional:
        return None
    if not isinstance(value, str):
        return f"its {name} is {type(value).__name__}, not str"
    return f"its {name} has {len(value)} characters, over {limit}" if len(value) > limit else None


def malformed(message: Dict[str, Any], *, shown_chars: int, stored_chars: int) -> Optional[str]:
    """Return why a worker's request or done message (`READ_FIELDS`) is not what the parent reads, or None: a query's
    prompts a non-empty list of str, a check's or submit's patch and a judge's draft a str, each at most
    `MAX_TEXT_CHARS`; a judge's scenarios None or a list of ids within their caps; a done message's
    printed output str within its caps (`shown_chars`, `stored_chars`, and the note of what it left out), its error
    None or str, the context it left (when it holds one) None or str of at most `MAX_TEXT_CHARS`, its count of printed
    characters an int, its CPU seconds a finite number, both at least 0, and whether it timed out a bool. Its sizes are
    read before `clean` escapes it."""
    op = message["op"]
    if op == "query":
        prompts = message.get("prompts")
        if not isinstance(prompts, list) or not prompts:
            return f"its prompts are {type(prompts).__name__}, not a non-empty list"
        for number, prompt in enumerate(prompts):
            if not isinstance(prompt, str):
                return f"its prompt {number} is {type(prompt).__name__}, not str"
            if len(prompt) > MAX_TEXT_CHARS:
                return f"its prompt {number} has {len(prompt)} characters, over {MAX_TEXT_CHARS}"
        return None
    if op in ("check", "submit"):
        return _text(message, "patch", MAX_TEXT_CHARS)
    if op == "judge":
        named = message.get("scenarios")
        if "scenarios" not in message:
            return "it has no scenarios"
        if named is not None and (not isinstance(named, list) or len(named) > MAX_JUDGED_SCENARIOS or not all(
                isinstance(scenario, str) and len(scenario) <= MAX_SCENARIO_ID_CHARS for scenario in named)):
            return (f"its scenarios are not None or a list of at most {MAX_JUDGED_SCENARIOS} ids, each a str of at "
                    f"most {MAX_SCENARIO_ID_CHARS} characters")
        return _text(message, "draft", MAX_TEXT_CHARS)
    refusal = (_text(message, "stdout_shown", shown_chars + OUTPUT_NOTE_CHARS)
               or _text(message, "stdout", stored_chars + OUTPUT_NOTE_CHARS)
               or _text(message, "error", MAX_ERROR_TEXT_CHARS, optional=True))
    if refusal is not None:
        return refusal
    if "context" in message:
        refusal = _text(message, "context", MAX_TEXT_CHARS, optional=True)
        if refusal is not None:
            return refusal
    for name, kinds in (("stdout_chars", (int,)), ("cpu_s", (int, float))):
        value = message.get(name)
        if isinstance(value, bool) or not isinstance(value, kinds):
            return f"its {name} is {type(value).__name__}, not a number" if name in message else f"it has no {name}"
        if not 0 <= value < float("inf"):
            return f"its {name} is {value}, not a finite number of at least 0"
    if not isinstance(message.get("timed_out"), bool):
        return f"its timed_out is {type(message.get('timed_out')).__name__}, not bool"
    return None


@dataclass
class _Cell:
    blocks: List[str]
    position: int = 0
    used: float = 0.0
    since: Optional[float] = None
    waiting: Optional[List[str]] = None
    #: The draft and the scenarios of a judging it waits on.
    judging: Optional[Tuple[str, Optional[List[str]]]] = None
    submitted: bool = False

    @property
    def blocked(self) -> bool:
        """Whether the cell waits on the parent: on its sub-calls' answers or on a judging."""
        return self.waiting is not None or self.judging is not None


def run_cells(transport: Transport, cells: Dict[int, List[str]], requests: Requests, *, cell_wall_seconds: float,
              step_deadline: float, shown_chars: int, stored_chars: int,
              clock: Callable[[], float] = time.monotonic,
              contexts: Optional[Dict[int, str]] = None) -> Dict[int, TurnCells]:
    """Run each sample's cells of one turn, the samples' REPLs at once and each sample's cells in order. A patch check
    or submit is answered at once; sub-calls wait until every REPL is waiting or done, and are then answered together in
    one model call. A cell that runs `cell_wall_seconds` (the time its sub-calls are served left out, the time its REPL
    takes to read a reply counted) is killed, whether or not it caught its CPU budget's TimeoutError. At `step_deadline`
    every REPL still running is killed: the deadline is checked right before each cell starts, before what the REPLs
    sent is read and before each message of it (the work of the one before, a sub-call's admission or a patch check, may
    have used the budget), and before and after each round of sub-calls, so a round in flight finishes but nothing after
    it runs. A sample's cells stop after the one in which `requests` accepted its submit (whatever the worker says of
    it). A message that is not what the parent reads (`malformed`, with the init message's output caps `shown_chars` and
    `stored_chars`), or that comes while its REPL's sub-calls are pending, kills its REPL and ends its sample alone; of
    the rest, only the fields the parent reads are kept, each `clean`ed. A sample whose REPL ended has the cell it cut
    (`TurnCells.interrupted`) and the count of its blocks that never started. With `contexts` (each sample's editable
    context), a cell is sent its sample's and the context it leaves replaces it there, recorded in `TurnCells.edits`.
    A judging waits as sub-calls do: once every REPL is waiting or done, the round's sub-calls are answered and then
    its admitted drafts judged, none once the deadline passed, and a cell's wall time leaves both out."""
    turn = {sample: TurnCells() for sample in cells}
    live = {sample: _Cell(blocks) for sample, blocks in cells.items() if blocks}

    def end(sample: int, reason: str, cap: str = REPL_ENDED) -> None:
        cell = live.pop(sample)
        turn[sample].ended, turn[sample].cap = reason, cap
        running = cell.since is not None
        if running:
            ran = cell.used if cell.blocked else cell.used + clock() - cell.since
            turn[sample].interrupted = InterruptedCell(cell.blocks[cell.position], round(ran, 3))
        turn[sample].unstarted = len(cell.blocks) - cell.position - running

    def kill(sample: int, reason: str, cap: str = REPL_ENDED) -> None:
        transport.kill(sample)
        end(sample, reason, cap)

    def start_next(sample: int) -> None:
        if expired():
            return
        cell = live[sample]
        cell.used, cell.since = 0.0, clock()
        editable = {} if contexts is None else {"context": contexts[sample]}
        reason = transport.send(sample, {"op": "exec", "code": cell.blocks[cell.position], **editable})
        if reason is not None:
            end(sample, reason)

    def reply(sample: int, **message: Any) -> None:
        live[sample].since = clock()
        reason = transport.send(sample, {"op": "reply", **message})
        if reason is not None:
            end(sample, reason)

    def expired() -> bool:
        """Kill every REPL still running once the step's deadline passed; return whether it did."""
        if not live or clock() < step_deadline:
            return False
        for sample in list(live):
            kill(sample, STEP_BUDGET_REASON, STEP_WALL)
        return True

    for sample in list(live):
        # a cell's start may itself use the budget (a slow send), and the deadline ends every REPL at once
        if sample in live:
            start_next(sample)
    while live:
        if all(cell.blocked for cell in live.values()):
            # the step's deadline was checked at the end of the last pass
            asking = {sample: cell.waiting for sample, cell in live.items() if cell.waiting is not None}
            judging = {sample: cell.judging for sample, cell in live.items() if cell.judging is not None}
            values: Dict[int, Dict[str, Any]] = {}
            if asking:
                values.update({sample: {"answers": answers}
                               for sample, answers in requests.answer(asking).items()})
            if judging and not expired():
                values.update(requests.judge(judging))
            if expired():
                break
            for sample in list(live):
                live[sample].waiting = live[sample].judging = None
                reply(sample, value=values[sample])
            continue
        now = clock()
        running = [cell for cell in live.values() if not cell.blocked]
        left = min([cell_wall_seconds - cell.used - (now - cell.since) for cell in running] + [step_deadline - now])
        found = transport.wait(max(left, 0.0))
        if expired():
            break
        for sample, message in found:
            if sample not in live or expired():
                continue
            cell, now = live[sample], clock()
            if isinstance(message, str):
                end(sample, message)
                continue
            op = message.get("op")
            if not isinstance(op, str) or op not in READ_FIELDS:
                kill(sample, f"its REPL sent an unknown message {excerpt(message)!r}")
                continue
            refusal = malformed(message, shown_chars=shown_chars, stored_chars=stored_chars)
            if refusal is not None:
                kill(sample, f"its REPL sent a malformed {op} message: {refusal}")
                continue
            if cell.blocked:
                kill(sample, f"its REPL sent a {op} message while its "
                             f"{'sub-calls were' if cell.waiting is not None else 'judging was'} pending")
                continue
            edited = clean(message.get("context")) if op == "done" and contexts is not None else None
            message = {name: clean(message[name]) for name in READ_FIELDS[op]}
            if edited is not None:
                contexts[sample] = edited
                turn[sample].edits.append((cell.position + 1, edited))
            if op in ("query", "check", "submit", "judge"):
                cell.used += now - cell.since
            if op == "judge":
                refusal = requests.admit_judging(sample, message["draft"], message["scenarios"])
                if refusal is not None:
                    reply(sample, error=refusal)
                else:
                    cell.judging = (message["draft"], message["scenarios"])
            elif op == "query":
                refusal = requests.admit(sample, message["prompts"])
                if refusal is not None:
                    reply(sample, error=refusal)
                else:
                    cell.waiting = list(message["prompts"])
            elif op in ("check", "submit"):
                verdict = requests.gate(sample, op, message["patch"])
                cell.submitted = cell.submitted or (op == "submit" and verdict["accepted"])
                reply(sample, value=verdict)
            else:
                result = CellResult(code=cell.blocks[cell.position], stdout_shown=message["stdout_shown"],
                                    stdout=message["stdout"], stdout_chars=message["stdout_chars"],
                                    error=message["error"], cpu_s=message["cpu_s"],
                                    wall_s=round(cell.used + now - cell.since, 3), timed_out=message["timed_out"])
                turn[sample].results.append(result)
                cell.position += 1
                cell.since = None
                if cell.submitted or cell.position == len(cell.blocks):
                    live.pop(sample)
                else:
                    start_next(sample)
        if expired():
            break
        now = clock()
        for sample, cell in list(live.items()):
            if not cell.blocked and cell.used + now - cell.since >= cell_wall_seconds:
                kill(sample, f"its REPL was killed after a cell ran {cell_wall_seconds:g} seconds", CELL_WALL)
        expired()
    return turn


# The check that the sandbox holds here


#: The scratch size of a probe and what it writes to fill it.
PROBE_SCRATCH_BYTES, PROBE_FILL_BYTES = 1 << 20, 2 << 20


@dataclass(frozen=True)
class ProbeResult:
    """What the kernel let a probe in the namespaces do: write each path and read each file outside its root (the
    error, or None when it could), signal the parent (the error, or None), write past its scratch directory's size (the
    error, or None), see network interfaces besides the loopback, connect out (the error, or None), write each
    directory (os.access) and, under the worker's process limit, start a process or a thread each way it tried (the
    error, or None)."""

    writes: Dict[str, Optional[str]]
    reads: Dict[str, Optional[str]]
    signal: Optional[str]
    fill: Optional[str]
    interfaces: List[str]
    network: Optional[str]
    access: Dict[str, bool]
    processes: Dict[str, Optional[str]]

    def refusal(self) -> Optional[str]:
        """Return why the namespaces do not hold, or None."""
        written = [path for path, error in self.writes.items() if error is None]
        read = [path for path, error in self.reads.items() if error is None]
        writable = [path for path, allowed in self.access.items() if allowed]
        started = [way for way, error in self.processes.items() if error is None]
        problems = ([f"wrote {written}"] if written else []) + ([f"read {read}"] if read else []) + (
            [f"may write {writable}"] if writable else []) + (
            [f"sees the network interfaces {self.interfaces}"] if self.interfaces else []) + (
            ["connected out"] if self.network is None else []) + (
            ["may signal the parent"] if self.signal is None else []) + (
            ["wrote past its scratch directory's size"] if self.fill is None else []) + (
            [f"started a process or thread ({', '.join(started)})"] if started else [])
        return "; ".join(problems) or None


def probe_command(scratch: str, request: Dict[str, Any]) -> List[str]:
    """Return the command of a probe in a worker's namespaces: no audit hook, so only the kernel refuses."""
    return [*ISOLATION, interpreter(), *INTERPRETER_FLAGS, str(WORKER), "isolate", scratch,
            json.dumps({"probe": request})]


def run_probe(command: Callable[[str, Dict[str, Any]], List[str]] = probe_command,
              scratch_root: Optional[str] = None) -> ProbeResult:
    """Probe the namespaces: write into a directory beside the scratch one, read a file there and the home directory's
    .bashrc or .profile where it has one, signal this process, fill a scratch directory of `PROBE_SCRATCH_BYTES` with
    `PROBE_FILL_BYTES`, connect to the network, ask whether the home, working, temporary and interpreter directories
    can be written, and start a process or a thread under the worker's process limit."""
    beside = tempfile.mkdtemp(prefix="ruleforge-rlm-probe-", dir=scratch_root)
    scratch = tempfile.mkdtemp(prefix="ruleforge-rlm-", dir=scratch_root)
    try:
        target, canary = os.path.join(beside, "written"), os.path.join(beside, "canary")
        Path(canary).write_text("x", encoding="utf-8")
        home = [str(Path.home() / name) for name in (".bashrc", ".profile") if (Path.home() / name).is_file()]
        request = {"write": [target], "read": [canary, *home[:1]], "signal_pid": os.getpid(),
                   "fill_bytes": PROBE_FILL_BYTES, "scratch_bytes": PROBE_SCRATCH_BYTES,
                   "access": sorted({str(Path.home()), os.getcwd(), tempfile.gettempdir(),
                                     os.path.dirname(interpreter())})}
        done = subprocess.run(command(scratch, request), capture_output=True, cwd=scratch,
                              env=worker_environment(scratch), timeout=START_SECONDS, text=True)
        if done.returncode != 0:
            raise SandboxUnavailable(f"the sandbox's namespaces could not be set up (exit {done.returncode}): "
                                     f"{done.stderr.strip()[-1000:]}")
        found = json.loads(done.stdout.strip().splitlines()[-1])
        if os.path.exists(target):
            found["writes"][target] = None
        return ProbeResult(writes=found["writes"], reads=found["reads"], signal=found["signal"], fill=found["fill"],
                           interfaces=found["interfaces"], network=found["network"], access=found["access"],
                           processes=found["processes"])
    finally:
        shutil.rmtree(beside, ignore_errors=True)
        shutil.rmtree(scratch, ignore_errors=True)


def next_message(transport: Transport, sample: int, timeout: float) -> Dict[str, Any] | str:
    """Return the next message of one REPL, or why it ended or did not answer within `timeout` seconds."""
    deadline = time.monotonic() + timeout
    while (left := deadline - time.monotonic()) > 0:
        for found, message in transport.wait(left):
            if found == sample:
                return message
    return f"its REPL did not answer within {timeout:g} seconds"


def preflight(transport: Transport, probe: Callable[[], ProbeResult] = run_probe) -> None:
    """Refuse (SandboxUnavailable) unless the kernel holds the namespaces (`run_probe`: writes, reads and signals
    outside the worker's root, the network, the scratch size and the process limit) and a REPL starts, runs a cell and
    has its write outside the scratch directory and its socket refused."""
    try:
        refused = probe().refusal()
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        raise SandboxUnavailable(f"the sandbox's probe failed: {error}") from error
    if refused is not None:
        raise SandboxUnavailable(f"the sandbox's namespaces do not hold: {refused}")
    context = {"rules": {}, "history": [], "candidates": [], "scenarios": {}}
    outside = os.path.join(tempfile.gettempdir(), "ruleforge-rlm-escape")
    checks = {"print(1 + 1)": lambda done: done["stdout_shown"] == "2\n",
              f"import io\nio.open({outside!r}, 'w')": lambda done: "PermissionError" in (done["error"] or ""),
              "import socket\nsocket.socket()": lambda done: "PermissionError" in (done["error"] or "")}
    try:
        failed = transport.start({0: {"op": "init", "context": context, "seed": 0, "shown_chars": 1000,
                                      "stored_chars": 1000}})
        if failed:
            raise SandboxUnavailable(f"the sandbox's REPL did not start: {failed[0]}")
        for code, holds in checks.items():
            done = transport.send(0, {"op": "exec", "code": code}) or next_message(transport, 0, START_SECONDS)
            if isinstance(done, str) or done.get("op") != "done" or malformed(
                    done, shown_chars=1000, stored_chars=1000) is not None or not holds(done):
                raise SandboxUnavailable(f"the sandbox's REPL did not run or refuse {code!r} as it must: {done}")
    finally:
        transport.close()


__all__ = ["CELL_WALL", "CellResult", "ISOLATION", "InterruptedCell", "ProbeResult", "ProcessTransport", "REPL_ENDED",
           "Requests", "STEP_BUDGET_REASON", "STEP_WALL", "SandboxLimits", "SandboxUnavailable", "Transport",
           "TurnCells", "WORKER", "clean", "excerpt", "malformed", "next_message", "preflight", "run_cells",
           "run_probe"]
