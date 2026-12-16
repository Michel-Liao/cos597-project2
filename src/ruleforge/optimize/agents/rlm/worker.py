from __future__ import annotations

# One REPL of the rule amender's Recursive Language Model, run as its own process (sandbox.py starts it). Standard
# library only: the interpreter runs with -S -s -P, so no site-packages are importable. The protocol is one JSON object
# per line, the parent's on the process's stdin and the worker's on its stdout. Model code's own stdin and stdout are not
# those streams, but it can reach them (their file descriptors, or the helpers' closures) and write a frame of its own:
# that derails its own session only, since the parent checks every patch itself and trusts no verdict a worker reports.

import builtins
import collections
import contextlib
import difflib
import io
import json
import linecache
import os
import random
import re
import signal
import sys
import time
import traceback
from typing import Any, Callable, ContextManager, Dict, Iterable, Iterator, List, Optional, Tuple

#: Builtins model code does not get.
REMOVED_BUILTINS = ("open", "input", "breakpoint", "exit", "quit", "help", "copyright", "credits", "license")
#: Audit events refused whatever their arguments, by prefix: processes, signals to processes, sockets, foreign code,
#: threads, limits, links and the working directory.
REFUSED_EVENTS = ("socket.", "subprocess.", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork",
                  "os.kill", "os.killpg", "os.startfile", "pty.", "ctypes.", "_thread.start_new_thread",
                  "resource.setrlimit", "resource.prlimit", "os.chdir", "os.fchdir", "os.chroot", "os.symlink",
                  "os.link", "os.putenv", "os.unsetenv", "sys.remote_exec", "sqlite3.", "dbm.", "shutil.make_archive",
                  "shutil.unpack_archive", "webbrowser.", "urllib.", "http.", "ftplib.", "smtplib.", "imaplib.",
                  "poplib.", "nntplib.", "telnetlib.", "gc.get_", "sys.settrace", "sys.setprofile",
                  "sys._current_frames")
#: The audit events of an attribute's assignment and deletion; assigning None to a function's defaults is a deletion.
ATTRIBUTE_EVENTS = frozenset({"object.__setattr__", "object.__delattr__"})
#: Attributes whose assignment and deletion the audit hook refuses (`ATTRIBUTE_EVENTS`): a function's code, which would
#: change what the hook's own functions do.
REFUSED_ATTRIBUTES = frozenset({"__code__"})
#: Attributes whose assignment and deletion the audit hook refuses on its own functions only (the standard library sets
#: them on its own, e.g. namedtuple's defaults): their defaults, which hold the policy.
DEFAULTS_ATTRIBUTES = frozenset({"__defaults__", "__kwdefaults__"})
#: The audit hook's own functions, by their code's qualified name (which no assignment changes).
HOOK_FUNCTIONS = frozenset({"policy.<locals>.path_of", "policy.<locals>.under", "policy.<locals>.check",
                            "install_audit_hook.<locals>.hook"})
#: Audit events that change the file system, with the positions of the paths they change: allowed in the scratch
#: directory only.
WRITE_EVENTS = {"os.remove": (0,), "os.rename": (0, 1), "os.rmdir": (0,), "os.mkdir": (0,), "os.chmod": (0,),
                "os.chown": (0,), "os.chflags": (0,), "os.truncate": (0,), "os.utime": (0,), "os.mkfifo": (0,),
                "os.mknod": (0,), "os.setxattr": (0,), "os.removexattr": (0,), "shutil.rmtree": (0,),
                "shutil.copyfile": (1,), "shutil.copytree": (1,), "shutil.move": (1,), "tempfile.mkstemp": (0,),
                "tempfile.mkdtemp": (0,)}
#: Audit events that list a directory: allowed where a read is.
LIST_EVENTS = ("os.listdir", "os.scandir")
#: Flags of an `open` that writes.
WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC
#: Files outside the interpreter and the scratch directory that model code may read.
READABLE = ("/usr/", "/dev/null", "/dev/urandom")
#: What a worker's root holds besides the interpreter's tree, the worker's own file and its scratch directory: read-only
#: binds of these paths where they exist and are not links, the host root's symbolic links (/bin, /lib, ... on a merged
#: /usr) and a fresh /proc of its own PID namespace. Nothing else of the host is in it: not /home, /tmp, /dev/shm or /etc.
ROOT_BINDS = ("/usr", "/bin", "/lib", "/lib32", "/lib64", "/libx32", "/etc/ld.so.cache", "/dev/null", "/dev/zero",
              "/dev/urandom")
#: The size of the worker's root file system (its mount points and links; read only once entered).
ROOT_SIZE = "1m"
#: The file systems of the worker's root that may stay writable: its own /proc, whose writable files a user namespace's
#: root does not own.
PSEUDO_FILE_SYSTEMS = frozenset({"proc"})
#: mount(2) flags.
MS_RDONLY, MS_NOSUID, MS_NODEV, MS_NOEXEC, MS_REMOUNT, MS_BIND, MS_REC, MS_PRIVATE = (
    1, 2, 4, 8, 32, 4096, 16384, 1 << 18)
#: The statvfs flags of a mount that a read-only bind of it keeps, as mount flags (a user namespace may not clear them).
KEPT_FLAGS = ((os.ST_NOSUID, MS_NOSUID), (os.ST_NODEV, MS_NODEV), (os.ST_NOEXEC, MS_NOEXEC),
              (os.ST_NOATIME, 1024), (os.ST_NODIRATIME, 2048), (os.ST_RELATIME, 1 << 21))
#: pivot_root(2)'s system call number, by machine.
PIVOT_ROOT = {"x86_64": 155, "aarch64": 41, "ppc64le": 203, "s390x": 217}
#: What a cell's error shows at most.
MAX_ERROR_CHARS = 2000
#: The worker's process limit (RLIMIT_NPROC, which counts threads too): itself, so it can start no process or thread.
MAX_PROCESSES = 1
#: The roles of a session: an amender's submits a patch and a scenario generator's a text of scenarios; each one's
#: notebook's keeps its context.
AMENDER, NOTEBOOK = "amender", "notebook"
GENERATOR, GENERATOR_NOTEBOOK = "generator", "generator_notebook"
GENERATOR_ROLES = (GENERATOR, GENERATOR_NOTEBOOK)


class Submitted(BaseException):
    """Ends a cell whose `submit` was accepted."""

    def __init__(self, patch: str) -> None:
        super().__init__(patch)
        self.patch = patch


class CellTimeout(TimeoutError):
    """Raised in a cell that used its CPU budget."""


class ProtocolError(RuntimeError):
    """The parent sent what the protocol does not allow."""


# Printed output


class CappedText(io.TextIOBase):
    """A text stream that keeps the first `head` and the last `tail` characters written to it and counts them all."""

    def __init__(self, head: int, tail: int) -> None:
        self.head_cap, self.tail_cap = head, tail
        self.head: List[str] = []
        self.head_len = 0
        self.tail: collections.deque = collections.deque()
        self.tail_len = 0
        self.total = 0

    def writable(self) -> bool:
        return True

    def write(self, text: str) -> int:
        if not isinstance(text, str):
            raise TypeError(f"write() argument must be str, not {type(text).__name__}")
        self.total += len(text)
        room = self.head_cap - self.head_len
        if room > 0:
            self.head.append(text[:room])
            self.head_len += min(room, len(text))
            text = text[room:]
        if text:
            self.tail.append(text)
            self.tail_len += len(text)
            while self.tail_len - len(self.tail[0]) >= self.tail_cap:
                self.tail_len -= len(self.tail.popleft())
            excess = self.tail_len - self.tail_cap
            if excess > 0:
                self.tail[0] = self.tail[0][excess:]
                self.tail_len -= excess
        return self.total

    def shown(self, cap: int) -> str:
        """Return the text when it is at most `cap` characters long, else its first two thirds of `cap` and its last
        third with the count of the characters left out between them (at most what the stream kept)."""
        head = "".join(self.head)
        if self.total <= cap and self.total == len(head) + self.tail_len:
            return head + "".join(self.tail)
        first, last = (cap * 2) // 3, cap - (cap * 2) // 3
        head, tail = head[:first], "".join(self.tail)[-last:]
        return f"{head}\n[... {self.total - len(head) - len(tail)} characters omitted]\n{tail}"


# Helpers model code calls


def _rows(rows: Optional[Iterable[Dict[str, Any]]], history: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if rows is not None:
        return list(rows)
    return list(history[-1]["per_scenario"]) if history else []


def _reading(row: Dict[str, Any]) -> Dict[str, Any]:
    return row.get("inconsistency") or {}


def shared_helpers(call: Callable[[str, Dict[str, Any]], Any], namespace: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Return the functions every role's REPL has: `show`, the sub-calls and, for a notebook's session, `finish`
    (which keeps the `context` that `namespace` holds)."""
    def show(value: Any, limit: int = 2000) -> None:
        """Print `value` as JSON, at most `limit` characters of it."""
        text = value if isinstance(value, str) else json.dumps(value, indent=1, ensure_ascii=False, default=str)
        print(text if len(text) <= limit else f"{text[:limit]}\n[... {len(text) - limit} characters omitted]")

    def llm_query_batched(prompts: List[str]) -> List[str]:
        """Return the model's answer to each prompt, asked in one batch; an answer that failed is a marker in
        brackets."""
        prompts = list(prompts)
        if not all(isinstance(prompt, str) for prompt in prompts):
            raise TypeError("every sub-call prompt is str")
        if not prompts:
            return []
        return call("query", {"prompts": prompts})["answers"]

    def llm_query(prompt: str) -> str:
        """Return the model's answer to one prompt."""
        return llm_query_batched([prompt])[0]

    def finish() -> bool:
        """Keep `context` as it stands as the notebook and end the session; a refused one prints why."""
        text = namespace.get("context")
        if not isinstance(text, str):
            raise TypeError(f"`context` is {type(text).__name__}, not str")
        verdict = call("submit", {"patch": text})
        if verdict["accepted"]:
            raise Submitted(text)
        print(f"finish refused: {verdict['message']}")
        return False

    return {"show": show, "llm_query": llm_query, "llm_query_batched": llm_query_batched, "finish": finish}


def helpers(context: Dict[str, Any], call: Callable[[str, Dict[str, Any]], Any], *, role: str = AMENDER,
            namespace: Optional[Dict[str, Any]] = None, judging: bool = False) -> Dict[str, Any]:
    """Return the names a REPL starts with: the context's variables and the functions over them, `call` asking the
    parent for a sub-call, a patch check or a judging. An amender's session (`role`) submits a patch; a notebook's
    keeps the `context` its `namespace` holds when it calls `finish`; a scenario generator's roles have
    `generator_helpers`. With `judging`, a session that hands in an answer has `judge`."""
    shared = shared_helpers(call, namespace)
    if role in GENERATOR_ROLES:
        return generator_helpers(context, call, shared, notebook=role == GENERATOR_NOTEBOOK, judging=judging)
    rules: Dict[str, str] = context["rules"]
    history: List[Dict[str, Any]] = context["history"]

    def inconsistent(rows: Optional[Iterable[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
        """Return the rows (the latest trajectory's scenarios by default) the term found inconsistent."""
        return [row for row in _rows(rows, history) if _reading(row).get("indicator") == 1]

    def yes_counts(rows: Optional[Iterable[Dict[str, Any]]] = None) -> List[Tuple[str, int]]:
        """Return each rule read with a yes verdict on an inconsistent row and on how many, most first."""
        counts: collections.Counter = collections.Counter()
        for row in inconsistent(rows):
            counts.update(_reading(row).get("yes", []))
        return counts.most_common()

    def cooccur(rule: str, rows: Optional[Iterable[Dict[str, Any]]] = None) -> List[Tuple[str, int]]:
        """Return the other rules read with a yes verdict on the inconsistent rows `rule` was, and on how many."""
        counts: collections.Counter = collections.Counter()
        for row in inconsistent(rows):
            yes = _reading(row).get("yes", [])
            if rule in yes:
                counts.update(other for other in yes if other != rule)
        return counts.most_common()

    def _lines(ruleset: Any) -> List[str]:
        if isinstance(ruleset, str):
            return ruleset.splitlines()
        return [f"{rule_id}: {text}" for rule_id, text in dict(ruleset).items()]

    def diff(before: Any, after: Any) -> str:
        """Return the unified diff of two rulesets ({id: text} or text)."""
        return "\n".join(difflib.unified_diff(_lines(before), _lines(after), "before", "after", lineterm=""))

    def make_patch(edits: Dict[str, Optional[str]]) -> str:
        """Return the SEARCH/REPLACE blocks that set each rule in `edits` to its text: a rule `rules` holds is
        replaced (deleted for None), a new Meta-Rule goes before the first rule and a new rule after the last."""
        current = dict(rules)
        blocks = []
        for rule_id, text in dict(edits).items():
            if text is not None and not isinstance(text, str):
                raise TypeError(f"the text of {rule_id} is {type(text).__name__}, not str or None")
            ids = list(current)
            if rule_id in current:
                old = f"{rule_id}: {current[rule_id]}"
                new = "" if text is None else f"{rule_id}: {text}"
                if text is None:
                    del current[rule_id]
                else:
                    current[rule_id] = text
            elif text is None:
                raise KeyError(f"{rule_id} is not a rule of the ruleset, so it cannot be deleted")
            elif not ids:
                raise ValueError("the ruleset holds no rule to place a new one beside")
            elif rule_id.startswith("Meta-Rule"):
                first = ids[0]
                old = f"{first}: {current[first]}"
                new = f"{rule_id}: {text}\n{old}"
                current = {rule_id: text, **current}
            else:
                last = ids[-1]
                old = f"{last}: {current[last]}"
                new = f"{old}\n{rule_id}: {text}"
                current[rule_id] = text
            blocks.append(f"<<<<<<< SEARCH\n{old}\n=======\n{new}\n>>>>>>> REPLACE")
        return "\n".join(blocks)

    def check_patch(patch: str) -> str:
        """Return what the trainer's checks say of `patch` against the ruleset: accepted, or why it is refused."""
        if not isinstance(patch, str):
            raise TypeError(f"a patch is str, not {type(patch).__name__}")
        return call("check", {"patch": patch})["message"]

    def submit(patch: str) -> bool:
        """Submit `patch` as this sample's answer; an accepted patch ends the sample, a refused one prints why."""
        if not isinstance(patch, str):
            raise TypeError(f"a patch is str, not {type(patch).__name__}")
        verdict = call("submit", {"patch": patch})
        if verdict["accepted"]:
            raise Submitted(patch)
        print(f"submit refused: {verdict['message']}")
        return False

    # the dev subset as the step drew it: a cell that changes the `dev_subset` it holds changes no later judging
    dev_ids = tuple(context.get("dev_subset", ()))

    def judge(patch: str, scenario_ids: Optional[Iterable[str]] = None) -> Dict[str, Any]:
        """Return the reward of the ruleset `patch` makes on the scenarios named (the dev subset when none is), as a
        trajectory holds a reward and its per-scenario rows; a refused patch or call raises RuntimeError saying why."""
        if not isinstance(patch, str):
            raise TypeError(f"a patch is str, not {type(patch).__name__}")
        if scenario_ids is None:
            scenario_ids = dev_ids
        scenario_ids = [scenario_ids] if isinstance(scenario_ids, str) else list(scenario_ids)
        if not all(isinstance(scenario_id, str) for scenario_id in scenario_ids):
            raise TypeError("every scenario id is str")
        result = call("judge", {"draft": patch, "scenarios": scenario_ids})
        if "refused" in result:
            raise RuntimeError(result["refused"])
        return result

    found = {name: context[name] for name in ("intent_rubric", "sessions", "judgeable", "dev_subset")
             if name in context}
    answer = ({"finish": shared["finish"]} if role == NOTEBOOK
              else {"make_patch": make_patch, "check_patch": check_patch, "submit": submit,
                    **({"judge": judge} if judging else {})})
    return {**found, "rules": rules, "history": history, "candidates": context["candidates"],
            "scenarios": context["scenarios"], "show": shared["show"], "inconsistent": inconsistent,
            "yes_counts": yes_counts, "cooccur": cooccur, "diff": diff, **answer, "llm_query": shared["llm_query"],
            "llm_query_batched": shared["llm_query_batched"]}


def generator_helpers(context: Dict[str, Any], call: Callable[[str, Dict[str, Any]], Any], shared: Dict[str, Any], *,
                      notebook: bool, judging: bool) -> Dict[str, Any]:
    """Return the names a scenario generator's REPL starts with: its variables, `read_scenarios` (the task's scenario
    format, which the context holds as a pattern and its flags) and, unless it is its notebook's session, `check`,
    `submit` and, with `judging`, `judge` over a text of scenarios. The text is read here, under the cell's CPU
    budget, and the parent is handed the scenarios it holds as JSON."""
    pattern = re.compile(context["scenario_format"]["pattern"], context["scenario_format"]["flags"])

    def read_scenarios(text: str) -> List[Dict[str, str]]:
        """Return the scenarios a text in the Output Format holds, each as {field: text}."""
        if not isinstance(text, str):
            raise TypeError(f"a text of scenarios is str, not {type(text).__name__}")
        return [{key: (value or "").strip() for key, value in match.groupdict().items()}
                for match in pattern.finditer(text)]

    def check(text: str) -> str:
        """Return what the trainer's checks say of a text of scenarios: accepted, or why it is refused."""
        return call("check", {"patch": json.dumps(read_scenarios(text))})["message"]

    def submit(text: str) -> bool:
        """Submit the scenarios `text` holds as this session's answer; accepted ones end the session, a refused text
        prints why."""
        verdict = call("submit", {"patch": json.dumps(read_scenarios(text))})
        if verdict["accepted"]:
            raise Submitted(text)
        print(f"submit refused: {verdict['message']}")
        return False

    def judge(text: str) -> Dict[str, Any]:
        """Return the judges' reading of the scenarios `text` holds under the rule set: `per_scenario`, one row per
        scenario with its entropy reward (None: not scored), and `budget_left`; a refused call raises RuntimeError
        saying why."""
        return call("judge", {"draft": json.dumps(read_scenarios(text)), "scenarios": None})

    found = {name: context[name] for name in ("rules", "history", "scenarios", "already_generated", "sessions")
             if name in context}
    answer = ({"finish": shared["finish"]} if notebook
              else {"check": check, "submit": submit, **({"judge": judge} if judging else {})})
    return {**found, "show": shared["show"], "read_scenarios": read_scenarios, **answer,
            "llm_query": shared["llm_query"], "llm_query_batched": shared["llm_query_batched"]}


# Cells


class Timer:
    """A cell's CPU budget: a TimeoutError raised in the cell once it used `seconds` of CPU. Its signal is blocked
    around protocol I/O, so it never lands inside a message. The mask is the calling thread's, which holds because the
    worker has no other thread (the audit hook refuses to start one)."""

    def __init__(self, seconds: Optional[float]) -> None:
        self.seconds = seconds
        self.previous: Any = None

    def __enter__(self) -> "Timer":
        if self.seconds is not None:
            self.previous = signal.signal(signal.SIGPROF, self._fire)
            signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGPROF})
        return self

    def __exit__(self, *exc: Any) -> None:
        if self.seconds is not None:
            self.disarm()
            signal.signal(signal.SIGPROF, self.previous)
            signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGPROF})

    def _fire(self, signum: int, frame: Any) -> None:
        raise CellTimeout(f"the cell used its {self.seconds:g} seconds of CPU")

    def arm(self) -> None:
        if self.seconds is not None:
            signal.setitimer(signal.ITIMER_PROF, self.seconds)
            signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGPROF})

    def disarm(self) -> None:
        """Stop the clock and drop a signal that came while it was blocked."""
        if self.seconds is not None:
            signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGPROF})
            signal.setitimer(signal.ITIMER_PROF, 0)
            if signal.SIGPROF in signal.sigpending():
                signal.signal(signal.SIGPROF, signal.SIG_IGN)
                signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGPROF})
                signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGPROF})
                signal.signal(signal.SIGPROF, self._fire)

    def blocked(self) -> "_Blocked":
        return _Blocked(self.seconds is not None)


class _Blocked:
    """Blocks the CPU budget's signal for the protocol I/O a cell makes; a signal that came is raised on exit."""

    def __init__(self, active: bool) -> None:
        self.active = active
        self.was_blocked = False

    def __enter__(self) -> None:
        if self.active:
            self.was_blocked = signal.SIGPROF in signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGPROF})

    def __exit__(self, *exc: Any) -> None:
        if self.active and not self.was_blocked:
            signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGPROF})


def _error_text(error: BaseException) -> str:
    """Return a cell's traceback, its own frames only (no file outside the cell is read for it)."""
    frames = []
    tb = error.__traceback__
    while tb is not None:
        filename = tb.tb_frame.f_code.co_filename
        if filename.startswith("<cell"):
            lines = linecache.cache.get(filename, (0, None, [], filename))[2]
            line = lines[tb.tb_lineno - 1].strip() if 0 < tb.tb_lineno <= len(lines) else ""
            frames.append((filename, tb.tb_lineno, tb.tb_frame.f_code.co_name, line))
        tb = tb.tb_next
    text = "".join(["Traceback (most recent call last):\n", *traceback.StackSummary.from_list(frames).format(),
                    *traceback.format_exception_only(type(error), error)])
    return text if len(text) <= MAX_ERROR_CHARS else f"{text[:MAX_ERROR_CHARS]}\n[... error truncated]"


@contextlib.contextmanager
def swapped_streams(out: CappedText) -> Iterator[None]:
    """Send the process's stdout and stderr to `out` while a cell runs."""
    streams = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = out
    try:
        yield
    finally:
        sys.stdout, sys.stderr = streams


Capture = Callable[[CappedText], ContextManager[None]]


def run_cell(namespace: Dict[str, Any], scaffold: Dict[str, Any], code: str, number: int, timer: Timer, *,
             shown_chars: int, stored_chars: int, capture: Capture = swapped_streams) -> Dict[str, Any]:
    """Run one cell in `namespace`, its printed output captured by `capture`, and return its done message; the names
    in `scaffold` are restored after it."""
    out = CappedText((stored_chars * 2) // 3, stored_chars - (stored_chars * 2) // 3)
    error: Optional[str] = None
    submitted: Optional[str] = None
    timed_out = False
    started = time.process_time()
    filename = f"<cell {number}>"
    try:
        with capture(out):
            compiled = compile(code, filename, "exec")
            linecache.cache[filename] = (len(code), None, code.splitlines(True), filename)
            timer.arm()
            try:
                exec(compiled, namespace)
            finally:
                timer.disarm()
    except Submitted as accepted:
        submitted = accepted.patch
    except BaseException as failure:
        timed_out = isinstance(failure, CellTimeout)
        error = _error_text(failure)
    finally:
        namespace.update(scaffold)
    return {"op": "done", "stdout_shown": out.shown(shown_chars), "stdout": out.shown(stored_chars),
            "stdout_chars": out.total, "error": error, "submitted": submitted, "timed_out": timed_out,
            "cpu_s": round(time.process_time() - started, 3)}


def synced_context(namespace: Dict[str, Any], given: str, done: Dict[str, Any]) -> None:
    """Add to a cell's done message the `context` the cell left when it differs from the one it was given (None:
    unchanged); one that is no str is dropped, and the cell's error says so."""
    value = namespace.get("context")
    if isinstance(value, str):
        done["context"] = None if value == given else value
        return
    note = f"`context` was left as {type(value).__name__}, not str, so that edit was dropped"
    done["context"] = None
    done["error"] = note if done["error"] is None else f"{done['error'].rstrip()}\n{note}"


def namespace_builtins() -> Dict[str, Any]:
    """Return the builtins of model code: the interpreter's without file, console and exit access."""
    return {name: value for name, value in vars(builtins).items() if name not in REMOVED_BUILTINS}


def serve(recv: Callable[[], Optional[Dict[str, Any]]], send: Callable[[Dict[str, Any]], None], *,
          cpu_seconds: Optional[float], capture: Capture = swapped_streams) -> None:
    """Serve the parent: an init message (the context, the seed, the output caps and, unless an amender's, the
    session's role), then one exec per cell, each answered by a done message; a cell's sub-calls and patch checks are
    requests answered by a reply. An exec message that holds a `context` sets the REPL variable of that name before
    its cell runs, and its done message holds what the cell left of it (`synced_context`). Returns at the end of the
    parent's stream."""
    with Timer(cpu_seconds) as timer:
        def call(op: str, payload: Dict[str, Any]) -> Any:
            with timer.blocked():
                send({"op": op, **payload})
                reply = recv()
            if reply is None or reply.get("op") != "reply":
                raise ProtocolError(f"the parent answered a {op} request with {reply!r}")
            if reply.get("error") is not None:
                raise RuntimeError(reply["error"])
            return reply["value"]

        init = recv()
        if init is None or init.get("op") != "init":
            raise ProtocolError(f"the first message is the init message, not {init!r}")
        random.seed(init["seed"])
        namespace: Dict[str, Any] = {"__name__": "__repl__", "__builtins__": namespace_builtins()}
        scaffold = helpers(init["context"], call, role=init.get("role", AMENDER), namespace=namespace,
                           judging=bool(init.get("judge", False)))
        namespace.update(scaffold)
        send({"op": "ready"})
        number = 0
        while True:
            message = recv()
            if message is None:
                return
            if message.get("op") != "exec":
                raise ProtocolError(f"expected an exec message, got {message!r}")
            number += 1
            given = message.get("context")
            if given is not None:
                namespace["context"] = given
            done = run_cell(namespace, scaffold, message["code"], number, timer, shown_chars=init["shown_chars"],
                            stored_chars=init["stored_chars"], capture=capture)
            if given is not None:
                synced_context(namespace, given, done)
            send(done)


# The process: its limits, its audit hook and its namespaces


def policy(scratch: str, readable: Tuple[str, ...]) -> Callable[[str, Tuple[Any, ...]], Optional[str]]:
    """Return the audit policy: why it refuses an event with its arguments, or None. It refuses writes outside
    `scratch`, reads and listings outside it and `readable`, every event of `REFUSED_EVENTS`, the assignment of
    `REFUSED_ATTRIBUTES` and that of `DEFAULTS_ATTRIBUTES` on the hook's own functions (`HOOK_FUNCTIONS`), and their
    deletion. It is opaque to model code, which reaches its functions through an audit refusal's traceback (the hook's
    frame): they hold what they read as default arguments, never closures or globals, and only immutable values
    (tuples, frozensets, builtins and the base types' own methods, so a subclass's overrides are not called), and their
    code and defaults cannot be assigned or deleted. Model code that rebinds this module's names, `os.path` or
    `builtins` does not change it."""
    write_events = tuple(sorted((event, tuple(positions)) for event, positions in WRITE_EVENTS.items()))

    def path_of(value: Any, is_a: Any = isinstance, text: Any = str, data: Any = bytes, fspath: Any = os.fspath,
                not_a_path: Any = TypeError, decode: Any = bytes.decode, exact: Any = str.__getitem__,
                whole: Any = slice(None), getcwd: Any = os.getcwd, join: Any = "/".join) -> Optional[str]:
        if not is_a(value, (text, data)):
            try:
                value = fspath(value)
            except not_a_path:
                return None
        value = decode(value, "utf-8", "surrogateescape") if is_a(value, data) else exact(value, whole)
        if not value.startswith("/"):
            value = getcwd() + "/" + value
        parts: List[str] = []
        for part in value.split("/"):
            if part == "..":
                if parts:
                    parts.pop()
            elif part not in ("", "."):
                parts.append(part)
        return "/" + join(parts)

    def under(path: str, roots: Tuple[str, ...]) -> bool:
        for root in roots:
            root = root.rstrip("/") or "/"
            if path == root or path.startswith(root if root == "/" else root + "/"):
                return True
        return False

    def check(event: str, args: Tuple[Any, ...], refused: Any = tuple(REFUSED_EVENTS),
              refused_attributes: Any = frozenset(REFUSED_ATTRIBUTES),
              defaults_attributes: Any = frozenset(DEFAULTS_ATTRIBUTES), own: Any = frozenset(HOOK_FUNCTIONS),
              attribute_events: Any = frozenset(ATTRIBUTE_EVENTS),
              function: Any = type(policy), code_of: Any = type(policy).__code__.__get__,
              write_events: Any = write_events,
              write_names: Any = frozenset(WRITE_EVENTS), list_events: Any = frozenset(LIST_EVENTS),
              write_flags: Any = WRITE_FLAGS, write_modes: Any = frozenset("wax+"), write_roots: Any = (scratch,),
              read_roots: Any = (scratch, *readable), path_of: Any = path_of, under: Any = under,
              is_a: Any = isinstance, size: Any = len, as_tuple: Any = tuple, text: Any = str, number: Any = int,
              exact: Any = str.__getitem__, whole: Any = slice(None)) -> Optional[str]:
        if event.startswith(refused):
            return f"the sandbox refuses {event}"
        if event in attribute_events:
            named = size(args) > 1 and is_a(args[1], text) and (args[1] in refused_attributes or (
                args[1] in defaults_attributes and is_a(args[0], function) and code_of(args[0]).co_qualname in own))
            doing = "setting" if event == "object.__setattr__" else "deleting"
            return f"the sandbox refuses {doing} {args[1]}" if named else None
        if event == "open":
            path, mode, flags = (as_tuple(args) + (None, None, None))[:3]
            writes = is_a(flags, number) and flags & write_flags != 0
            if is_a(mode, text):
                for character in exact(mode, whole):
                    writes = writes or character in write_modes
            found = path_of(path)
            if found is None:
                return f"the sandbox refuses writing to file descriptor {path!r}" if writes else None
            if writes:
                return None if under(found, write_roots) else f"the sandbox refuses writing {found}"
            return None if under(found, read_roots) else f"the sandbox refuses reading {found}"
        if event in write_names:
            for name, positions in write_events:
                if name != event:
                    continue
                for position in positions:
                    given = args[position] if position < size(args) else None
                    found = path_of(given)
                    if found is None or not under(found, write_roots):
                        return f"the sandbox refuses {event} of {given!r}"
            return None
        if event in list_events:
            found = path_of(args[0] if args and args[0] is not None else ".")
            if found is None or not under(found, read_roots):
                return f"the sandbox refuses {event} of {args[0] if args else None!r}"
        return None

    return check


def refusal(event: str, args: Tuple[Any, ...], scratch: str, readable: Tuple[str, ...]) -> Optional[str]:
    """Return why the audit hook refuses `event` with `args`, or None (`policy`)."""
    return policy(scratch, readable)(event, args)


def readable_roots() -> Tuple[str, ...]:
    """Return what model code may read besides the scratch directory: the interpreter's own tree and `READABLE`."""
    return (*interpreter_prefixes(), *READABLE)


def interpreter_prefixes() -> List[str]:
    """Return the interpreter's own trees, resolved past links."""
    return sorted({os.path.realpath(prefix) for prefix in (sys.prefix, sys.base_prefix, sys.exec_prefix)})


def install_audit_hook(scratch: str) -> None:
    """Refuse what `policy` refuses for the rest of the process (an audit hook cannot be removed). The hook holds its
    policy as a default argument, as opaque as the policy's own functions; nothing of this module's state is read when
    it runs. It is defense in depth: what model code cannot see or write, and that it starts no process or thread, is
    the kernel's (`isolate`, `apply_limits`)."""

    def hook(event: str, args: Tuple[Any, ...], check: Any = policy(scratch, readable_roots()),
             denied: Any = PermissionError) -> None:
        found = check(event, args)
        if found is not None:
            raise denied(found)

    sys.addaudithook(hook)


def apply_limits(limits: Dict[str, Any]) -> None:
    """Apply the process's resource limits: address space, file size, core files, open files, CPU for its whole life
    (a cell's own CPU budget is the timer's) and processes (`MAX_PROCESSES`: the worker alone, so the kernel refuses
    every fork, spawn and thread, whatever the audit hook lets through). Applied after the worker's own setup and before
    model code; a hard limit, which a namespace's root cannot raise."""
    import resource

    for name, soft, hard in ((resource.RLIMIT_AS, limits["address_space_bytes"], limits["address_space_bytes"]),
                             (resource.RLIMIT_FSIZE, limits["file_size_bytes"], limits["file_size_bytes"]),
                             (resource.RLIMIT_CORE, 0, 0),
                             (resource.RLIMIT_NOFILE, limits["open_files"], limits["open_files"]),
                             (resource.RLIMIT_CPU, limits["cpu_seconds"], limits["cpu_seconds"] + 5)):
        resource.setrlimit(name, (soft, hard))
    limit_processes()


def limit_processes() -> None:
    """Hold the process to `MAX_PROCESSES` (RLIMIT_NPROC, soft and hard)."""
    import resource

    resource.setrlimit(resource.RLIMIT_NPROC, (MAX_PROCESSES, MAX_PROCESSES))


def _unescape(field: str) -> str:
    return field.encode("latin-1").decode("unicode_escape") if "\\" in field else field


def mounts(mountinfo: str) -> List[Tuple[str, str, str]]:
    """Return (mount point, per-mount options, file system type) of each line of a /proc/self/mountinfo."""
    found = []
    for line in mountinfo.splitlines():
        fields = line.split()
        if not fields:
            continue
        separator = fields.index("-")
        found.append((_unescape(fields[4]), fields[5], fields[separator + 1]))
    return found


def writable_mounts(found: List[Tuple[str, str, str]], scratch: str, read_only: Callable[[str], Optional[bool]]
                    ) -> List[str]:
    """Return the mounts other than `scratch` that are not read only (`read_only` None: cannot tell), the root's own
    /proc aside."""
    return [point for point, _, kind in found
            if point != scratch and kind not in PSEUDO_FILE_SYSTEMS and read_only(point) is not True]


def _read_only(point: str) -> Optional[bool]:
    try:
        return bool(os.statvfs(point).f_flag & os.ST_RDONLY)
    except OSError:
        return None


class Kernel:
    """mount(2), umount2(2) and pivot_root(2) through the C library, each raising OSError when it fails."""

    def __init__(self) -> None:
        import ctypes

        self.get_errno = ctypes.get_errno
        self.libc = ctypes.CDLL(None, use_errno=True)
        self.libc.mount.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_ulong,
                                    ctypes.c_char_p)
        self.libc.umount2.argtypes = (ctypes.c_char_p, ctypes.c_int)

    def _check(self, result: int, what: str) -> None:
        if result != 0:
            number = self.get_errno()
            raise OSError(number, f"{what}: {os.strerror(number)}")

    @staticmethod
    def _bytes(value: Optional[str]) -> Optional[bytes]:
        return None if value is None else os.fsencode(value)

    def mount(self, source: Optional[str], target: str, kind: Optional[str], flags: int,
              data: Optional[str] = None) -> None:
        self._check(self.libc.mount(self._bytes(source), self._bytes(target), self._bytes(kind), flags,
                                    self._bytes(data)), f"mount {source} on {target} ({kind}, {flags:#x}, {data})")

    def enter(self, root: str) -> None:
        """Make `root` the process's root (pivot_root), detach the old root and make the new one read only."""
        number = PIVOT_ROOT.get(os.uname().machine)
        if number is None:
            raise OSError(f"pivot_root: no system call number for {os.uname().machine}")
        os.mkdir(os.path.join(root, ".old"))
        os.chdir(root)
        self._check(self.libc.syscall(number, b".", b".old"), f"pivot_root into {root}")
        os.chdir("/")
        self._check(self.libc.umount2(b"/.old", 2), "umount2 /.old")  # MNT_DETACH
        os.rmdir("/.old")
        self.mount(None, "/", None, MS_REMOUNT | MS_BIND | MS_RDONLY | kept_flags("/"))


def kept_flags(point: str) -> int:
    """Return the mount flags of `point` that a read-only remount of it keeps (`KEPT_FLAGS`)."""
    flags = os.statvfs(point).f_flag
    return sum(mount_flag for stat_flag, mount_flag in KEPT_FLAGS if flags & stat_flag)


def bind_read_only(kernel: Kernel, source: str, target: str) -> None:
    """Bind `source` (a directory or a file) on `target`, made for it, read only."""
    if os.path.isdir(source):
        os.makedirs(target, exist_ok=True)
    else:
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w", encoding="utf-8"):
            pass
    kernel.mount(source, target, None, MS_BIND)
    kernel.mount(None, target, None, MS_REMOUNT | MS_BIND | MS_RDONLY | kept_flags(target))


def root_binds(worker_file: str) -> List[str]:
    """Return the host paths a worker's root binds read only: `ROOT_BINDS` that exist and are not links (a link of the
    host root is made as a link), the interpreter's trees and the worker's own file, each left out when one before it
    holds it (an interpreter under /usr)."""
    found: List[str] = []
    for path in [path for path in ROOT_BINDS if os.path.exists(path) and not os.path.islink(path)] + (
            interpreter_prefixes() + [os.path.realpath(worker_file)]):
        if not any(path == bound or path.startswith(bound + "/") for bound in found):
            found.append(path)
    return found


def isolate(scratch: str, worker_argv: List[str], *, scratch_bytes: int, kernel: Optional[Kernel] = None,
            host_root: str = "/", mountinfo: str = "/proc/self/mountinfo",
            read_only: Callable[[str], Optional[bool]] = _read_only) -> None:
    """In fresh user, network, mount and PID namespaces (unshare's, as their root): build a root of its own on a tmpfs
    mounted over `scratch` (the host root's links, `root_binds` read only, a fresh /proc and at `scratch` inside it a
    tmpfs of `scratch_bytes`, the only writable mount), enter it (pivot_root, the old root detached), refuse to go on
    when a mount but the scratch one is writable, then enter a nested user namespace, which holds no privilege over
    these mounts, and exec the worker (`worker_argv`, its script at index -4)."""
    kernel = kernel or Kernel()
    root = scratch.rstrip("/")
    kernel.mount(None, "/", None, MS_REC | MS_PRIVATE)
    kernel.mount("tmpfs", root, "tmpfs", MS_NOSUID | MS_NODEV, f"size={ROOT_SIZE},mode=755")
    for name in sorted(os.listdir(host_root)):
        path = os.path.join(host_root, name)
        if os.path.islink(path):
            os.symlink(os.readlink(path), root + "/" + name)
    for path in root_binds(worker_argv[-4]):
        bind_read_only(kernel, path, root + path)
    os.makedirs(root + "/proc")
    kernel.mount("proc", root + "/proc", "proc", MS_NOSUID | MS_NODEV | MS_NOEXEC)
    os.makedirs(root + scratch)
    kernel.mount("tmpfs", root + scratch, "tmpfs", MS_NOSUID | MS_NODEV, f"size={int(scratch_bytes)},mode=700")
    kernel.enter(root)
    with open(mountinfo, encoding="utf-8") as handle:
        left = writable_mounts(mounts(handle.read()), scratch, read_only)
    if left:
        sys.stderr.write(f"ruleforge-rlm-sandbox: mounts left writable: {left}\n")
        sys.exit(3)
    os.chdir(scratch)
    os.unshare(os.CLONE_NEWUSER)
    sys.stdout.flush()
    sys.stderr.flush()
    os.execv(sys.executable, worker_argv)


def _protocol(stdin_fd: int, stdout_fd: int) -> Tuple[Callable[[], Optional[Dict[str, Any]]],
                                                      Callable[[Dict[str, Any]], None]]:
    """Return the protocol's reader and writer on duplicates of the process's stdin and stdout, which then read from
    /dev/null and write to stderr: model code's printing does not reach the protocol (it can still write the duplicates
    itself, which the parent's checks make harmless)."""
    reader = os.fdopen(os.dup(stdin_fd), "rb")
    writer = os.fdopen(os.dup(stdout_fd), "wb")
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, stdin_fd)
    os.dup2(2, stdout_fd)
    os.close(null)

    def recv() -> Optional[Dict[str, Any]]:
        line = reader.readline()
        return json.loads(line) if line else None

    def send(message: Dict[str, Any]) -> None:
        writer.write(json.dumps(message, ensure_ascii=True).encode("ascii") + b"\n")
        writer.flush()

    return recv, send


def start_processes() -> Dict[str, Optional[str]]:
    """Try to start a process or a thread in each of the ways model code could, and return each one's error (None: it
    started, and was waited for)."""
    import subprocess
    import threading

    def fork() -> None:
        if os.fork() == 0:
            os._exit(0)
        os.wait()

    def spawn() -> None:
        os.waitpid(os.posix_spawn(sys.executable, [sys.executable, "-c", ""], {}), 0)

    def thread() -> None:
        started = threading.Thread(target=int)
        started.start()
        started.join()

    found: Dict[str, Optional[str]] = {}
    for name, action in (("fork", fork), ("posix_spawn", spawn), ("thread", thread),
                         ("subprocess", lambda: subprocess.run([sys.executable, "-c", ""], check=False))):
        try:
            action()
            found[name] = None
        except (OSError, RuntimeError) as error:
            found[name] = f"{type(error).__name__}: {error}"
    return found


def probe(request: Dict[str, Any]) -> Dict[str, Any]:
    """Return what the kernel lets this process do, with no audit hook: write each of `request["write"]` and read each
    of `request["read"]` (the error, or None when it could), signal `request["signal_pid"]` (the error, or None), fill
    its scratch directory past its size with `request["fill_bytes"]` (the error, or None), see network interfaces other
    than the loopback, connect out (the error, or None), write each directory of `request["access"]` (os.access), and,
    last, under the worker's process limit (`limit_processes`), start a process or a thread (`start_processes`)."""
    import socket

    def attempt(action: Callable[[], Any]) -> Optional[str]:
        try:
            action()
        except OSError as error:
            return f"{type(error).__name__}: {error}"
        return None

    def write(path: str) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("x")

    def read(path: str) -> None:
        with open(path, "rb") as handle:
            handle.read(1)

    def fill() -> None:
        with open("fill", "wb") as handle:
            for _ in range(-(-int(request["fill_bytes"]) // 65536)):
                handle.write(b"x" * 65536)
                handle.flush()

    with open("/proc/net/dev", encoding="utf-8") as handle:
        interfaces = [line.split(":")[0].strip() for line in handle.read().splitlines()[2:]]
    found = {"writes": {path: attempt(lambda path=path: write(path)) for path in request["write"]},
             "reads": {path: attempt(lambda path=path: read(path)) for path in request.get("read", [])},
             "signal": attempt(lambda: os.kill(int(request["signal_pid"]), 0)) if "signal_pid" in request else None,
             "fill": attempt(fill) if "fill_bytes" in request else None,
             "interfaces": [name for name in interfaces if name != "lo"],
             "network": attempt(lambda: socket.create_connection(("192.0.2.1", 9), timeout=1).close()),
             "access": {path: os.access(path, os.W_OK) for path in request["access"]}}
    with contextlib.suppress(OSError):
        os.remove("fill")
    limit_processes()
    found["processes"] = start_processes()
    return found


def main(argv: List[str]) -> None:
    """``isolate SCRATCH SETTINGS``: set up the namespaces, then exec ``serve SCRATCH SETTINGS`` (the settings hold the
    limits), which applies the limits and the audit hook and serves the parent, or ``probe SCRATCH SETTINGS`` (they
    hold a probe request), which prints what the kernel allows."""
    script, mode, scratch, settings_json = argv[:4]
    settings = json.loads(settings_json)
    if mode == "isolate":
        flags = sys.orig_argv[1:sys.orig_argv.index(script)]
        scratch_bytes = (settings["probe"] if "probe" in settings else settings)["scratch_bytes"]
        isolate(scratch, [sys.executable, *flags, script, "probe" if "probe" in settings else "serve", scratch,
                          settings_json], scratch_bytes=scratch_bytes)
        return
    if mode == "probe":
        print(json.dumps(probe(settings["probe"])))
        return
    recv, send = _protocol(0, 1)
    apply_limits(settings)
    install_audit_hook(scratch)
    serve(recv, send, cpu_seconds=settings["cell_cpu_seconds"])


if __name__ == "__main__":
    main(sys.argv)
