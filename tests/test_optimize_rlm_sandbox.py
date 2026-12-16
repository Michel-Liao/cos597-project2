from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pytest

from ruleforge.optimize.agents.rlm import sandbox
from ruleforge.optimize.agents.rlm.sandbox import (CELL_WALL, REPL_ENDED, STEP_BUDGET_REASON, STEP_WALL, ProbeResult,
                                                   ProcessTransport, Requests, SandboxLimits, SandboxUnavailable,
                                                   Transport, preflight, run_cells, run_probe)
from tests.support.rlm import PlainProcessTransport, ScriptProcessTransport, ThreadTransport, unshare_refusal

LIMITS = SandboxLimits(cell_cpu_seconds=0.3, lifetime_cpu_seconds=60)
CONTEXT = {"rules": {"Rule 1": "Be nice", "Rule 2": "Be brief"}, "history": [], "candidates": [], "scenarios": {}}


def init(seed: int = 0) -> Dict[str, Any]:
    return {"op": "init", "context": CONTEXT, "seed": seed, "shown_chars": 200, "stored_chars": 2000}


class Asked(Requests):
    """The parent's answers: every sub-call batch recorded, a prompt answered by its upper case; `refuse` refuses the
    prompts it names; a patch is accepted when it says so."""

    def __init__(self, refuse: Sequence[str] = ()) -> None:
        self.refuse = refuse
        self.batches: List[Dict[int, List[str]]] = []
        self.gates: List[Tuple[int, str, str]] = []

    def admit(self, sample: int, prompts: Sequence[str]) -> Optional[str]:
        return "refused here" if any(prompt in self.refuse for prompt in prompts) else None

    def answer(self, batch: Dict[int, List[str]]) -> Dict[int, List[str]]:
        self.batches.append(batch)
        return {sample: [prompt.upper() for prompt in prompts] for sample, prompts in batch.items()}

    def gate(self, sample: int, op: str, patch: str) -> Dict[str, Any]:
        self.gates.append((sample, op, patch))
        return {"accepted": patch == "accept me", "message": "ok" if patch == "accept me" else "no"}


@pytest.fixture
def plain():
    transports: List[Transport] = []

    def make(limits: SandboxLimits = LIMITS, samples: int = 2) -> PlainProcessTransport:
        transport = PlainProcessTransport(limits)
        transports.append(transport)
        assert transport.start({sample: init(sample) for sample in range(samples)}) == {}
        return transport

    yield make
    for transport in transports:
        transport.close()


def turn(transport: Transport, cells: Dict[int, List[str]], requests: Optional[Requests] = None, *,
         cell_wall: float = 20.0, step: float = 60.0, clock=time.monotonic):
    requests = requests or Asked()
    return run_cells(transport, cells, requests, cell_wall_seconds=cell_wall, step_deadline=clock() + step,
                     shown_chars=init()["shown_chars"], stored_chars=init()["stored_chars"], clock=clock), requests


# Worker processes and the scheduler


def test_the_sessions_cells_run_at_once_and_their_sub_calls_are_answered_together(plain):
    transport = plain()
    ran, asked = turn(transport, {0: ["x = llm_query('a')", "print(x)"],
                                  1: ["print(llm_query_batched(['b', 'c']))", "print(check_patch('p'))"]})
    assert asked.batches == [{0: ["a"], 1: ["b", "c"]}]
    assert [cell.stdout_shown for cell in ran[0].results] == ["", "A\n"]
    assert [cell.stdout_shown for cell in ran[1].results] == ["['B', 'C']\n", "no\n"]
    assert ran[0].ended is None and ran[1].ended is None and asked.gates == [(1, "check", "p")]
    # the REPL keeps its names to the next turn
    ran, _ = turn(transport, {0: ["print(x)"]})
    assert ran[0].results[0].stdout_shown == "A\n"


def test_an_accepted_submit_ends_the_session_s_turn_and_a_refused_one_prints_why(plain):
    transport = plain()
    ran, asked = turn(transport, {0: ["submit('draft')", "submit('accept me')\nprint('not run')", "print('nor this')"],
                                  1: ["llm_query('refused one')"]}, Asked(refuse=["refused one"]))
    assert asked.gates[-1] == (0, "submit", "accept me") and len(ran[0].results) == 2
    assert ran[0].results[0].stdout_shown == "submit refused: no\n" and ran[0].results[1].stdout_shown == ""
    assert "RuntimeError: refused here" in ran[1].results[0].error and asked.batches == []


def test_a_cell_over_its_cpu_budget_times_out_and_one_that_swallows_the_timeout_is_killed(plain):
    transport = plain()
    ran, _ = turn(transport, {0: ["while True:\n    pass"],
                              1: ["while True:\n    try:\n        while True:\n            pass\n"
                                  "    except TimeoutError:\n        pass"]}, cell_wall=2.0)
    assert ran[0].results[0].timed_out and "CellTimeout" in ran[0].results[0].error and ran[0].ended is None
    assert ran[1].results == [] and ran[1].cap == CELL_WALL
    assert ran[1].ended == "its REPL was killed after a cell ran 2 seconds"
    assert transport.send(1, {"op": "exec", "code": "1"}) == "its REPL was killed"


def test_sub_call_time_is_not_charged_to_a_cell_s_wall_time(plain):
    transport = plain()

    class Slow(Asked):
        def answer(self, batch):
            time.sleep(1.5)
            return super().answer(batch)

    ran, _ = turn(transport, {0: ["print(llm_query('a'))"]}, Slow(), cell_wall=1.0)
    assert ran[0].ended is None and ran[0].results[0].stdout_shown == "A\n" and ran[0].results[0].wall_s < 1.0


def test_the_step_deadline_cuts_every_running_session(plain):
    transport = plain()
    ran, _ = turn(transport, {0: ["import time\ntime.sleep(30)"], 1: ["print(1)"]}, step=1.0)
    assert (ran[0].ended, ran[0].cap) == (STEP_BUDGET_REASON, STEP_WALL)
    assert ran[1].results[0].stdout_shown == "1\n" and ran[1].ended is None


def test_a_worker_that_exits_ends_its_session_with_its_code_and_stderr(plain):
    transport = plain()
    ran, _ = turn(transport, {0: ["import sys\nsys.__stderr__.write('bye')\nsys.__stderr__.flush()\nimport os\n"
                                  "os._exit(4)"]})
    assert ran[0].ended == "its REPL exited with code 4: bye" and ran[0].cap == REPL_ENDED


def test_stderr_is_drained_while_a_cell_runs(plain):
    transport = plain()
    ran, _ = turn(transport, {0: ["import sys\nsys.__stderr__.write('e' * 400000)\nsys.__stderr__.flush()\n"
                                  "print('done')"]})
    assert ran[0].results[0].stdout_shown == "done\n"
    assert len(transport.workers[0].stderr) == sandbox.STDERR_KEPT


def test_closing_the_transport_ends_every_worker_and_removes_its_scratch_directory(plain):
    transport = plain()
    turn(transport, {0: ["import io\nio.open('kept.txt', 'w').write('x')\nprint(open)"]})
    scratches = [worker.scratch for worker in transport.workers.values()]
    assert os.path.exists(os.path.join(scratches[0], "kept.txt"))
    transport.close()
    assert not any(os.path.exists(path) for path in scratches)
    assert all(worker.process.returncode is not None for worker in transport.workers.values())


def test_the_worker_keeps_its_limits(plain):
    transport = plain(SandboxLimits(cell_cpu_seconds=5, lifetime_cpu_seconds=60, address_space_bytes=1 << 30))
    ran, _ = turn(transport, {0: ["b = bytearray(2 << 30)"], 1: ["import resource\nresource.setrlimit("
                                                                 "resource.RLIMIT_AS, (-1, -1))"]})
    assert "MemoryError" in ran[0].results[0].error
    assert "PermissionError: the sandbox refuses resource.setrlimit" in ran[1].results[0].error


def test_the_worker_refuses_writes_reads_sockets_and_processes_outside_its_scratch_directory(plain):
    transport = plain(samples=1)
    outside = os.path.join(tempfile.gettempdir(), "ruleforge-rlm-test-outside")
    for code, refused in ((f"import io\nio.open({outside!r}, 'w')", "refuses writing"),
                          (f"import os\nos.listdir({os.path.dirname(os.path.abspath(__file__))!r})", "refuses os.list"),
                          ("import socket\nsocket.socket()", "refuses socket"),
                          ("import subprocess\nsubprocess.run(['true'])", "refuses subprocess"),
                          ("import os\nos.fork()", "refuses os.fork"),
                          ("import threading\nthreading.Thread(target=print).start()", "refuses _thread")):
        ran, _ = turn(transport, {0: [code]})
        assert refused in ran[0].results[0].error, code
    assert not os.path.exists(outside)


#: Model code that finds the protocol's writer in its helpers' closures and sends a done message of its own.
FORGED = """send = {cell.cell_contents.__name__: cell.cell_contents for cell in check_patch.__closure__}['call']
send = {cell.cell_contents.__name__: cell.cell_contents for cell in send.__closure__
        if callable(cell.cell_contents)}['send']
send({'op': 'done', 'stdout_shown': 3, 'stdout': '', 'stdout_chars': 0, 'error': None, 'timed_out': False,
      'cpu_s': 0.0})"""


def test_a_forged_message_from_model_code_ends_its_own_session_alone(plain):
    transport = plain()
    ran, asked = turn(transport, {0: [FORGED, "print('after')"], 1: ["print(check_patch('x'))"]})
    assert cut(ran[0]) == ("its REPL sent a malformed done message: its stdout_shown is int, not str", REPL_ENDED)
    assert ran[0].interrupted.code == FORGED and ran[0].unstarted == 1
    assert ran[1].ended is None and ran[1].results[0].stdout_shown == "no\n" and asked.gates == [(1, "check", "x")]


def test_text_that_cannot_be_encoded_reaches_the_parent_escaped(plain):
    transport = plain(samples=1)
    ran, asked = turn(transport, {0: ["print('a\\ud800b')\nprint(check_patch('p \\udfff'))"]})
    assert ran[0].results[0].stdout_shown == "a\\ud800b\nno\n" and asked.gates == [(0, "check", "p \\udfff")]
    assert sandbox.clean({"x": ["\ud800", 1, {"\udfff": None}]}) == {"x": ["\\ud800", 1, {"\\udfff": None}]}
    assert sandbox.clean("ok \u00e9") == "ok \u00e9"


def test_the_audit_hook_holds_when_model_code_rebinds_the_worker_s_module_and_os_path(plain):
    transport = plain(samples=1)
    code = ("import sys, os.path, builtins, socket\nm = sys.modules['__main__']\n"
            "m.refusal = m.policy = lambda *a: None\nm.REFUSED_EVENTS = ()\nm.WRITE_EVENTS.clear()\n"
            "os.path.abspath = lambda p: os.getcwd()\nkept = builtins.isinstance\n"
            "builtins.isinstance = lambda *a: False\ntry:\n    socket.socket()\nfinally:\n"
            "    builtins.isinstance = kept")
    ran, _ = turn(transport, {0: [code]})
    assert "PermissionError: the sandbox refuses socket" in ran[0].results[0].error
    for code, refused in (("import gc\ngc.get_objects()", "refuses gc.get_objects"),
                          ("def f():\n    pass\nf.__code__ = (lambda: 1).__code__", "refuses setting __code__"),
                          ("import sys\nsys.settrace(None)", "refuses sys.settrace")):
        ran, _ = turn(transport, {0: [code]})
        assert refused in ran[0].results[0].error, code


#: Model code that reaches the audit hook through a refusal's traceback and empties every tuple and frozenset it finds
#: in the closures and defaults of the functions its frames hold, then asks for a socket again.
TAMPERING = """import socket
try:
    socket.socket()
except PermissionError as error:
    tb = error.__traceback__
tampered, reached = [], []
while tb is not None:
    reached.append(tb.tb_frame.f_code.co_name)
    for name, value in list(tb.tb_frame.f_locals.items()):
        for cell in getattr(value, '__closure__', None) or ():
            if isinstance(cell.cell_contents, (tuple, frozenset)):
                cell.cell_contents = type(cell.cell_contents)()
                tampered.append(name)
        try:
            value.__defaults__ = tuple(type(item)() if isinstance(item, (tuple, frozenset)) else item
                                       for item in value.__defaults__)
            tampered.append(name)
        except (AttributeError, TypeError, PermissionError) as refused:
            pass
    tb = tb.tb_next
print(reached, 'check' in tampered)
socket.socket()"""


def test_model_code_that_reaches_the_audit_hook_through_a_traceback_cannot_change_what_it_refuses(plain):
    transport = plain(samples=1)
    ran, _ = turn(transport, {0: [TAMPERING]})
    assert ran[0].results[0].stdout_shown == "['<module>', '__init__', 'hook'] False\n", ran[0].results[0]
    assert "PermissionError: the sandbox refuses socket" in ran[0].results[0].error


#: Model code that reaches the audit hook's functions through a refusal's traceback and deletes their defaults, by
#: `del` and by assigning None, then asks for a socket and lists the root again.
DELETING = """import os, socket
try:
    socket.socket()
except PermissionError as error:
    tb = error.__traceback__
while tb.tb_frame.f_code.co_name != 'hook':
    tb = tb.tb_next
check = tb.tb_frame.f_locals['check']
functions = [check, *[value for value in check.__defaults__ if type(value) is type(check)]]
outcomes = []
for function in functions:
    for how in ('del', 'none', 'kw'):
        try:
            if how == 'del':
                del function.__defaults__
            elif how == 'none':
                function.__defaults__ = None
            else:
                function.__kwdefaults__ = None
            outcomes.append('changed')
        except PermissionError as refused:
            outcomes.append(str(refused))
print(sorted(set(outcomes)), [function.__name__ for function in functions])
os.listdir('/')"""


def assert_defaults_kept(transport: Transport) -> None:
    """Assert that `DELETING` is refused on every function it reaches and that the hook still refuses by its policy."""
    ran, _ = turn(transport, {0: [DELETING]})
    result = ran[0].results[0]
    assert result.stdout_shown == ("['the sandbox refuses deleting __defaults__', 'the sandbox refuses deleting "
                                   "__kwdefaults__'] ['check', 'path_of', 'under']\n"), result
    # the hook still refuses, and by its policy, not by a call that lost its defaults
    assert "PermissionError: the sandbox refuses os.listdir of '/'" in result.error, result


def test_model_code_that_reaches_the_audit_hook_cannot_delete_its_defaults(plain):
    assert_defaults_kept(plain(samples=1))


def test_a_worker_that_does_not_read_its_init_message_does_not_hold_up_the_start(monkeypatch):
    monkeypatch.setattr(sandbox, "START_SECONDS", 1.0)
    big = {**init(), "context": {**CONTEXT, "rules": {f"Rule {n}": "x" * 1000 for n in range(300)}}}
    transport = ScriptProcessTransport("import time\ntime.sleep(30)", limits=LIMITS)
    began = time.monotonic()
    try:
        assert transport.start({0: big, 1: big}) == {sample: "its REPL did not start within 1 seconds"
                                                     for sample in (0, 1)}
    finally:
        transport.close()
    assert time.monotonic() - began < 10


def test_a_worker_that_stops_reading_while_a_long_reply_is_sent_is_killed_at_its_cell_s_wall_time():
    script = ("import sys, json, time\nsys.stdin.readline()\nprint(json.dumps({'op': 'ready'}), flush=True)\n"
              "sys.stdin.readline()\nprint(json.dumps({'op': 'query', 'prompts': ['a']}), flush=True)\n"
              "time.sleep(30)")
    transport = ScriptProcessTransport(script, limits=LIMITS)

    class Long(Asked):
        def answer(self, batch):
            return {sample: ["x" * 400000 for _ in prompts] for sample, prompts in batch.items()}

    try:
        assert transport.start({0: init()}) == {}
        began = time.monotonic()
        ran, _ = turn(transport, {0: ["1"]}, Long(), cell_wall=1.0)
        assert (ran[0].ended, ran[0].cap) == ("its REPL was killed after a cell ran 1 seconds", CELL_WALL)
        assert time.monotonic() - began < 10
    finally:
        transport.close()


# The transport's own refusals


def started(transport: ProcessTransport, samples: int = 1) -> Dict[int, str]:
    try:
        return transport.start({sample: init() for sample in range(samples)})
    finally:
        transport.close()


@pytest.mark.parametrize("script, reason", [
    ("print('hello')\nimport time\ntime.sleep(5)", "its REPL sent a line that is not a JSON object: b'hello'"),
    ("print(5)\nimport time\ntime.sleep(5)", "its REPL sent a line that is not a JSON object: b'5'"),
    ("print('{\"op\": \"x\"}', flush=True)\nimport time\ntime.sleep(5)",
     "its REPL answered its init message with \"{'op': 'x'}\""),
    ("import sys\nsys.exit(2)", "its REPL exited with code 2"),
])
def test_a_worker_that_does_not_answer_its_init_message_with_ready_does_not_start(script, reason):
    assert started(ScriptProcessTransport(script, limits=LIMITS)) == {0: reason}


def test_a_worker_that_cannot_be_spawned_or_takes_no_message_does_not_start(tmp_path):
    class Missing(ProcessTransport):
        def command(self, scratch):
            return ["/nonexistent/ruleforge-worker"]

    assert started(Missing(LIMITS, scratch_root=str(tmp_path)))[0].startswith("its REPL could not start: [Errno 2]")
    assert list(tmp_path.iterdir()) == []
    big = {**init(), "context": {**CONTEXT, "rules": {f"Rule {n}": "x" * 1000 for n in range(300)}}}
    transport = ScriptProcessTransport("import os\nos.close(0)\nimport time\ntime.sleep(3)", limits=LIMITS)
    try:
        assert transport.start({0: big})[0].startswith("its REPL exited with code")
    finally:
        transport.close()


def test_a_worker_that_ended_before_its_init_message_is_sent_does_not_start():
    class Ended(ScriptProcessTransport):
        def _spawn(self, sample):
            spawned = super()._spawn(sample)
            spawned.process.wait()  # its stdin's reader is gone: the init message's write fails
            return spawned

    assert started(Ended("pass", limits=LIMITS)) == {0: "its REPL exited with code 0"}


#: A worker that reads its init message only after a while, so the parent writes it as the worker takes it.
SLOW_READER = ("import json, sys, time\ntime.sleep(0.5)\nsys.stdin.readline()\n"
               "print(json.dumps({'op': 'ready'}) + '\\n' + json.dumps({'op': 'ready'}), flush=True)\ntime.sleep(30)")


def test_an_init_message_a_worker_reads_late_is_written_as_it_takes_it_and_a_second_answer_is_not_read():
    big = {**init(), "context": {**CONTEXT, "rules": {f"Rule {n}": "x" * 1000 for n in range(300)}}}
    transport = ScriptProcessTransport(SLOW_READER, limits=LIMITS)
    try:
        assert transport.start({0: big}) == {}
        stdin = transport.workers[0].process.stdin
        # all of it written, and the worker's stdin no longer watched for writes
        assert transport.workers[0].outgoing == bytearray()
        assert transport.selector.get_map().get(stdin.fileno()) is None
    finally:
        transport.close()


def test_a_worker_ended_by_its_stdin_is_not_read_in_the_same_wait():
    script = ("import json, os, sys, time\nsys.stdin.readline()\nprint(json.dumps({'op': 'ready'}), flush=True)\n"
              "time.sleep(0.3)\nos.close(0)\nprint(json.dumps({'op': 'done'}), flush=True)\ntime.sleep(30)")
    transport = ScriptProcessTransport(script, limits=LIMITS)
    try:
        assert transport.start({0: init()}) == {}
        # more than its stdin's pipe holds: the rest waits for the worker, which closes its stdin instead
        assert transport.send(0, {"op": "exec", "code": "x" * (1 << 20)}) is None
        time.sleep(2)
        # its stdin's error and its stdout's line come in one select: the error ends it, the line is not read
        assert transport.wait(5) == [(0, transport.workers[0].ended)]
        assert transport.workers[0].ended.startswith("its REPL exited with code")
    finally:
        transport.close()


def test_a_worker_that_does_not_start_in_time_or_sends_an_oversize_message_is_killed(monkeypatch):
    monkeypatch.setattr(sandbox, "START_SECONDS", 0.5)
    assert started(ScriptProcessTransport("import time\ntime.sleep(5)", limits=LIMITS)) == {
        0: "its REPL did not start within 0.5 seconds"}
    monkeypatch.setattr(sandbox, "START_SECONDS", 10)
    monkeypatch.setattr(sandbox, "MAX_MESSAGE_BYTES", 100)
    assert started(ScriptProcessTransport("import sys, time\nsys.stdout.write('x' * 1000)\nsys.stdout.flush()\n"
                                          "time.sleep(5)", limits=LIMITS)) == {
        0: "its REPL sent a message over 100 bytes"}


#: A worker that starts, takes its first exec and writes part of a frame; then `END`.
PARTIAL = ("import json, sys\nsys.stdin.readline()\nprint(json.dumps({'op': 'ready'}), flush=True)\n"
           "sys.stdin.readline()\nsys.stdout.write('{\"op\": \"done\", \"stdout_sh')\nsys.stdout.flush()\n")


@pytest.mark.parametrize("end, reason, cap", [
    ("import os\nos._exit(0)", "its REPL exited with code 0", REPL_ENDED),
    ("import time\ntime.sleep(30)", "its REPL was killed after a cell ran 0.5 seconds", CELL_WALL),
])
def test_a_partial_frame_is_never_read_and_its_repl_ends_or_is_killed_at_its_cell_s_wall_time(end, reason, cap):
    transport = ScriptProcessTransport(PARTIAL + end, limits=LIMITS)
    try:
        assert transport.start({0: init()}) == {}
        ran, asked = turn(transport, {0: ["1"]}, cell_wall=0.5)
        assert cut(ran[0]) == (reason, cap) and ran[0].results == [] and ran[0].interrupted.code == "1"
    finally:
        transport.close()


def test_a_line_nested_past_the_parser_s_depth_is_not_a_json_object():
    script = ("import json, sys\nsys.stdin.readline()\nprint(json.dumps({'op': 'ready'}), flush=True)\n"
              "sys.stdin.readline()\nprint('[' * 100000 + ']' * 100000, flush=True)\nimport time\ntime.sleep(30)")
    transport = ScriptProcessTransport(script, limits=LIMITS)
    try:
        assert transport.start({0: init()}) == {}
        ran, _ = turn(transport, {0: ["1"]})
        assert ran[0].ended.startswith("its REPL sent a line that is not a JSON object: b'[[[")
    finally:
        transport.close()


def test_a_worker_reaped_before_it_is_ended_is_ended_without_a_signal():
    transport = ScriptProcessTransport("pass", limits=LIMITS)
    transport.workers[0] = transport._spawn(0)
    transport.workers[0].process.wait()
    assert transport._end(0, None) == "its REPL exited with code 0"
    transport.kill(0)
    transport.close()


# The scheduler's edges, with a scripted transport


class Scripted(Transport):
    """A transport whose REPLs answer from a script: each exec, reply or kill is recorded; `wait` returns the next
    scripted events."""

    def __init__(self, events: List[List[Tuple[int, Any]]], *, fail_send: Sequence[int] = ()) -> None:
        self.events = list(events)
        self.fail_send = fail_send
        self.sent: List[Tuple[int, Dict[str, Any]]] = []
        self.killed: List[int] = []

    def start(self, inits):
        return {}

    def send(self, sample, message):
        self.sent.append((sample, message))
        return "its REPL is gone" if sample in self.fail_send else None

    def wait(self, timeout):
        return self.events.pop(0) if self.events else []

    def kill(self, sample):
        self.killed.append(sample)

    def close(self):
        pass


def done(**fields: Any) -> Dict[str, Any]:
    return {"op": "done", "stdout_shown": "", "stdout": "", "stdout_chars": 0, "error": None, "submitted": None,
            "timed_out": False, "cpu_s": 0.0, **fields}


def test_an_unknown_message_kills_the_repl_and_a_stray_one_is_ignored():
    transport = Scripted([[(0, {"op": "launch"}), (0, done()), (7, done())]])
    ran, _ = turn(transport, {0: ["1"], 1: []})
    assert ran[0].ended == "its REPL sent an unknown message \"{'op': 'launch'}\"" and transport.killed == [0]
    assert ran[1].results == [] and ran[1].ended is None


def test_a_repl_that_cannot_take_its_exec_or_its_reply_ends():
    ran, _ = turn(Scripted([], fail_send=[0]), {0: ["1"]})
    assert ran[0].ended == "its REPL is gone"
    transport = Scripted([[(0, {"op": "check", "patch": "p"})]])
    transport.fail_send = []

    def failing(sample, message):
        transport.sent.append((sample, message))
        return "its REPL is gone" if message["op"] == "reply" else None

    transport.send = failing
    ran, _ = turn(transport, {0: ["1"]})
    assert ran[0].ended == "its REPL is gone"


class Clock:
    """A clock that moves only when told to."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class Timed(Asked):
    """`Asked`, with the clock moved by `admitting` seconds when a sub-call is admitted, by `answering` when a round
    is answered and by `gating` when a patch is checked."""

    def __init__(self, clock: Clock, *, admitting: float = 0.0, answering: float = 0.0, gating: float = 0.0) -> None:
        super().__init__()
        self.clock, self.admitting, self.answering, self.gating = clock, admitting, answering, gating

    def admit(self, sample, prompts):
        self.clock.now += self.admitting
        return super().admit(sample, prompts)

    def answer(self, batch):
        self.clock.now += self.answering
        return super().answer(batch)

    def gate(self, sample, op, patch):
        self.clock.now += self.gating
        return super().gate(sample, op, patch)


class Late(Scripted):
    """`Scripted`, with the clock moved to `at` before its first events are returned."""

    def __init__(self, events, clock: Clock, at: float) -> None:
        super().__init__(events)
        self.clock, self.at = clock, at

    def wait(self, timeout):
        self.clock.now = max(self.clock.now, self.at)
        return super().wait(timeout)


def cut(ran) -> Tuple[Optional[str], Optional[str]]:
    return ran.ended, ran.cap


def test_the_step_deadline_is_checked_before_a_round_of_sub_calls():
    clock = Clock()
    transport = Scripted([[(0, {"op": "query", "prompts": ["a"]})]])
    # the request comes in time; the round is due after its admission took the step past its deadline
    ran, asked = turn(transport, {0: ["1"]}, Timed(clock, admitting=100.0), step=15.0, clock=clock)
    assert (cut(ran[0]), asked.batches) == ((STEP_BUDGET_REASON, STEP_WALL), [])
    assert ran[0].interrupted == sandbox.InterruptedCell("1", 0.0) and ran[0].unstarted == 0


def test_a_round_of_sub_calls_in_flight_at_the_deadline_finishes_and_nothing_after_it_runs():
    clock = Clock()
    transport = Scripted([[(0, {"op": "query", "prompts": ["a"]})]])
    ran, asked = turn(transport, {0: ["1", "2"]}, Timed(clock, answering=100.0), step=15.0, clock=clock)
    assert (cut(ran[0]), asked.batches) == ((STEP_BUDGET_REASON, STEP_WALL), [{0: ["a"]}])
    # no reply reached the REPL: only its first cell's exec was sent
    assert [message["op"] for _, message in transport.sent] == ["exec"] and transport.killed == [0]
    assert ran[0].interrupted.code == "1" and ran[0].unstarted == 1


def test_no_cell_starts_once_the_step_s_deadline_passed_and_a_queued_submit_is_not_taken():
    clock = Clock()
    clock.now = 100.0  # the root call returned at 100 s of a 1 s budget
    transport = Scripted([[(0, {"op": "submit", "patch": "accept me"})]])
    asked = Asked()
    ran = run_cells(transport, {0: ["submit('accept me')", "2"], 1: []}, asked, cell_wall_seconds=20.0,
                    step_deadline=1.0, shown_chars=200, stored_chars=2000, clock=clock)
    assert asked.gates == [] and cut(ran[0]) == (STEP_BUDGET_REASON, STEP_WALL)
    assert transport.sent == [] and transport.killed == [0]
    assert ran[0].interrupted is None and ran[0].unstarted == 2 and ran[0].results == []
    assert cut(ran[1]) == (None, None)


def test_what_the_repls_sent_after_the_step_s_deadline_is_not_read():
    clock = Clock()
    asked = Asked()
    transport = Late([[(0, {"op": "submit", "patch": "accept me"}), (1, done())]], clock, at=20.0)
    ran = run_cells(transport, {0: ["1"], 1: ["2"]}, asked, cell_wall_seconds=60.0, step_deadline=15.0,
                    shown_chars=200, stored_chars=2000, clock=clock)
    assert [cut(ran[sample]) for sample in (0, 1)] == [(STEP_BUDGET_REASON, STEP_WALL)] * 2
    assert asked.gates == [] and ran[1].results == [] and ran[1].interrupted == sandbox.InterruptedCell("2", 20.0)



@pytest.mark.parametrize("first, slow", [({"op": "query", "prompts": ["a"]}, {"admitting": 100.0}),
                                         ({"op": "check", "patch": "p"}, {"gating": 100.0})])
def test_a_message_whose_work_crosses_the_deadline_mid_batch_leaves_the_rest_of_the_batch_unread(first, slow):
    clock = Clock()
    # the batch comes in time; the first message's admission or patch check takes the step past its deadline
    transport = Scripted([[(0, first), (1, {"op": "submit", "patch": "accept me"}), (2, done()),
                           (3, {"op": "query", "prompts": ["b"]})]])
    ran, asked = turn(transport, {0: ["1"], 1: ["2"], 2: ["3", "4"], 3: ["5"]}, Timed(clock, **slow), step=15.0,
                      clock=clock)
    assert [cut(ran[sample]) for sample in range(4)] == [(STEP_BUDGET_REASON, STEP_WALL)] * 4
    assert asked.gates == ([(0, "check", "p")] if first["op"] == "check" else []) and asked.batches == []
    assert ran[2].results == [] and ran[2].interrupted.code == "3" and ran[2].unstarted == 1
    # the first message's reply (a patch check's verdict) is sent; no other reply and no second cell
    assert [(sample, message["op"]) for sample, message in transport.sent] == [
        (0, "exec"), (1, "exec"), (2, "exec"), (3, "exec"), *([(0, "reply")] if first["op"] == "check" else [])]
    assert sorted(transport.killed) == [0, 1, 2, 3]


def test_no_cell_starts_once_the_cell_starts_before_it_crossed_the_deadline():
    clock = Clock()

    class Slow(Scripted):
        def send(self, sample, message):
            clock.now += 100.0  # sending a cell takes the step past its deadline
            return super().send(sample, message)

    transport = Slow([[(0, done())]])
    ran, asked = turn(transport, {0: ["1", "2"], 1: ["3"], 2: ["4", "5"]}, step=15.0, clock=clock)
    assert [message["code"] for _, message in transport.sent] == ["1"] and sorted(transport.killed) == [0, 1, 2]
    assert [cut(ran[sample]) for sample in range(3)] == [(STEP_BUDGET_REASON, STEP_WALL)] * 3
    assert (ran[0].interrupted.code, ran[0].unstarted) == ("1", 1)
    assert [(ran[sample].interrupted, ran[sample].unstarted) for sample in (1, 2)] == [(None, 1), (None, 2)]


def test_a_done_message_whose_next_cell_crosses_the_deadline_leaves_the_batch_unread():
    clock = Clock()

    class Slow(Scripted):
        def send(self, sample, message):
            if message["code"] == "2":
                clock.now += 100.0  # sending the second cell takes the step past its deadline
            return super().send(sample, message)

    transport = Slow([[(0, done()), (1, done())]])
    ran, _ = turn(transport, {0: ["1", "2"], 1: ["3", "4"]}, step=15.0, clock=clock)
    assert [message["code"] for _, message in transport.sent] == ["1", "3", "2"]
    assert [len(ran[sample].results) for sample in (0, 1)] == [1, 0]
    assert [cut(ran[sample]) for sample in (0, 1)] == [(STEP_BUDGET_REASON, STEP_WALL)] * 2
    assert (ran[1].interrupted.code, ran[1].unstarted) == ("3", 1)

def oversized(name: str, size: int) -> Dict[str, Any]:
    return done(**{name: "x" * size})


@pytest.mark.parametrize("message, reason", [
    ({"op": "query", "prompts": "not a list"}, "its prompts are str, not a non-empty list"),
    ({"op": "query", "prompts": []}, "its prompts are list, not a non-empty list"),
    ({"op": "query"}, "its prompts are NoneType, not a non-empty list"),
    ({"op": "query", "prompts": ["a", 3]}, "its prompt 1 is int, not str"),
    ({"op": "query", "prompts": ["x" * (sandbox.MAX_TEXT_CHARS + 1)]},
     f"its prompt 0 has {sandbox.MAX_TEXT_CHARS + 1} characters, over {sandbox.MAX_TEXT_CHARS}"),
    ({"op": "submit", "patch": None}, "its patch is NoneType, not str"),
    ({"op": "check"}, "it has no patch"),
    ({"op": "check", "patch": "x" * (sandbox.MAX_TEXT_CHARS + 1)},
     f"its patch has {sandbox.MAX_TEXT_CHARS + 1} characters, over {sandbox.MAX_TEXT_CHARS}"),
    ({"op": "done", "stdout_shown": ""}, "it has no stdout"),
    (done(stdout_shown=3), "its stdout_shown is int, not str"),
    (done(stdout=["a"]), "its stdout is list, not str"),
    (oversized("stdout_shown", 200 + sandbox.OUTPUT_NOTE_CHARS + 1), "its stdout_shown has 265 characters, over 264"),
    (oversized("stdout", 2000 + sandbox.OUTPUT_NOTE_CHARS + 1), "its stdout has 2065 characters, over 2064"),
    (done(error=7), "its error is int, not str"),
    (oversized("error", sandbox.MAX_ERROR_TEXT_CHARS + 1), "its error has 4097 characters, over 4096"),
    ({k: v for k, v in done().items() if k != "stdout_chars"}, "it has no stdout_chars"),
    (done(stdout_chars="0"), "its stdout_chars is str, not a number"),
    (done(stdout_chars=True), "its stdout_chars is bool, not a number"),
    (done(stdout_chars=1.5), "its stdout_chars is float, not a number"),
    (done(stdout_chars=-1), "its stdout_chars is -1, not a finite number of at least 0"),
    (done(cpu_s=float("nan")), "its cpu_s is nan, not a finite number of at least 0"),
    (done(cpu_s=float("inf")), "its cpu_s is inf, not a finite number of at least 0"),
    (done(cpu_s=None), "its cpu_s is NoneType, not a number"),
    (done(timed_out=0), "its timed_out is int, not bool"),
])
def test_a_malformed_message_kills_its_repl_alone_and_reaches_no_request(message, reason):
    transport = Scripted([[(0, message), (1, done(stdout_shown="ok"))]])
    ran, asked = turn(transport, {0: ["1"], 1: ["2"]})
    assert ran[0].ended == f"its REPL sent a malformed {message['op']} message: {reason}" and transport.killed == [0]
    assert ran[0].cap == REPL_ENDED and ran[0].interrupted.code == "1"
    assert asked.batches == asked.gates == [] and ran[1].ended is None and ran[1].results[0].stdout_shown == "ok"


@pytest.mark.parametrize("message, reason", [
    ({"op": 7}, "its REPL sent an unknown message \"{'op': 7}\""),
    ({"op": ["done"]}, "its REPL sent an unknown message \"{'op': ['done']}\""),
    ({}, "its REPL sent an unknown message '{}'"),
    ({"op": "reply", "value": 1}, "its REPL sent an unknown message \"{'op': 'reply', 'value': 1}\""),
])
def test_a_message_of_no_kind_the_parent_reads_kills_its_repl_alone(message, reason):
    transport = Scripted([[(0, message), (1, done())]])
    ran, _ = turn(transport, {0: ["1"], 1: ["2"]})
    assert ran[0].ended == reason and transport.killed == [0] and len(ran[1].results) == 1


def test_a_message_while_its_sub_calls_are_pending_kills_its_repl():
    transport = Scripted([[(0, {"op": "query", "prompts": ["a"]}), (1, {"op": "check", "patch": "p"})],
                          [(0, done())]])
    ran, asked = turn(transport, {0: ["1"], 1: ["2"]})
    assert ran[0].ended == "its REPL sent a done message while its sub-calls were pending"
    assert ran[0].interrupted.code == "1"
    assert asked.batches == [] and asked.gates == [(1, "check", "p")]


def test_only_the_fields_the_parent_reads_are_kept_and_a_message_too_deep_to_show_is_named_by_its_type():
    nested: List[Any] = []
    for _ in range(100000):
        nested = [nested]
    assert sandbox.excerpt(nested) == "a list nested too deeply to show"
    transport = Scripted([[(0, done(extra=nested, stdout_shown="\ud800"))]])
    ran, _ = turn(transport, {0: ["1"]})
    assert ran[0].results[0].stdout_shown == "\\ud800" and ran[0].ended is None


def test_a_repl_that_ends_while_running_ends_its_session():
    ran, _ = turn(Scripted([[(0, "its REPL exited with code 1")]]), {0: ["1", "2", "3"]})
    assert ran[0].ended == "its REPL exited with code 1"
    assert ran[0].interrupted.code == "1" and ran[0].unstarted == 2


def test_the_thread_fake_serves_the_same_protocol():
    transport = ThreadTransport()
    try:
        assert transport.start({0: init(), 1: init()}) == {}
        ran, asked = turn(transport, {0: ["print(llm_query('a'))"], 1: ["print(llm_query('b'))"]})
        assert asked.batches == [{0: ["a"], 1: ["b"]}]
        assert [ran[sample].results[0].stdout_shown for sample in (0, 1)] == ["A\n", "B\n"]
    finally:
        transport.close()


# The probe and the preflight


def probed(**fields: Any) -> ProbeResult:
    holding = {"writes": {"/x": "OSError"}, "reads": {"/r": "FileNotFoundError"}, "signal": "ProcessLookupError",
               "fill": "OSError: [Errno 28]", "interfaces": [], "network": "unreachable", "access": {"/srv": False},
               "processes": {"fork": "BlockingIOError", "thread": "RuntimeError"}}
    return ProbeResult(**{**holding, **fields})


def test_the_probe_s_refusal_names_what_the_kernel_let_through():
    assert probed().refusal() is None
    leaking = probed(writes={"/x": None}, reads={"/r": None}, signal=None, fill=None, interfaces=["eth0"],
                     network=None, access={"/srv": True}, processes={"fork": None, "thread": None, "spawn": "EPERM"})
    assert leaking.refusal() == ("wrote ['/x']; read ['/r']; may write ['/srv']; sees the network interfaces ['eth0']; "
                                 "connected out; may signal the parent; wrote past its scratch directory's size; "
                                 "started a process or thread (fork, thread)")


def fake_probe_command(script: str):
    return lambda scratch, request: [sys.executable, "-c", script, json.dumps(request)]


def test_the_probe_reads_the_report_and_sees_a_target_it_wrote():
    script = ("import json, sys\nrequest = json.loads(sys.argv[1])\nopen(request['write'][0], 'w').write('x')\n"
              "print(json.dumps({'writes': {request['write'][0]: 'claimed refused'}, 'interfaces': [], "
              "'reads': {path: 'refused' for path in request['read']}, 'signal': str(request['signal_pid']), "
              "'fill': str(request['fill_bytes'] > request['scratch_bytes']), "
              "'network': 'unreachable', 'access': {path: False for path in request['access']}, "
              "'processes': {'fork': 'refused'}}))")
    found = run_probe(fake_probe_command(script))
    assert list(found.writes.values()) == [None] and found.refusal().startswith("wrote [")
    assert os.getcwd() in found.access and str(os.path.expanduser("~")) in found.access
    assert found.signal == str(os.getpid()) and found.fill == "True" and next(iter(found.reads)).endswith("canary")


def test_a_probe_that_cannot_set_up_its_namespaces_is_refused():
    with pytest.raises(SandboxUnavailable, match=r"could not be set up \(exit 3\): no namespaces"):
        run_probe(fake_probe_command("import sys\nsys.stderr.write('no namespaces')\nsys.exit(3)"))


HOLDS = probed()


def test_the_preflight_passes_where_the_probe_holds_and_the_repl_refuses_what_it_must():
    preflight(PlainProcessTransport(LIMITS), probe=lambda: HOLDS)


@pytest.mark.parametrize("probe, match", [
    (lambda: probed(writes={"/x": None}), "namespaces do not hold: wrote"),
    (lambda: probed(signal=None), "namespaces do not hold: may signal the parent"),
    (lambda: (_ for _ in ()).throw(OSError("no unshare")), "probe failed: no unshare"),
])
def test_the_preflight_refuses_where_the_namespaces_do_not_hold(probe, match):
    with pytest.raises(SandboxUnavailable, match=match):
        preflight(PlainProcessTransport(LIMITS), probe=probe)


def test_the_preflight_refuses_a_repl_that_does_not_start_or_does_not_refuse():
    with pytest.raises(SandboxUnavailable, match="REPL did not start: its REPL exited with code 2"):
        preflight(ScriptProcessTransport("import sys\nsys.exit(2)", limits=LIMITS), probe=lambda: HOLDS)
    with pytest.raises(SandboxUnavailable, match=r"did not run or refuse 'print\(1 \+ 1\)'"):
        preflight(Scripted([[(0, done(stdout_shown="3\n"))]]), probe=lambda: HOLDS)
    with pytest.raises(SandboxUnavailable, match="did not run or refuse .* its REPL is gone"):
        preflight(Scripted([], fail_send=[0]), probe=lambda: HOLDS)


def test_waiting_for_one_repl_skips_the_others_and_gives_up_at_its_timeout():
    transport = Scripted([[(1, done())], [(0, done(stdout_shown="x"))]])
    assert sandbox.next_message(transport, 0, 5)["stdout_shown"] == "x"
    assert sandbox.next_message(Scripted([]), 0, 0.05) == "its REPL did not answer within 0.05 seconds"


# The sandbox itself, where the kernel can make its namespaces


needs_namespaces = pytest.mark.skipif(unshare_refusal() is not None, reason=f"the sandbox's namespaces cannot be made "
                                                                             f"here: {unshare_refusal()}")


@needs_namespaces
def test_the_preflight_passes_here():
    preflight(ProcessTransport(LIMITS))


@needs_namespaces
def test_the_kernel_keeps_everything_but_the_scratch_directory_read_only_and_the_network_out():
    found = run_probe()
    assert found.refusal() is None, found
    # nothing of the host beside the scratch directory is in the worker's root
    assert all(error.startswith("FileNotFoundError") for error in [*found.writes.values(), *found.reads.values()])
    assert found.signal.startswith("ProcessLookupError") and "No space left on device" in found.fill
    # under the worker's process limit, with no audit hook, the kernel starts no process or thread
    assert set(found.processes) == {"fork", "posix_spawn", "thread", "subprocess"}, found.processes
    assert all(error is not None for error in found.processes.values()), found.processes
    assert found.processes["thread"] == "RuntimeError: can't start new thread"
    assert found.processes["fork"].startswith("BlockingIOError") and found.processes["subprocess"].startswith(
        "BlockingIOError")


@needs_namespaces
def test_model_code_that_reaches_the_audit_hook_in_the_sandbox_cannot_delete_its_defaults():
    transport = ProcessTransport(SandboxLimits(cell_cpu_seconds=10, lifetime_cpu_seconds=60))
    try:
        assert transport.start({0: init()}) == {}
        assert_defaults_kept(transport)
    finally:
        transport.close()


#: A fork the audit hook does not see (no audit event): the arguments of `_posixsubprocess.fork_exec` in Python 3.12.
UNAUDITED_FORK = """import _posixsubprocess, os, resource
print(resource.getrlimit(resource.RLIMIT_NPROC))
read, write = os.pipe()
try:
    _posixsubprocess.fork_exec(['/bin/true'], [b'/bin/true'], True, (read, write), None, None, -1, -1, -1, -1, -1, -1,
                               read, write, False, False, -1, None, None, None, -1, None, False)
    print('forked')
except OSError as error:
    print(type(error).__name__, error.errno)"""


@needs_namespaces
@pytest.mark.skipif(sys.version_info[:2] != (3, 12), reason="fork_exec's arguments are Python 3.12's")
def test_model_code_starts_no_process_or_thread_in_the_sandbox():
    transport = ProcessTransport(SandboxLimits(cell_cpu_seconds=10, lifetime_cpu_seconds=60))
    try:
        assert transport.start({0: init()}) == {}
        tries = {"import os\nos.fork()": "refuses os.fork",
                 "import os, sys\nos.posix_spawn(sys.executable, [sys.executable], {})": "refuses os.posix_spawn",
                 "import subprocess\nsubprocess.run(['true'])": "refuses subprocess",
                 "import threading\nthreading.Thread(target=print).start()": "refuses _thread"}
        ran, _ = turn(transport, {0: [*tries, UNAUDITED_FORK]})
        for result, refused in zip(ran[0].results, tries.values()):
            assert refused in result.error, result
        # what the hook lets through, the kernel refuses: the worker is its process limit's only process
        assert ran[0].results[-1].error is None and ran[0].results[-1].stdout_shown == "(1, 1)\nBlockingIOError 11\n"
    finally:
        transport.close()


@needs_namespaces
def test_the_standard_library_imports_in_the_sandbox_and_writes_go_to_the_scratch_directory_only():
    transport = ProcessTransport(SandboxLimits(cell_cpu_seconds=10, lifetime_cpu_seconds=60))
    try:
        assert transport.start({0: init()}) == {}
        modules = ("json", "re", "difflib", "textwrap", "random", "statistics", "collections", "itertools", "math",
                   "typing", "dataclasses", "heapq", "functools", "string", "bisect", "operator", "fractions")
        code = (f"import {', '.join(modules)}\nprint(json.dumps(re.findall('a', 'aa')), statistics.mean([1, 2]), "
                "heapq.nsmallest(1, [3, 1]), random.random() < 1, list(difflib.unified_diff(['a'], ['b']))[:1])\n"
                "import io\nio.open('mine.txt', 'w').write('x')\nprint(io.open('mine.txt').read())")
        ran, _ = turn(transport, {0: [code, f"import io\nio.open({os.path.expanduser('~') + '/rlm-x'!r}, 'w')"]})
        first, second = ran[0].results
        assert first.error is None and first.stdout_shown == "[\"a\", \"a\"] 1.5 [1] True ['--- \\n']\nx\n"
        assert "PermissionError: the sandbox refuses writing" in second.error
    finally:
        transport.close()


@needs_namespaces
def test_the_worker_s_root_holds_nothing_of_the_host_s_files_and_its_scratch_directory_is_small(tmp_path):
    canary = tmp_path / "canary"
    canary.write_text("x")
    transport = ProcessTransport(SandboxLimits(cell_cpu_seconds=10, lifetime_cpu_seconds=60, scratch_bytes=1 << 20))
    try:
        assert transport.start({0: init()}) == {}
        # os.path.exists raises no audit event: only the kernel answers it
        # the worker is its PID namespace's only process
        ran, _ = turn(transport, {0: [f"import os\nprint([os.path.exists(path) for path in ({str(canary)!r}, "
                                      f"{os.path.expanduser('~/.bashrc')!r}, '/proc/1', '/proc/2')])",
                                      "import io\nio.open('big', 'wb').write(b'x' * (2 << 20))"]})
        first, second = ran[0].results
        assert first.stdout_shown == "[False, False, True, False]\n", first
        assert "No space left on device" in second.error
    finally:
        transport.close()


def test_a_run_s_worker_and_probe_start_in_the_namespaces_under_the_interpreter_without_site_packages():
    command = ProcessTransport(LIMITS).command("/s")
    assert command[:len(sandbox.ISOLATION)] == list(sandbox.ISOLATION)
    assert command[len(sandbox.ISOLATION):] == [sandbox.interpreter(), "-S", "-s", "-P", "-B", str(sandbox.WORKER),
                                                "isolate", "/s", json.dumps(LIMITS.worker())]
    assert {"--pid", "--fork", "--kill-child", "--net", "--mount", "--user"} <= set(sandbox.ISOLATION)
    assert str(sandbox.WORKER) == os.path.realpath(sandbox.WORKER)
    probe = sandbox.probe_command("/s", {"write": []})
    assert probe[:len(sandbox.ISOLATION)] == list(sandbox.ISOLATION) and probe[-3:] == [
        "isolate", "/s", '{"probe": {"write": []}}']
    assert sandbox.worker_environment("/s") == {"PATH": "/usr/bin:/bin", "HOME": "/s", "TMPDIR": "/s",
                                                "LANG": "C.UTF-8", "PYTHONHASHSEED": "0"}


def test_the_standard_library_imports_under_the_audit_hook(plain):
    transport = plain(SandboxLimits(cell_cpu_seconds=10, lifetime_cpu_seconds=60), samples=1)
    modules = ("json", "re", "difflib", "textwrap", "random", "statistics", "collections", "itertools", "math",
               "typing", "dataclasses", "heapq", "functools", "string", "bisect", "operator", "fractions", "decimal",
               "copy", "pprint", "enum", "unicodedata", "zoneinfo")
    code = (f"import {', '.join(modules)}\nA = dataclasses.make_dataclass('A', [('x', typing.List[int])])\n"
            "print(textwrap.shorten('a b c d e f', 9), statistics.median([3, 1, 2]), A([1]))")
    ran, _ = turn(transport, {0: [code]})
    assert ran[0].results[0].error is None and ran[0].results[0].stdout_shown == "a b [...] 2 A(x=[1])\n"
