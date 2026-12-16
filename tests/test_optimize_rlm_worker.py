from __future__ import annotations

import io
import json
import os
import signal
import sys
import threading
from typing import Any, Dict, List, Optional

import pytest

from ruleforge.optimize.agents.rlm import worker
from ruleforge.optimize.agents.rlm.worker import CappedText, ProtocolError, Timer

RULES = {"Meta-Rule 1": "Rule 2 wins", "Rule 1": "Be nice", "Rule 2": "Be brief"}


def reading(indicator: Optional[int], yes: List[str]) -> Dict[str, Any]:
    return {"indicator": indicator, "full": "no", "strongest": "yes" if yes else "no", "yes": yes, "unsure": [],
            "read": 3}


ROWS = [{"id": "a", "entropy_reward": 1.0, "inconsistency": reading(1, ["Rule 1", "Rule 2"])},
        {"id": "b", "entropy_reward": 0.5, "inconsistency": reading(1, ["Rule 1"])},
        {"id": "c", "entropy_reward": 0.5, "inconsistency": reading(0, ["Rule 2"])},
        {"id": "d", "entropy_reward": 0.5, "inconsistency": None}]
CONTEXT = {"rules": RULES, "history": [{"index": 0, "per_scenario": ROWS}], "candidates": [], "scenarios": {}}


class Parent:
    """The parent's side of `call`: each request recorded and answered by `answers[op]`."""

    def __init__(self, **answers: Any) -> None:
        self.answers = answers
        self.requests: List[tuple] = []

    def __call__(self, op: str, payload: Dict[str, Any]) -> Any:
        self.requests.append((op, payload))
        return self.answers[op](payload) if callable(self.answers[op]) else self.answers[op]


def names(parent: Optional[Parent] = None, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return worker.helpers(context or CONTEXT, parent or Parent())


# Printed output


def test_a_short_output_is_shown_whole_and_a_long_one_by_its_head_and_tail():
    out = CappedText(20, 10)
    out.write("abc")
    assert out.shown(6) == "abc" and out.writable() and out.total == 3
    out = CappedText(20, 10)
    for _ in range(10):
        out.write("0123456789")
    assert out.total == 100
    assert out.shown(30) == "01234567890123456789\n[... 70 characters omitted]\n0123456789"
    assert out.shown(9) == "012345\n[... 91 characters omitted]\n789"
    with pytest.raises(TypeError, match="must be str"):
        out.write(b"bytes")


def test_an_output_that_fits_the_cap_but_not_what_the_stream_kept_is_cut():
    out = CappedText(2, 2)
    out.write("abcdefg")
    assert out.shown(10) == "ab\n[... 3 characters omitted]\nfg" and out.tail_len == 2


def test_a_cap_of_one_shows_the_last_character():
    out = CappedText(4, 4)
    out.write("abcdefgh")
    assert out.shown(1) == "\n[... 7 characters omitted]\nh"


# Helpers


def test_the_evidence_helpers_count_over_the_last_trajectory_or_the_rows_given():
    found = names()
    assert [row["id"] for row in found["inconsistent"]()] == ["a", "b"]
    assert found["yes_counts"]() == [("Rule 1", 2), ("Rule 2", 1)]
    assert found["cooccur"]("Rule 1") == [("Rule 2", 1)] and found["cooccur"]("Rule 2") == [("Rule 1", 1)]
    assert found["yes_counts"](ROWS[1:2]) == [("Rule 1", 1)]
    assert names(context={**CONTEXT, "history": []})["inconsistent"]() == []


def test_show_prints_json_cut_to_its_limit_and_text_as_it_is(capsys):
    found = names()
    found["show"]({"a": 1})
    found["show"]("plain", limit=3)
    found["show"]("x" * 10, limit=4)
    assert capsys.readouterr().out == '{\n "a": 1\n}\npla\n[... 2 characters omitted]\nxxxx\n[... 6 characters omitted]\n'


def test_diff_compares_rulesets_given_as_dicts_or_text():
    found = names()
    text = found["diff"](RULES, "Meta-Rule 1: Rule 2 wins\nRule 1: Be kind\nRule 2: Be brief")
    assert "-Rule 1: Be nice\n+Rule 1: Be kind" in text and text.startswith("--- before\n+++ after")


def test_make_patch_replaces_deletes_and_places_new_rules_against_the_text_so_far():
    patch = names()["make_patch"]({"Rule 1": "Be kind", "Meta-Rule 2": "Rule 1 wins", "Rule 3": "Be clear",
                                   "Rule 2": None})
    assert patch == "\n".join([
        "<<<<<<< SEARCH\nRule 1: Be nice\n=======\nRule 1: Be kind\n>>>>>>> REPLACE",
        "<<<<<<< SEARCH\nMeta-Rule 1: Rule 2 wins\n=======\nMeta-Rule 2: Rule 1 wins\nMeta-Rule 1: Rule 2 wins\n"
        ">>>>>>> REPLACE",
        "<<<<<<< SEARCH\nRule 2: Be brief\n=======\nRule 2: Be brief\nRule 3: Be clear\n>>>>>>> REPLACE",
        "<<<<<<< SEARCH\nRule 2: Be brief\n=======\n\n>>>>>>> REPLACE"])


@pytest.mark.parametrize("edits, error", [({"Rule 9": None}, KeyError), ({"Rule 1": 3}, TypeError)])
def test_make_patch_refuses_what_it_cannot_write(edits, error):
    with pytest.raises(error):
        names()["make_patch"](edits)


def test_make_patch_needs_a_rule_to_place_a_new_one_beside():
    with pytest.raises(ValueError, match="no rule"):
        names(context={**CONTEXT, "rules": {}})["make_patch"]({"Rule 1": "x"})


def test_check_and_submit_ask_the_parent_and_an_accepted_submit_ends_the_cell(capsys):
    parent = Parent(check={"accepted": False, "message": "refused: no block"},
                    submit=lambda payload: {"accepted": payload["patch"] == "good", "message": "why"})
    found = names(parent)
    assert found["check_patch"]("p") == "refused: no block"
    assert found["submit"]("bad") is False
    assert capsys.readouterr().out == "submit refused: why\n"
    with pytest.raises(worker.Submitted) as ended:
        found["submit"]("good")
    assert ended.value.patch == "good"
    assert [op for op, _ in parent.requests] == ["check", "submit", "submit"]
    for name in ("check_patch", "submit"):
        with pytest.raises(TypeError, match="a patch is str"):
            found[name](3)


def test_sub_calls_go_to_the_parent_as_one_batch():
    parent = Parent(query=lambda payload: {"answers": [prompt.upper() for prompt in payload["prompts"]]})
    found = names(parent)
    assert found["llm_query"]("a") == "A"
    assert found["llm_query_batched"](["b", "c"]) == ["B", "C"]
    assert found["llm_query_batched"]([]) == []
    with pytest.raises(TypeError, match="every sub-call prompt is str"):
        found["llm_query_batched"](["d", 4])
    assert parent.requests == [("query", {"prompts": ["a"]}), ("query", {"prompts": ["b", "c"]})]


# Cells


def run(code: str, namespace: Optional[Dict[str, Any]] = None, *, shown: int = 100, timer: Optional[Timer] = None,
        scaffold: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    namespace = namespace if namespace is not None else {"__builtins__": worker.namespace_builtins()}
    return worker.run_cell(namespace, scaffold or {}, code, 1, timer or Timer(None), shown_chars=shown,
                           stored_chars=300)


def test_a_cell_s_output_error_and_names_are_kept_and_its_scaffold_is_restored():
    namespace = {"__builtins__": worker.namespace_builtins(), "rules": RULES}
    done = run("x = 2\nprint('hi', x)\nrules = None", namespace, scaffold={"rules": RULES})
    assert (done["op"], done["stdout_shown"], done["stdout"], done["stdout_chars"], done["error"],
            done["submitted"], done["timed_out"]) == ("done", "hi 2\n", "hi 2\n", 5, None, None, False)
    assert namespace["x"] == 2 and namespace["rules"] is RULES
    done = run("def f():\n    return 1 / 0\nprint('before')\nf()", namespace)
    assert done["stdout_shown"] == "before\n"
    assert done["error"] == ('Traceback (most recent call last):\n  File "<cell 1>", line 4, in <module>\n    f()\n'
                             '  File "<cell 1>", line 2, in f\n    return 1 / 0\nZeroDivisionError: division by zero\n')


def test_a_cell_shows_its_long_output_cut_and_stores_more_of_it():
    done = run("print('y' * 1000)", shown=60)
    assert done["stdout_shown"].startswith("y" * 40 + "\n[... ") and len(done["stdout"]) < 400
    assert done["stdout_chars"] == 1001


def test_model_code_has_no_open_input_or_exit_and_a_syntax_error_is_its_error():
    for name in worker.REMOVED_BUILTINS:
        assert name not in worker.namespace_builtins()
    assert "NameError: name 'open' is not defined" in run("open('x')")["error"]
    assert "SyntaxError" in run("def (")["error"]
    assert "SystemExit" in run("import sys\nsys.exit(3)")["error"]


def test_an_error_text_is_capped(monkeypatch):
    monkeypatch.setattr(worker, "MAX_ERROR_CHARS", 40)
    assert run("raise ValueError('v' * 100)")["error"].endswith("\n[... error truncated]")


def test_an_error_line_outside_the_cell_s_source_is_shown_empty():
    try:
        exec(compile("raise KeyError(1)", "<cell 9>", "exec"))
    except KeyError as error:
        assert '  File "<cell 9>", line 1, in <module>\n' in worker._error_text(error)


def test_a_cell_over_its_cpu_budget_gets_a_timeout_and_keeps_the_repl_s_state():
    namespace = {"__builtins__": worker.namespace_builtins()}
    with Timer(0.2) as timer:
        done = run("n = 0\nwhile True:\n    n += 1", namespace, timer=timer)
        assert done["timed_out"] and "CellTimeout: the cell used its 0.2 seconds of CPU" in done["error"]
        assert namespace["n"] > 0
        assert run("print(n > 0)", namespace, timer=timer)["stdout_shown"] == "True\n"
    assert signal.SIGPROF not in signal.pthread_sigmask(signal.SIG_BLOCK, set())


def test_a_signal_that_came_while_blocked_is_dropped_when_the_clock_stops():
    with Timer(5) as timer:
        timer.arm()
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGPROF})
        signal.pthread_kill(threading.main_thread().ident, signal.SIGPROF)
        assert signal.SIGPROF in signal.sigpending()
        timer.disarm()
        assert signal.SIGPROF not in signal.sigpending()


def test_protocol_io_in_a_cell_holds_the_signal_and_raises_it_after():
    with Timer(5) as timer:
        timer.arm()
        with pytest.raises(worker.CellTimeout):
            with timer.blocked():
                signal.pthread_kill(threading.main_thread().ident, signal.SIGPROF)
                assert signal.SIGPROF in signal.sigpending()
        timer.disarm()
        with timer.blocked():
            pass
    with Timer(None).blocked():
        pass


# The protocol loop


class Loopback:
    """The parent's side of `serve`: messages to send in order, requests answered by `reply(message)`."""

    def __init__(self, messages: List[Optional[Dict[str, Any]]], reply=None) -> None:
        self.messages = list(messages)
        self.reply = reply
        self.sent: List[Dict[str, Any]] = []

    def recv(self) -> Optional[Dict[str, Any]]:
        if self.sent and self.sent[-1]["op"] in ("query", "check", "submit"):
            return self.reply(self.sent[-1])
        return self.messages.pop(0) if self.messages else None

    def send(self, message: Dict[str, Any]) -> None:
        self.sent.append(message)


INIT = {"op": "init", "context": CONTEXT, "seed": 3, "shown_chars": 100, "stored_chars": 300}


def test_serve_starts_from_its_init_runs_each_cell_and_answers_requests():
    loop = Loopback([INIT, {"op": "exec", "code": "import random\nprint(random.random())"},
                     {"op": "exec", "code": "print(llm_query('q'))"}, {"op": "exec", "code": "submit('p')"}],
                    reply=lambda message: {"op": "reply", "value": {"answers": ["A"]}} if message["op"] == "query"
                    else {"op": "reply", "value": {"accepted": True, "message": "ok"}})
    worker.serve(loop.recv, loop.send, cpu_seconds=None)
    import random
    assert [message["op"] for message in loop.sent] == ["ready", "done", "query", "done", "submit", "done"]
    assert loop.sent[1]["stdout_shown"] == f"{random.Random(3).random()}\n"
    assert loop.sent[3]["stdout_shown"] == "A\n" and loop.sent[5]["submitted"] == "p"


def test_a_refused_request_is_an_error_in_the_cell():
    loop = Loopback([INIT, {"op": "exec", "code": "llm_query('q')"}],
                    reply=lambda message: {"op": "reply", "error": "sub-call budget: 0 left"})
    worker.serve(loop.recv, loop.send, cpu_seconds=1)
    assert "RuntimeError: sub-call budget: 0 left" in loop.sent[-1]["error"]


@pytest.mark.parametrize("messages, reply, match", [
    ([{"op": "exec", "code": "1"}], None, "the first message is the init message"),
    ([None], None, "the first message is the init message"),
    ([INIT, {"op": "reply"}], None, "expected an exec message"),
])
def test_serve_refuses_messages_out_of_order(messages, reply, match):
    loop = Loopback(messages, reply)
    with pytest.raises(ProtocolError, match=match):
        worker.serve(loop.recv, loop.send, cpu_seconds=None)


def test_a_reply_that_is_not_a_reply_breaks_the_cell():
    loop = Loopback([INIT, {"op": "exec", "code": "llm_query('q')"}], reply=lambda message: {"op": "exec"})
    worker.serve(loop.recv, loop.send, cpu_seconds=None)
    assert "ProtocolError: the parent answered a query request" in loop.sent[-1]["error"]


def test_the_protocol_uses_duplicates_of_the_streams_it_takes_over():
    stdin_read, stdin_write = os.pipe()
    stdout_read, stdout_write = os.pipe()
    recv, send = worker._protocol(stdin_read, stdout_write)
    os.write(stdin_write, b'{"op": "init"}\n')
    os.close(stdin_write)
    assert recv() == {"op": "init"} and recv() is None
    send({"op": "ready", "text": "\u00e9"})
    assert os.read(stdout_read, 100) == b'{"op": "ready", "text": "\\u00e9"}\n'
    assert os.read(stdin_read, 10) == b""  # now /dev/null
    for fd in (stdin_read, stdout_read, stdout_write):
        os.close(fd)


# The process: audit policy, limits, namespaces


SCRATCH = "/dev/shm/ruleforge-rlm-x"
READABLE = ("/opt/python", *worker.READABLE)


@pytest.mark.parametrize("event, args, refused", [
    ("open", ("/opt/python/lib/json/__init__.py", "r", os.O_RDONLY), None),
    ("open", (f"{SCRATCH}/a.txt", "w", os.O_WRONLY | os.O_CREAT), None),
    ("open", ("/srv/u/a.txt", "w", 0), "the sandbox refuses writing /srv/u/a.txt"),
    ("open", ("/srv/u/a.txt", None, os.O_APPEND), "the sandbox refuses writing /srv/u/a.txt"),
    ("open", ("/srv/u/a.txt", "r", 0), "the sandbox refuses reading /srv/u/a.txt"),
    ("open", (b"/usr/share/zoneinfo/UTC", "rb", 0), None),
    ("open", (3, "w", 0), "the sandbox refuses writing to file descriptor 3"),
    ("open", (0, "r", 0), None),
    ("open", ("/dev/null",), None),
    ("open", (f"{SCRATCH}/../../../etc/passwd", "r", 0), "the sandbox refuses reading /etc/passwd"),
    ("open", ("/../../tmp/a", "w", 0), "the sandbox refuses writing /tmp/a"),
    ("open", (f"{SCRATCH}/a/../b.txt", "w", 0), None),
    ("os.remove", (f"{SCRATCH}/a", None), None),
    ("os.remove", ("/tmp/a", None), "the sandbox refuses os.remove of '/tmp/a'"),
    ("os.rename", (f"{SCRATCH}/a", "/tmp/b", None, None), "the sandbox refuses os.rename of '/tmp/b'"),
    ("os.truncate", (5, 0), "the sandbox refuses os.truncate of 5"),
    ("shutil.copyfile", ("/opt/python/x",), "the sandbox refuses shutil.copyfile of None"),
    ("os.listdir", ("/opt/python/lib",), None),
    ("os.listdir", (None,), "the sandbox refuses os.listdir of None"),
    ("os.scandir", ("/srv/u",), "the sandbox refuses os.scandir of '/srv/u'"),
    ("os.scandir", (7,), "the sandbox refuses os.scandir of 7"),
    ("os.listdir", (), "the sandbox refuses os.listdir of None"),
    ("socket.connect", (None, ("1.1.1.1", 80)), "the sandbox refuses socket.connect"),
    ("subprocess.Popen", ("ls", ["ls"], None, None), "the sandbox refuses subprocess.Popen"),
    ("os.system", (b"ls",), "the sandbox refuses os.system"),
    ("ctypes.dlopen", ("libc.so.6",), "the sandbox refuses ctypes.dlopen"),
    ("_thread.start_new_thread", (None, (), {}), "the sandbox refuses _thread.start_new_thread"),
    ("import", ("json", None, [], [], []), None),
    ("compile", (b"", "<cell 1>"), None),
])
def test_the_audit_policy_refuses_what_leaves_the_scratch_directory_and_the_interpreter(event, args, refused):
    assert worker.refusal(event, args, SCRATCH, READABLE) == refused


def test_the_listing_of_the_working_directory_is_read_from_the_scratch_directory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert worker.refusal("os.listdir", (".",), str(tmp_path), READABLE) is None


def test_the_readable_roots_are_the_interpreter_s_tree_and_a_few_devices():
    roots = worker.readable_roots()
    assert os.path.realpath(sys.base_prefix) in roots and roots[-3:] == worker.READABLE


def test_the_audit_hook_raises_what_the_policy_refuses(monkeypatch):
    hooks = []
    monkeypatch.setattr(sys, "addaudithook", hooks.append)
    worker.install_audit_hook(SCRATCH)
    hooks[0]("import", ("json",))
    with pytest.raises(PermissionError, match="refuses os.system"):
        hooks[0]("os.system", (b"ls",))


def test_the_limits_cover_memory_files_core_dumps_and_the_cpu_of_the_worker_s_life(monkeypatch):
    import resource

    set_limits = []
    monkeypatch.setattr(resource, "setrlimit", lambda name, value: set_limits.append((name, value)))
    worker.apply_limits({"address_space_bytes": 10, "file_size_bytes": 20, "open_files": 30, "cpu_seconds": 40})
    assert set_limits == [(resource.RLIMIT_AS, (10, 10)), (resource.RLIMIT_FSIZE, (20, 20)),
                          (resource.RLIMIT_CORE, (0, 0)), (resource.RLIMIT_NOFILE, (30, 30)),
                          (resource.RLIMIT_CPU, (40, 45)), (resource.RLIMIT_NPROC, (1, 1))]


def test_the_policy_and_the_hook_hold_their_state_in_defaults_that_cannot_be_reassigned(monkeypatch):
    import dis

    hooks = []
    monkeypatch.setattr(sys, "addaudithook", hooks.append)
    worker.install_audit_hook(SCRATCH)
    check = hooks[0].__defaults__[0]
    functions = [hooks[0], check, *[value for value in check.__defaults__ if isinstance(value, type(check))]]
    assert {function.__name__ for function in functions} == {"hook", "check", "path_of", "under"}
    for function in functions:
        # no closure cell, no global or builtin read: nothing model code could rebind changes what they do
        assert function.__closure__ is None and function.__code__.co_freevars == ()
        assert not [instruction for instruction in dis.get_instructions(function)
                    if "GLOBAL" in instruction.opname or "DEREF" in instruction.opname or "NAME" in instruction.opname]
        assert all(isinstance(value, (str, int, tuple, frozenset, slice, type)) or callable(value)
                   for value in function.__defaults__ or ())
    assert {function.__code__.co_qualname for function in functions} == worker.HOOK_FUNCTIONS
    for function in functions:
        for name in ("__code__", "__defaults__", "__kwdefaults__"):
            assert check("object.__setattr__", (function, name, None)) == f"the sandbox refuses setting {name}"
            # `del f.__defaults__` and `f.__defaults__ = None` audit as a deletion
            assert check("object.__delattr__", (function, name)) == f"the sandbox refuses deleting {name}"
    # the standard library sets defaults of its own functions (namedtuple's), and a class's attribute is not a default
    assert check("object.__setattr__", (len, "__defaults__", None)) is None
    assert check("object.__setattr__", (lambda: None, "__defaults__", None)) is None
    assert check("object.__setattr__", (type("A", (), {}), "__defaults__", None)) is None
    assert check("object.__setattr__", (check, "__doc__", None)) is None
    assert check("object.__delattr__", (len, "__defaults__")) is None
    assert check("object.__delattr__", (check, "__doc__")) is None


MOUNTINFO = """22 1 259:2 / / ro,relatime shared:1 - tmpfs tmpfs rw
25 22 0:5 / /usr ro,nosuid,relatime - ext4 /dev/nvme0n1p2 rw
26 22 0:6 / /proc rw,nosuid,nodev,noexec - proc proc rw
42 22 0:40 / /srv rw,relatime shared:7 - nfs server:/export rw
43 22 0:28 / /dev/shm/x rw,nosuid,nodev - tmpfs tmpfs rw
44 22 0:41 / /mnt/with\\040space rw shared:8 - ext4 /dev/sdb rw

"""


def test_mountinfo_is_read_as_mount_points_options_and_types():
    found = worker.mounts(MOUNTINFO)
    assert found[0] == ("/", "ro,relatime", "tmpfs") and found[-1] == ("/mnt/with space", "rw", "ext4")


def test_a_mount_left_writable_is_found_unless_it_is_the_scratch_directory_or_the_root_s_proc():
    found = worker.mounts(MOUNTINFO)
    writable = {"/srv", "/proc", "/dev/shm/x"}
    assert worker.writable_mounts(found, "/dev/shm/x", lambda point: point not in writable) == ["/srv"]
    assert worker.writable_mounts(found, "/dev/shm/x", lambda point: None if point == "/usr" else True) == ["/usr"]
    assert worker._read_only("/") in (False, True) and worker._read_only("/no/such/mount") is None


def test_a_read_only_remount_keeps_the_flags_a_user_namespace_may_not_clear(monkeypatch):
    class Found:
        f_flag = os.ST_RDONLY | os.ST_NOSUID | os.ST_NODEV | os.ST_RELATIME

    monkeypatch.setattr(os, "statvfs", lambda point: Found())
    assert worker.kept_flags("/x") == worker.MS_NOSUID | worker.MS_NODEV | (1 << 21)


def test_the_root_binds_the_system_tree_the_interpreter_and_the_worker_once_each(monkeypatch):
    monkeypatch.setattr(worker, "interpreter_prefixes", lambda: ["/opt/py", "/usr/lib/py"])
    binds = worker.root_binds("/src/w.py")
    assert binds[0] == "/usr" and binds[-2:] == ["/opt/py", "/src/w.py"] and "/usr/lib/py" not in binds
    assert set(binds) <= {*worker.ROOT_BINDS, "/opt/py", "/src/w.py"}
    assert not [path for path in binds if os.path.islink(path)]


class Exec(BaseException):
    pass


class FakeKernel:
    """The C library's mount calls recorded; `enter` changes no root."""

    def __init__(self, calls):
        self.calls = calls

    def mount(self, source, target, kind, flags, data=None):
        self.calls.append(("mount", source, target, kind, flags, data))

    def enter(self, root):
        self.calls.append(("enter", root))


def isolation(monkeypatch, tmp_path, read_only):
    calls: List[Any] = []
    host = tmp_path / "host"
    host.mkdir()
    (host / "usr").mkdir()
    (host / "bin").symlink_to("usr/bin")
    monkeypatch.setattr(os, "chdir", lambda path: calls.append(("chdir", path)))
    monkeypatch.setattr(os, "unshare", lambda flags: calls.append(("unshare", flags)))
    monkeypatch.setattr(worker, "root_binds", lambda worker_file: [str(host / "usr"), worker_file])
    monkeypatch.setattr(worker, "kept_flags", lambda point: 0)

    def execv(path, argv):
        calls.append(("execv", path, argv))
        raise Exec()

    monkeypatch.setattr(os, "execv", execv)
    info = tmp_path / "mountinfo"
    info.write_text(MOUNTINFO)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    script = tmp_path / "w.py"
    script.write_text("")
    argv = ["python", str(script), "serve", str(scratch), "{}"]
    return calls, scratch, host, lambda: worker.isolate(
        str(scratch), argv, scratch_bytes=4096, kernel=FakeKernel(calls), host_root=str(host), mountinfo=str(info),
        read_only=read_only)


def test_isolation_builds_a_root_of_its_own_enters_it_then_drops_its_privilege(monkeypatch, tmp_path):
    calls, scratch, host, isolate = isolation(monkeypatch, tmp_path, lambda point: True)
    with pytest.raises(Exec):
        isolate()
    root = str(scratch)
    mounts = [call[1:] for call in calls if call[0] == "mount"]
    assert mounts[0] == (None, "/", None, worker.MS_REC | worker.MS_PRIVATE, None)
    assert mounts[1] == ("tmpfs", root, "tmpfs", worker.MS_NOSUID | worker.MS_NODEV, "size=1m,mode=755")
    binds = [(source, target) for source, target, kind, flags, _ in mounts if flags == worker.MS_BIND]
    assert binds == [(str(host / "usr"), root + str(host / "usr")), (str(tmp_path / "w.py"), root + str(tmp_path / "w.py"))]
    assert ("proc", root + "/proc", "proc", worker.MS_NOSUID | worker.MS_NODEV | worker.MS_NOEXEC, None) in mounts
    assert mounts[-1] == ("tmpfs", root + root, "tmpfs", worker.MS_NOSUID | worker.MS_NODEV, "size=4096,mode=700")
    assert os.readlink(root + "/bin") == "usr/bin" and os.path.isfile(root + str(tmp_path / "w.py"))
    assert calls[-4:] == [("enter", root), ("chdir", root), ("unshare", os.CLONE_NEWUSER),
                          ("execv", sys.executable, ["python", str(tmp_path / "w.py"), "serve", root, "{}"])]


def test_isolation_refuses_to_go_on_with_a_mount_left_writable(monkeypatch, tmp_path, capsys):
    calls, _, _, isolate = isolation(monkeypatch, tmp_path, lambda point: point != "/srv")
    with pytest.raises(SystemExit) as stopped:
        isolate()
    assert stopped.value.code == 3 and "mounts left writable: ['/srv']" in capsys.readouterr().err
    assert not [call for call in calls if call[0] in ("unshare", "execv")]


def test_the_kernel_calls_fail_with_the_c_library_s_error():
    kernel = worker.Kernel()
    with pytest.raises(OSError, match="mount None on /no/such/mount"):
        kernel.mount(None, "/no/such/mount", None, worker.MS_REMOUNT | worker.MS_BIND | worker.MS_RDONLY)


class FakeLibc:
    """The C library's mount, umount2 and syscall, each recorded and answering `result`."""

    def __init__(self, calls, result=0):
        self.calls, self.result = calls, result

    def mount(self, *args):
        self.calls.append(("mount", *args))
        return self.result

    def umount2(self, *args):
        self.calls.append(("umount2", *args))
        return self.result

    def syscall(self, *args):
        self.calls.append(("syscall", *args))
        return self.result


def test_the_kernel_enters_a_root_by_pivot_root_detaches_the_old_one_and_remounts_the_new_one_read_only(monkeypatch,
                                                                                                        tmp_path):
    calls: List[Any] = []
    kernel = worker.Kernel()
    kernel.libc = FakeLibc(calls)
    monkeypatch.setattr(worker, "PIVOT_ROOT", {os.uname().machine: 155})
    monkeypatch.setattr(worker, "kept_flags", lambda point: 0)
    for name in ("chdir", "rmdir"):
        monkeypatch.setattr(os, name, lambda path, name=name: calls.append((name, path)))
    kernel.enter(str(tmp_path))
    assert (tmp_path / ".old").is_dir()
    assert calls == [("chdir", str(tmp_path)), ("syscall", 155, b".", b".old"), ("chdir", "/"),
                     ("umount2", b"/.old", 2), ("rmdir", "/.old"),
                     ("mount", None, b"/", None, worker.MS_REMOUNT | worker.MS_BIND | worker.MS_RDONLY, None)]


def test_the_kernel_refuses_a_machine_without_a_pivot_root_number_and_reports_a_failed_call(monkeypatch, tmp_path):
    kernel = worker.Kernel()
    monkeypatch.setattr(worker, "PIVOT_ROOT", {})
    with pytest.raises(OSError, match="pivot_root: no system call number for"):
        kernel.enter(str(tmp_path))
    assert list(tmp_path.iterdir()) == []
    calls: List[Any] = []
    kernel.libc = FakeLibc(calls, result=-1)
    monkeypatch.setattr(worker, "PIVOT_ROOT", {os.uname().machine: 155})
    monkeypatch.setattr(os, "chdir", lambda path: calls.append(("chdir", path)))
    with pytest.raises(OSError, match=f"pivot_root into {tmp_path}"):
        kernel.enter(str(tmp_path))
    assert calls[-1] == ("syscall", 155, b".", b".old")


@pytest.fixture
def no_process_limit(monkeypatch):
    """The probe's process limit and starts, faked: the test process keeps its own limit."""
    calls: List[str] = []
    monkeypatch.setattr(worker, "limit_processes", lambda: calls.append("limit"))
    monkeypatch.setattr(worker, "start_processes", lambda: calls.append("start") or {"fork": "refused"})
    return calls


def test_the_probe_reports_what_the_kernel_lets_it_write_and_reach(monkeypatch, tmp_path, no_process_limit):
    import socket

    class Connection:
        def close(self):
            pass

    monkeypatch.setattr(socket, "create_connection", lambda address, timeout: Connection())
    written, refused = tmp_path / "w", tmp_path / "missing" / "w"
    found = worker.probe({"write": [str(written), str(refused)], "access": [str(tmp_path)]})
    assert found["writes"][str(written)] is None and found["writes"][str(refused)].startswith("FileNotFoundError")
    assert found["network"] is None and found["access"] == {str(tmp_path): True}
    assert "lo" not in found["interfaces"]

    def unreachable(address, timeout):
        raise OSError(101, "Network is unreachable")

    monkeypatch.setattr(socket, "create_connection", unreachable)
    found = worker.probe({"write": [], "access": []})
    assert found["network"] == "OSError: [Errno 101] Network is unreachable"
    assert (found["reads"], found["signal"], found["fill"]) == ({}, None, None)
    # the process limit is set last, then the starts are tried under it
    assert found["processes"] == {"fork": "refused"} and no_process_limit == ["limit", "start"] * 2


def test_the_probe_reports_what_it_could_read_signal_and_fill(monkeypatch, tmp_path, no_process_limit):
    import socket

    def unreachable(address, timeout):
        raise OSError(101, "Network is unreachable")

    monkeypatch.setattr(socket, "create_connection", unreachable)
    monkeypatch.chdir(tmp_path)
    readable = tmp_path / "r"
    readable.write_text("x")
    found = worker.probe({"write": [], "access": [], "read": [str(readable), str(tmp_path / "none")],
                          "signal_pid": os.getpid(), "fill_bytes": 100})
    assert found["reads"][str(readable)] is None and found["reads"][str(tmp_path / "none")].startswith("FileNotFound")
    assert found["signal"] is None and found["fill"] is None and not (tmp_path / "fill").exists()
    found = worker.probe({"write": [], "access": [], "signal_pid": 2 ** 22 + 1})
    assert found["signal"].startswith("ProcessLookupError")


def test_the_process_limit_is_the_worker_alone(monkeypatch):
    import resource

    set_limits = []
    monkeypatch.setattr(resource, "setrlimit", lambda name, value: set_limits.append((name, value)))
    worker.limit_processes()
    assert set_limits == [(resource.RLIMIT_NPROC, (1, 1))] and worker.MAX_PROCESSES == 1


def test_starting_processes_reports_each_way_that_started_or_its_error(monkeypatch):
    import subprocess

    calls: List[Any] = []
    monkeypatch.setattr(os, "fork", lambda: 0)
    monkeypatch.setattr(os, "_exit", lambda code: calls.append(("exit", code)))
    monkeypatch.setattr(os, "wait", lambda: calls.append("wait"))
    monkeypatch.setattr(os, "posix_spawn", lambda path, argv, env: 7)
    monkeypatch.setattr(os, "waitpid", lambda pid, options: calls.append(("waitpid", pid)))
    monkeypatch.setattr(subprocess, "run", lambda argv, check: calls.append(("run", argv[1:])))
    assert worker.start_processes() == {"fork": None, "posix_spawn": None, "thread": None, "subprocess": None}
    assert calls == [("exit", 0), "wait", ("waitpid", 7), ("run", ["-c", ""])]

    def refused(*args: Any, **kwargs: Any) -> Any:
        raise BlockingIOError(11, "Resource temporarily unavailable")

    def no_thread(self: Any) -> None:
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(os, "fork", lambda: 5)
    monkeypatch.setattr(os, "wait", refused)
    monkeypatch.setattr(os, "posix_spawn", refused)
    monkeypatch.setattr(threading.Thread, "start", no_thread)
    monkeypatch.setattr(subprocess, "run", refused)
    assert worker.start_processes() == {
        "fork": "BlockingIOError: [Errno 11] Resource temporarily unavailable",
        "posix_spawn": "BlockingIOError: [Errno 11] Resource temporarily unavailable",
        "thread": "RuntimeError: can't start new thread",
        "subprocess": "BlockingIOError: [Errno 11] Resource temporarily unavailable"}


def test_main_isolates_then_serves_or_probes(monkeypatch, capsys):
    seen: List[Any] = []
    monkeypatch.setattr(sys, "orig_argv", ["python", "-S", "-s", "w.py", "isolate", "s", "{}"])
    monkeypatch.setattr(worker, "isolate", lambda scratch, argv, scratch_bytes: seen.append(
        ("isolate", scratch, argv, scratch_bytes)))
    worker.main(["w.py", "isolate", "s", '{"scratch_bytes": 5}'])
    worker.main(["w.py", "isolate", "s", '{"probe": {"scratch_bytes": 6}}'])
    assert seen == [("isolate", "s", [sys.executable, "-S", "-s", "w.py", "serve", "s", '{"scratch_bytes": 5}'], 5),
                    ("isolate", "s", [sys.executable, "-S", "-s", "w.py", "probe", "s",
                                      '{"probe": {"scratch_bytes": 6}}'], 6)]
    monkeypatch.setattr(worker, "probe", lambda request: {"asked": request})
    worker.main(["w.py", "probe", "s", '{"probe": {"write": []}}'])
    assert json.loads(capsys.readouterr().out) == {"asked": {"write": []}}
    order: List[str] = []
    monkeypatch.setattr(worker, "_protocol", lambda stdin, stdout: (order.append("protocol"), ("recv", "send"))[1])
    monkeypatch.setattr(worker, "apply_limits", lambda limits: order.append("limits"))
    monkeypatch.setattr(worker, "install_audit_hook", lambda scratch: order.append(f"hook {scratch}"))
    monkeypatch.setattr(worker, "serve", lambda recv, send, cpu_seconds: order.append(f"serve {cpu_seconds}"))
    worker.main(["w.py", "serve", "s", '{"cell_cpu_seconds": 7}'])
    assert order == ["protocol", "limits", "hook s", "serve 7"]


def test_the_worker_imports_nothing_outside_the_standard_library():
    source = open(worker.__file__, encoding="utf-8").read()
    imports = [line for line in source.splitlines() if line.startswith(("import ", "from ")) or "    import " in line]
    assert imports and not [line for line in imports if "ruleforge" in line]
    assert isinstance(CappedText(1, 1), io.TextIOBase)
