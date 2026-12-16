from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

from ruleforge.optimize.agents.prime.runner import SANDBOX

#: The stand-in's files: the release's binary, how its sessions behave, and what each of its runs was started with.
BINARY, PLAN_FNAME, SEEN_FNAME = "prime-agent", "plan.json", "seen.jsonl"
#: The endpoint and model the stand-in's runs name; nothing listens there, and the stand-in calls no model.
BASE_URL, MODEL = "http://127.0.0.1:1/v1", "stand-in"

#: A stand-in for the `prime-agent` binary. `plan.json` beside it names how `session_<i>` (the directory above its
#: working directory) behaves: "accept" (the default) has the gate refuse a patch without a block and then accept one
#: clarifying a rule, "refuse" stops after the refusal, "silent" starts no session and writes no patch, and "hang"
#: starts a child process, names it in `child.pid` and outlives SIGTERM with it. Resumed, a session ends its stream
#: with `refine_complete` unless the plan's "refine" is "declined"; it exits with 0 either way, as Prime Agent does.
STAND_IN = r'''#!/usr/bin/env python3
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

args = sys.argv[1:]
plan = json.loads(Path(__file__).resolve().with_name("plan.json").read_text())
name = Path.cwd().parent.name
seen = {"argv": args, "cwd": os.getcwd(), "started": time.time(), "environment": dict(os.environ),
        "root": sorted(os.listdir("/"))}


def writable(directory):
    try:
        Path(directory, "probe").write_text("x")
    except OSError:
        return False
    return True


def note(**event):
    print(json.dumps(event), flush=True)


def check(gate):
    done = subprocess.run(gate, shell=True, capture_output=True, text=True)
    note(type="gate", code=done.returncode, out=done.stdout.strip())
    return done.returncode


def project():
    """The directory Prime Agent takes a session to belong to: the path it was started under, not what it resolves to."""
    logical = os.environ.get("PWD")
    return logical if logical and os.path.isdir(logical) and os.path.samefile(logical, ".") else os.getcwd()


def leave(code):
    seen["ended"] = time.time()
    with open("seen.jsonl", "a") as handle:
        handle.write(json.dumps(seen) + "\n")
    sys.exit(code)


seen["writable"] = {directory: writable(directory) for directory in plan.get("probe", [])}
behaviour = plan.get(name, "accept")
if behaviour == "silent":
    print("no session started", file=sys.stderr)
    leave(3)
projects = Path(os.environ["PRIME_AGENT_CODING_AGENT_DIR"], "projects")
if "--resume" in args:
    known = projects / args[args.index("--resume") + 1]
    if known.is_file() and known.read_text() != project():
        print(f"Error: session {known.name} belongs to a different project ({known.read_text()}).", file=sys.stderr)
        leave(1)
else:
    projects.mkdir(parents=True, exist_ok=True)
    (projects / ("stand-in-" + name)).write_text(project())
note(type="session", id="stand-in-" + name)
if behaviour == "hang":
    # an ignored signal stays ignored in the child
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    child = subprocess.Popen(["sleep", "300"])
    Path("child.pid.tmp").write_text(str(child.pid))
    os.replace("child.pid.tmp", "child.pid")
    time.sleep(300)
if "--resume" in args:
    if plan.get("check_on_resume"):
        check("python3 check_patch.py patch.txt")
    if plan.get("refine") != "declined":
        note(type="refine_complete", resumed=args[args.index("--resume") + 1],
             result={"scope": "global", "appliedEdits": [{"applied": True}, {"applied": False}]})
    leave(0)
gate = args[args.index("--autonomous-gate") + 1]
Path("patch.txt").write_text("no block")
code = check(gate)
if behaviour == "accept":
    rules = json.loads(Path("data/rules.json").read_text())
    regular = [rule for rule in rules if rule.startswith("Rule")]
    rule = regular[int(name.rsplit("_", 1)[1]) % len(regular)]
    Path("patch.txt").write_text(f"<<<<<<< SEARCH\n{rule}: {rules[rule]}\n=======\n{rule}: {rules[rule]} (clarified)\n"
                                 ">>>>>>> REPLACE")
    code = check(gate)
leave(code)
'''


def stand_in(directory: Path, **plan: Any) -> Path:
    """Write a release directory holding the stand-in binary and its `plan`, and return it."""
    directory.mkdir(parents=True, exist_ok=True)
    binary = directory / BINARY
    binary.write_text(STAND_IN, encoding="utf-8")
    binary.chmod(0o755)
    (directory / PLAN_FNAME).write_text(json.dumps(plan), encoding="utf-8")
    return directory


def kernel_venv(directory: Path) -> Path:
    """Write a Python environment that is its `bin/python`, a link to this interpreter's own installation as a real
    environment's is, the file that makes its packages that interpreter's, and an empty refine skill among them, and
    return it."""
    interpreter = Path(os.path.realpath(sys.executable))
    (directory / "bin").mkdir(parents=True, exist_ok=True)
    (directory / "bin" / "python").symlink_to(interpreter)
    (directory / "pyvenv.cfg").write_text(f"home = {interpreter.parent}\n", encoding="utf-8")
    skill = directory / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages" / "refine"
    skill.mkdir(parents=True)
    (skill / "__init__.py").write_text("", encoding="utf-8")
    return directory


def prime_keys(root: Path, plan: Optional[Dict[str, Any]] = None, **given: Any) -> Dict[str, Any]:
    """Return the `rule_amendment` keys of a run whose sessions are the stand-in's, written under `root`, without the
    sandbox; `given` names a setting without its `prime_agent_` prefix."""
    settings = {"dir": str(stand_in(root / "release", **(plan or {}))), "kernel_venv": str(kernel_venv(root / "venv")),
                "base_url": BASE_URL, "model": MODEL, "sandbox": False, "step_wall_seconds": 120, **given}
    return {"prime_agent": True, **{f"prime_agent_{name}": value for name, value in settings.items()}}


def seen(work: Path) -> List[Dict[str, Any]]:
    """Return what each of the stand-in's runs in a working directory was started with, in order."""
    return [json.loads(line) for line in (work / SEEN_FNAME).read_text(encoding="utf-8").splitlines()]


@lru_cache(maxsize=1)
def wrapper_refusal() -> Optional[str]:
    """Return why the sandbox wrapper cannot build its root here (None: it can): no namespaces, or no mount in them."""
    try:
        done = subprocess.run([str(SANDBOX), "true"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as error:
        return f"{type(error).__name__}: {error}"
    if done.returncode != 0:
        return (done.stderr.strip().splitlines() or [f"exit code {done.returncode}"])[-1]
    return None


class Clock:
    """A clock that only `sleep` moves; `on_sleep` is called with the time each sleep ends at."""

    def __init__(self, on_sleep: Optional[Callable[[float], None]] = None) -> None:
        self.now = 0.0
        self.on_sleep = on_sleep
        self.sleeps: List[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds
        if self.on_sleep is not None:
            self.on_sleep(self.now)


class FakeProcess:
    """A session that exits with `code` once the clock reaches `ends` (None: never by itself) and, when `yields`,
    with -15 once terminated. Every signal its process group is sent is recorded with its time, and its wait."""

    def __init__(self, clock: Clock, *, ends: Optional[float] = None, code: int = 0, yields: bool = False) -> None:
        self.clock, self.ends, self.code, self.yields = clock, ends, code, yields
        self.pid = -1
        self.signals: List[tuple[str, float]] = []

    def poll(self) -> Optional[int]:
        sent = [name for name, _ in self.signals]
        if "SIGKILL" in sent:
            return -9
        if self.yields and "SIGTERM" in sent:
            return -15
        return self.code if self.ends is not None and self.clock() >= self.ends else None

    def wait(self) -> int:
        self.signals.append(("wait", self.clock()))
        return -9


class FakePopen:
    """`subprocess.Popen` replaced by `processes`, handed out in order (an exception is raised in its turn); every
    call's arguments are recorded. `killpg` is `os.killpg` over the processes it handed out."""

    def __init__(self, processes: List[Union[FakeProcess, Exception]]) -> None:
        self.processes = list(processes)
        self.calls: List[Dict[str, Any]] = []

    def __call__(self, command: List[str], **kwargs: Any) -> FakeProcess:
        self.calls.append({"command": command, **kwargs})
        process = self.processes[len(self.calls) - 1]
        if isinstance(process, Exception):
            raise process
        process.pid = 70000 + len(self.calls)
        return process

    def killpg(self, pid: int, signum: int) -> None:
        [process] = [found for found in self.processes if isinstance(found, FakeProcess) and found.pid == pid]
        process.signals.append((signal.Signals(signum).name, process.clock()))
