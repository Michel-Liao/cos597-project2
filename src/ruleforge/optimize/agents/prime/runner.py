from __future__ import annotations

import contextlib
import json
import logging
import os
import signal
import stat
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

from ruleforge.env import is_credential_name
from ruleforge.optimize.agents.prime.relay import RELAYED
from ruleforge.optimize.agents.prime.settings import PrimeAgentSettings
from ruleforge.optimize.agents.prime.workspace import PATCH_FNAME, REQUESTS_DIRNAME, RESPONSES_DIRNAME

logger = logging.getLogger(__name__)

#: The wrapper that runs a session in namespaces of its own, beside this module.
SANDBOX = Path(__file__).with_name("sandbox.sh")
#: A session's event stream and what it wrote to stderr, in its directory beside its working directory.
EVENTS_FNAME, STDERR_FNAME, WORK_DIRNAME = "events.jsonl", "stderr.log", "work"
#: Seconds between two looks at the sessions' patch checks and exits.
POLL_SECONDS = 0.2
#: Seconds the sandbox's check may take.
PREFLIGHT_SECONDS = 60.0
#: What a Python environment runs when it holds Prime Agent's refine skill (the release's `skills/refine`).
REFINE_CHECK = "import refine"
#: The longest file of a session's that the trainer reads, in bytes.
SESSION_FILE_BYTES = 4 * 1024 * 1024
#: How a directory of a session's is opened: as a directory, and not through a link left under its name.
AS_DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
#: The most patch checks answered at one look, so that a session that leaves many cannot keep the trainer from its
#: other sessions and from the step's wall budget.
CHECKS_PER_LOOK = 32
#: The event that ends a refining run's stream when Prime Agent has refined what it keeps.
REFINED_EVENT = "refine_complete"
#: Seconds a session has to end after its step's wall budget before it is killed.
GRACE_SECONDS = 30.0
#: A patch check's verdict: the trainer's refusal, or None.
Gate = Callable[[str], Optional[str]]


@dataclass
class SessionResult:
    """How one session ended: its exit code (None: killed at the step's wall budget), its wall seconds, the id of its
    Prime Agent session (None: its event stream names none) and the patch checks it asked for."""

    exit_code: Optional[int]
    wall_s: float
    session_id: Optional[str]
    checks: int = 0


def interpreter_root(kernel_venv: str) -> Path:
    """Return the installation of the interpreter a Python environment links to, which a sandbox must hold too."""
    return Path(os.path.realpath(Path(kernel_venv) / "bin" / "python")).parent.parent


def sandbox_environment(settings: PrimeAgentSettings, *, work: Path, agent_dir: Path) -> Dict[str, str]:
    """Return what a sandboxed session's environment names for `SANDBOX` (nothing unsandboxed): the release, its
    REPL's Python environment and that environment's interpreter read only, the session's working directory and the
    run's agent directory writable, and the working directory as where it starts."""
    if not settings.sandbox:
        return {}
    read_only = [settings.dir, settings.kernel_venv, str(interpreter_root(settings.kernel_venv))]
    return {"SANDBOX_RO": ":".join(read_only), "SANDBOX_RW": f"{work}:{agent_dir}", "SANDBOX_CWD": str(work)}


class PrimeAgentUnavailable(RuntimeError):
    """Raised where the Prime Agent amender cannot run its sessions: no binary, or no sandbox."""


def checked(run: Callable[..., Any], command: List[str], what: str, **named: Any) -> Any:
    """Run one of `preflight`'s commands and return how it ended, refusing (`PrimeAgentUnavailable`) when it cannot
    start or has not ended in `PREFLIGHT_SECONDS`."""
    try:
        return run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=PREFLIGHT_SECONDS,
                   **named)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise PrimeAgentUnavailable(f"{what} could not be run ({type(error).__name__}: {error})") from error


def preflight(settings: PrimeAgentSettings, agent_dir: Path, run: Callable[..., Any] = subprocess.run) -> None:
    """Refuse to go on (`PrimeAgentUnavailable`) unless the release holds its binary, with the sandbox on the
    wrapper builds a session's root here and runs a command in the run's agent directory, and with `refine` on its
    REPL's interpreter runs `REFINE_CHECK` where a session runs, in the sandbox when that is on (Prime Agent starts
    without a skill its REPL cannot import, and a session asked to refine would then keep nothing)."""
    if not settings.binary.is_file():
        raise PrimeAgentUnavailable(f"{settings.binary} is not a file: rule_amendment.prime_agent_dir names no Prime "
                                    "Agent release")
    wrapper: List[str] = []
    # what a session inherits, and no more: a directory a session wrote in is where these commands run
    environment = inherited(os.environ, settings)
    if settings.sandbox:
        agent_dir.mkdir(parents=True, exist_ok=True)
        wrapper = [str(SANDBOX)]
        environment.update(sandbox_environment(settings, work=agent_dir, agent_dir=agent_dir))
        found = checked(run, [*wrapper, "true"], "the sandbox wrapper", env=environment)
        if found.returncode != 0:
            raise PrimeAgentUnavailable(
                f"the sandbox wrapper cannot run a command here (exit {found.returncode}): "
                f"{found.stderr.strip()[-500:]}; rule_amendment.prime_agent_sandbox=false runs the sessions with the "
                "user's permissions")
    if settings.refine:
        python = Path(settings.kernel_venv) / "bin" / "python"
        # -I: the skill is the environment's, not a file of that name where the command runs
        found = checked(run, [*wrapper, str(python), "-I", "-c", REFINE_CHECK],
                        "rule_amendment.prime_agent_kernel_venv's interpreter", env=environment)
        if found.returncode != 0:
            raise PrimeAgentUnavailable(
                f"{python} cannot run `{REFINE_CHECK}`{' in the sandbox' if wrapper else ''} "
                f"({found.stderr.strip()[-300:]}), and Prime Agent starts without a skill its REPL cannot import: "
                f"install {settings.dir}/skills/refine into {settings.kernel_venv}, or set "
                "rule_amendment.prime_agent_refine=false")


def signal_group(process: Any, signum: int) -> None:
    """Send a signal to a session's process group, which holds every process the session started; one that is gone
    already is passed over."""
    try:
        os.killpg(process.pid, signum)
    except ProcessLookupError:
        pass


def session_id(events: Path) -> Optional[str]:
    """Return the id of the Prime Agent session an event stream belongs to: its first event's, when it names one."""
    try:
        with events.open(encoding="utf-8") as handle:
            first = json.loads(handle.readline() or "{}")
    except (OSError, ValueError):
        return None
    if not isinstance(first, dict):
        return None
    found = first.get("id") or first.get("sessionId") or first.get("session_id")
    return found if isinstance(found, str) else None


def last_event(events: Path, kind: str) -> Optional[Dict[str, Any]]:
    """Return an event stream's last event of type `kind`, or None; a line that is no JSON object is no event."""
    try:
        lines = events.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("type") == kind:
            return event
    return None


def refinement(events: Path) -> Dict[str, Any]:
    """Return what a refining run's stream says of it: whether it holds `REFINED_EVENT` and, by the last one, the
    scope refined (`global`: what every later session starts with) and how many edits Prime Agent applied."""
    event = last_event(events, REFINED_EVENT)
    result = event.get("result") if event is not None else None
    result = result if isinstance(result, dict) else {}
    edits = result.get("appliedEdits")
    applied = sum(isinstance(edit, dict) and bool(edit.get("applied")) for edit in edits) if isinstance(edits, list) else 0
    return {"completed": event is not None, "scope": result.get("scope"), "applied_edits": applied}


def usage(events: Path) -> Dict[str, Any]:
    """Return what a session's stream says its model's answers used: their count and their input and output tokens
    (tokens read from the provider's cache apart). An answer whose stream stopped before it ended is not in it."""
    total = {"answers": 0, "input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0}
    try:
        lines = events.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return total
    for line in lines:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        message = event.get("message") if isinstance(event, dict) and event.get("type") == "message_end" else None
        used = message.get("usage") if isinstance(message, dict) and message.get("role") == "assistant" else None
        if not isinstance(used, dict):
            continue
        total["answers"] += 1
        for ours, theirs in (("input_tokens", "input"), ("cached_input_tokens", "cacheRead"),
                             ("output_tokens", "output")):
            value = used.get(theirs)
            total[ours] += value if isinstance(value, int) and not isinstance(value, bool) else 0
    return total


def answer_checks(work: Path, gate: Gate) -> int:
    """Answer the patches a session left for the trainer with the trainer's verdict, `CHECKS_PER_LOOK` at most, and
    return how many were. The session owns both directories and may do with them as its model writes: they are opened
    as directories and not through a link, and a request is read, answered and removed by its name in the directory
    opened, so a link left under either directory's name, then or meanwhile, has the trainer read, write and remove
    nothing elsewhere. Nothing is answered while either is no directory, and a directory under a request's name is
    passed over. A verdict is in place before its request is removed, so one that could not be written is tried again
    at the next look."""
    opened: List[int] = []
    answered = 0
    try:
        opened.append(os.open(work, AS_DIRECTORY))
        for name in (REQUESTS_DIRNAME, RESPONSES_DIRNAME):
            opened.append(os.open(name, AS_DIRECTORY, dir_fd=opened[0]))
        _, requests, responses = opened
        for name in sorted(name for name in os.listdir(requests) if name.endswith(".patch"))[:CHECKS_PER_LOOK]:
            stem = name[:-len(".patch")]
            if stat.S_ISDIR(os.stat(name, dir_fd=requests, follow_symlinks=False).st_mode):
                continue
            patch = session_text(requests, name)
            refusal = "the patch is no regular file of the working directory" if patch is None else gate(patch)
            verdict = {"accepted": refusal is None,
                       "message": "accepted: the trainer's checks pass" if refusal is None else f"refused: {refusal}"}
            try:
                # a new file under the pending name, whatever a session left there, put in place whole
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(f"{stem}.tmp", dir_fd=responses)
                pending = os.open(f"{stem}.tmp", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644,
                                  dir_fd=responses)
                with os.fdopen(pending, "w", encoding="utf-8") as handle:
                    handle.write(json.dumps(verdict))
                os.replace(f"{stem}.tmp", f"{stem}.json", src_dir_fd=responses, dst_dir_fd=responses)
            except OSError:
                continue
            with contextlib.suppress(FileNotFoundError):  # the session removed it first
                os.unlink(name, dir_fd=requests)
            answered += 1
    except OSError:
        pass
    finally:
        for descriptor in opened:
            os.close(descriptor)
    return answered


def inherited(environ: Mapping[str, str], settings: Optional[PrimeAgentSettings] = None) -> Dict[str, str]:
    """Return what a session inherits of the trainer's environment: all but the variables named as credentials
    (`env.is_credential_name`), which the code a session's model writes could read, and, with the `settings` of a
    relayed provider, any variable that holds its key under another name."""
    key = ""
    if settings is not None and not settings.served_here:
        key = (environ.get(RELAYED[settings.provider][0]) or "").strip()
    return {name: value for name, value in environ.items()
            if not is_credential_name(name) and not (key and key in value)}


def session_text(directory: int, name: str) -> Optional[str]:
    """Return the text of the regular file `name` in a directory of a session's, given as its open descriptor, or
    None: no file, a link, a pipe, a directory, or one above `SESSION_FILE_BYTES`. Read by its path, a link a
    session's code left in that path could have the trainer copy a file of its own, its environment among them, into
    a trace."""
    try:
        descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    except OSError:
        return None
    if not stat.S_ISREG(os.fstat(descriptor).st_mode):
        os.close(descriptor)  # a directory's descriptor opens as no file
        return None
    with os.fdopen(descriptor, "rb") as handle:
        content = handle.read(SESSION_FILE_BYTES + 1)
    return None if len(content) > SESSION_FILE_BYTES else content.decode("utf-8", errors="replace")


def run_sessions(settings: PrimeAgentSettings, commands: Dict[int, List[str]], directories: Dict[int, Path], *,
                 agent_dir: Path, gate: Gate, work_directories: Optional[Dict[int, Path]] = None,
                 credentials: Optional[Mapping[str, str]] = None,
                 popen: Callable[..., Any] = subprocess.Popen, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep) -> Dict[int, SessionResult]:
    """Run each session's command in its directory's working directory (or the one `work_directories` gives it), all
    at once, and return how each ended. While they run, the patches they leave for the trainer are answered with
    `gate`'s verdict. A session still running when the step's wall budget is out is terminated, and killed when it
    has not ended `GRACE_SECONDS` later. A session's event stream and stderr go to its directory. Of the trainer's
    environment a session has what `inherited` leaves, and `credentials` (a relay's token as the provider's key)."""
    works = {index: (work_directories or {}).get(index, directories[index] / WORK_DIRNAME) for index in commands}
    started = clock()
    running: Dict[int, Any] = {}
    results: Dict[int, SessionResult] = {}
    files = []
    checks = {index: 0 for index in commands}
    terminated = False
    try:
        for index, command in commands.items():
            directory, work = directories[index], works[index]
            events, errors = (directory / EVENTS_FNAME).open("w"), (directory / STDERR_FNAME).open("w")
            files += [events, errors]
            kept = inherited(os.environ, settings)
            # from what is kept, not the trainer's own: a variable held back is not put back under a derived name
            environment = {**kept, **settings.environment(agent_dir, kept),
                           **sandbox_environment(settings, work=work, agent_dir=agent_dir), **(credentials or {})}
            # a process group of its own: what a session started ends with it
            running[index] = popen([str(SANDBOX), *command] if settings.sandbox else command, cwd=str(work),
                                   env=environment, stdin=subprocess.DEVNULL, stdout=events, stderr=errors,
                                   start_new_session=True)
        while running:
            for index in list(running):
                checks[index] += answer_checks(works[index], gate)
                code = running[index].poll()
                if code is not None:
                    del running[index]
                    results[index] = SessionResult(code, clock() - started, None, checks[index])
            elapsed = clock() - started
            if running and elapsed >= settings.step_wall_seconds + GRACE_SECONDS:
                break
            if running and elapsed >= settings.step_wall_seconds and not terminated:
                terminated = True
                logger.warning(f"Prime Agent: the step's wall budget ran out with {len(running)} sessions running")
                for process in running.values():
                    signal_group(process, signal.SIGTERM)
            if running:
                sleep(POLL_SECONDS)
    finally:
        for index, process in running.items():
            signal_group(process, signal.SIGKILL)
            process.wait()
            results[index] = SessionResult(None, clock() - started, None, checks[index])
        for handle in files:
            handle.close()
    for index, result in results.items():
        result.session_id = session_id(directories[index] / EVENTS_FNAME)
    return results


def patch_of(directory: Path) -> Optional[str]:
    """Return the patch a session wrote to its working directory, or None."""
    try:
        work = os.open(directory / WORK_DIRNAME, AS_DIRECTORY)
    except OSError:
        return None
    try:
        return session_text(work, PATCH_FNAME)
    finally:
        os.close(work)


__all__ = ["EVENTS_FNAME", "GRACE_SECONDS", "Gate", "POLL_SECONDS", "PREFLIGHT_SECONDS", "PrimeAgentUnavailable",
           "REFINED_EVENT", "REFINE_CHECK", "SANDBOX", "STDERR_FNAME", "SessionResult", "WORK_DIRNAME", "answer_checks",
           "checked", "inherited", "interpreter_root", "last_event", "patch_of", "preflight", "refinement", "run_sessions", "sandbox_environment", "session_id", "session_text",
           "signal_group", "usage"]
