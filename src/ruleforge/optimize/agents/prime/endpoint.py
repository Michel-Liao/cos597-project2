from __future__ import annotations

import argparse
import json
import os
import secrets
import shlex
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, List, Mapping, Optional, Sequence, Tuple

from ruleforge.optimize.agents.prime.runner import signal_group

#: The variable the command reads the endpoint from: a task config's `prime_agent_base_url` names it.
BASE_URL_ENV = "RULEFORGE_PRIME_AGENT_BASE_URL"
HOST = "127.0.0.1"
POLL_SECONDS = 5.0
#: How long a server told to stop has before it is killed.
GRACE_SECONDS = 30.0


class EndpointError(RuntimeError):
    """Raised when the server cannot be given its GPUs, or does not answer."""


class Terminated(BaseException):
    """Raised in the wrapper when it is told to terminate, so that it stops what it started before it exits."""

    def __init__(self, signum: int) -> None:
        super().__init__(signum)
        self.signum = signum


def exit_status(code: int) -> int:
    """Return a child's exit code as a shell reports it: a child a signal ended exits with 128 plus the signal."""
    return code if code >= 0 else 128 - code


def split_gpus(visible: Optional[str], served: int) -> Tuple[str, str]:
    """Return the job's GPUs (`CUDA_VISIBLE_DEVICES`) as the command's and the server's: the server takes the last
    `served`, the command the rest. A job that would leave the command none is refused."""
    ids = [part.strip() for part in (visible or "").split(",") if part.strip()]
    if served < 1:
        raise EndpointError(f"--gpus {served}: the server takes at least 1 GPU")
    if len(ids) <= served:
        raise EndpointError(f"CUDA_VISIBLE_DEVICES={visible!r} names {len(ids)} GPUs: the server takes {served} and "
                            "the command needs at least 1 more")
    return ",".join(ids[:-served]), ",".join(ids[-served:])


def free_port() -> int:
    """Return a TCP port nothing listens on at `HOST` now."""
    with socket.socket() as probe:
        probe.bind((HOST, 0))
        return probe.getsockname()[1]


def server_command(args: argparse.Namespace, port: int, token: str) -> List[str]:
    """Return the vLLM server's command: the model served under its name, and under `token` (a name no other server
    has, which tells this server from another that answers at the port), at `HOST` and `port`, split over the
    server's GPUs, answering with tool calls read by the model's parser, and sampling at vLLM's defaults (temperature
    1 with no truncation, as a run's own engine samples) where a request names none, not at those the model ships;
    `--serve` adds arguments as written."""
    command = [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", str(args.model_path),
               "--served-model-name", args.served_name, token, "--host", HOST, "--port", str(port),
               "--tensor-parallel-size", str(args.gpus), "--max-model-len", str(args.max_model_len),
               "--seed", str(args.seed), "--generation-config", "vllm", "--enable-auto-tool-choice",
               "--tool-call-parser", args.tool_call_parser]
    if args.reasoning_parser:
        command += ["--reasoning-parser", args.reasoning_parser]
    return command + shlex.split(args.serve or "")


def answers(url: str, token: str) -> bool:
    """Return whether the server at `url` is this wrapper's and up: asked without a proxy, it lists `token` among the
    names it serves. Another server that took the port first answers, and does not."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"{url}/v1/models", timeout=POLL_SECONDS) as response:
            served = json.loads(response.read())
    except (urllib.error.URLError, OSError, ValueError):
        return False
    models = served.get("data") if isinstance(served, dict) else None
    return isinstance(models, list) and any(isinstance(model, dict) and model.get("id") == token for model in models)


def wait_until_up(server: Any, url: str, token: str, *, seconds: float, log: Path,
                  probe: Callable[[str, str], bool] = answers, clock: Callable[[], float] = time.monotonic,
                  sleep: Callable[[float], None] = time.sleep) -> None:
    """Return once the server answers as this wrapper's (`answers`); a server that exits first, or does not answer
    within `seconds`, is refused with where its log is."""
    deadline = clock() + seconds
    while True:
        code = server.poll()
        if code is not None:
            raise EndpointError(f"the server exited with code {code} before it answered; its log is {log}")
        if probe(url, token):
            return
        if clock() >= deadline:
            raise EndpointError(f"the server did not answer within {seconds:g} seconds; its log is {log}")
        sleep(POLL_SECONDS)


def stop(server: Any, *, grace: float = GRACE_SECONDS) -> None:
    """Terminate the server's process group, give its leader `grace` seconds to exit, then kill what is left of the
    group: a leader that exited by itself may have left workers that hold its GPUs."""
    signal_group(server, signal.SIGTERM)
    try:
        server.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        pass
    signal_group(server, signal.SIGKILL)
    server.wait()


def run_command(command: Sequence[str], env: Mapping[str, str], *, popen: Callable[..., Any] = subprocess.Popen,
                grace: float = GRACE_SECONDS) -> int:
    """Run the command and return its exit status (`exit_status`). When the wrapper is interrupted meanwhile, the
    command is terminated, killed `grace` seconds later if it has not exited, and the interruption goes on."""
    child = popen(list(command), env=dict(env))
    try:
        return exit_status(child.wait())
    except BaseException:
        child.terminate()
        try:
            child.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
        raise


def parser() -> argparse.ArgumentParser:
    made = argparse.ArgumentParser(
        description="Serve a model from some of the job's GPUs behind an OpenAI-compatible endpoint while a command "
                    f"runs on the rest, with {BASE_URL_ENV} naming the endpoint; the server stops when the command "
                    "ends or this wrapper is told to terminate, and the command's exit status is this one's (128 "
                    "plus the signal for a command, or a wrapper, a signal ended). The Prime Agent amender's "
                    "sessions call it.")
    made.add_argument("--model-path", type=Path, required=True, help="the weights' directory")
    made.add_argument("--served-name", required=True, help="the model's name at the endpoint")
    made.add_argument("--gpus", type=int, required=True, help="how many of the job's GPUs, its last ones, serve it")
    made.add_argument("--tool-call-parser", required=True, help="vLLM's tool-call parser for the model")
    made.add_argument("--reasoning-parser", default=None, help="vLLM's reasoning parser for the model")
    made.add_argument("--max-model-len", type=int, default=131072, help="the served context window (%(default)s)")
    made.add_argument("--seed", type=int, default=16, help="the server's seed (%(default)s)")
    made.add_argument("--port", type=int, default=None, help="the port (default: a free one)")
    made.add_argument("--startup-seconds", type=float, default=1800.0,
                      help="how long the server has to answer (%(default)s)")
    made.add_argument("--serve", default=None, help="further `vllm serve` arguments, as one string")
    made.add_argument("--log", type=Path, required=True, help="the file the server's output is appended to")
    made.add_argument("command", nargs=argparse.REMAINDER, help="after `--`: the command to run")
    return made


def _terminate(signum: int, frame: Any) -> None:
    raise Terminated(signum)


def main(argv: Optional[Sequence[str]] = None, *, popen: Callable[..., Any] = subprocess.Popen,
         run: Callable[..., int] = run_command, wait: Callable[..., None] = wait_until_up) -> int:
    args = parser().parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        raise EndpointError("no command to run: give it after `--`")
    kept, served = split_gpus(os.environ.get("CUDA_VISIBLE_DEVICES"), args.gpus)
    port = args.port or free_port()
    url, token = f"http://{HOST}:{port}", f"ruleforge-endpoint-{secrets.token_hex(8)}"
    args.log.parent.mkdir(parents=True, exist_ok=True)
    # a job at its time limit is sent SIGTERM: the server and the command are stopped before the wrapper exits
    previous = signal.signal(signal.SIGTERM, _terminate)
    try:
        with args.log.open("ab") as log:
            server = popen(server_command(args, port, token), env={**os.environ, "CUDA_VISIBLE_DEVICES": served},
                           stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                wait(server, url, token, seconds=args.startup_seconds, log=args.log)
                return run(command, {**os.environ, "CUDA_VISIBLE_DEVICES": kept, BASE_URL_ENV: f"{url}/v1"})
            finally:
                stop(server)
    except Terminated as told:
        return 128 + told.signum
    finally:
        signal.signal(signal.SIGTERM, previous)


__all__ = ["BASE_URL_ENV", "EndpointError", "GRACE_SECONDS", "HOST", "POLL_SECONDS", "Terminated", "answers",
           "exit_status", "free_port", "main", "parser", "run_command", "server_command", "split_gpus", "stop",
           "wait_until_up"]


if __name__ == "__main__":
    sys.exit(main())
