from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from ruleforge.optimize.agents.prime import PrimeAgentSettings, endpoint
from ruleforge.optimize.agents.prime.endpoint import (BASE_URL_ENV, GRACE_SECONDS, HOST, POLL_SECONDS, EndpointError,
                                                      Terminated, answers, exit_status, free_port, main, parser,
                                                      run_command, server_command, split_gpus, stop, wait_until_up)
from ruleforge.optimize.config import PRIME_AGENT_KEYS, RAConfig
from tests.support.prime_agent import Clock

REPO = Path(__file__).resolve().parents[1]
REQUIRED = ["--model-path", "/weights/m", "--served-name", "m", "--gpus", "2", "--tool-call-parser", "gemma4"]


@pytest.mark.parametrize("visible, served, split", [
    ("0,1,2,3", 2, ("0,1", "2,3")),
    (" GPU-a , GPU-b,GPU-c ", 1, ("GPU-a,GPU-b", "GPU-c")),
    ("4,7", 1, ("4", "7")),
])
def test_the_server_takes_the_job_s_last_gpus_and_the_command_the_rest(visible, served, split):
    assert split_gpus(visible, served) == split


@pytest.mark.parametrize("visible, served, message", [
    ("0,1", 0, "--gpus 0: the server takes at least 1 GPU"),
    ("0,1", 2, "CUDA_VISIBLE_DEVICES='0,1' names 2 GPUs: the server takes 2 and the command needs at least 1 more"),
    (None, 1, "CUDA_VISIBLE_DEVICES=None names 0 GPUs"),
    ("", 1, "names 0 GPUs"),
])
def test_a_job_that_leaves_the_command_no_gpu_is_refused(visible, served, message):
    with pytest.raises(EndpointError, match=message):
        split_gpus(visible, served)


def test_a_free_port_is_one_a_socket_can_listen_on():
    port = free_port()
    with socket.socket() as listener:
        listener.bind((HOST, port))
    assert 0 < port < 65536 and HOST == "127.0.0.1"


def test_the_server_s_command_serves_the_model_under_its_name_and_the_token_and_adds_what_serve_names():
    args = parser().parse_args([*REQUIRED, "--log", "s.log"])
    assert server_command(args, 8123, "tok") == [
        sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", "/weights/m", "--served-model-name", "m", "tok",
        "--host", "127.0.0.1", "--port", "8123", "--tensor-parallel-size", "2", "--max-model-len", "131072", "--seed",
        "16", "--generation-config", "vllm", "--enable-auto-tool-choice", "--tool-call-parser", "gemma4"]
    more = parser().parse_args([*REQUIRED, "--log", "s.log", "--reasoning-parser", "gemma4", "--max-model-len", "4096",
                                "--seed", "3", "--serve", "--trust-remote-code --attention-backend 'TRITON ATTN'"])
    assert server_command(more, 9, "tok")[-5:] == ["--reasoning-parser", "gemma4", "--trust-remote-code",
                                                    "--attention-backend", "TRITON ATTN"]
    assert server_command(more, 9, "tok")[14:18] == ["--max-model-len", "4096", "--seed", "3"]


class Models(BaseHTTPRequestHandler):
    """A server whose `/v1/models` answers `body` with `status`."""

    status, body = 200, b""

    def do_GET(self):
        self.send_response(Models.status if self.path == "/v1/models" else 404)
        self.end_headers()
        self.wfile.write(Models.body)

    def log_message(self, *args):
        pass


def test_a_server_is_this_wrapper_s_when_it_lists_the_token_asked_without_a_proxy(monkeypatch):
    """Another server that took the port answers too, and lists other names."""
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    server = HTTPServer((HOST, 0), Models)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://{HOST}:{server.server_address[1]}"
    try:
        Models.status, Models.body = 200, json.dumps({"data": [{"id": "m"}, {"id": "tok"}]}).encode()
        assert answers(url, "tok") and not answers(url, "other")
        for body in (b"not json", b"[]", b'{"data": "tok"}', b'{"data": ["tok", {"id": "m"}]}', b"{}"):
            Models.body = body
            assert not answers(url, "tok")
        Models.status, Models.body = 503, json.dumps({"data": [{"id": "tok"}]}).encode()
        assert not answers(url, "tok")
    finally:
        Models.status, Models.body = 200, b""
        server.shutdown()
        server.server_close()
    assert not answers(url, "tok")


class Server:
    """A process that exits with `code` at its `exits_at`-th poll (never, with None), and when told to wait within a
    timeout exits only if it `stops`."""

    def __init__(self, exits_at: Optional[int] = None, code: int = 1, stops: bool = True) -> None:
        self.exits_at, self.code, self.stops = exits_at, code, stops
        self.polls, self.pid, self.waits = 0, 4242, []
        self.exited: Optional[int] = None
        self.told: List[str] = []

    def poll(self) -> Optional[int]:
        self.polls += 1
        if self.exited is None and self.exits_at is not None and self.polls >= self.exits_at:
            self.exited = self.code
        return self.exited

    def wait(self, timeout: Optional[float] = None) -> int:
        self.waits.append(timeout)
        if timeout is not None and not self.stops:
            raise subprocess.TimeoutExpired("server", timeout)
        if self.exited is None:
            self.exited = self.code
        return self.exited

    def terminate(self) -> None:
        self.told.append("terminate")

    def kill(self) -> None:
        self.told.append("kill")


def test_the_wait_ends_when_the_server_answers_as_this_wrapper_s(tmp_path):
    clock, asked = Clock(), []

    def probe(url, token):
        asked.append((url, token))
        return len(asked) == 3

    wait_until_up(Server(), "http://h:1", "tok", seconds=60, log=tmp_path / "s.log", probe=probe, clock=clock,
                  sleep=clock.sleep)
    assert asked == [("http://h:1", "tok")] * 3 and clock.sleeps == [POLL_SECONDS, POLL_SECONDS] and POLL_SECONDS == 5


def test_a_server_that_exits_or_never_answers_is_refused_with_its_log(tmp_path):
    clock, log = Clock(), tmp_path / "s.log"
    with pytest.raises(EndpointError, match=f"the server exited with code 3 before it answered; its log is {log}"):
        wait_until_up(Server(exits_at=2, code=3), "u", "tok", seconds=60, log=log, probe=lambda url, token: False,
                      clock=clock, sleep=clock.sleep)
    assert clock.sleeps == [POLL_SECONDS]
    clock = Clock()
    with pytest.raises(EndpointError, match=f"the server did not answer within 12 seconds; its log is {log}"):
        wait_until_up(Server(), "u", "tok", seconds=12, log=log, probe=lambda url, token: False, clock=clock,
                      sleep=clock.sleep)
    assert clock.sleeps == [POLL_SECONDS] * 3


def test_stopping_terminates_the_server_s_group_then_kills_what_is_left_of_it(monkeypatch):
    """A leader that exited by itself may have left workers: its group is signalled whether or not it has."""
    sent: List[Any] = []
    monkeypatch.setattr(endpoint, "signal_group", lambda process, signum: sent.append((process.pid, signum)))
    for server, waits in [(Server(exits_at=1), [GRACE_SECONDS, None]), (Server(), [GRACE_SECONDS, None]),
                          (Server(stops=False), [2, None])]:
        sent.clear()
        stop(server, **({} if server.stops else {"grace": 2}))
        assert sent == [(4242, signal.SIGTERM), (4242, signal.SIGKILL)] and server.waits == waits
    assert GRACE_SECONDS == 30


def test_a_server_s_workers_are_killed_after_their_leader_has_exited(tmp_path):
    """With real processes: the leader exits at once and its child stays, until the group is stopped."""
    marker = tmp_path / "child.pid"
    leader = subprocess.Popen(
        [sys.executable, "-c", "import subprocess, sys; child = subprocess.Popen([sys.executable, '-c', "
                               "'import time; time.sleep(600)']); open(sys.argv[1], 'w').write(str(child.pid))",
         str(marker)], start_new_session=True)
    leader.wait(timeout=60)
    child = int(marker.read_text())
    os.kill(child, 0)
    stop(leader, grace=1)
    for _ in range(100):
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        os.kill(child, signal.SIGKILL)
        pytest.fail("the server's worker outlived its group's stop")


@pytest.mark.parametrize("code, status", [(0, 0), (7, 7), (-15, 143), (-9, 137)])
def test_a_child_a_signal_ended_exits_with_128_plus_the_signal(code, status):
    assert exit_status(code) == status


def test_the_command_runs_with_the_environment_given_and_its_exit_status_is_returned():
    made: List[Dict[str, Any]] = []

    def popen(command, **kwargs):
        made.append({"command": command, **kwargs})
        return Server(code=-15)

    assert run_command(("python", "-m", "x"), {"A": "1"}, popen=popen) == 143
    assert made == [{"command": ["python", "-m", "x"], "env": {"A": "1"}}]


@pytest.mark.parametrize("stops, told, waits", [(True, ["terminate"], [None, GRACE_SECONDS]),
                                                (False, ["terminate", "kill"], [None, 3, None])])
def test_a_command_interrupted_is_terminated_then_killed_and_the_interruption_goes_on(stops, told, waits):
    class Interrupted(Server):
        def wait(self, timeout=None):
            if not self.waits:
                self.waits.append(timeout)
                raise Terminated(signal.SIGTERM)
            return super().wait(timeout)

    child = Interrupted(stops=stops)
    with pytest.raises(Terminated) as interrupted:
        run_command(["x"], {}, popen=lambda command, **kwargs: child, **({} if stops else {"grace": 3}))
    assert interrupted.value.signum == signal.SIGTERM and child.told == told and child.waits == waits


class Started:
    """`subprocess.Popen` and the command's run replaced: what each was given, and the server the first returns."""

    def __init__(self, code: int = 0, interrupt: Optional[BaseException] = None) -> None:
        self.code, self.interrupt, self.server = code, interrupt, Server()
        self.popen_calls: List[Dict[str, Any]] = []
        self.runs: List[Dict[str, Any]] = []

    def popen(self, command: List[str], **kwargs: Any) -> Server:
        self.popen_calls.append({"command": command, **kwargs})
        return self.server

    def run(self, command: List[str], env: Dict[str, str]) -> int:
        self.runs.append({"command": command, "env": env, "handler": signal.getsignal(signal.SIGTERM)})
        if self.interrupt is not None:
            raise self.interrupt
        return self.code


@pytest.fixture
def quiet(monkeypatch):
    """A job of four GPUs whose server's group is signalled nowhere."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setattr(endpoint, "signal_group", lambda process, signum: None)
    monkeypatch.setattr(endpoint.secrets, "token_hex", lambda size: "ab" * size)


TOKEN = "ruleforge-endpoint-" + "ab" * 8


def test_the_command_runs_on_the_rest_of_the_gpus_with_the_endpoint_named_and_the_server_stops_after(tmp_path, quiet):
    started, waited, log = Started(code=7), [], tmp_path / "logs" / "s.log"
    before = signal.getsignal(signal.SIGTERM)

    def wait(server, url, token, *, seconds, log):
        waited.append((server, url, token, seconds, log))

    code = main([*REQUIRED, "--port", "8123", "--startup-seconds", "9", "--log", str(log), "--", "python", "-m", "x",
                 "a=b"], popen=started.popen, run=started.run, wait=wait)
    assert code == 7 and waited == [(started.server, "http://127.0.0.1:8123", TOKEN, 9.0, log)]
    [served] = started.popen_calls
    assert served["command"] == server_command(parser().parse_args([*REQUIRED, "--log", str(log)]), 8123, TOKEN)
    assert served["env"]["CUDA_VISIBLE_DEVICES"] == "2,3" and served["start_new_session"] is True
    assert served["stdin"] == subprocess.DEVNULL and served["stderr"] == subprocess.STDOUT
    assert served["stdout"].name == str(log) and served["stdout"].closed and log.is_file()
    [ran] = started.runs
    assert ran["command"] == ["python", "-m", "x", "a=b"]
    assert ran["env"]["CUDA_VISIBLE_DEVICES"] == "0,1" and ran["env"][BASE_URL_ENV] == "http://127.0.0.1:8123/v1"
    assert ran["env"]["PATH"] == os.environ["PATH"] and BASE_URL_ENV == "RULEFORGE_PRIME_AGENT_BASE_URL"
    assert started.server.waits == [GRACE_SECONDS, None]
    # while it runs, a SIGTERM raises in the wrapper; after, the handler is what it was
    assert ran["handler"] is endpoint._terminate and signal.getsignal(signal.SIGTERM) is before
    with pytest.raises(Terminated) as told:
        endpoint._terminate(signal.SIGTERM, None)
    assert told.value.signum == signal.SIGTERM


def test_a_wrapper_told_to_terminate_stops_the_server_and_exits_with_128_plus_the_signal(tmp_path, quiet):
    """A job at its time limit: nothing the wrapper started outlives it."""
    before = signal.getsignal(signal.SIGTERM)
    started = Started(interrupt=Terminated(signal.SIGTERM))
    assert main([*REQUIRED, "--port", "1", "--log", str(tmp_path / "s.log"), "--", "x"], popen=started.popen,
                run=started.run, wait=lambda *given, **named: None) == 143
    assert started.server.waits == [GRACE_SECONDS, None] and signal.getsignal(signal.SIGTERM) is before


def test_a_server_that_does_not_come_up_is_stopped_and_the_command_never_runs(tmp_path, quiet, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2")
    monkeypatch.setattr(endpoint, "free_port", lambda: 8200)
    started = Started()

    def wait(server, url, token, *, seconds, log):
        raise EndpointError(f"no answer at {url} in {seconds:g}")

    with pytest.raises(EndpointError, match="no answer at http://127.0.0.1:8200 in 1800"):
        main([*REQUIRED, "--log", str(tmp_path / "s.log"), "--", "true"], popen=started.popen, run=started.run,
             wait=wait)
    assert started.runs == [] and started.server.waits == [GRACE_SECONDS, None]
    assert started.popen_calls[0]["env"]["CUDA_VISIBLE_DEVICES"] == "1,2"


@pytest.mark.parametrize("command", [[], ["--"]])
def test_without_a_command_nothing_starts(tmp_path, quiet, command):
    started = Started()
    with pytest.raises(EndpointError, match="no command to run: give it after `--`"):
        main([*REQUIRED, "--log", str(tmp_path / "s.log"), *command], popen=started.popen, run=started.run)
    assert started.popen_calls == [] and not (tmp_path / "s.log").exists()


def test_a_command_given_without_the_separator_runs_as_given(tmp_path, quiet):
    started = Started()
    assert main([*REQUIRED, "--port", "1", "--log", str(tmp_path / "s.log"), "true", "x"], popen=started.popen,
                run=started.run, wait=lambda *given, **named: None) == 0
    assert started.runs[0]["command"] == ["true", "x"]


def composed(task: str, monkeypatch, machine: bool = True) -> Dict[str, Any]:
    for name in ("DIR", "KERNEL_VENV", "BASE_URL"):
        if machine:
            monkeypatch.setenv(f"RULEFORGE_PRIME_AGENT_{name}", f"/{name.lower()}")
        else:
            monkeypatch.delenv(f"RULEFORGE_PRIME_AGENT_{name}", raising=False)
    monkeypatch.setenv("RULEFORGE_MODEL_ROOT", "/weights")
    GlobalHydra.instance().clear()
    try:
        with initialize_config_dir(config_dir=str(REPO / "configs"), version_base=None):
            return OmegaConf.to_container(compose(config_name="config", overrides=[f"task={task}"]), resolve=True)
    finally:
        GlobalHydra.instance().clear()


def test_the_named_config_is_openai_inconsistency_v2_with_the_prime_agent_amender_on(monkeypatch):
    """Its release, environment and endpoint are the machine's, read from the variables the wrapper and the user set."""
    first = composed("modelspec/openai_inconsistency_v2", monkeypatch)
    second = composed("modelspec/openai_inconsistency_v2_prime_agent", monkeypatch)
    assert second["task_name"] == "openai_inconsistency_v2_prime_agent"
    defaults = {key: getattr(RAConfig(), key) for key in PRIME_AGENT_KEYS}
    assert second["rule_amendment"] == {
        **first["rule_amendment"], "prime_agent": True, **defaults, "prime_agent_dir": "/dir",
        "prime_agent_kernel_venv": "/kernel_venv", "prime_agent_base_url": "/base_url",
        "prime_agent_model": "gemma-4-31B-it"}
    assert {**second, "task_name": None, "rule_amendment": None} == {**first, "task_name": None,
                                                                     "rule_amendment": None}
    settings = PrimeAgentSettings.from_config(second["rule_amendment"])
    assert (settings.dir, settings.base_url, settings.refine, settings.sandbox) == ("/dir", "/base_url", True, True)


def test_the_named_config_resolves_without_the_machine_s_variables_and_the_amender_then_refuses_it(monkeypatch):
    """A run's config is read again where no endpoint is up, by the scoring of its rulesets say."""
    amendment = composed("modelspec/openai_inconsistency_v2_prime_agent", monkeypatch, machine=False)["rule_amendment"]
    assert (amendment["prime_agent_dir"], amendment["prime_agent_kernel_venv"], amendment["prime_agent_base_url"]) == (
        "", "", "")
    with pytest.raises(ValueError, match="rule_amendment.prime_agent_dir is unset: the Prime Agent amender needs it"):
        PrimeAgentSettings.from_config(amendment)


def test_the_launch_spec_wraps_the_run_in_the_endpoint_on_half_of_four_gpus():
    import yaml

    spec = yaml.safe_load((REPO / "configs" / "launch" / "ruleforge_prime_agent.yaml").read_text(encoding="utf-8"))
    sweep = yaml.safe_load((REPO / "configs" / "launch" / "ruleforge_modelspec.yaml").read_text(encoding="utf-8"))
    separator = spec["args"].index("--")
    wrapper = parser().parse_args(spec["args"][3:])
    assert spec["args"][:3] == ["python", "-m", "ruleforge.optimize.agents.prime.endpoint"]
    assert (wrapper.gpus, wrapper.tool_call_parser, wrapper.reasoning_parser) == (2, "{tool_call_parser}",
                                                                                  "{reasoning_parser}")
    # the run is the plain sweep's, asking the endpoint for the name it serves the weights under
    named = "rule_amendment.prime_agent_model={weights}"
    assert wrapper.command[0] == "--" and wrapper.served_name == "{weights}"
    # at the model the plain sweep runs when none is named
    plain = [item.replace("{model}", sweep["vars"]["model"]) for item in sweep["args"]]
    assert [item for item in spec["args"][separator + 1:] if item != named] == plain
    assert spec["args"].index(named) == spec["args"].index("hydra.job.num={member}") - 2
    # twice the plain sweep's GPUs for half its time: the same GPU-hours a seed
    assert (spec["gpu-count"], spec["timeout-min"]) == (2 * sweep["gpu-count"], sweep["timeout-min"] // 2)
    assert spec["axis"] == sweep["axis"] and spec["vars"]["task"] == "modelspec/openai_inconsistency_v2_prime_agent"
    # the server's own parser of the model's tool calls, the judge config's attention backend, and a cap on the
    # sequences vLLM's start-up warms its sampler with
    judge = OmegaConf.load(REPO / "configs" / "model" / "gemma4-31b-tp-2.yaml")
    assert wrapper.serve == f"--trust-remote-code --attention-backend {judge.attention_backend} --max-num-seqs 512"
    assert spec["vars"]["tool_call_parser"] == spec["vars"]["reasoning_parser"] == "gemma4"
