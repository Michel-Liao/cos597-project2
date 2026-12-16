from __future__ import annotations

import enum
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

from ruleforge.launch import modal_image
from ruleforge.launch.backends import (EXPIRED_CALL_RESULT, MISSING_CALL_ID, MODAL_ENDED_DIRNAME,
                                       MODAL_MAX_TIMEOUT_MIN, RETIRED_RECORD, ModalBackend, backend_for)
from ruleforge.launch.cli import main
from ruleforge.launch.environment import LaunchError
from ruleforge.launch.jobs import JobSpec, Resources
from ruleforge.launch.records import STOP_FNAME, LaunchRecord

REPO = Path(__file__).resolve().parents[1]
#: The Python these tests run on, which a test checkout's commit names: a launcher refuses containers on another.
PYTHON = "{}.{}".format(*sys.version_info[:2])


class FakeImage:
    """An image as the steps that made it, each `(method, args, kwargs)`; a step Modal's images do not have is none
    of its."""

    STEPS = ("add_local_dir", "add_local_file", "apt_install", "env", "pip_install", "run_commands", "uv_sync")

    def __init__(self, steps=()):
        self.steps = list(steps)

    def __getattr__(self, name):
        if name not in self.STEPS:
            raise AttributeError(name)
        return lambda *args, **kwargs: FakeImage([*self.steps, (name, args, kwargs)])

    def named(self, name):
        return [step for step in self.steps if step[0] == name]


class FakeCall:
    """A call that answers `result`: a value `get` returns, or an exception it raises."""

    def __init__(self, object_id, result=None, status="PENDING"):
        self.object_id, self.result, self.status = object_id, result, status
        self.cancelled, self.cancel_fails = [], None

    def get(self, timeout=None):
        assert timeout == 0
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result

    def get_call_graph(self):
        if isinstance(self.status, BaseException):
            raise self.status
        return [types.SimpleNamespace(status=types.SimpleNamespace(name=self.status))]

    def cancel(self, terminate_containers=False):
        if self.cancel_fails is not None:
            raise self.cancel_fails
        self.cancelled.append(terminate_containers)


class FakeFunction:
    def __init__(self, modal, options, body):
        self.modal, self.options, self.body = modal, options, body

    def spawn(self, *args):
        if self.modal.spawn_fails_at == len(self.modal.spawned):
            raise self.modal.spawn_failure
        call = FakeCall(f"fc-{len(self.modal.spawned)}")
        self.modal.spawned.append((self.options["name"], args))
        self.modal.calls[call.object_id] = call
        return call


class FakeApp:
    def __init__(self, modal, name):
        self.modal, self.name, self.app_id, self.functions, self.runs = modal, name, "ap-1", [], []
        modal.apps.append(self)

    def function(self, **options):
        def wrap(body):
            self.functions.append(FakeFunction(self.modal, options, body))
            return self.functions[-1]
        return wrap

    def run(self, detach=False):
        app = self

        class Running:
            def __enter__(self):
                app.runs.append({"detach": detach, "open": True})

            def __exit__(self, kind, *error):
                app.runs[-1]["open"] = False
                return kind is KeyboardInterrupt  # as Modal's does: an interrupted block ends without a word

        return Running()


class FakeVolume:
    """A volume holding `files` (path to bytes) and `others` (path to an entry type's name); one made by name is not
    known to Modal until it is asked for."""

    def __init__(self, modal, name, *, create=False, version=None):
        self.modal, self.name, self.create, self.version = modal, name, create, version

    @property
    def object_id(self):
        return f"vo-{self.name}"

    def hydrate(self):
        if self.name not in self.modal.existing:
            if not self.create:
                raise self.modal.exception.NotFoundError(self.name)
            self.modal.existing[self.name] = self.version
        return self

    def listdir(self, path, recursive=False):
        self.modal.listed.append((path, recursive))
        if self.modal.listing_fails is not None:
            raise self.modal.listing_fails
        kinds = self.modal.volume.FileEntryType
        held = {**{name: kinds.FILE for name in self.modal.files},
                **{name: kinds[kind] for name, kind in self.modal.others.items()}}
        found = [types.SimpleNamespace(path=name, type=kind) for name, kind in sorted(held.items())
                 if name == path or name.startswith(f"{path}/") or name in self.modal.listed_outside]
        if not found:
            raise self.modal.exception.NotFoundError(path)
        return found

    def read_file_into_fileobj(self, path, handle):
        if path in self.modal.unreadable:
            handle.write(b"half")
            raise OSError("the connection dropped")
        handle.write(self.modal.files[path])


def fake_modal():
    """A stand-in for the `modal` package that records what a backend asks of it."""

    class Error(Exception):
        pass

    errors = {name: type(name, (Error,), {}) for name in (
        "ExecutionError", "FunctionTimeoutError", "InternalFailure", "NotFoundError", "OutputExpiredError",
        "RemoteError")}
    modal = types.SimpleNamespace(
        apps=[], spawned=[], calls={}, spawn_fails_at=None, spawn_failure=RuntimeError("Modal did not answer"),
        files={}, others={}, listed_outside=(), unreadable=(), listing_fails=None, listed=[], volumes=[], secrets=[],
        existing={"ruleforge-results": 1},
        exception=types.SimpleNamespace(Error=Error, **errors),
        volume=types.SimpleNamespace(FileEntryType=enum.IntEnum("FileEntryType", "FILE DIRECTORY SYMLINK")),
    )
    modal.Image = types.SimpleNamespace(
        debian_slim=lambda **kwargs: FakeImage([("debian_slim", (), kwargs)]))
    modal.App = lambda name: FakeApp(modal, name)

    def volume_from_name(name, create_if_missing=False, version=None):
        modal.volumes.append((name, create_if_missing, version))
        return FakeVolume(modal, name, create=create_if_missing, version=version)

    def volume_from_id(volume_id):
        modal.volumes.append(volume_id)
        return FakeVolume(modal, volume_id.removeprefix("vo-"))

    def from_id(call_id):
        if call_id not in modal.calls:
            raise ConnectionError("Modal is not reachable")
        return modal.calls[call_id]

    def from_local_environ(names):
        modal.secrets.append(list(names))
        return ("secret", tuple(names))

    modal.Volume = types.SimpleNamespace(from_name=volume_from_name, from_id=volume_from_id)
    modal.FunctionCall = types.SimpleNamespace(from_id=from_id)
    modal.Secret = types.SimpleNamespace(from_local_environ=from_local_environ)
    return modal


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                          check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    """A git checkout with one commit, a Python version and a lock; no Prime Agent and no volume is named."""
    for name in ("RULEFORGE_PRIME_AGENT_DIR", "RULEFORGE_PRIME_AGENT_KERNEL_VENV", "RULEFORGE_MODAL_VOLUME"):
        monkeypatch.delenv(name, raising=False)
    repo = tmp_path / "checkout"
    (repo / "src").mkdir(parents=True)
    (repo / ".python-version").write_text(f"{PYTHON}\n")
    (repo / "pyproject.toml").write_text("[project]\nname = 'x'\n")
    (repo / "uv.lock").write_text("version = 1\n")
    (repo / "src" / "code.py").write_text("committed = True\n")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "first")
    return repo


def _spec(job_id="j", **overrides) -> JobSpec:
    fields = {"argv": ("python", "x.py"), "resources": Resources("cpu", cpus=2, mem_gb=8, timeout_min=30), **overrides}
    return JobSpec(job_id, "job", 0, fields.pop("argv"), fields.pop("resources"), **fields)


def _record(tmp_path: Path, backend: ModalBackend, specs, *, state="submitted") -> LaunchRecord:
    specs = [backend.prepare(spec) for spec in specs]
    jobs = [{**spec.to_json(), "request": request} for spec, request in zip(specs, backend.render(specs))]
    commit = _git(backend.repo, "rev-parse", "HEAD")
    record = LaunchRecord.create(tmp_path / "launches" / "L1", {
        "launch_id": "L1", "backend": backend.name, "code": {"commit": commit, "dirty": False}, "jobs": jobs})
    # as a launch that started its jobs records them: the app and the volume by their ids
    record.data.update(state=state, modal={"app_id": "ap-1", "volume_id": "vo-ruleforge-results"})
    record.save()
    return record


def _backend(checkout, modal=None, secrets=(), echo=None):
    said = [] if echo is None else echo
    return ModalBackend(checkout, {"secrets": list(secrets)}, modal=modal or fake_modal(), echo=said.append)


def test_a_modal_request_is_the_command_in_the_containers_checkout_with_what_it_asks_of_modal(checkout, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-not-recorded")
    backend = _backend(checkout, secrets=["OPENAI_API_KEY"])
    spec = backend.prepare(_spec(argv=("python", "x.py", "--out", "{artifact_root}/sweep"), workdir="src",
                                 env=("WANDB_GROUP=g", "A=1")))
    [request] = backend.render([spec])
    assert request == {
        "argv": ["python", "x.py", "--out", "/root/repo/experiments/results/sweep"], "cwd": "/root/repo/src",
        "env": {"WANDB_MODE": "offline", "WANDB_GROUP": "g", "A": "1"},
        "modal": {"cpu": 2, "memory_mb": 8192, "timeout_s": 1800, "volume": "ruleforge-results",
                  "secrets": ["OPENAI_API_KEY"]},
        "image": {"python": PYTHON, "extras": ["providers", "wandb"],
                  "apt": ["git", "util-linux", "procps", "ca-certificates"], "prime_agent": None},
    }
    assert "sk-not-recorded" not in json.dumps(request)


def test_a_container_logs_to_wandb_offline_unless_it_is_given_the_key_or_exports_a_mode(checkout, monkeypatch):
    monkeypatch.setenv("WANDB_API_KEY", "k")
    assert "WANDB_MODE" not in _backend(checkout, secrets=["WANDB_API_KEY"]).render([_spec()])[0]["env"]
    [request] = _backend(checkout).render([_spec(env=("WANDB_MODE=disabled",))])
    assert request["env"] == {"WANDB_MODE": "disabled"}


def test_the_volume_is_the_one_its_variable_names(checkout, monkeypatch):
    monkeypatch.setenv("RULEFORGE_MODAL_VOLUME", "mine")
    assert _backend(checkout).render([_spec()])[0]["modal"]["volume"] == "mine"


@pytest.mark.parametrize(("spec", "message"), [
    (_spec(resources=Resources("gpu", cpus=2, gpus=1, mem_gb=8, timeout_min=30)), "the modal backend runs CPU jobs"),
    (_spec(resources=Resources("cpu", cpus=2, mem_gb=8, timeout_min=30, resumable=True)), "no requeue"),
    (_spec(depends_on=("other",)), "no dependency"),
    (_spec(resources=Resources("cpu", cpus=2, mem_gb=8, timeout_min=MODAL_MAX_TIMEOUT_MIN + 1)),
     "over the 1440 minutes Modal lets one call run"),
])
def test_a_job_modal_cannot_run_as_asked_is_refused_before_anything_is_built(checkout, spec, message):
    with pytest.raises(LaunchError, match=message):
        _backend(checkout).render([spec])


def test_a_container_has_no_weights_root(checkout):
    with pytest.raises(LaunchError, match="holds no weights root"):
        _backend(checkout).prepare(_spec(argv=("python", "x.py", "{model_root}/m")))


@pytest.mark.parametrize(("names", "message"), [
    (["UNSET_KEY"], "--secret UNSET_KEY: unset in this environment"),
    (["A_KEY", "A_KEY"], "--secret names A_KEY more than once"),
    (["not a name"], "not an environment variable name"),
    (["PYTHONPATH"], "the launcher owns that variable"),
    (["A_KEY=sk-pasted"], "--secret takes the name of a variable this environment holds"),
])
def test_a_secret_is_a_variable_set_here_named_once(checkout, monkeypatch, names, message):
    monkeypatch.setenv("A_KEY", "v")
    monkeypatch.setenv("PYTHONPATH", "p")
    with pytest.raises(LaunchError, match=message) as refused:
        _backend(checkout, secrets=names).render([_spec()])
    assert "sk-pasted" not in str(refused.value)  # a value given where a name belongs is not repeated


def test_an_image_is_built_on_the_python_the_commit_names_whatever_the_working_copy_does(checkout):
    (checkout / ".python-version").write_text("2.7\n")
    assert _backend(checkout).render([_spec()])[0]["image"]["python"] == PYTHON


def test_a_commit_on_another_python_than_the_launchers_is_refused(checkout):
    """A job's command is sent to its container as compiled code, which another Python does not read."""
    (checkout / ".python-version").write_text("2.7\n")
    _git(checkout, "commit", "-q", "-am", "an older interpreter")
    with pytest.raises(LaunchError, match=f"containers run Python 2.7 and this launcher Python {PYTHON}"):
        _backend(checkout).render([_spec()])


def test_a_commit_must_name_its_python(checkout):
    (checkout / ".python-version").write_text("pypy\n")
    _git(checkout, "commit", "-q", "-am", "another interpreter")
    with pytest.raises(LaunchError, match="the commit's .python-version: 'pypy' is not a Python version"):
        _backend(checkout).render([_spec()])
    _git(checkout, "rm", "-q", ".python-version")
    _git(checkout, "commit", "-q", "-m", "none")
    with pytest.raises(LaunchError, match="the commit holds no .python-version"):
        _backend(checkout).render([_spec()])


def test_a_launch_whose_checkout_moved_to_another_python_while_it_was_made_is_refused(checkout, tmp_path):
    modal = fake_modal()
    backend = _backend(checkout, modal)
    record = _record(tmp_path, backend, [_spec()])
    record.jobs[0]["request"]["image"]["python"] = "2.7"
    with pytest.raises(LaunchError, match=f"names Python {PYTHON} and its record 2.7"):
        backend.submit(record)
    assert modal.spawned == []


@pytest.mark.parametrize(("outputs", "message"), [
    ((("sweep/L/0",), ("sweep/L/0",)), "b writes sweep/L/0 and a writes sweep/L/0"),
    ((("sweep/L",), ("sweep/L/1",)), "b writes sweep/L/1 and a writes sweep/L"),
    ((("sweep/L/0/logs",), ("sweep/L/0",)), "b writes sweep/L/0 and a writes sweep/L/0/logs"),
])
def test_two_jobs_of_a_launch_writing_one_place_on_the_volume_are_refused(checkout, outputs, message):
    with pytest.raises(LaunchError, match=f"{message}: each job of a launch writes a directory of its own"):
        _backend(checkout).render([_spec("a", outputs=outputs[0]), _spec("b", outputs=outputs[1])])


def test_a_job_may_not_declare_the_launchers_own_place_on_the_volume_as_its_output(checkout):
    with pytest.raises(LaunchError, match="--output .ruleforge-modal/L1 is where the launcher marks"):
        _backend(checkout).render([_spec(outputs=(".ruleforge-modal/L1",))])


def test_jobs_writing_places_apart_and_a_job_writing_two_of_its_own_are_taken(checkout):
    specs = [_spec("a", outputs=("sweep/L1", "sweep/L1/extra")), _spec("b", outputs=("sweep/L10",))]
    assert len(_backend(checkout).render(specs)) == 2


def test_the_containers_checkout_is_the_commit_alone_whatever_the_working_copy_holds(checkout, tmp_path):
    commit = _git(checkout, "rev-parse", "HEAD")
    (checkout / "src" / "code.py").write_text("committed = False\n")
    (checkout / "untracked.txt").write_text("not committed\n")
    tree = modal_image.export_commit(checkout, commit, tmp_path / "tree", run=subprocess.run)
    assert (tree / "src" / "code.py").read_text() == "committed = True\n" and not (tree / "untracked.txt").exists()
    assert _git(tree, "rev-parse", "HEAD") == commit and _git(tree, "status", "--porcelain") == ""
    assert _git(tree, "rev-list", "--count", "HEAD") == "1"
    # an image keeps no empty directory, and git reads no checkout without refs/: the branch keeps a file there
    assert (tree / ".git" / "refs" / "heads" / modal_image.CHECKOUT_BRANCH).read_text().strip() == commit


def test_a_commit_the_checkout_does_not_hold_is_refused(checkout, tmp_path):
    with pytest.raises(LaunchError, match=r"fetch -q --depth 1 .* failed"):
        modal_image.export_commit(checkout, "0" * 40, tmp_path / "tree", run=subprocess.run)


def test_a_launch_builds_one_image_and_starts_one_detached_call_per_job(checkout, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-not-recorded")
    modal, said = fake_modal(), []
    backend = _backend(checkout, modal, secrets=["OPENAI_API_KEY"], echo=said)
    record = _record(tmp_path, backend, [_spec("j-0", argv=("python", "x.py", "seed=1"), env=("A=1",)),
                                         _spec("j-1", argv=("python", "x.py", "seed=2"))], state="submitting")
    backend.submit(record)
    [app] = modal.apps
    assert app.name == "ruleforge-L1" and app.runs == [{"detach": True, "open": False}]
    [function] = app.functions  # the jobs ask for the same machine: one function
    options = dict(function.options)
    image = options.pop("image")
    assert options == {"name": "job-0", "serialized": True, "cpu": 2, "memory": 8192, "timeout": 1800,
                       "nonpreemptible": True, "single_use_containers": True,
                       "volumes": {"/root/repo/experiments/results": options["volumes"][
                           "/root/repo/experiments/results"]}, "secrets": [("secret", ("OPENAI_API_KEY",))]}
    assert options["volumes"]["/root/repo/experiments/results"].object_id == "vo-ruleforge-results"
    assert modal.volumes == [("ruleforge-results", False, None)] and modal.secrets == [["OPENAI_API_KEY"]]
    assert [step[0] for step in image.steps] == ["debian_slim", "apt_install", "uv_sync", "env", "add_local_dir"]
    assert image.named("debian_slim")[0][2] == {"python_version": PYTHON}
    assert image.named("uv_sync")[0][2] == {"extras": ["providers", "wandb"], "extra_options": "--no-default-groups"}
    assert image.named("env")[0][1] == ({"PYTHONPATH": "/root/repo/src", "PYTHONUNBUFFERED": "1",
                                         "RULEFORGE_ARTIFACT_ROOT": "/root/repo/experiments/results"},)
    assert image.named("add_local_dir")[0][2] == {"remote_path": "/root/repo", "copy": True}
    started = "/root/repo/experiments/results/.ruleforge-modal/L1"
    assert modal.spawned == [
        ("job-0", (["python", "x.py", "seed=1"], "/root/repo", {"WANDB_MODE": "offline", "A": "1"},
                   "vo-ruleforge-results", f"{started}/j-0.started")),
        ("job-0", (["python", "x.py", "seed=2"], "/root/repo", {"WANDB_MODE": "offline"},
                   "vo-ruleforge-results", f"{started}/j-1.started"))]
    assert record.refresh().runs == [{"job_id": "j-0", "app_id": "ap-1", "call_id": "fc-0"},
                                     {"job_id": "j-1", "app_id": "ap-1", "call_id": "fc-1"}]
    assert record.data["modal"] == {"app_id": "ap-1", "volume_id": "vo-ruleforge-results"}
    assert said[-2:] == ["== j-0: Modal call fc-0 in app ap-1", "== j-1: Modal call fc-1 in app ap-1"]
    assert "sk-not-recorded" not in record.path.read_text()


def test_a_volume_no_one_made_is_made_of_the_version_many_jobs_may_write(checkout, tmp_path, monkeypatch):
    monkeypatch.setenv("RULEFORGE_MODAL_VOLUME", "sweep")
    modal, said = fake_modal(), []
    backend = _backend(checkout, modal, echo=said)
    record = _record(tmp_path, backend, [_spec()])
    backend.submit(record)
    assert modal.volumes == [("sweep", False, None), ("sweep", True, 2)] and modal.existing["sweep"] == 2
    assert said[0] == "== making the Modal volume sweep (version 2)"
    assert record.refresh().data["modal"]["volume_id"] == "vo-sweep"


def test_an_interrupted_launch_says_which_jobs_it_named_no_call_for(checkout, tmp_path):
    """Modal ends an interrupted app's block without raising: the launch must not read as submitted whole."""
    modal = fake_modal()
    modal.spawn_fails_at, modal.spawn_failure = 1, KeyboardInterrupt()
    backend = _backend(checkout, modal)
    record = _record(tmp_path, backend, [_spec("j-0"), _spec("j-1"), _spec("j-2")], state="submitting")
    with pytest.raises(LaunchError, match="interrupted with no call named for j-1, j-2: .*modal app logs ap-1"):
        backend.submit(record)
    assert [run["call_id"] for run in record.refresh().runs] == ["fc-0", None]


def test_jobs_asking_for_different_machines_get_a_function_each(checkout, tmp_path):
    modal = fake_modal()
    backend = _backend(checkout, modal)
    big = Resources("cpu", cpus=8, mem_gb=32, timeout_min=60)
    backend.submit(_record(tmp_path, backend, [_spec("small"), _spec("big", resources=big), _spec("small-2")]))
    assert [(function.options["name"], function.options["cpu"]) for function in modal.apps[0].functions] == [
        ("job-0", 2), ("job-1", 8)]
    assert [name for name, _ in modal.spawned] == ["job-0", "job-1", "job-0"]


def test_a_call_modal_was_asked_for_and_never_named_is_never_read_as_not_launched(checkout, tmp_path):
    modal = fake_modal()
    modal.spawn_fails_at = 1
    backend = _backend(checkout, modal)
    record = _record(tmp_path, backend, [_spec("j-0"), _spec("j-1"), _spec("j-2")], state="submitting")
    with pytest.raises(RuntimeError, match="Modal did not answer"):
        backend.submit(record)
    assert [run["call_id"] for run in record.refresh().runs] == ["fc-0", None] and not modal.apps[0].runs[0]["open"]
    modal.calls["fc-0"].result = TimeoutError()
    assert backend.states(record) == {"j-0": {"state": "running"}, "j-1": {"state": "submitting"},
                                      "j-2": {"state": "submitting"}}
    record.finish(RuntimeError("Modal did not answer"))
    assert backend.states(record)["j-1"] == {"state": "unknown", "error": MISSING_CALL_ID}
    assert backend.states(record)["j-2"] == {"state": "not-launched"}
    with pytest.raises(LaunchError, match="modal app stop.*--ignore-launch L1"):
        backend.stop(record, record.run_for("j-1"))


def test_a_stop_during_a_launch_starts_no_later_call(checkout, tmp_path):
    modal = fake_modal()
    backend = _backend(checkout, modal)
    record = _record(tmp_path, backend, [_spec("j-0")], state="submitting")
    (record.directory / STOP_FNAME).write_text("[]")
    with pytest.raises(LaunchError, match="a stop of L1 was requested"):
        backend.submit(record)
    assert modal.spawned == [] and record.refresh().runs == []


def _running(checkout, tmp_path, result, status="PENDING"):
    modal = fake_modal()
    backend = _backend(checkout, modal)
    record = _record(tmp_path, backend, [_spec()])
    record.add_run({"job_id": "j", "app_id": "ap-1", "call_id": "fc-9"})
    modal.calls["fc-9"] = FakeCall("fc-9", result, status)
    return modal, backend, record


@pytest.mark.parametrize(("code", "state"), [(0, {"state": "succeeded", "exit_code": 0}),
                                             (3, {"state": "failed", "exit_code": 3})])
def test_a_calls_exit_status_is_its_runs_state(checkout, tmp_path, code, state):
    modal, backend, record = _running(checkout, tmp_path, TimeoutError())
    assert backend.states(record) == {"j": {"state": "running"}}
    modal.calls["fc-9"].result = code
    assert backend.states(record) == {"j": state}


def test_a_call_modal_started_again_did_not_run_twice_and_failed(checkout, tmp_path):
    _, backend, record = _running(checkout, tmp_path, modal_image.STARTED_TWICE)
    assert backend.states(record) == {"j": {
        "state": "failed", "error": "Modal started the call again after its container ended, and the job did not run "
                                    "twice: what its first start wrote is on the volume"}}


def test_a_run_the_retired_modal_runner_recorded_is_not_read_as_one_of_this_backends(checkout, tmp_path):
    backend = _backend(checkout)
    record = _record(tmp_path, backend, [_spec()])
    record.add_run({"job_id": "j", "run_id": "ap-old"})
    assert backend.states(record) == {"j": {"state": "unknown", "error": RETIRED_RECORD}}
    with pytest.raises(LaunchError, match="recorded by the retired Modal runner"):
        backend.stop(record, record.run_for("j"))


def test_how_a_call_ended_is_kept_once_read_since_modal_forgets(checkout, tmp_path, artifacts):
    modal, backend, record = _running(checkout, tmp_path, TimeoutError())
    backend.states(record)
    assert not (record.directory / MODAL_ENDED_DIRNAME).exists()  # a running call is asked about again
    modal.calls["fc-9"].result = 0
    assert backend.states(record) == {"j": {"state": "succeeded", "exit_code": 0}}
    assert json.loads((record.directory / MODAL_ENDED_DIRNAME / "j.json").read_text()) == {
        "call_id": "fc-9", "ended": {"state": "succeeded", "exit_code": 0}}
    modal.calls["fc-9"].result = modal.exception.OutputExpiredError()
    assert backend.states(record) == {"j": {"state": "succeeded", "exit_code": 0}}
    del modal.calls["fc-9"]
    assert backend.states(record) == {"j": {"state": "succeeded", "exit_code": 0}}


def test_a_kept_ending_that_is_no_ending_is_not_believed(checkout, tmp_path, artifacts):
    _, backend, record = _running(checkout, tmp_path, TimeoutError())
    (record.directory / MODAL_ENDED_DIRNAME).mkdir()
    ended = {"state": "succeeded", "exit_code": 0}
    for text in ("not json", json.dumps(["succeeded"]), json.dumps(ended),
                 json.dumps({"call_id": "fc-9", "ended": {"state": "running"}}),
                 json.dumps({"call_id": "fc-another", "ended": ended})):
        (record.directory / MODAL_ENDED_DIRNAME / "j.json").write_text(text)
        assert backend.states(record) == {"j": {"state": "running"}}


def test_an_ending_is_kept_in_a_directory_of_the_records_own_never_through_a_link(checkout, tmp_path, artifacts):
    modal, backend, record = _running(checkout, tmp_path, 0)
    outside = tmp_path / "outside"
    outside.mkdir()
    (record.directory / MODAL_ENDED_DIRNAME).symlink_to(outside)
    assert backend.states(record) == {"j": {"state": "succeeded", "exit_code": 0}}
    assert list(outside.iterdir()) == []
    (outside / "j.json").write_text(json.dumps({"call_id": "fc-9", "ended": {"state": "failed", "exit_code": 1}}))
    assert backend.states(record) == {"j": {"state": "succeeded", "exit_code": 0}}  # nor read through one


def test_a_record_that_cannot_be_written_still_answers_from_modal(checkout, tmp_path, artifacts):
    _, backend, record = _running(checkout, tmp_path, 0)
    (record.directory / MODAL_ENDED_DIRNAME).write_text("a file where the directory would be\n")
    assert backend.states(record) == {"j": {"state": "succeeded", "exit_code": 0}}


@pytest.mark.parametrize(("status", "state"), [("TERMINATED", "stopped"), ("FAILURE", "failed"),
                                               ("INIT_FAILURE", "failed"), ("TIMEOUT", "failed")])
def test_a_call_that_raised_ended_the_way_its_status_says(checkout, tmp_path, status, state):
    modal, backend, record = _running(checkout, tmp_path, None, status)
    modal.calls["fc-9"].result = modal.exception.RemoteError("Function call was cancelled by user or a failure.")
    assert backend.states(record) == {"j": {
        "state": state, "error": "RemoteError: Function call was cancelled by user or a failure."}}


def test_a_call_over_its_limit_failed(checkout, tmp_path):
    modal, backend, record = _running(checkout, tmp_path, None)
    modal.calls["fc-9"].result = modal.exception.FunctionTimeoutError("hit its timeout of 60s")
    assert backend.states(record) == {"j": {"state": "failed",
                                            "error": "it reached its time limit (hit its timeout of 60s)"}}


@pytest.mark.parametrize("status", ["PENDING", ConnectionError("no graph")])
@pytest.mark.parametrize("kind", ["RemoteError", "ExecutionError"])
def test_an_error_only_an_ended_call_raises_says_it_failed_and_is_asked_again_while_modal_gives_no_status(
        checkout, tmp_path, artifacts, kind, status):
    modal, backend, record = _running(checkout, tmp_path, None, status)
    modal.calls["fc-9"].result = getattr(modal.exception, kind)("the container ended")
    assert backend.states(record) == {"j": {"state": "failed", "error": f"{kind}: the container ended"}}
    assert not (record.directory / MODAL_ENDED_DIRNAME).exists()  # not kept: Modal may yet say it was stopped
    modal.calls["fc-9"].status = "TERMINATED"
    assert backend.states(record) == {"j": {"state": "stopped", "error": f"{kind}: the container ended"}}
    assert (record.directory / MODAL_ENDED_DIRNAME / "j.json").is_file()


def test_a_fault_of_modals_own_that_it_may_yet_get_over_is_unknown(checkout, tmp_path):
    modal, backend, record = _running(checkout, tmp_path, None)
    modal.calls["fc-9"].result = modal.exception.InternalFailure("a worker was lost")
    assert backend.states(record) == {"j": {
        "state": "unknown", "error": "Modal could not be asked (InternalFailure: a worker was lost)"}}


@pytest.mark.parametrize(("result", "status", "error"), [
    (RuntimeError("the network is down"), "PENDING", "Modal could not be asked (RuntimeError: the network is down)"),
    (RuntimeError("odd"), ConnectionError("gone"), "Modal could not be asked (RuntimeError: odd)"),
    (True, "SUCCESS", "the call answered True, which is no exit status"),
    ("done", "SUCCESS", "the call answered 'done', which is no exit status"),
])
def test_a_run_modal_cannot_say_ended_is_unknown_never_ended(checkout, tmp_path, result, status, error):
    """A network fault while asking must not read as a failed run: a later launch would write over a live one."""
    _, backend, record = _running(checkout, tmp_path, result, status)
    assert backend.states(record) == {"j": {"state": "unknown", "error": error}}


def test_a_result_modal_no_longer_holds_and_a_call_it_cannot_find_are_unknown(checkout, tmp_path):
    modal, backend, record = _running(checkout, tmp_path, None)
    modal.calls["fc-9"].result = modal.exception.OutputExpiredError()
    assert backend.states(record) == {"j": {"state": "unknown", "error": EXPIRED_CALL_RESULT}}
    del modal.calls["fc-9"]
    assert backend.states(record) == {"j": {
        "state": "unknown", "error": "Modal could not be asked (ConnectionError: Modal is not reachable)"}}


def test_a_stop_cancels_the_call_and_ends_its_container(checkout, tmp_path):
    modal, backend, record = _running(checkout, tmp_path, TimeoutError())
    assert backend.stop(record, record.run_for("j")) == {"call_id": "fc-9", "requested": True}
    assert modal.calls["fc-9"].cancelled == [True]
    modal.calls["fc-9"].cancel_fails = RuntimeError("no such call")
    with pytest.raises(LaunchError, match="cancelling Modal call fc-9 failed .RuntimeError: no such call"):
        backend.stop(record, record.run_for("j"))


@pytest.fixture
def artifacts(tmp_path, monkeypatch):
    root = tmp_path / "artifacts"
    root.mkdir()
    monkeypatch.setenv("RULEFORGE_ARTIFACT_ROOT", str(root))
    return root


def test_a_pull_copies_the_volumes_regular_files_under_the_path_into_the_artifact_root(checkout, tmp_path, artifacts,
                                                                                    monkeypatch):
    modal, said = fake_modal(), []
    modal.files = {"sweep/L1/0/trainer.log": b"log\n", "sweep/L1/0/episode_0/rules.jsonl": b"{}\n",
                   "sweep/L1/1/trainer.log": b"other member\n", "sweep/L10/0/trainer.log": b"another launch\n"}
    modal.others = {"sweep/L1/0/episode_0": "DIRECTORY", "sweep/L1/0/link": "SYMLINK"}
    backend = _backend(checkout, modal, echo=said)
    record = _record(tmp_path, backend, [_spec()])
    (artifacts / "sweep" / "L1" / "0").mkdir(parents=True)
    (artifacts / "sweep" / "L1" / "0" / "trainer.log").write_text("an earlier pull\n")
    backend.pull(record, "sweep/L1/0")
    found = {path.relative_to(artifacts).as_posix(): path.read_bytes()
             for path in artifacts.rglob("*") if path.is_file()}
    assert found == {"sweep/L1/0/trainer.log": b"log\n", "sweep/L1/0/episode_0/rules.jsonl": b"{}\n"}
    assert said == ["== pulled 2 file(s) of sweep/L1/0 from the volume"]
    assert modal.volumes == ["vo-ruleforge-results"] and modal.listed == [("sweep/L1/0", True)]
    (artifacts / "sweep" / "L1" / "0" / "left-here.txt").write_text("not on the volume\n")
    monkeypatch.setenv("RULEFORGE_MODAL_VOLUME", "another")
    backend.pull(record, "sweep/L1/0")
    assert modal.volumes[-1] == "vo-ruleforge-results"  # by the id its launch recorded, whatever the name names now
    assert (artifacts / "sweep" / "L1" / "0" / "left-here.txt").exists()
    assert oct((artifacts / "sweep" / "L1" / "0" / "trainer.log").stat().st_mode & 0o777) == oct(
        (artifacts / "sweep" / "L1" / "0" / "left-here.txt").stat().st_mode & 0o777)


def test_a_pull_that_fails_part_way_leaves_no_half_written_file(checkout, tmp_path, artifacts):
    modal = fake_modal()
    modal.files, modal.unreadable = {"out/a.txt": b"whole\n", "out/b.txt": b"whole\n"}, ("out/b.txt",)
    backend = _backend(checkout, modal)
    (artifacts / "out").mkdir()
    (artifacts / "out" / "b.txt").write_text("kept\n")
    with pytest.raises(OSError, match="the connection dropped"):
        backend.pull(_record(tmp_path, backend, [_spec()]), "out")
    assert sorted(path.name for path in (artifacts / "out").iterdir()) == ["a.txt", "b.txt"]
    assert (artifacts / "out" / "b.txt").read_text() == "kept\n"


def test_a_pull_writes_through_no_link_left_under_the_artifact_root(checkout, tmp_path, artifacts):
    modal = fake_modal()
    modal.files = {"out/run/a.txt": b"pulled\n"}
    backend = _backend(checkout, modal)
    record = _record(tmp_path, backend, [_spec()])
    outside = tmp_path / "outside"
    outside.mkdir()
    (artifacts / "out").mkdir()
    (artifacts / "out" / "run").symlink_to(outside)
    with pytest.raises(LaunchError, match="symlink"):
        backend.pull(record, "out/run")
    with pytest.raises(LaunchError, match="link"):
        backend.pull(record, "out")
    assert list(outside.iterdir()) == []
    (artifacts / "out" / "run").unlink()
    (artifacts / "out" / "run").mkdir()
    (artifacts / "out" / "run" / "a.txt").symlink_to(outside / "a.txt")  # where the file goes: the link is refused too
    with pytest.raises(LaunchError, match="link"):
        backend.pull(record, "out/run")
    assert list(outside.iterdir()) == []


def test_a_pull_makes_and_enters_no_directory_through_a_link_above_its_path(checkout, tmp_path, artifacts):
    modal = fake_modal()
    modal.files = {"linked/run/deep/a.txt": b"pulled\n"}
    backend = _backend(checkout, modal)
    record = _record(tmp_path, backend, [_spec()])
    outside = tmp_path / "outside"
    outside.mkdir()
    (artifacts / "linked").symlink_to(outside)
    with pytest.raises(LaunchError, match="linked/run/deep under .* is no chain of directories a pull may write"):
        backend.pull(record, "linked/run")
    assert list(outside.iterdir()) == []  # not so much as a directory
    (artifacts / "linked").unlink()
    (artifacts / "linked").write_text("a file where a directory would be\n")
    with pytest.raises(LaunchError, match="replaces no file with a directory"):
        backend.pull(record, "linked/run")


def test_a_pull_for_a_launch_that_recorded_no_volume_is_refused(checkout, tmp_path, artifacts):
    """A volume's name may name another volume by now: nothing is read by it."""
    modal = fake_modal()
    modal.files = {"out/a.txt": b"another volume's\n"}
    backend = _backend(checkout, modal)
    record = _record(tmp_path, backend, [_spec()])
    del record.data["modal"]
    with pytest.raises(LaunchError, match="L1 recorded no volume"):
        backend.pull(record, "out")
    assert modal.volumes == [] and not (artifacts / "out").exists()


def test_a_pulled_file_may_have_a_name_as_long_as_a_name_may_be(checkout, tmp_path, artifacts):
    modal = fake_modal()
    name = "n" * 255
    modal.files = {f"out/{name}": b"whole\n"}
    backend = _backend(checkout, modal)
    backend.pull(_record(tmp_path, backend, [_spec()]), "out")
    assert [path.name for path in (artifacts / "out").iterdir()] == [name]


def test_a_pull_of_a_path_that_holds_no_file_is_refused(checkout, tmp_path, artifacts):
    """A job that succeeded and wrote elsewhere must not read as pulled."""
    modal = fake_modal()
    modal.others = {"sweep/L1/0": "DIRECTORY", "sweep/L1/0/link": "SYMLINK"}
    backend = _backend(checkout, modal)
    with pytest.raises(LaunchError, match="the volume ruleforge-results .vo-ruleforge-results. holds no file under "
                                          "sweep/L1/0"):
        backend.pull(_record(tmp_path, backend, [_spec()]), "sweep/L1/0")
    assert not (artifacts / "sweep").exists()


def test_a_fault_of_modals_while_pulling_is_a_refusal_of_that_path(checkout, tmp_path, artifacts):
    modal = fake_modal()
    modal.listing_fails = modal.exception.Error("the token expired")
    backend = _backend(checkout, modal)
    record = _record(tmp_path, backend, [_spec()])
    with pytest.raises(LaunchError, match="reading out from the volume ruleforge-results .* failed .Error: the token"):
        backend.pull(record, "out")
    with pytest.raises(LaunchError, match="the volume ruleforge-results could not be asked for out .Error: the token"):
        backend.exists("out")


def test_a_pull_refuses_a_path_the_volume_does_not_hold_and_a_listing_outside_it(checkout, tmp_path, artifacts):
    modal = fake_modal()
    backend = _backend(checkout, modal)
    record = _record(tmp_path, backend, [_spec()])
    with pytest.raises(LaunchError, match="the volume ruleforge-results .* holds no sweep/none"):
        backend.pull(record, "sweep/none")
    modal.files = {"sweep/L1/a": b"a", "elsewhere/b": b"b", "../up": b"c"}
    modal.listed_outside = ("elsewhere/b",)
    with pytest.raises(LaunchError, match="the volume listed elsewhere/b under sweep/L1"):
        backend.pull(record, "sweep/L1")
    modal.listed_outside = ("../up",)
    with pytest.raises(ValueError, match="must name a path below the root"):
        backend.pull(record, "sweep/L1")
    assert not (artifacts.parent / "up").exists() and not (artifacts / "elsewhere").exists()


def test_a_path_exists_where_the_volume_holds_it(checkout, artifacts):
    modal = fake_modal()
    modal.files = {"training/run/checkpoint-100/model.bin": b"w"}
    backend = _backend(checkout, modal)
    assert backend.exists("training/run/checkpoint-100") and backend.exists("artifact://training/run")
    assert not backend.exists("training/run/checkpoint-200")


def test_the_modal_backend_asks_for_the_package_it_lacks(checkout, monkeypatch):
    monkeypatch.setitem(sys.modules, "modal", None)
    backend = backend_for("modal", checkout)
    assert backend.render([_spec()])[0]["modal"]["cpu"] == 2  # rendering, and so a dry run, needs no package
    with pytest.raises(LaunchError, match="needs the Modal client.*uv run --no-sync --with modal"):
        backend.client()


def _kernel(tmp_path: Path, release: Path, *, version="version_info = 3.11.13\n") -> Path:
    """A Python environment holding two pinned distributions, the release's runtime and two of its skills."""
    venv = tmp_path / "kernel-venv"
    packages = venv / "lib" / "python3.11" / "site-packages"
    packages.mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text(f"home = /somewhere/bin\n{version}")
    for name, release_version, origin in (
            ("Zebra", "2.0", None), ("anyio", "4.16.0", None),
            ("prime-agent-runtime", "0.1.0", {"url": f"file://{release}/prime-agent-runtime", "dir_info": {}}),
            ("refine", "0.1.0", {"url": f"file://{release}/skills/refine", "dir_info": {"editable": True}}),
            ("agent-message", "0.1.0", {"url": f"file://{release}/skills/agent-message", "dir_info": {}})):
        info = packages / f"{name.replace('-', '_')}-{release_version}.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {release_version}\n")
        if origin is not None:
            (info / "direct_url.json").write_text(json.dumps(origin))
    return venv


@pytest.fixture
def release(tmp_path, monkeypatch):
    root = tmp_path / "prime-agent-1.0"
    (root / "skills").mkdir(parents=True)
    (root / "prime-agent").write_text("#!/bin/sh\n")
    monkeypatch.setenv("RULEFORGE_PRIME_AGENT_DIR", str(root))
    monkeypatch.setenv("RULEFORGE_PRIME_AGENT_KERNEL_VENV", str(_kernel(tmp_path, root)))
    return root


def test_an_image_holds_prime_agent_as_this_machine_does(checkout, release):
    described = modal_image.image_config(checkout, run=subprocess.run)["prime_agent"]
    assert described == {"release": str(release), "digest": modal_image.tree_digest(release), "python": "3.11.13",
                         "pins": ["anyio==4.16.0", "Zebra==2.0"],
                         "skills": [{"name": "agent-message", "editable": False}, {"name": "refine", "editable": True}]}
    assert modal_image.container_env({"prime_agent": described}) == {
        "PYTHONPATH": "/root/repo/src", "PYTHONUNBUFFERED": "1",
        "RULEFORGE_ARTIFACT_ROOT": "/root/repo/experiments/results", "RULEFORGE_PRIME_AGENT_DIR": "/opt/prime-agent",
        "RULEFORGE_PRIME_AGENT_KERNEL_VENV": "/opt/prime-agent-state/kernel-venv"}
    bootstrap, pins, skills = modal_image.prime_agent_commands(described, "/opt/pins.txt")
    assert bootstrap == ("UV_PYTHON=3.11.13 PRIME_AGENT_KERNEL_VENV=/opt/prime-agent-state/kernel-venv "
                         "PRIME_AGENT_CODING_AGENT_DIR=/tmp/prime-agent-bootstrap DO_NOT_TRACK=1 "
                         "PRIME_AGENT_TELEMETRY=0 PI_SKIP_VERSION_CHECK=1 /opt/prime-agent/prime-agent "
                         "--prime-agent-bootstrap")
    assert pins == "uv pip install --python /opt/prime-agent-state/kernel-venv/bin/python -r /opt/pins.txt"
    assert skills == ("uv pip install --python /opt/prime-agent-state/kernel-venv/bin/python --no-deps "
                      "/opt/prime-agent/skills/agent-message -e /opt/prime-agent/skills/refine")


def test_an_image_with_prime_agent_copies_the_release_and_installs_its_pins(checkout, release, tmp_path):
    modal = fake_modal()
    backend = _backend(checkout, modal)
    backend.submit(_record(tmp_path, backend, [_spec()]))
    image = modal.apps[0].functions[0].options["image"]
    assert [step[0] for step in image.steps] == ["debian_slim", "apt_install", "pip_install", "add_local_dir",
                                                 "add_local_file", "env", "run_commands", "uv_sync", "env",
                                                 "add_local_dir"]
    assert image.named("add_local_dir")[0][1:] == ((str(release),), {"remote_path": "/opt/prime-agent", "copy": True})
    assert image.named("add_local_file")[0][1][1] == "/opt/prime-agent-pins.txt"
    assert len(image.named("run_commands")[0][1]) == 3
    assert image.named("env")[1][1][0]["RULEFORGE_PRIME_AGENT_DIR"] == "/opt/prime-agent"


def test_a_releases_digest_is_of_its_files_names_and_contents(release):
    first = modal_image.tree_digest(release)
    assert len(first) == 64 and modal_image.tree_digest(release) == first
    (release / "skills" / "empty").mkdir()
    assert modal_image.tree_digest(release) == first  # an image keeps no empty directory
    (release / "prime-agent").rename(release / "prime-agent-renamed")
    renamed = modal_image.tree_digest(release)
    (release / "prime-agent-renamed").write_text("#!/bin/sh\nexit 1\n")
    rewritten = modal_image.tree_digest(release)
    (release / "prime-agent-renamed").chmod(0o755)
    runnable = modal_image.tree_digest(release)
    (release / "prime-agent-renamed").chmod(0o744)
    assert len({first, renamed, rewritten, runnable, modal_image.tree_digest(release)}) == 5


def test_a_release_holding_a_link_or_changed_since_the_launch_recorded_it_is_refused(checkout, release, tmp_path):
    modal = fake_modal()
    backend = _backend(checkout, modal)
    record = _record(tmp_path, backend, [_spec()])
    (release / "skills" / "new.py").write_text("added = True\n")
    with pytest.raises(LaunchError, match="changed since the launch recorded it"):
        backend.submit(record)
    assert modal.spawned == []
    (release / "skills" / "keys").symlink_to(tmp_path)
    with pytest.raises(LaunchError, match="skills/keys is a link"):
        modal_image.prime_agent()


def test_a_release_without_its_environment_or_its_binary_is_refused(checkout, release, monkeypatch):
    monkeypatch.delenv("RULEFORGE_PRIME_AGENT_KERNEL_VENV")
    with pytest.raises(LaunchError, match="names a release and RULEFORGE_PRIME_AGENT_KERNEL_VENV no environment"):
        modal_image.prime_agent()
    monkeypatch.setenv("RULEFORGE_PRIME_AGENT_KERNEL_VENV", str(release / "nowhere"))
    with pytest.raises(LaunchError, match="pyvenv.cfg cannot be read"):
        modal_image.prime_agent()
    (release / "prime-agent").unlink()
    with pytest.raises(LaunchError, match="holds no prime-agent binary"):
        modal_image.prime_agent()


def test_an_environment_an_image_cannot_copy_is_refused(checkout, release, tmp_path, monkeypatch):
    elsewhere = tmp_path / "elsewhere"
    monkeypatch.setenv("RULEFORGE_PRIME_AGENT_KERNEL_VENV", str(_kernel(elsewhere, release, version="")))
    with pytest.raises(LaunchError, match="is not a Python environment an image can copy"):
        modal_image.prime_agent()
    venv = _kernel(tmp_path / "local", release)
    monkeypatch.setenv("RULEFORGE_PRIME_AGENT_KERNEL_VENV", str(venv))
    info = venv / "lib" / "python3.11" / "site-packages" / "mine-1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: mine\nVersion: 1.0\n")
    (info / "direct_url.json").write_text(json.dumps({"url": f"file://{tmp_path}/my-package", "dir_info": {}}))
    with pytest.raises(LaunchError, match="holds mine installed from .*my-package, which is outside"):
        modal_image.prime_agent()
    (info / "direct_url.json").write_text(json.dumps({"url": "git+https://example.com/mine.git"}))
    with pytest.raises(LaunchError, match="mine was installed from 'git\\+https://example.com/mine.git'"):
        modal_image.prime_agent()


#: A child that loads a container's entry point as Modal sends it (by value, with nothing of this package to import)
#: beside a stand-in for the Modal client a container holds, then runs the jobs given to it and prints each answer.
_CONTAINER = """
import json, pickle, sys, types
sys.modules['ruleforge'] = None
said = lambda *words: print(*words, flush=True)
volume = lambda volume_id: types.SimpleNamespace(reload=lambda: said('reload', volume_id),
                                                 commit=lambda: said('commit', volume_id))
sys.modules['modal'] = types.SimpleNamespace(Volume=types.SimpleNamespace(from_id=volume))
with open(sys.argv[1], 'rb') as handle:
    run = pickle.load(handle)
for argv, marker in json.loads(sys.argv[3]):
    said('answered', repr(run(argv, sys.argv[2], {'A': 'given'}, 'vo-1', marker)))
"""


def _in_a_container(tmp_path: Path, jobs: list) -> list[str]:
    cloudpickle = pytest.importorskip("cloudpickle")
    sent = tmp_path / "entrypoint.pickle"
    sent.write_bytes(cloudpickle.dumps(modal_image.container_entrypoint()))
    done = subprocess.run([sys.executable, "-c", _CONTAINER, str(sent), str(tmp_path), json.dumps(jobs)],
                          capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"})
    assert done.returncode == 0, done.stderr
    return done.stdout.splitlines()


def test_a_containers_entry_point_runs_its_command_between_two_commits_of_the_volume(tmp_path):
    """It is run in a child, since it ends the process's core dumps; the child imports nothing of this package."""
    marker = tmp_path / "volume" / ".ruleforge-modal" / "L1" / "j.started"
    said = _in_a_container(tmp_path, [(["sh", "-c", "ulimit -c; echo $A $PWD; exit 7"], str(marker)),
                                      (["no-such-program"], f"{marker}-other")])
    assert said == [
        # the volume as it is now, the marker committed before the command starts, its answer before the call's
        "reload vo-1", "commit vo-1", "0", f"given {tmp_path}", "commit vo-1", "answered 7",
        "reload vo-1", "commit vo-1",
        "no-such-program: FileNotFoundError: [Errno 2] No such file or directory: 'no-such-program'",
        "commit vo-1", "answered 127"]
    assert marker.read_text() == "7\n"


def test_a_call_started_again_runs_nothing_and_answers_what_its_first_start_left(tmp_path):
    """Modal starts a call again when its container ends under it: after the command ended, the call answers the
    command's status; before, it answers that it started twice."""
    ended, cut_short = tmp_path / "ended.started", tmp_path / "cut-short.started"
    ended.write_text("3\n")
    cut_short.write_text("")
    again = ["sh", "-c", "echo ran again"]
    assert _in_a_container(tmp_path, [(again, str(ended)), (again, str(cut_short))]) == [
        "reload vo-1", f"{ended}: Modal started this call again after its command ended with 3", "answered 3",
        "reload vo-1", f"{cut_short}: Modal started this call again after its container ended, and a job runs once",
        "answered 'started-twice'"]


@pytest.fixture
def launcher(checkout, artifacts, monkeypatch):
    """The checkout as the launcher's repository, with a key a job may be given."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-not-recorded")
    return checkout


def test_the_job_verb_launches_on_modal_and_follows_it(launcher, artifacts, capsys):
    modal = fake_modal()
    argv = ["job", "--backend", "modal", "--name", "run", "--cpus", "4", "--mem-gb", "16", "--timeout-min", "720",
            "--secret", "OPENAI_API_KEY", "--output", "sweep/{launch_id}/{member}", "--axis", "seed=1,2", "--json"]
    assert main([*argv, "--", "python", "x.py", "{launch_id}"], repo=launcher, modal=modal) == 0
    launched = json.loads(capsys.readouterr().out)
    launch_id = launched["launch_id"]
    record = json.loads((artifacts / ".ruleforge-launch" / launch_id / "launch.json").read_text())
    assert record["backend"] == "modal" and record["options"]["secrets"] == ["OPENAI_API_KEY"]
    assert [job["outputs"] for job in record["jobs"]] == [[f"sweep/{launch_id}/0"], [f"sweep/{launch_id}/1"]]
    assert record["jobs"][1]["request"]["argv"] == ["python", "x.py", launch_id, "seed=2"]
    assert record["jobs"][0]["request"]["modal"] == {"cpu": 4, "memory_mb": 16384, "timeout_s": 43200,
                                                     "volume": "ruleforge-results", "secrets": ["OPENAI_API_KEY"]}
    assert "sk-not-recorded" not in json.dumps(record)
    modal.calls["fc-0"].result, modal.calls["fc-1"].result = 0, TimeoutError()
    assert main(["status", launch_id], repo=launcher, modal=modal) == 0
    printed = capsys.readouterr().out
    assert "1 running, 1 succeeded" in printed and "run-1  running       call_id=fc-1" in printed
    assert "run-0  succeeded     call_id=fc-0 exit_code=0" in printed
    assert modal.spawned[0][1][3:] == ("vo-ruleforge-results",
                                       f"/root/repo/experiments/results/.ruleforge-modal/{launch_id}/run-0.started")
    assert main(["stop", launch_id, "--json"], repo=launcher, modal=modal) == 0
    assert json.loads(capsys.readouterr().out)["stopped"] == {"run-1": {"call_id": "fc-1", "requested": True}}
    modal.calls["fc-1"].result, modal.calls["fc-1"].status = modal.exception.RemoteError("cancelled"), "TERMINATED"
    modal.files = {f"sweep/{launch_id}/0/trainer.log": b"log\n", f"sweep/{launch_id}/1/trainer.log": b"cut short\n"}
    assert main(["pull", launch_id, "--json"], repo=launcher, modal=modal) == 1  # the stopped run's output is held
    pulled = json.loads(capsys.readouterr().out)
    assert pulled["pulled"] == [f"sweep/{launch_id}/0"] and pulled["held"] == [f"sweep/{launch_id}/1"]
    assert (artifacts / "sweep" / launch_id / "0" / "trainer.log").read_bytes() == b"log\n"
    assert not (artifacts / "sweep" / launch_id / "1").exists()


def test_a_dry_run_on_modal_prints_what_it_would_ask_and_needs_no_package(launcher, capsys, monkeypatch):
    monkeypatch.setitem(sys.modules, "modal", None)
    assert main(["job", "--backend", "modal", "--dry-run", "--", "python", "x.py"], repo=launcher) == 0
    printed = capsys.readouterr().out.splitlines()
    assert printed[:2] == ["== job", "python x.py"] and json.loads(printed[2])["volume"] == "ruleforge-results"


@pytest.mark.parametrize(("argv", "message"), [
    (["--backend", "modal", "--gpu-count", "1"], "--gpu-count applies to slurm only, not modal"),
    (["--backend", "modal", "--resumable"], "--resumable applies to slurm only, not modal"),
    (["--backend", "modal", "--qos", "q"], "--qos applies to slurm only, not modal"),
    (["--backend", "slurm", "--secret", "OPENAI_API_KEY"], "--secret applies to modal only, not slurm"),
    (["--backend", "local", "--secret", "OPENAI_API_KEY"], "--secret applies to modal only, not local"),
    (["--backend", "modal", "--secret", "NO_SUCH_KEY"], "--secret NO_SUCH_KEY: unset in this environment"),
    (["--backend", "modal", "--env", "OPENAI_API_KEY=x"], "looks like a credential.*a Modal job's: --secret"),
    (["--backend", "modal", "--timeout-min", "1441"], "over the 1440 minutes"),
    (["--backend", "modal", "--output", "sweep/shared/{member}"],
     "--output sweep/shared/{member}: on Modal each path a launch writes names the launch and no other"),
    (["--backend", "modal", "--output", "sweep/20261204T025204Z-98158111-3c51/{launch_id}"],
     "--output sweep/20261204T025204Z-98158111-3c51/.*names the launch and no other"),
])
def test_the_job_verb_refuses_invalid_backend_options_before_submitting(launcher, capsys, argv, message):
    import re

    assert main(["job", "--dry-run", *argv, "--", "true"], repo=launcher) == 2
    assert re.search(message, capsys.readouterr().err)


def test_the_shipped_spec_renders_for_modal_as_the_docs_launch_it(artifacts, capsys, monkeypatch):
    """The documented command, dry: each member's Hydra directory is the `--output` path the launch would pull."""
    for name in ("RULEFORGE_PRIME_AGENT_DIR", "RULEFORGE_PRIME_AGENT_KERNEL_VENV", "RULEFORGE_MODAL_VOLUME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-not-recorded")
    argv = ["job", "--spec", "ruleforge_modelspec", "--backend", "modal", "--gpu-count", "0", "--cpus", "2",
            "--mem-gb", "4", "--timeout-min", "1440", "--secret", "OPENAI_API_KEY", "--axis", "judge_model.seed=1..5",
            "--var", "task=modelspec/openai_inconsistency_v2_rlm", "--var", "model=gpt-6-luna", "--var", "run_name=rlm",
            "--output", "sweep/{task}/{launch_id}/{member}", "--allow-dirty", "--dry-run", "--json"]
    assert main([*argv, "--", "max_episodes=8", "+confirm_spend=true"], repo=REPO) == 0
    planned = json.loads(capsys.readouterr().out)
    assert len(planned["jobs"]) == 5
    for member, job in enumerate(planned["jobs"]):
        [output] = job["outputs"]
        directory = next(word for word in job["request"]["argv"] if word.startswith("hydra.run.dir="))
        task_spec, task_name, launch_id, index = output.removeprefix("sweep/").split("/")
        assert index == str(member) and (task_spec, task_name) == ("modelspec", "openai_inconsistency_v2_rlm")
        assert directory == ("hydra.run.dir=experiments/results/sweep/${task_spec}/${task_name}/"
                             f"{launch_id}/{member}")
        assert job["request"]["argv"][-1] == f"judge_model.seed={member + 1}"


def test_only_the_job_verb_takes_modal(launcher, capsys):
    for verb in (["campaign"], ["train", "--run-name", "r"]):
        with pytest.raises(SystemExit):
            main([*verb, "--backend", "modal", "--dry-run"], repo=launcher)
        assert "invalid choice: 'modal'" in capsys.readouterr().err
