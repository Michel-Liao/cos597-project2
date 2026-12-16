from __future__ import annotations

import json
import os
import re
import shlex
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional, Sequence

import submitit

from ruleforge.launch import modal_image
from ruleforge.launch.environment import (LAUNCHER_CONFIG, MODEL_ROOT_ENV, artifact_relative, check_env_name, env_pairs,
                                          env_script, export_lines, launcher_setup, relative_subpath)
from ruleforge.launch.jobs import (
    TIMEOUT_REQUEUES,
    JobSpec,
    Resources,
    fill,
    submitit_parameters,
)
from ruleforge.launch.environment import LaunchError
from ruleforge.launch.records import (
    FAILED, PENDING, RUNNING, STOPPED, SUBMITTING, SUCCEEDED, UNKNOWN, LaunchRecord,
    check_writes, run_states,
)
from ruleforge.core.artifacts import write_text_atomically
from ruleforge.env import artifact_root, env_value

if TYPE_CHECKING:
    from ruleforge.launch.profile import Profile

Runner = Callable[..., subprocess.CompletedProcess]

#: Placeholders `prepare` fills in a job's command and exports.
ROOTS = ("artifact_root", "model_root")
_ROOT = re.compile(r"(?<!\$)\{(" + "|".join(ROOTS) + r")\}")

#: A CPU job's QOS when none is asked for: `compact` requires a GPU.
CPU_QOS = "normal"
DEPENDENCY = "afterok:{}"
SLURM_STATES = {
    **dict.fromkeys(("PENDING", "REQUEUED", "REQUEUE_FED", "REQUEUE_HOLD", "RESV_DEL_HOLD", "CONFIGURING"), PENDING),
    **dict.fromkeys(("RUNNING", "COMPLETING", "SUSPENDED", "STAGE_OUT", "SIGNALING", "RESIZING", "STOPPED"), RUNNING),
    "COMPLETED": SUCCEEDED,
    "CANCELLED": STOPPED,
    **dict.fromkeys(("FAILED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY", "BOOT_FAIL", "DEADLINE", "PREEMPTED",
                     "REVOKED", "SPECIAL_EXIT"), FAILED),
}
#: States SLURM requeues a `--requeue` job after; pending for a resumable job.
REQUEUED_WHEN_RESUMABLE = ("PREEMPTED", "NODE_FAIL")
_ARRAY_ROW = re.compile(r"^(\d+)_\[([^\]]+)\]$")


def _stderr(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


class Backend:
    """What every backend does alike."""

    name = ""
    #: Whether `submit` returns only once its runs have ended.
    foreground = False

    def __init__(
        self, repo: Path | str, options: Optional[Mapping[str, Any]] = None, *, run: Runner = subprocess.run,
        popen: Callable[..., Any] = subprocess.Popen, executor: Optional[Callable[..., Any]] = None,
        echo: Callable[[str], None] = _stderr, modal: Any = None,
    ) -> None:
        self.repo = Path(repo)
        self.options = dict(options or {})
        self.run = run
        self.popen = popen
        self.executor = executor or slurm_executor
        self.echo = echo
        self.modal = modal

    def prepare(self, spec: JobSpec) -> JobSpec:
        """Return the spec with the artifact and weights roots filled into its command and exports."""
        used = sorted({match.group(1) for item in (*spec.argv, *spec.env) for match in _ROOT.finditer(item)})
        if not used:
            return spec
        values = {name: self.root(name) for name in used}
        return replace(spec, argv=tuple(fill(item, values) for item in spec.argv),
                       env=tuple(fill(item, values) for item in spec.env))

    def root(self, name: str) -> str:
        """Return a root of `ROOTS` as a job sees it (this machine's)."""
        if name == "artifact_root":
            return str(artifact_root())
        model_root = env_value("MODEL_ROOT")
        if model_root is None:
            raise LaunchError(f"{{model_root}} is ${MODEL_ROOT_ENV}, which is unset: "
                              "export the weights root")
        return model_root

    def setup_lines(self) -> list[str]:
        """Return the lines every job runs before its command."""
        return launcher_setup(self.repo)

    def render(self, specs: Sequence[JobSpec]) -> list[dict[str, Any]]:
        """Return each job's request: what the record keeps and `submit` sends."""
        raise NotImplementedError

    def submit(self, record: LaunchRecord) -> None:
        raise NotImplementedError

    def states(self, record: LaunchRecord) -> dict[str, dict[str, Any]]:
        return run_states(record, self.found(record) if record.runs else {})

    def found(self, record: LaunchRecord) -> dict[str, dict[str, Any]]:
        """Return `{job id: {"state": ...}}` for the record's runs the backend can report on."""
        raise NotImplementedError

    def pull(self, record: LaunchRecord, path: str) -> None:
        """Nothing to copy: the jobs wrote the shared filesystem."""

    def stop(self, record: LaunchRecord, run: Mapping[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def exists(self, path: str) -> bool:
        return (artifact_root() / artifact_relative(path)).exists()


def environment_bin() -> str:
    """Return this environment's `bin` directory, whose `python` a job runs."""
    return str(Path(sys.executable).parent)


def with_bin(bin_dir: str, environ: Optional[Mapping[str, str]] = None) -> dict[str, str]:
    """Return `environ` (default this process's) with `bin_dir` first on `PATH`."""
    environ = dict(os.environ if environ is None else environ)
    return {**environ, "PATH": os.pathsep.join(part for part in (bin_dir, environ.get("PATH")) if part)}


def stream(popen: Callable[..., Any], argv: Sequence[str], *, cwd: Path | str, echo: Callable[[str], None],
           log: Any = None, merge_stderr: bool = False, env: Optional[Mapping[str, str]] = None) -> int:
    """Run `argv`, handing each output line to `echo` (and `log`) as it comes, and return its exit status; the child is
    killed and reaped if the launch fails while reading it."""
    process = popen(list(argv), cwd=str(cwd), stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT if merge_stderr else None, text=True, errors="replace", bufsize=1,
                    env=None if env is None else dict(env))
    try:
        for line in process.stdout:
            echo(line.rstrip("\n"))
            if log is not None:
                log.write(line)
        return process.wait()
    except BaseException:
        process.kill()
        process.wait()
        raise


class CommandFailed(RuntimeError):
    """A job's command exited non-zero: the SLURM job fails with it."""


def ignore_warning_signal() -> None:
    """Ignore the warning signal SLURM sends before the wall, so the job's own handler decides what happens."""
    signal.signal(signal.SIGUSR2, signal.SIG_IGN)


class Command:
    """What a SLURM job runs: `argv` from `cwd` with `bin_dir` first on `PATH`; a non-zero exit fails the job."""

    def __init__(self, argv: Sequence[str], cwd: Path | str, bin_dir: str) -> None:
        self.argv = [str(part) for part in argv]
        self.cwd = str(cwd)
        self.bin_dir = bin_dir

    def __call__(self) -> int:
        code = subprocess.run(self.argv, cwd=self.cwd, env=with_bin(self.bin_dir), check=False,
                              preexec_fn=ignore_warning_signal).returncode
        if code != 0:
            raise CommandFailed(f"{shlex.join(self.argv)} exited with status {code}")
        return code


class ResumableCommand(Command, submitit.helpers.Checkpointable):
    """A command submitit requeues with the same arguments when the job reaches its wall."""


def _with_dependency(job: Mapping[str, Any], submitted: Mapping[str, str]) -> Mapping[str, Any]:
    if not job.get("depends_on"):
        return job
    extra = job["request"]["submitit"]["slurm_additional_parameters"]
    dependency = DEPENDENCY.format(":".join(submitted[name] for name in job["depends_on"]))
    submitit_request = {**job["request"]["submitit"], "slurm_additional_parameters": {**extra, "dependency": dependency}}
    return {**job, "request": {**job["request"], "submitit": submitit_request}}


def slurm_executor(folder: Path, max_num_timeout: int) -> Any:
    return submitit.AutoExecutor(folder=str(folder), cluster="slurm", slurm_max_num_timeout=max_num_timeout)


def slurm_rows(text: str) -> dict[str, str]:
    """Return `sacct`'s or `squeue`'s `id|state` lines as `{job id: state}`, a pending array row spread over its tasks.
    """
    rows = {}
    for line in text.splitlines():
        job, separator, state = line.strip().partition("|")
        if not separator:
            continue
        match = _ARRAY_ROW.match(job)
        if match is None:
            rows[job] = state
            continue
        for part in match.group(2).split("%")[0].split(","):
            first, _, last = part.partition("-")
            for index in range(int(first), int(last or first) + 1):
                rows[f"{match.group(1)}_{index}"] = state
    return rows


UNREAD_SUBMISSION = "its submission raised after sbatch was asked: sbatch may have queued it, and no job id was read"


def slurm_state(raw: str, *, resumable: bool = False) -> str:
    """Return a run's state for a raw SLURM state; a resumable job's requeue states are `pending`."""
    word = (raw.split() or [""])[0].rstrip("+")
    return PENDING if resumable and word in REQUEUED_WHEN_RESUMABLE else SLURM_STATES.get(word, UNKNOWN)


@dataclass(frozen=True)
class QosLimits:
    """What `sacctmgr` says of the QOS: which another may preempt, and each one's longest wall in minutes."""

    preempted: frozenset[str]
    max_wall_min: Mapping[str, int]


def wall_minutes(text: str) -> Optional[int]:
    """Return a SLURM wall (`[D-]HH:MM:SS`) in whole minutes, or None for anything else."""
    days, _, clock = text.strip().rpartition("-")
    parts = clock.split(":")
    if len(parts) != 3 or not all(part.isdigit() for part in parts) or not (days == "" or days.isdigit()):
        return None
    hours, minutes, _ = map(int, parts)
    return (int(days or 0) * 24 + hours) * 60 + minutes


class SlurmBackend(Backend):
    """SLURM, with the cluster and setup lines of the launcher config or of `profile` when given."""

    name = "slurm"

    def __init__(self, repo: Path | str, options: Optional[Mapping[str, Any]] = None, *,
                 profile: Optional["Profile"] = None, **kwargs: Any) -> None:
        super().__init__(repo, options, **kwargs)
        self.profile = profile

    def site(self) -> dict[str, Any]:
        """Return the cluster: partition, account, the warning signal's lead and the excluded nodes."""
        if self.profile is not None:
            return self.profile.site()
        from omegaconf import OmegaConf

        config = OmegaConf.load(self.repo / LAUNCHER_CONFIG)
        return {"partition": config.partition, "account": config.get("account"),
                "signal_delay_s": config.get("signal_delay_s")}

    def prepare(self, spec: JobSpec) -> JobSpec:
        spec = super().prepare(spec)
        if spec.resources.gpus or spec.resources.qos:
            return spec
        return replace(spec, resources=replace(spec.resources, qos=CPU_QOS))

    def tasks(self, spec: JobSpec) -> dict[str, int]:
        """Return a GPU job's tasks under the `rank_per_gpu` option: one per GPU, the CPUs split among them."""
        ranks = spec.resources.gpus if self.options.get("rank_per_gpu") else 1
        return {} if ranks < 2 else {"tasks_per_node": ranks, "cpus_per_task": spec.resources.cpus // ranks}

    def setup_lines(self) -> list[str]:
        """Return the lines every job runs before its command: the launcher config's or the profile's."""
        return list(self.profile.setup) if self.profile is not None else super().setup_lines()

    def render(self, specs: Sequence[JobSpec]) -> list[dict[str, Any]]:
        site, setup = self.site(), self.setup_lines()
        delay = {} if site["signal_delay_s"] is None else {"slurm_signal_delay_s": site["signal_delay_s"]}
        known = {spec.job_id for spec in specs}
        requests = []
        for spec in specs:
            unknown = sorted(set(spec.depends_on) - known)
            if unknown:
                raise LaunchError(f"{spec.job_id} depends on {', '.join(unknown)}, which this launch does not submit")
            if self.profile is not None:
                self.profile.check_gpus(spec.job_id, spec.resources.gpus)
            submitit_request = {**submitit_parameters(spec, site), **self.tasks(spec),
                                "slurm_setup": [*setup, *export_lines(spec.env)], **delay}
            if spec.depends_on:
                submitit_request["slurm_additional_parameters"] = {
                    **submitit_request["slurm_additional_parameters"],
                    "dependency": DEPENDENCY.format(":".join(f"{{{job}}}" for job in spec.depends_on))}
            requests.append({
                "submitit": submitit_request,
                "max_num_timeout": TIMEOUT_REQUEUES if spec.resources.resumable else 0,
                "argv": list(spec.argv),
                "cwd": str(self.repo / spec.workdir),
                "bin": environment_bin(),
            })
        return requests

    def submit(self, record: LaunchRecord) -> None:
        """Submit the jobs in waves, each once the jobs it depends on are submitted; jobs sharing their parameters go out
        as one array."""
        pending = list(record.jobs)
        while pending:
            submitted = {run["job_id"]: run["slurm_job"] for run in record.runs if run["slurm_job"] is not None}
            wave = [job for job in pending if all(name in submitted for name in job.get("depends_on") or ())]
            if not wave:
                raise LaunchError(f"jobs {[job['job_id'] for job in pending]} depend on one another in a cycle: none "
                                  "can be submitted first")
            self._submit_wave(record, [_with_dependency(job, submitted) for job in wave])
            pending = [job for job in pending if job not in wave]

    def _submit_wave(self, record: LaunchRecord, wave: Sequence[Mapping[str, Any]]) -> None:
        groups: dict[str, list[Mapping[str, Any]]] = {}
        for job in wave:
            request = job["request"]
            key = json.dumps([{**request["submitit"], "name": None}, request["max_num_timeout"]], sort_keys=True)
            groups.setdefault(key, []).append(job)
        for jobs in groups.values():
            record.check_not_stopped()
            first = jobs[0]["request"]
            executor = self.executor(record.directory / "submitit", first["max_num_timeout"])
            name = jobs[0]["job_id"] if len(jobs) == 1 else record.launch_id
            executor.update_parameters(**{**first["submitit"], "name": name})
            commands = [(ResumableCommand if job["resources"]["resumable"] else Command)(
                job["request"]["argv"], job["request"]["cwd"], job["request"]["bin"]) for job in jobs]
            # recorded before sbatch is asked: a submission that raises after sbatch answered may still have queued the job
            record.add_runs([{"job_id": job["job_id"], "slurm_job": None} for job in jobs])
            if len(commands) == 1:
                handles = [executor.submit(commands[0])]
            else:
                with executor.batch():
                    handles = [executor.submit(command) for command in commands]
            record.update_runs({job["job_id"]: {"slurm_job": str(handle.job_id)}
                                for job, handle in zip(jobs, handles)})
            for job, handle in zip(jobs, handles):
                self.echo(f"== {job['job_id']}: SLURM job {handle.job_id}")

    def _ask(self, argv: Sequence[str]) -> Optional[str]:
        try:
            result = self.run(list(argv), capture_output=True, text=True, check=False)
        except OSError:
            return None
        return result.stdout if result.returncode == 0 else None

    def _query(self, argv: Sequence[str]) -> dict[str, str]:
        return slurm_rows(self._ask(argv) or "")

    def qos_limits(self) -> Optional[QosLimits]:
        """Return what `sacctmgr` says of the QOS, or None when it cannot say."""
        text = self._ask(["sacctmgr", "-nP", "show", "qos", "format=Name,Preempt,MaxWall"])
        if text is None:
            return None
        preempted: set[str] = set()
        walls: dict[str, int] = {}
        for line in text.splitlines():
            name, _, rest = line.partition("|")
            preempt, _, wall = rest.partition("|")
            preempted.update(filter(None, preempt.split(",")))
            minutes = wall_minutes(wall)
            if name and minutes is not None:
                walls[name] = minutes
        return QosLimits(frozenset(preempted), walls)

    def found(self, record: LaunchRecord) -> dict[str, dict[str, Any]]:
        """Return each run's state from sacct, else squeue; a run whose job id was never read is `submitting` while its
        launch is and `unknown` after."""
        unread = {run["job_id"]: {"state": SUBMITTING} if record.data.get("state") == "submitting" else
                  {"state": UNKNOWN, "error": UNREAD_SUBMISSION} for run in record.runs if run["slurm_job"] is None}
        ids = [run["slurm_job"] for run in record.runs if run["slurm_job"] is not None]
        if not ids:
            return unread
        raw = self._query(["sacct", "-X", "-n", "-P", "-o", "JobID,State", "-j", ",".join(ids)])
        missing = [job for job in ids if job not in raw]
        if missing:
            raw.update(self._query(["squeue", "-h", "-r", "-o", "%i|%T", "-j", ",".join(missing)]))
        resumable = {job["job_id"]: bool(job["resources"]["resumable"]) for job in record.jobs}
        return {**unread, **{run["job_id"]: {"state": slurm_state(raw[run["slurm_job"]],
                                                                  resumable=resumable[run["job_id"]]),
                                             "slurm_state": raw[run["slurm_job"]]}
                             for run in record.runs if run["slurm_job"] in raw}}

    def stop(self, record: LaunchRecord, run: Mapping[str, Any]) -> dict[str, Any]:
        if run["slurm_job"] is None:
            raise LaunchError(f"{run['job_id']}: {UNREAD_SUBMISSION}; look by hand (squeue --me: the job named "
                              f"{run['job_id']} or {record.launch_id}), scancel what it queued, then pass "
                              f"--ignore-launch {record.launch_id}")
        result = self.run(["scancel", run["slurm_job"]], capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise LaunchError(f"scancel {run['slurm_job']} failed ({result.returncode}): {result.stderr.strip()}")
        return {"slurm_job": run["slurm_job"], "requested": True}


class LocalBackend(Backend):
    """This machine: each job in the foreground under the launcher config's setup lines, or `setup` when given."""

    name = "local"
    foreground = True

    def __init__(self, repo: Path | str, options: Optional[Mapping[str, Any]] = None, *,
                 setup: Optional[Sequence[str]] = None, **kwargs: Any) -> None:
        super().__init__(repo, options, **kwargs)
        self.setup = None if setup is None else list(setup)

    def setup_lines(self) -> list[str]:
        return super().setup_lines() if self.setup is None else list(self.setup)

    def render(self, specs: Sequence[JobSpec]) -> list[dict[str, Any]]:
        setup = self.setup_lines()
        return [{"argv": ["bash", "-c", env_script(setup, spec.env), "ruleforge-launch", *spec.argv],
                 "cwd": str(self.repo / spec.workdir), "bin": environment_bin()} for spec in specs]

    def submit(self, record: LaunchRecord) -> None:
        """Run each job in turn in the foreground, recording its run before the child starts and its exit status once it
        ends."""
        for job in record.jobs:
            record.check_not_stopped()
            log = record.directory / "logs" / f"{job['job_id']}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            record.add_run({"job_id": job["job_id"], "log": str(log)})
            child = _Child(self.popen)
            try:
                with log.open("w", encoding="utf-8") as handle:
                    code = stream(child, job["request"]["argv"], cwd=job["request"]["cwd"], echo=self.echo,
                                  log=handle, merge_stderr=True, env=with_bin(job["request"]["bin"]))
            except BaseException as error:
                record.update_run(job["job_id"], error=f"{type(error).__name__}: {error}",
                                  **({} if child.started else {"exit_code": None}))
                raise
            record.update_run(job["job_id"], exit_code=code)
            self.echo(f"== {job['job_id']}: exit status {code} (log {log})")

    def found(self, record: LaunchRecord) -> dict[str, dict[str, Any]]:
        """Return a run's state from its exit status; one with none is `submitting` while its launch is and `unknown`
        after."""
        return {run["job_id"]: (
            {"state": SUCCEEDED if run["exit_code"] == 0 else FAILED, "exit_code": run["exit_code"]} if "exit_code" in run
            else {"state": SUBMITTING if record.data.get("state") == "submitting" else UNKNOWN,
                  **({"error": run["error"]} if run.get("error") else {})}) for run in record.runs}

    def stop(self, record: LaunchRecord, run: Mapping[str, Any]) -> dict[str, Any]:
        """Nothing to stop: a local job ran in its launch's foreground."""
        raise LaunchError(f"{run['job_id']} ran on this machine in its launch's foreground: no launcher can stop it "
                          "now; look for it by hand (pgrep), stop it, then pass --ignore-launch "
                          f"{record.launch_id}")


class _Child:

    def __init__(self, popen: Callable[..., Any]) -> None:
        self.popen = popen
        self.started = False

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        process = self.popen(*args, **kwargs)
        self.started = True
        return process


#: Minutes Modal lets one call run.
MODAL_MAX_TIMEOUT_MIN = 24 * 60
#: What is said of a call whose result Modal dropped (it keeps one seven days) before any verb read how it ended.
EXPIRED_CALL_RESULT = ("Modal no longer has this call's result, and no status, wait or pull read how it ended while "
                       "it did: check the app's logs, or take the files from the volume (modal volume get)")
#: What is said of a run whose launch ended between asking Modal for its call and recording the call's id.
MISSING_CALL_ID = "its launch recorded no Modal call id: check the recorded app for a running job"
#: What is said of a run the Modal runner this backend replaced recorded: it named runs otherwise.
RETIRED_RECORD = ("this launch was recorded by the retired Modal runner, whose runs this backend does not read: look "
                  "its recorded app up in Modal")
#: The volume when `RULEFORGE_MODAL_VOLUME` names none.
MODAL_VOLUME_ENV, MODAL_DEFAULT_VOLUME = "MODAL_VOLUME", "ruleforge-results"
#: The version of the volume a launch makes when none of its name exists: Modal recommends no more than five jobs
#: writing a version 1 volume at once, and a sweep has more.
MODAL_VOLUME_VERSION = 2
#: Where a launch's record keeps how each call ended, once Modal has said so for certain: Modal forgets, and a pull
#: asks.
MODAL_ENDED_DIRNAME = "modal-ended"
#: What a call's own status says of how it ended.
MODAL_ENDED = {"TERMINATED": STOPPED, "FAILURE": FAILED, "INIT_FAILURE": FAILED, "TIMEOUT": FAILED}


def modal_volume_name() -> str:
    """Return the Modal volume a launch's jobs write: `RULEFORGE_MODAL_VOLUME`'s, else `MODAL_DEFAULT_VOLUME`."""
    return env_value(MODAL_VOLUME_ENV) or MODAL_DEFAULT_VOLUME


class ModalBackend(Backend):
    """Modal: each job is one call in a detached app made for the launch. The image holds the recorded commit and its
    locked dependencies, and the app mounts a volume as the artifact root. The launch may end once it has submitted:
    a later process follows the calls by their ids."""

    name = "modal"

    def client(self) -> Any:
        """Return the `modal` package, imported when a launch first needs it."""
        if self.modal is None:
            try:
                import modal
            except ImportError as error:
                raise LaunchError("the modal backend needs the Modal client, which this environment does not hold "
                                  "and no extra of the project names: run the launcher with it beside (uv run "
                                  "--no-sync --with modal ruleforge jobs ...), after modal setup, once, for a token"
                                  ) from error
            self.modal = modal
        return self.modal

    def root(self, name: str) -> str:
        """Return a root of `ROOTS` as a container sees it: the volume's mount; a container holds no weights."""
        if name == "artifact_root":
            return modal_image.ARTIFACT_DIR
        raise LaunchError("{model_root}: a Modal container holds no weights root (the modal backend runs jobs whose "
                          "models are hosted)")

    def setup_lines(self) -> list[str]:
        """A container needs no setup lines: its image is its environment."""
        return []

    def secrets(self) -> list[str]:
        """Return the names of this environment's variables the jobs get as a Modal secret; one that is unset here is
        refused, and so is anything but a name, which is not repeated: it may hold a value."""
        names = list(self.options.get("secrets") or ())
        for name in names:
            if "=" in name:
                raise LaunchError("--secret takes the name of a variable this environment holds (--secret "
                                  "OPENAI_API_KEY), not NAME=VALUE: a value on a command line is in the shell's "
                                  "history, and is not repeated here")
            check_env_name(name, flag="--secret", credentials=True)
            if not os.environ.get(name):
                raise LaunchError(f"--secret {name}: unset in this environment, whose value the jobs would get")
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            raise LaunchError(f"--secret names {', '.join(repeated)} more than once")
        return names

    def render(self, specs: Sequence[JobSpec]) -> list[dict[str, Any]]:
        secrets, volume = self.secrets(), modal_volume_name()
        image = modal_image.image_config(self.repo, run=self.run)
        here = "{}.{}".format(*sys.version_info[:2])
        if image["python"] != here:
            raise LaunchError(f"the commit's containers run Python {image['python']} and this launcher Python {here}: "
                              "a job's command is sent to its container as compiled code, which another Python does "
                              f"not read; run the launcher on Python {image['python']}")
        # a container has no W&B account unless it is given one
        offline = {} if "WANDB_API_KEY" in secrets else {"WANDB_MODE": "offline"}
        requests, writers = [], {}
        for spec in specs:
            resources = spec.resources
            if resources.gpus or resources.resumable or spec.depends_on:
                raise LaunchError(f"{spec.job_id}: the modal backend runs CPU jobs, each once and none after another "
                                  "(no GPUs, no requeue, no dependency)")
            if resources.timeout_min > MODAL_MAX_TIMEOUT_MIN:
                raise LaunchError(f"{spec.job_id}: --timeout-min {resources.timeout_min} is over the "
                                  f"{MODAL_MAX_TIMEOUT_MIN} minutes Modal lets one call run")
            for path in spec.outputs:
                if PurePosixPath(path).parts[0] == modal_image.STARTED_DIRNAME:
                    raise LaunchError(f"{spec.job_id}: --output {path} is where the launcher marks on the volume "
                                      "that a job started: a job's output is another directory")
                shared = next((other for other in writers if _one_holds_other(path, other)), None)
                if shared is not None:
                    raise LaunchError(f"{spec.job_id} writes {path} and {writers[shared]} writes {shared}: each job "
                                      "of a launch writes a directory of its own on the volume (name {member} in "
                                      "--output)")
            writers.update(dict.fromkeys(spec.outputs, spec.job_id))
            requests.append({
                "argv": list(spec.argv),
                "cwd": str(PurePosixPath(modal_image.REPO_DIR) / spec.workdir),
                "env": {**offline, **dict(env_pairs(spec.env))},
                "modal": {"cpu": resources.cpus, "memory_mb": resources.mem_gb * 1024,
                          "timeout_s": resources.timeout_min * 60, "volume": volume, "secrets": secrets},
                "image": image,
            })
        return requests

    def _new_or_named(self, name: str) -> Any:
        """Return the volume `name`, known to Modal by its id: the one that exists, else a new one of
        `MODAL_VOLUME_VERSION`."""
        modal = self.client()
        try:
            return modal.Volume.from_name(name).hydrate()
        except modal.exception.NotFoundError:
            self.echo(f"== making the Modal volume {name} (version {MODAL_VOLUME_VERSION})")
            return modal.Volume.from_name(name, create_if_missing=True, version=MODAL_VOLUME_VERSION).hydrate()

    def submit(self, record: LaunchRecord) -> None:
        """Build the image from the launch's commit, then start one call per job in an app that outlives this process;
        each run is recorded before Modal is asked and named by its call once Modal answers. A launch that leaves a job
        without a call's id says so: Modal ends an interrupted app's block quietly."""
        modal = self.client()
        first = record.jobs[0]["request"]
        app = modal.App(f"ruleforge-{record.launch_id}")
        volume = self._new_or_named(first["modal"]["volume"])
        with tempfile.TemporaryDirectory(prefix="ruleforge-modal-") as scratch:
            tree = modal_image.export_commit(self.repo, record.data["code"]["commit"], Path(scratch) / "checkout",
                                             run=self.run)
            modal_image.check_python(tree, first["image"])
            image = modal_image.build_image(modal, tree, first["image"], Path(scratch))
            functions: dict[str, Any] = {}
            for job in record.jobs:
                asked = job["request"]["modal"]
                key = json.dumps(asked, sort_keys=True)
                if key not in functions:
                    functions[key] = app.function(
                        name=f"job-{len(functions)}", serialized=True, image=image, cpu=asked["cpu"],
                        memory=asked["memory_mb"], timeout=asked["timeout_s"], nonpreemptible=True,
                        # a container of its own for each call: it mounts the volume as it is when the call starts
                        single_use_containers=True, volumes={modal_image.ARTIFACT_DIR: volume},
                        secrets=[modal.Secret.from_local_environ(asked["secrets"])] if asked["secrets"] else [],
                    )(modal_image.container_entrypoint())
            self.echo(f"== building the image of commit {record.data['code']['commit'][:12]} on Modal (minutes, the "
                      "first time a commit or a lock is built)")
            with app.run(detach=True):
                # what a later verb finds the launch's calls and files by, whatever the names then name
                record.data["modal"] = {"app_id": app.app_id, "volume_id": volume.object_id}
                record.save()
                for job in record.jobs:
                    record.check_not_stopped()
                    request = job["request"]
                    # recorded before Modal is asked: a launch that dies in between may still have started the call
                    record.add_run({"job_id": job["job_id"], "app_id": app.app_id, "call_id": None})
                    call = functions[json.dumps(request["modal"], sort_keys=True)].spawn(
                        request["argv"], request["cwd"], request["env"], volume.object_id,
                        modal_image.started_marker(record.launch_id, job["job_id"]))
                    record.update_run(job["job_id"], call_id=call.object_id)
                    self.echo(f"== {job['job_id']}: Modal call {call.object_id} in app {app.app_id}")
        named = {run["job_id"] for run in record.runs if run.get("call_id") is not None}
        unnamed = [job["job_id"] for job in record.jobs if job["job_id"] not in named]
        if unnamed:
            raise LaunchError(f"the launch was interrupted with no call named for {', '.join(unnamed)}: see what the "
                              f"app runs (modal app list; modal app logs {app.app_id}) before launching them again")

    def _ended_path(self, record: LaunchRecord, job_id: str) -> Path:
        return record.directory / MODAL_ENDED_DIRNAME / f"{job_id}.json"

    def _remembered(self, record: LaunchRecord, run: Mapping[str, Any]) -> Optional[dict[str, Any]]:
        """Return how the run's call ended as an earlier verb read it, or None."""
        path = self._ended_path(record, run["job_id"])
        try:
            kept = None if path.parent.is_symlink() else json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(kept, dict) or kept.get("call_id") != run["call_id"]:
            return None
        ended = kept.get("ended")
        return ended if isinstance(ended, dict) and ended.get("state") in (SUCCEEDED, FAILED, STOPPED) else None

    def _remember(self, record: LaunchRecord, run: Mapping[str, Any], ended: Mapping[str, Any]) -> None:
        """Keep how the run's call ended beside the launch's record, where that may be written (a directory of the
        record's own, never a link): a status still answers from Modal where it may not."""
        path = self._ended_path(record, run["job_id"])
        try:
            check_writes(record)
            if not path.parent.is_symlink():
                write_text_atomically(path, json.dumps({"call_id": run["call_id"], "ended": ended},
                                                       sort_keys=True) + "\n")
        except (OSError, ValueError):
            pass

    def found(self, record: LaunchRecord) -> dict[str, dict[str, Any]]:
        """Return each run's state from its call. A call Modal has not answered for is `running` (Modal does not say
        whether it waits for a container), and a run whose call was never read is `submitting` while its launch is and
        `unknown` after, as is a run Modal cannot be asked about. How a call ended is kept once Modal has said so for
        certain, and read from there after."""
        states = {}
        for run in record.runs:
            job_id = run["job_id"]
            if "call_id" not in run:
                states[job_id] = {"state": UNKNOWN, "error": RETIRED_RECORD}
            elif run["call_id"] is None:
                states[job_id] = ({"state": SUBMITTING} if record.data.get("state") == "submitting" else
                                  {"state": UNKNOWN, "error": MISSING_CALL_ID})
            else:
                states[job_id] = self._remembered(record, run) or self._asked(record, run)
        return states

    def _asked(self, record: LaunchRecord, run: Mapping[str, Any]) -> dict[str, Any]:
        state, certain = self._state(run["call_id"])
        if certain:
            self._remember(record, run, state)
        return state

    def _state(self, call_id: str) -> tuple[dict[str, Any], bool]:
        """Return the call's state and whether Modal said for certain that it ended so."""
        modal = self.client()
        try:
            call = modal.FunctionCall.from_id(call_id)
            try:
                answer = call.get(timeout=0)
            except TimeoutError:
                return {"state": RUNNING}, False
            except modal.exception.OutputExpiredError:
                return {"state": UNKNOWN, "error": EXPIRED_CALL_RESULT}, False
            except modal.exception.FunctionTimeoutError as error:
                return {"state": FAILED, "error": f"it reached its time limit ({error})"}, True
            except Exception as error:
                # Modal raises what ended the call; which way it ended is the call's own status. Where Modal gives
                # none yet, an error only an ended call raises says it failed, and the next look asks again
                said = f"{type(error).__name__}: {error}"[:500]
                try:
                    status = call.get_call_graph()[0].status.name
                except Exception:
                    status = None
                if status in MODAL_ENDED:
                    return {"state": MODAL_ENDED[status], "error": said}, True
                if isinstance(error, (modal.exception.RemoteError, modal.exception.ExecutionError)):
                    return {"state": FAILED, "error": said}, False
                raise
        except Exception as error:
            asked = f"Modal could not be asked ({type(error).__name__}: {error})"[:500]
            return {"state": UNKNOWN, "error": asked}, False
        if answer == modal_image.STARTED_TWICE:
            return {"state": FAILED, "error": "Modal started the call again after its container ended, and the job "
                                              "did not run twice: what its first start wrote is on the volume"}, True
        if isinstance(answer, int) and not isinstance(answer, bool):
            return {"state": SUCCEEDED if answer == 0 else FAILED, "exit_code": answer}, True
        return {"state": UNKNOWN, "error": f"the call answered {answer!r}, which is no exit status"[:500]}, False

    def stop(self, record: LaunchRecord, run: Mapping[str, Any]) -> dict[str, Any]:
        """Cancel the run's call and end its container."""
        if run.get("call_id") is None:
            app = run.get("app_id") or f"ruleforge-{record.launch_id}"
            why = MISSING_CALL_ID if "call_id" in run else RETIRED_RECORD
            raise LaunchError(f"{run['job_id']}: {why}; look by hand (modal app logs {app}), stop the app (modal app "
                              f"stop {app}), then pass --ignore-launch {record.launch_id}")
        modal = self.client()
        try:
            modal.FunctionCall.from_id(run["call_id"]).cancel(terminate_containers=True)
        except Exception as error:
            raise LaunchError(f"cancelling Modal call {run['call_id']} failed ({type(error).__name__}: {error})") \
                from error
        return {"call_id": run["call_id"], "requested": True}

    def _volume(self, record: LaunchRecord) -> tuple[Any, str]:
        """Return the volume the launch's jobs wrote and what to call it: by the id its launch recorded, since a name
        may name another volume by now. A launch that recorded none started no job."""
        modal, name = self.client(), record.jobs[0]["request"]["modal"]["volume"]
        volume_id = (record.data.get("modal") or {}).get("volume_id")
        if volume_id is None:
            raise LaunchError(f"{record.launch_id} recorded no volume: it ended before it started a job, and the "
                              f"volume named {name} may be another by now (modal volume get takes a path by hand)")
        return modal.Volume.from_id(volume_id), f"{name} ({volume_id})"

    def pull(self, record: LaunchRecord, path: str) -> None:
        """Copy the regular files the volume holds under `path` to the same path under this machine's artifact root,
        each written whole to a file of its own before it takes its place. A file already there is replaced, and one
        the volume does not hold is left; a path that holds no file is refused, and no directory is made or entered
        through a link."""
        from ruleforge.evaluate.api import refuse_protected

        modal = self.client()
        root = artifact_root().resolve()
        try:
            refuse_protected(root / path, f"the path {path} a pull writes", below=True)
        except ValueError as error:
            raise LaunchError(str(error)) from error
        volume, named = self._volume(record)
        try:
            entries = volume.listdir(path, recursive=True)
            files = [entry for entry in entries if entry.type == modal.volume.FileEntryType.FILE]
            if not files:
                raise LaunchError(f"the volume {named} holds no file under {path}: the job wrote elsewhere, or "
                                  "nothing")
            for entry in files:
                relative = relative_subpath(entry.path, what="a volume's path")
                if relative != path and not relative.startswith(f"{path}/"):
                    raise LaunchError(f"the volume listed {entry.path} under {path}")
                *above, name = relative.split("/")
                parent = _directory_below(root, above)
                try:
                    # a name of this pull's own, made new: another pull of the path, or a link left there, is not
                    # written; short, so that it fits beside a file whose own name is as long as one may be
                    partial = f".pulling-{os.urandom(8).hex()}"
                    created = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o666,
                                      dir_fd=parent)
                    try:
                        try:
                            stream = os.fdopen(created, "wb")
                        except BaseException:
                            os.close(created)
                            raise
                        with stream:
                            volume.read_file_into_fileobj(entry.path, stream)
                        os.replace(partial, name, src_dir_fd=parent, dst_dir_fd=parent)
                    except BaseException:
                        os.unlink(partial, dir_fd=parent)
                        raise
                finally:
                    os.close(parent)
        except modal.exception.NotFoundError as error:
            raise LaunchError(f"the volume {named} holds no {path}") from error
        except modal.exception.Error as error:
            raise LaunchError(f"reading {path} from the volume {named} failed ({type(error).__name__}: {error})") \
                from error
        self.echo(f"== pulled {len(files)} file(s) of {path} from the volume")

    def exists(self, path: str) -> bool:
        """Return whether the volume of the artifact tree holds `path`."""
        modal, name = self.client(), modal_volume_name()
        try:
            modal.Volume.from_name(name).listdir(artifact_relative(path))
        except modal.exception.NotFoundError:
            return False
        except modal.exception.Error as error:
            raise LaunchError(f"the volume {name} could not be asked for {path} ({type(error).__name__}: {error})") \
                from error
        return True


def _directory_below(root: Path, parts: Sequence[str]) -> int:
    """Return a descriptor of the directory `parts` name below `root`, each part made where it is missing and opened
    as a directory of its parent, never through a link: what is written by the descriptor lands under `root`."""
    descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in parts:
            try:
                os.mkdir(part, dir_fd=descriptor)
            except FileExistsError:
                pass
            below = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = below
    except OSError as error:
        os.close(descriptor)
        raise LaunchError(f"{'/'.join(parts)} under {root} is no chain of directories a pull may write ("
                          f"{type(error).__name__}: {error}): it follows no link and replaces no file with a "
                          "directory") from error
    return descriptor


def _one_holds_other(path: str, other: str) -> bool:
    """Return whether two artifact paths are one path, or one lies in the other."""
    one, two = PurePosixPath(path), PurePosixPath(other)
    return one == two or one in two.parents or two in one.parents


BACKENDS: dict[str, type[Backend]] = {"slurm": SlurmBackend, "local": LocalBackend, "modal": ModalBackend}


def backend_for(name: str, repo: Path | str, options: Optional[Mapping[str, Any]] = None, **kwargs: Any) -> Backend:
    """Return the backend `name` built with `options`."""
    if name not in BACKENDS:
        raise LaunchError(f"backend {name!r}: one of {', '.join(sorted(BACKENDS))}")
    return BACKENDS[name](repo, options, **kwargs)


PREFLIGHT_RESOURCES = Resources("cpu", cpus=4, mem_gb=24, timeout_min=30)


def preflight_request(backend: Backend, spec: JobSpec) -> dict[str, Any]:
    """Return a preflight's request: run here, under the setup lines the launch's jobs run under."""
    here = LocalBackend(backend.repo, setup=backend.setup_lines())
    spec = here.prepare(spec)
    [request] = here.render([spec])
    return {**request, "where": "local", "shown": list(spec.argv)}


def run_preflight(backend: Backend, request: Mapping[str, Any], *, echo: Callable[[str], None]) -> int:
    """Run one preflight and return its exit status."""
    return stream(backend.popen, request["argv"], cwd=request["cwd"], echo=echo, merge_stderr=True,
                  env=with_bin(request["bin"]))
