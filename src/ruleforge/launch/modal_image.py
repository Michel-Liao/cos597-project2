from __future__ import annotations

import hashlib
import json
import shlex
import stat
from importlib import metadata
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Mapping, Optional
from urllib.parse import unquote, urlparse

from ruleforge.core.paths import ARTIFACT_ROOT_ENV
from ruleforge.env import PREFIX, env_value
from ruleforge.launch.environment import LaunchError

#: Where a container holds the launch's commit, and where it mounts the volume its jobs write the artifact tree to.
REPO_DIR = "/root/repo"
ARTIFACT_DIR = f"{REPO_DIR}/experiments/results"
#: What a container holds beside Python: git reads the checkout's commit, util-linux and procps serve the sandboxes.
APT_PACKAGES = ("git", "util-linux", "procps", "ca-certificates")
#: The project's extras a container installs from the commit's lock: the hosted providers' clients and W&B's.
EXTRAS = ("providers", "wandb")
#: The file of a checkout that names the Python its environment is built on.
PYTHON_VERSION_FNAME = ".python-version"
#: Where on the volume a launch's jobs each leave a file as they start, and what a call answers in place of an exit
#: status when it finds its own with no status in it: Modal starts a call again when its container ends under it, and
#: a job runs once.
STARTED_DIRNAME = ".ruleforge-modal"
STARTED_TWICE = "started-twice"
#: Where an image holds a Prime Agent release and its REPL's environment.
PRIME_AGENT_DIR, PRIME_AGENT_KERNEL_VENV = "/opt/prime-agent", "/opt/prime-agent-state/kernel-venv"
PRIME_AGENT_ENV, PRIME_AGENT_KERNEL_ENV = "PRIME_AGENT_DIR", "PRIME_AGENT_KERNEL_VENV"
#: What keeps a Prime Agent that only makes its environment from reporting home or looking for a newer release.
PRIME_AGENT_QUIET = {"DO_NOT_TRACK": "1", "PRIME_AGENT_TELEMETRY": "0", "PI_SKIP_VERSION_CHECK": "1"}

Runner = Callable[..., Any]


def python_version(text: str, *, where: str) -> str:
    """Return the `major.minor` Python a `.python-version` file's `text` names; `where` says whose file it is."""
    parts = (text.split() or [""])[0].split(".")
    if len(parts) < 2 or not all(part.isdigit() for part in parts[:2]):
        raise LaunchError(f"{where}: {'.'.join(parts)!r} is not a Python version (3.12), which a container's image is "
                          "built on")
    return ".".join(parts[:2])


def committed_python(repo: Path, *, run: Runner) -> str:
    """Return the Python the checkout's commit names: a container runs the commit, whatever the working copy holds."""
    argv = ["git", "-C", str(repo), "show", f"HEAD:{PYTHON_VERSION_FNAME}"]
    result = run(argv, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise LaunchError(f"the commit holds no {PYTHON_VERSION_FNAME}, which names the Python a container's image is "
                          f"built on ({shlex.join(argv)}: {result.stderr.strip()})")
    return python_version(result.stdout, where=f"the commit's {PYTHON_VERSION_FNAME}")


def check_python(tree: Path, image: Mapping[str, Any]) -> None:
    """Refuse a checkout made for the containers whose `.python-version` names another Python than `image` records."""
    path = Path(tree) / PYTHON_VERSION_FNAME
    try:
        named = python_version(path.read_text(encoding="utf-8"), where=str(path))
    except OSError as error:
        raise LaunchError(f"{path} cannot be read ({type(error).__name__}: {error})") from error
    if named != image["python"]:
        raise LaunchError(f"the launch's commit names Python {named} and its record {image['python']}: the checkout "
                          "moved to another commit while the launch was made; launch again")


def started_marker(launch_id: str, job_id: str) -> str:
    """Return the file a job of a launch leaves on the volume as it starts, as its container names it."""
    return f"{ARTIFACT_DIR}/{STARTED_DIRNAME}/{launch_id}/{job_id}.started"


def _local_source(found: metadata.Distribution) -> Optional[tuple[Path, bool]]:
    """Return the directory a distribution was installed from and whether it was installed editable, or None for one
    installed from an index."""
    text = found.read_text("direct_url.json")
    if text is None:
        return None
    origin = json.loads(text)
    url = urlparse(str(origin.get("url", "")))
    if url.scheme != "file":
        raise LaunchError(f"{found.metadata['Name']} was installed from {origin.get('url')!r}: an image installs "
                          "what an index or the release's skills/ holds")
    return Path(unquote(url.path)), bool((origin.get("dir_info") or {}).get("editable"))


def tree_digest(root: Path) -> str:
    """Return a SHA-256 over the names, contents and permission bits of the files under `root`; a link is refused,
    since an image holds a copy of what a link names, or nothing."""
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise LaunchError(f"{path} is a link: an image holds a release of files and directories only")
        if path.is_file():
            with path.open("rb") as handle:
                held = hashlib.file_digest(handle, "sha256").hexdigest()
            mode = stat.S_IMODE(path.stat().st_mode)
            digest.update(f"{path.relative_to(root).as_posix()}\0{mode:o}\0{held}\n".encode())
    return digest.hexdigest()


def prime_agent() -> Optional[dict[str, Any]]:
    """Return the Prime Agent release and its REPL's environment as this machine holds them (`RULEFORGE_PRIME_AGENT_DIR`
    and `_KERNEL_VENV`), for an image to hold alike: the release's directory and a digest of its files, the
    environment's Python, each distribution it holds from an index as a pin, and each of the release's skills it holds.
    None when no release is named."""
    release, kernel = env_value(PRIME_AGENT_ENV), env_value(PRIME_AGENT_KERNEL_ENV)
    if release is None:
        return None
    if kernel is None:
        raise LaunchError(f"{PREFIX}{PRIME_AGENT_ENV} names a release and {PREFIX}{PRIME_AGENT_KERNEL_ENV} no "
                          "environment: an image holds the versions this machine's holds (name it, or unset both "
                          "for an image without Prime Agent)")
    root, venv = Path(release).resolve(), Path(kernel)
    if not (root / "prime-agent").is_file():
        raise LaunchError(f"{root} holds no prime-agent binary: {PREFIX}{PRIME_AGENT_ENV} names a release's directory")
    settings = dict(line.split("=", 1) for line in _read(venv / "pyvenv.cfg").splitlines() if "=" in line)
    version = next((settings[key].strip() for key in settings if key.strip() in ("version_info", "version")), None)
    packages = sorted(venv.glob("lib/python*/site-packages"))
    if version is None or len(packages) != 1:
        raise LaunchError(f"{venv} is not a Python environment an image can copy (its pyvenv.cfg names no version, or "
                          "it holds no one site-packages)")
    pins, skills = [], []
    for found in metadata.distributions(path=[str(packages[0])]):
        source = _local_source(found)
        if source is None:
            pins.append(f"{found.metadata['Name']}=={found.version}")
            continue
        directory, editable = source[0].resolve(), source[1]
        if not directory.is_relative_to(root):
            raise LaunchError(f"{venv} holds {found.metadata['Name']} installed from {directory}, which is outside "
                              f"{root}: an image holds only the release")
        # what the release installs of itself outside skills/ (its runtime), its own making of the environment installs
        if directory.parent == root / "skills":
            skills.append({"name": directory.name, "editable": editable})
    return {"release": str(root), "digest": tree_digest(root), "python": version,
            "pins": sorted(pins, key=str.lower), "skills": sorted(skills, key=lambda skill: skill["name"])}


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError as error:
        raise LaunchError(f"{path} cannot be read ({type(error).__name__}: {error}): {PREFIX}{PRIME_AGENT_KERNEL_ENV} "
                          "names the Python environment Prime Agent's REPL runs in") from error


def image_config(repo: Path, *, run: Runner) -> dict[str, Any]:
    """Return what a launch records of its containers' image: the commit's Python, the extras, the system packages and
    the Prime Agent release with its REPL's environment, or None for an image without one."""
    return {"python": committed_python(repo, run=run), "extras": list(EXTRAS), "apt": list(APT_PACKAGES),
            "prime_agent": prime_agent()}


def container_env(image: Mapping[str, Any]) -> dict[str, str]:
    """Return the variables every job of an image described by `image` starts with."""
    prime = {} if image["prime_agent"] is None else {PREFIX + PRIME_AGENT_ENV: PRIME_AGENT_DIR,
                                                     PREFIX + PRIME_AGENT_KERNEL_ENV: PRIME_AGENT_KERNEL_VENV}
    return {"PYTHONPATH": f"{REPO_DIR}/src", "PYTHONUNBUFFERED": "1", ARTIFACT_ROOT_ENV: ARTIFACT_DIR, **prime}


def prime_agent_commands(prime: Mapping[str, Any], pins_path: str) -> list[str]:
    """Return the build commands that give an image the REPL environment `prime` describes: the release makes it and
    marks it its own (one made by hand it refuses where a sandbox holds it read-only), then it gets this machine's
    versions and the release's skills, which a sandboxed session cannot install."""
    python = f"{PRIME_AGENT_KERNEL_VENV}/bin/python"
    quiet = " ".join(f"{name}={value}" for name, value in PRIME_AGENT_QUIET.items())
    install = f"uv pip install --python {python}"
    skills = [("-e " if skill["editable"] else "") + shlex.quote(f"{PRIME_AGENT_DIR}/skills/{skill['name']}")
              for skill in prime["skills"]]
    return [f"UV_PYTHON={shlex.quote(prime['python'])} PRIME_AGENT_KERNEL_VENV={PRIME_AGENT_KERNEL_VENV} "
            f"PRIME_AGENT_CODING_AGENT_DIR=/tmp/prime-agent-bootstrap {quiet} {PRIME_AGENT_DIR}/prime-agent "
            "--prime-agent-bootstrap",
            f"{install} -r {pins_path}",
            *([f"{install} --no-deps {' '.join(skills)}"] if skills else [])]


def build_image(modal: Any, tree: Path, image: Mapping[str, Any], scratch: Path) -> Any:
    """Return the Modal image `image` describes around the checkout at `tree`: Prime Agent when described (first, so a
    new commit or lock builds on it), the commit's locked dependencies without the project, then the checkout itself at
    `REPO_DIR`."""
    built = modal.Image.debian_slim(python_version=image["python"]).apt_install(*image["apt"])
    prime = image["prime_agent"]
    if prime is not None:
        if tree_digest(Path(prime["release"])) != prime["digest"]:
            raise LaunchError(f"{prime['release']} changed since the launch recorded it: launch again")
        pins = Path(scratch) / "prime-agent-pins.txt"
        pins.write_text("".join(f"{pin}\n" for pin in prime["pins"]), encoding="utf-8")
        remote = str(PurePosixPath(PRIME_AGENT_DIR).with_name("prime-agent-pins.txt"))
        built = (built.pip_install("uv")
                 .add_local_dir(prime["release"], remote_path=PRIME_AGENT_DIR, copy=True)
                 .add_local_file(str(pins), remote, copy=True)
                 .env({"UV_PYTHON_INSTALL_DIR": "/opt/uv-python"})
                 .run_commands(*prime_agent_commands(prime, remote)))
    return (built.uv_sync(str(tree), extras=list(image["extras"]), extra_options="--no-default-groups")
            .env(container_env(image))
            .add_local_dir(str(tree), remote_path=REPO_DIR, copy=True))


#: The branch a container's checkout names its commit by. A branch keeps a file under `refs/`: Modal drops a copied
#: directory that is empty, and git reads no checkout whose `refs/` is gone.
CHECKOUT_BRANCH = "launched"


def export_commit(repo: Path, commit: str, tree: Path, *, run: Runner) -> Path:
    """Make `tree` a checkout of `commit` alone, one commit deep, and return it: a container runs the commit the launch
    recorded, whatever the working copy holds, and its programs read that commit from the checkout as they do here."""
    git = ["git", "-C", str(tree)]
    for argv in (["git", "init", "-q", str(tree)],
                 [*git, "fetch", "-q", "--depth", "1", str(repo), commit],
                 [*git, "checkout", "-q", "-B", CHECKOUT_BRANCH, "FETCH_HEAD"],
                 [*git, "rev-parse", "HEAD"]):
        result = run(argv, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise LaunchError(f"{shlex.join(argv)} failed ({result.returncode}): {result.stderr.strip()}")
    if result.stdout.strip() != commit:
        raise LaunchError(f"the checkout made for the containers is at {result.stdout.strip()!r}, not at {commit}")
    return tree


def container_entrypoint() -> Callable[..., Any]:
    """Return what a container runs for one job: its command from its directory with its exports, no core dump written
    by it (one would hold the keys the job was given), and the command's exit status as the call's answer.

    A job runs once, though Modal starts a call again when its container ends under it. So the call leaves `marker`
    on the volume and commits it before the command starts, and writes the exit status there and commits again before
    it answers. A call that finds its marker answers the status it holds, or `STARTED_TWICE` where it holds none,
    and runs nothing. A call that answered left what its command wrote.

    Defined inside this function so that it is sent to the container by value and imports nothing of this package
    there."""
    started_twice = STARTED_TWICE

    def run(argv: list[str], cwd: str, env: dict[str, str], volume_id: str, marker: str) -> Any:
        import os
        import resource
        import subprocess

        try:
            import modal
        except ImportError as error:
            print(f"this container holds no Modal client ({error}): nothing was run", flush=True)
            return 127

        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        results = modal.Volume.from_id(volume_id)
        # a container sees the volume as it was mounted: an earlier start's marker may have been committed since
        results.reload()
        os.makedirs(os.path.dirname(marker), exist_ok=True)
        try:
            os.close(os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            with open(marker, encoding="utf-8") as kept:
                answered = kept.read().strip()
            if answered.lstrip("-").isdigit():
                print(f"{marker}: Modal started this call again after its command ended with {answered}", flush=True)
                return int(answered)
            print(f"{marker}: Modal started this call again after its container ended, and a job runs once",
                  flush=True)
            return started_twice
        results.commit()
        try:
            code = subprocess.run(argv, cwd=cwd, env={**os.environ, **env}, check=False).returncode
        except OSError as error:
            print(f"{argv[0]}: {type(error).__name__}: {error}", flush=True)
            code = 127
        with open(marker, "w", encoding="utf-8") as kept:
            kept.write(f"{code}\n")
        results.commit()
        return code

    return run
