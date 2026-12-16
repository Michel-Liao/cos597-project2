from __future__ import annotations

import copy
import os
import stat
import sys
from pathlib import Path
from typing import Any, Callable, NamedTuple, Optional, Sequence

from ruleforge.core.errors import RuleForgeError
from ruleforge.core.provenance import CheckoutMismatch, repo_root

#: The checkout these programs were imported from.
REPO_ROOT = repo_root()
CONFIG_DIR = REPO_ROOT / "configs"
BASIC_SWEEPER = "hydra._internal.core_plugins.basic_sweeper.BasicSweeper"
#: `hydra.main`'s `version_base`: None is the installed hydra-core's own semantics.
VERSION_BASE: Optional[str] = None


class NoCheckout(RuleForgeError):
    """A job-side program run where no checkout's `configs/` is (an installed wheel)."""


class UncheckedJobs(RuleForgeError):
    """A command line whose jobs a checked program cannot lay out before Hydra runs them."""


class HydraJobs(NamedTuple):
    """What Hydra composes and runs for a program's command line."""

    #: The config Hydra composes before any job and configures its logging from; None when it composes none.
    launch: Optional[Any]
    jobs: list[Any]
    sweep: bool


def config_dir() -> str:
    """Return the checkout's config directory as Hydra's `config_path` takes it; refused where it is none."""
    if not Path(CONFIG_DIR).is_dir():
        raise NoCheckout(f"{CONFIG_DIR} is no directory: the launcher's job-side programs compose a checkout's "
                         "configs/ and run from a checkout's top (a launch's jobs do); run it from one")
    return str(CONFIG_DIR)


def check_top() -> Path:
    """Return the working directory, refused unless it is the top of the checkout these programs came from."""
    here = Path.cwd().resolve()
    if here != REPO_ROOT:
        raise CheckoutMismatch(
            f"this program runs from {here}, not from {REPO_ROOT}, the top of the checkout it imported ruleforge from: "
            "it would run that checkout's code and configs on the paths it reads from here. Run it from the top of "
            "the checkout whose code it should run, under that checkout's environment (uv run there) or with its "
            "src/ first on PYTHONPATH")
    return here


def run_program(task: Callable[[Any], Any], config_name: str, *,
                check: Optional[Callable[..., Any]] = None) -> None:
    """Run `task` under Hydra over the checkout's configs; with `check`, every job Hydra would run is checked first.
    """
    import hydra

    config_path = config_dir()
    check_top()
    if check is not None:
        check_jobs(task, config_path, config_name, sys.argv[1:], check)
    hydra.main(version_base=VERSION_BASE, config_path=config_path, config_name=config_name)(task)()


def check_jobs(task: Callable[[Any], Any], config_path: str, config_name: str, arguments: Sequence[str],
               check: Callable[..., Any]) -> None:
    """Check every job Hydra would run `task` on for `arguments` before Hydra makes anything: each job's config with
    `check`, then every place Hydra writes for it and for the command line. Nothing is written."""
    from hydra._internal.utils import run_and_report

    run_and_report(lambda: _check_jobs(task, config_path, config_name, arguments, check))


def _check_jobs(task: Callable[[Any], Any], config_path: str, config_name: str, arguments: Sequence[str],
                check: Callable[..., Any]) -> None:
    from hydra.core.hydra_config import HydraConfig
    from hydra.core.utils import env_override
    from omegaconf import open_dict, read_write

    launch, jobs, sweep = hydra_jobs(task, config_path, config_name, arguments)
    if launch is None:
        return
    held = HydraConfig.instance().cfg
    try:
        for job in jobs:
            HydraConfig.instance().set_config(job)
            try:
                output, unresolved = output_directory(job, sweep=sweep), None
            except Exception as error:
                output, unresolved = "", error
            task_cfg = copy.deepcopy(job)
            with read_write(task_cfg), open_dict(task_cfg):
                del task_cfg["hydra"]
            with env_override(job.hydra.job.env_set):
                check(task_cfg, workdir=None if unresolved is not None else job_workdir(job))
            if unresolved is not None:
                raise unresolved
            for place, what in hydra_places(job, output):
                refuse_place(place, what)
        HydraConfig.instance().set_config(launch)
        for place, what in hydra_launch_places(launch, sweep=sweep):
            refuse_place(place, what)
    finally:
        HydraConfig.instance().cfg = held


def hydra_jobs(task: Callable[[Any], Any], config_path: str, config_name: str,
               arguments: Sequence[str]) -> HydraJobs:
    """Return the configs Hydra would compose and run `task` on for `arguments`, composed as `hydra.main` composes them;
    a pickled rerun or another sweeper's sweep is refused."""
    from hydra import version
    from hydra._internal.core_plugins.basic_sweeper import BasicSweeper
    from hydra._internal.hydra import Hydra
    from hydra._internal.utils import (
        create_automatic_config_search_path,
        detect_calling_file_or_module_from_task_function,
        detect_task_name,
        get_args_parser,
    )
    from hydra.core.config_search_path import SearchPathQuery
    from hydra.core.global_hydra import GlobalHydra
    from hydra.core.override_parser.overrides_parser import OverridesParser
    from hydra.core.utils import validate_config_path
    from hydra.types import RunMode
    from omegaconf import OmegaConf, open_dict

    version.setbase(VERSION_BASE)
    args = get_args_parser().parse_args(list(arguments))
    if args.experimental_rerun is not None:
        raise UncheckedJobs("--experimental-rerun runs a pickled config, whose places this program cannot hold before "
                            "it writes them; run the job again with its arguments")
    config_name = config_name if args.config_name is None else args.config_name
    config_path = config_path if args.config_path is None else args.config_path
    validate_config_path(config_path)
    calling_file, calling_module = detect_calling_file_or_module_from_task_function(task)
    search_path = create_automatic_config_search_path(calling_file, calling_module, config_path)
    if args.config_dir is not None:
        search_path.prepend(provider="command-line", path=f"file://{os.path.abspath(args.config_dir)}",
                            anchor=SearchPathQuery(provider="schema"))
    hydra = Hydra.create_main_hydra2(task_name=detect_task_name(calling_file, calling_module),
                                     config_search_path=search_path)
    try:
        if args.help:
            return HydraJobs(hydra.compose_config(config_name, list(args.overrides), run_mode=RunMode.RUN), [], False)
        if args.resolve and args.cfg is None:
            return HydraJobs(None, [], False)
        if args.hydra_help:
            return HydraJobs(hydra.compose_config(None, list(args.overrides), run_mode=RunMode.RUN), [], False)
        commands = args.run + (args.cfg is not None) + args.multirun + args.shell_completion + (args.info is not None)
        if commands > 1 or not (args.run or args.multirun or commands == 0):
            return HydraJobs(None, [], False)
        overrides = list(args.overrides)
        mode = hydra.get_mode(config_name=config_name, overrides=overrides)
        if mode is None:
            mode = RunMode.MULTIRUN if args.multirun else RunMode.RUN
            overrides.append(f"hydra.mode={mode.name}")
        elif args.multirun and mode == RunMode.RUN:
            mode = RunMode.MULTIRUN
            overrides.append("hydra.mode=MULTIRUN")
        if mode == RunMode.RUN:
            job = hydra.compose_config(config_name, overrides, run_mode=RunMode.RUN)
            return HydraJobs(copy.deepcopy(job), [job], False)
        master = hydra.compose_config(config_name, overrides, run_mode=RunMode.MULTIRUN)
        sweeper = OmegaConf.select(master, "hydra.sweeper._target_")
        if sweeper != BASIC_SWEEPER:
            raise UncheckedJobs(f"hydra.sweeper {sweeper}: this program lays out only {BASIC_SWEEPER}'s jobs, to "
                                "check each before Hydra makes anything")
        params = OmegaConf.select(master, "hydra.sweeper.params") or {}
        task_overrides = OmegaConf.to_container(master.hydra.overrides.task, resolve=False)
        sweep = OverridesParser.create(config_loader=hydra.config_loader).parse_overrides(
            [*(f"{key}={value}" for key, value in params.items()), *task_overrides])
        jobs = [hydra.config_loader.load_sweep_config(master, list(job))
                for batch in BasicSweeper.split_arguments(sweep, None) for job in batch]
        for number, job in enumerate(jobs):
            with open_dict(job):
                job.hydra.job.id = job.hydra.job.num = number
        return HydraJobs(master, jobs, True)
    finally:
        GlobalHydra.instance().clear()


SAVED_CONFIGS = ("config.yaml", "hydra.yaml", "overrides.yaml")
MULTIRUN_CONFIG = "multirun.yaml"


def output_directory(job: Any, *, sweep: bool) -> str:
    """Return the directory Hydra makes for `job`, resolved as `run_job` resolves it; sets the job's
    `hydra.runtime.output_dir`."""
    from hydra.core.hydra_config import HydraConfig
    from omegaconf import OmegaConf, open_dict, read_write

    keys = ("hydra.sweep.dir", "hydra.sweep.subdir") if sweep else ("hydra.run.dir",)
    output = os.path.join(*(str(OmegaConf.select(job, key)) for key in keys))
    with read_write(job.hydra.runtime), open_dict(job.hydra.runtime):
        job.hydra.runtime.output_dir = os.path.abspath(output)
    HydraConfig.instance().set_config(job)
    return output


def job_workdir(job: Any) -> Optional[str]:
    """Return the directory `job` reads its relative paths from under `hydra.job.chdir`, else None."""
    return os.path.realpath(job.hydra.runtime.output_dir) if job.hydra.job.chdir else None


def hydra_places(job: Any, output: str) -> list[tuple[str, str]]:
    """Return the places Hydra writes for one job, each with what it is: its output directory, its saved configs and its
    log files."""
    places = [(output, "Hydra's output directory")]
    if job.hydra.output_subdir is not None:
        saved = os.path.join(job.hydra.runtime.output_dir, str(job.hydra.output_subdir))
        places += [(saved, "the directory Hydra saves the job's configs in (hydra.output_subdir)"),
                   *((os.path.join(saved, name), f"the {name} Hydra saves there") for name in SAVED_CONFIGS)]
    workdir = job_workdir(job)
    places += [(str(handler.filename) if workdir is None else os.path.join(workdir, str(handler.filename)),
                "a log file of hydra.job_logging") for handler in _handlers(job, "hydra.job_logging")]
    return places


def hydra_launch_places(config: Any, *, sweep: bool) -> list[tuple[str, str]]:
    """Return the places Hydra writes for a command line beside its jobs': its logging files and, for a sweep, its
    directory, master config and submitit folder."""
    from omegaconf import OmegaConf

    places = [(str(handler.filename), "a log file of hydra.hydra_logging")
              for handler in _handlers(config, "hydra.hydra_logging")]
    if sweep:
        directory = str(config.hydra.sweep.dir)
        places += [(directory, "Hydra's sweep directory"),
                   (os.path.join(directory, MULTIRUN_CONFIG), f"the {MULTIRUN_CONFIG} Hydra saves there")]
        folder = OmegaConf.select(config, "hydra.launcher.submitit_folder")
        if folder is not None:
            places.append((str(folder), "submitit's folder (hydra.launcher.submitit_folder)"))
    return places


def refuse_place(place: str, what: str) -> None:
    """Refuse a place Hydra writes on a pinned root's path, through a symlink, or with a hard link elsewhere."""
    from ruleforge.evaluate.api import CampaignError, refuse_pinned

    refuse_pinned(place, what)
    try:
        info = os.stat(place)
    except OSError:
        return
    if stat.S_ISREG(info.st_mode) and info.st_nlink > 1:
        raise CampaignError(f"{what} {place} is a file with {info.st_nlink} names (hard links): a write there would "
                            "change it under each of them, which no path shows -- a file of a root a committed golden "
                            "pins among them, possibly; remove it, or replace it with a file of its own")


def _handlers(config: Any, node: str) -> list[Any]:
    from omegaconf import OmegaConf

    return [handler for handler in (OmegaConf.select(config, f"{node}.handlers") or {}).values()
            if "filename" in handler]
