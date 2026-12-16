from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Optional

import yaml
from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import OmegaConfBaseException

from ruleforge.cli.common import Assignment, CliError, rebased
from ruleforge.cli.schema import JUDGE_PATH_OPTIONS

#: The group a model config is selected from in a composed config.
MODEL_GROUP = "model"


def is_named(value: str) -> bool:
    """Return whether ``value`` names a model config of the model group (not a file, not built from its spelling)."""
    return (":" not in value and value != "fake" and "/" not in value and "\\" not in value
            and Path(value).suffix not in (".yaml", ".yml"))


def judge_node(value: str, *, cwd: Path) -> DictConfig:
    """Return the model config ``value`` names, its path options absolute."""
    from ruleforge.judges import JudgeError, resolve

    if is_named(value):
        from ruleforge.judges.base import model_config_names, model_config_path

        named = model_config_path(value)
        if named is None:
            raise CliError(f"--judge {value}: no model config named {value!r} (there are "
                           f"{', '.join(model_config_names())}); or give a YAML file, fake[:SEED] or PROVIDER:MODEL")
        return _loaded(named, by_name=True)
    path = Path(value).expanduser()
    if path.suffix in (".yaml", ".yml") or path.is_file():
        return _loaded(path if path.is_absolute() else cwd / path)
    try:
        spec = resolve(value)
    except (JudgeError, OmegaConfBaseException, TypeError, ValueError) as error:
        raise CliError(f"--judge {value}: {error}") from error
    return OmegaConf.create(spec.options.written())


def judge_assignment(value: str, spelling: str, *, node: str, cwd: Path, name: str) -> Assignment:
    """Return the assignment for a judge given by flag or sweep: a config's name selects it from the model group;
    anything else becomes an option of the group and is selected."""
    if is_named(value):
        return Assignment(key=node, override=f"{MODEL_GROUP}@{node}={value}", spelling=spelling, group=True)
    return Assignment(key=node, override=f"{MODEL_GROUP}@{node}={name}", spelling=spelling, group=True,
                      files={f"{MODEL_GROUP}/{name}.yaml": judge_node(value, cwd=cwd)})


def judge_flag(args: argparse.Namespace, name: str, node: str, cwd: Path) -> Optional[Assignment]:
    """Return the assignment ``--<name>`` makes of config node ``node``, when it is given."""
    value = getattr(args, name)
    if value is None:
        return None
    return judge_assignment(value, f"--{name} {value}", node=node, cwd=cwd, name=f"__ruleforge_{name}__")


def engine_gpus(spec: Any) -> int:
    """The GPUs a judge's local engine takes (its tensor-parallel size); none for a judge without one."""
    return int(spec.options.get("tp_size") or 1) if spec.capabilities().local_engine else 0


def _loaded(path: Path, *, by_name: bool = False) -> DictConfig:
    try:
        node = OmegaConf.load(path)
    except (OSError, OmegaConfBaseException, ValueError, yaml.YAMLError) as error:
        raise CliError(f"--judge {path}: not a model config ({error})") from error
    if not isinstance(node, DictConfig):
        raise CliError(f"--judge {path}: not a model config (a mapping)")
    if by_name:
        from ruleforge.judges.base import as_packaged

        node = as_packaged(node)
    written = OmegaConf.to_container(node, resolve=False)
    for option in JUDGE_PATH_OPTIONS:
        if isinstance(written.get(option), str):
            node[option] = rebased(written[option], path.parent)
    return node


def judge_spec(node: Any) -> Any:
    """Return the judge a composed model config node describes, a batch transport's ``batch_root`` absolute."""
    from ruleforge.judges import JudgeError, JudgeSpec

    try:
        return absolute_batch_root(JudgeSpec.from_config(node))
    except (JudgeError, OmegaConfBaseException, TypeError, ValueError) as error:
        raise CliError(f"the judge's model config is refused: {error}") from error


def absolute_batch_root(spec: Any) -> Any:
    """Return ``spec`` with a batch transport's ``batch_root`` absolute."""
    try:
        given = spec.options.batch_root if spec.capabilities().batch else None
    except OmegaConfBaseException:
        return spec
    if not given:
        return spec
    place = os.path.join(os.getcwd(), os.path.expanduser(str(given)))
    return spec if place == given else spec.with_options(batch_root=place)
