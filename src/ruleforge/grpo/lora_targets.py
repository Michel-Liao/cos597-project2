from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Sequence

from ruleforge.grpo.lora_parity import (
    ADAPTER_WEIGHTS_FNAME,
    DEFAULT_TARGET_MODULES,
    AdapterReport,
    _meta_model,
    inspect_adapter,
)
from ruleforge.judges.weights import ParityError


def in_scope(path: str, target_modules: Sequence[str], module_scope: str | None = None) -> bool:
    """Return whether module `path` is a target: its leaf is one of `target_modules`, below `module_scope` when given.
    """
    return path.rpartition(".")[2] in target_modules and (module_scope is None or path.startswith(module_scope))


def peft_target_modules(target_modules: Sequence[str], module_scope: str | None = None) -> list[str] | str:
    """Return PEFT's `target_modules`: the leaves unscoped, else one full-match regex over the module path."""
    if module_scope is None:
        return list(target_modules)
    leaves = "|".join(re.escape(target) for target in target_modules)
    return rf"{re.escape(module_scope)}.*\.(?:{leaves})"


def make_scoped_adapter(
    model_path: Path,
    out_dir: Path,
    *,
    module_scope: str,
    target_modules: Sequence[str] = DEFAULT_TARGET_MODULES,
    rank: int = 8,
    alpha: float = 16.0,
    seed: int = 0,
    b_std: float = 2e-3,
) -> AdapterReport:
    """Write a PEFT adapter over the `target_modules` below `module_scope` of `model_path`'s own class, keyed by PEFT on
    the meta device; `b_std` 0 gives an adapter that changes nothing."""
    import torch
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
    from safetensors.torch import save_file

    model = _meta_model(model_path)
    module_names = [name for name, _ in model.named_modules()]
    unmatched = [t for t in target_modules if not any(in_scope(n, (t,), module_scope) for n in module_names)]
    if unmatched:
        raise ParityError(f"target modules {unmatched} match no module of {model_path} below {module_scope!r}")
    config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=0.0,
        bias="none",
        target_modules=peft_target_modules(target_modules, module_scope),
        base_model_name_or_path=str(model_path),
    )
    peft_model = get_peft_model(model, config)
    shapes = {key: tuple(value.shape) for key, value in get_peft_model_state_dict(peft_model).items()}
    generator = torch.Generator().manual_seed(seed)
    tensors = {}
    for key in sorted(shapes):
        shape = shapes[key]
        if key.endswith(".lora_A.weight"):
            bound = 1.0 / math.sqrt(shape[1])
            value = (torch.rand(shape, generator=generator) * 2.0 - 1.0) * bound
        else:
            value = torch.randn(shape, generator=generator) * b_std
        tensors[key] = value.contiguous()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    peft_model.peft_config["default"].save_pretrained(str(out_dir))
    save_file(tensors, str(out_dir / ADAPTER_WEIGHTS_FNAME), metadata={"format": "pt"})
    return inspect_adapter(out_dir, module_names=module_names)

