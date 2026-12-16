from __future__ import annotations

import math
from dataclasses import InitVar, asdict, dataclass
from typing import Any, Dict, Optional

from ruleforge.optimize.agents.rlm.sandbox import SandboxLimits
from ruleforge.optimize.config import RAConfig

_DEFAULTS = RAConfig()
#: Seconds of CPU a worker may use beyond the step's wall budget (its start, its last cell).
LIFETIME_CPU_MARGIN = 120


#: The config section whose `rlm_*` and `clm_*` keys hold the rule amender's settings; a refusal names its key by it.
RULE_AMENDMENT = "rule_amendment"


def _given(cfg: Any, key: str, default: Any) -> Any:
    value = cfg.get(key, default)
    return default if value is None else value


@dataclass(frozen=True)
class RLMSettings:
    """A REPL agent's caps, from the `rlm_*` keys of its section of the run's config (RAConfig's defaults for those it
    leaves out): each field is its key without `rlm_` (config.RLM_KEYS; a test holds the two equal). Root turns sample
    at the agent's `posterior_sampling_temperature`. `section` is the config section a refusal names."""

    max_root_turns: int = _DEFAULTS.rlm_max_root_turns
    max_sub_calls: int = _DEFAULTS.rlm_max_sub_calls
    max_sub_rounds_per_turn: int = _DEFAULTS.rlm_max_sub_rounds_per_turn
    root_max_new_tokens: int = _DEFAULTS.rlm_root_max_new_tokens
    sub_max_new_tokens: int = _DEFAULTS.rlm_sub_max_new_tokens
    sub_prompt_max_tokens: int = _DEFAULTS.rlm_sub_prompt_max_tokens
    sub_temperature: float = _DEFAULTS.rlm_sub_temperature
    max_stdout_chars: int = _DEFAULTS.rlm_max_stdout_chars
    cell_cpu_seconds: float = _DEFAULTS.rlm_cell_cpu_seconds
    cell_wall_seconds: float = _DEFAULTS.rlm_cell_wall_seconds
    step_wall_seconds: float = _DEFAULTS.rlm_step_wall_seconds
    root_temperature: float = _DEFAULTS.posterior_sampling_temperature
    section: InitVar[str] = RULE_AMENDMENT

    def __post_init__(self, section: str) -> None:
        for name in ("max_root_turns", "max_sub_rounds_per_turn", "root_max_new_tokens", "sub_max_new_tokens",
                     "sub_prompt_max_tokens", "max_stdout_chars"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{section}.rlm_{name}={value!r}: it must be a whole number of at least 1")
        if isinstance(self.max_sub_calls, bool) or not isinstance(self.max_sub_calls, int) or self.max_sub_calls < 0:
            raise ValueError(f"{section}.rlm_max_sub_calls={self.max_sub_calls!r}: it must be a whole number of "
                             "at least 0")
        if self.max_stdout_chars < 30:
            raise ValueError(f"{section}.rlm_max_stdout_chars={self.max_stdout_chars}: it must be at least 30")
        for name in ("cell_cpu_seconds", "cell_wall_seconds", "step_wall_seconds"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < math.inf:
                raise ValueError(f"{section}.rlm_{name}={value!r}: it must be a finite number above 0")
        for name, key in (("sub_temperature", "rlm_sub_temperature"),
                          ("root_temperature", "posterior_sampling_temperature")):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < math.inf:
                raise ValueError(f"{section}.{key}={value!r}: it must be a finite number of at least 0")

    @classmethod
    def from_config(cls, cfg: Any, section: str = RULE_AMENDMENT) -> "RLMSettings":
        """Return the settings a `section` of a run's config (a DictConfig or a mapping) holds."""
        return cls(**{name: _given(cfg, f"rlm_{name}", default) for name, default in asdict(cls()).items()
                      if name != "root_temperature"},
                   root_temperature=_given(cfg, "posterior_sampling_temperature",
                                           _DEFAULTS.posterior_sampling_temperature), section=section)

    @property
    def stored_stdout_chars(self) -> int:
        """Return how much of a cell's printed output its trace keeps: ten times what it shows."""
        return 10 * self.max_stdout_chars

    def limits(self) -> SandboxLimits:
        """Return a worker's limits: the cell CPU budget, and CPU for the step's whole wall budget."""
        return SandboxLimits(cell_cpu_seconds=float(self.cell_cpu_seconds),
                             lifetime_cpu_seconds=int(math.ceil(self.step_wall_seconds)) + LIFETIME_CPU_MARGIN)

    def record(self) -> Dict[str, Any]:
        """Return the settings as a trace records them."""
        return {**asdict(self), "stored_stdout_chars": self.stored_stdout_chars, **self.limits().worker()}


@dataclass(frozen=True)
class CLMSettings:
    """The budgets of a REPL agent's editable context, from the `clm_*` keys of its section of the run's config
    (RAConfig's defaults for those it leaves out): each field is its key without `clm_` (config.CLM_KEYS; a test holds
    the two equal). `section` is the config section a refusal names."""

    context_max_tokens: int = _DEFAULTS.clm_context_max_tokens
    reminder_tokens: int = _DEFAULTS.clm_reminder_tokens
    notebook_max_tokens: int = _DEFAULTS.clm_notebook_max_tokens
    notebook_max_root_turns: int = _DEFAULTS.clm_notebook_max_root_turns
    section: InitVar[str] = RULE_AMENDMENT

    def __post_init__(self, section: str) -> None:
        for name, value in asdict(self).items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{section}.clm_{name}={value!r}: it must be a whole number of at least 1")
        for name in ("reminder_tokens", "notebook_max_tokens"):
            if getattr(self, name) >= self.context_max_tokens:
                raise ValueError(f"{section}.clm_{name}={getattr(self, name)}: it must be below "
                                 f"clm_context_max_tokens={self.context_max_tokens}")

    @classmethod
    def from_config(cls, cfg: Any, section: str = RULE_AMENDMENT) -> Optional["CLMSettings"]:
        """Return the budgets a `section` of a run's config (a DictConfig or a mapping) holds, or None with its `clm`
        off; one that sets `clm` without `rlm` is refused."""
        if not cfg.get("clm", False):
            return None
        if not cfg.get("rlm", False):
            raise ValueError(f"{section}.clm=true edits a REPL agent's context: set {section}.rlm=true too")
        return cls(**{name: _given(cfg, f"clm_{name}", default) for name, default in asdict(cls()).items()},
                   section=section)

    def record(self) -> Dict[str, Any]:
        """Return the budgets as a trace records them."""
        return asdict(self)


__all__ = ["CLMSettings", "RLMSettings", "RULE_AMENDMENT"]
