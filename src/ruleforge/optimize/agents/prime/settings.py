from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from ruleforge.optimize.agents.prime.relay import RELAYED
from ruleforge.optimize.config import RAConfig

_DEFAULTS = RAConfig()
#: The provider name a session's models.json gives the endpoint.
PROVIDER = "endpoint"
#: How much a session's model may think (`prime-agent --thinking`).
THINKING_LEVELS = ("off", "minimal", "low", "medium", "high", "xhigh", "max")
#: What Prime Agent is told so that it starts without its network services: no telemetry, no update or catalog fetch.
OFFLINE = {"PI_OFFLINE": "1", "DO_NOT_TRACK": "1", "PRIME_AGENT_TELEMETRY": "0", "PI_SKIP_VERSION_CHECK": "1"}
#: The hosts a session reaches without a proxy, added to those its environment names already.
LOCAL_HOSTS = "localhost,127.0.0.1"


@dataclass(frozen=True)
class PrimeAgentSettings:
    """How the Prime Agent amender runs its sessions, from the `prime_agent_*` keys of the run's `rule_amendment`
    config: each field is its key without `prime_agent_` (config.PRIME_AGENT_KEYS; a test holds the two equal)."""

    #: The directory of a Prime Agent release: its `prime-agent` binary beside `prime-agent-runtime/`.
    dir: str = _DEFAULTS.prime_agent_dir
    #: The Python environment its REPL runs in (`prime-agent --prime-agent-bootstrap` makes it).
    kernel_venv: str = _DEFAULTS.prime_agent_kernel_venv
    #: The OpenAI-compatible endpoint that serves the model, with its `/v1`.
    base_url: str = _DEFAULTS.prime_agent_base_url
    #: The model's name at that endpoint, or at `provider`.
    model: str = _DEFAULTS.prime_agent_model
    #: `PROVIDER`: the endpoint at `base_url` serves the model. A name of `relay.RELAYED`: that provider of Prime
    #: Agent's own catalog does, which bills each call; the sessions reach it through the trainer's relay, which keeps
    #: its key, and `base_url`, `context_window` and `max_new_tokens` are then the relay's and the catalog's, not these.
    provider: str = _DEFAULTS.prime_agent_provider
    #: One of `THINKING_LEVELS`.
    thinking: str = _DEFAULTS.prime_agent_thinking
    context_window: int = _DEFAULTS.prime_agent_context_window
    max_new_tokens: int = _DEFAULTS.prime_agent_max_new_tokens
    max_turns: int = _DEFAULTS.prime_agent_max_turns
    max_tokens: int = _DEFAULTS.prime_agent_max_tokens
    step_wall_seconds: float = _DEFAULTS.prime_agent_step_wall_seconds
    refine: bool = _DEFAULTS.prime_agent_refine
    sandbox: bool = _DEFAULTS.prime_agent_sandbox

    def __post_init__(self) -> None:
        for name in ("dir", "kernel_venv", "model", "provider", *(("base_url",) if self.served_here else ())):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"rule_amendment.prime_agent_{name} is unset: the Prime Agent amender needs it")
        if not self.served_here and self.base_url:
            raise ValueError(f"rule_amendment.prime_agent_base_url={self.base_url!r} names an endpoint no session "
                             f"would call: rule_amendment.prime_agent_provider={self.provider!r} serves the model. "
                             "Leave it empty, or set the provider to 'endpoint'")
        if not self.served_here and self.provider not in RELAYED:
            raise ValueError(f"rule_amendment.prime_agent_provider={self.provider!r}: it is 'endpoint' or one of "
                             f"{', '.join(sorted(RELAYED))}, the providers the trainer's relay keeps the key of")
        if not self.served_here and self.sandbox is False:
            raise ValueError(f"rule_amendment.prime_agent_sandbox=false with prime_agent_provider={self.provider!r}: "
                             "without the sandbox a session's code can read the trainer's environment, which holds "
                             "the provider's key")
        if self.thinking not in THINKING_LEVELS:
            raise ValueError(f"rule_amendment.prime_agent_thinking={self.thinking!r}: it is one of "
                             f"{', '.join(THINKING_LEVELS)}")
        for name in ("context_window", "max_new_tokens", "max_turns", "max_tokens"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"rule_amendment.prime_agent_{name}={value!r}: it must be a whole number of at "
                                 "least 1")
        for name in ("refine", "sandbox"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"rule_amendment.prime_agent_{name}={getattr(self, name)!r}: it must be true or "
                                 "false")
        seconds = self.step_wall_seconds
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not 0 < seconds < math.inf:
            raise ValueError(f"rule_amendment.prime_agent_step_wall_seconds={seconds!r}: it must be a finite number "
                             "above 0")

    @classmethod
    def from_config(cls, ra_cfg: Any) -> "PrimeAgentSettings":
        """Return the settings a `rule_amendment` config (a DictConfig or a mapping) holds."""
        def given(name: str) -> Any:
            value = ra_cfg.get(f"prime_agent_{name}")
            return getattr(_DEFAULTS, f"prime_agent_{name}") if value is None else value

        return cls(**{name: given(name) for name in cls.__dataclass_fields__})

    @property
    def binary(self) -> Path:
        return Path(self.dir) / "prime-agent"

    @property
    def served_here(self) -> bool:
        """Return whether the model is the endpoint's at `base_url`, not a billed provider's."""
        return self.provider == PROVIDER

    def models(self, relay_url: Optional[str] = None) -> Dict[str, Any]:
        """Return the models.json that names the endpoint as Prime Agent's one provider and model; where the model is
        a provider's of Prime Agent's own catalog, one that gives that provider `relay_url` as its address."""
        if not self.served_here:
            if not relay_url:
                raise ValueError(f"the provider {self.provider!r} is reached through a relay: pass its address")
            return {"providers": {self.provider: {"baseUrl": relay_url}}}
        return {"providers": {PROVIDER: {
            "baseUrl": self.base_url, "apiKey": "EMPTY", "api": "openai-completions",
            "compat": {"supportsStore": False, "supportsDeveloperRole": False, "supportsReasoningEffort": False,
                       "maxTokensField": "max_tokens"},
            "models": [{"id": self.model, "reasoning": False, "input": ["text"],
                        "contextWindow": self.context_window, "maxTokens": self.max_new_tokens}]}}}

    def agent_settings(self) -> Dict[str, Any]:
        """Return the settings.json of the run's agent directory: the provider's model, and no telemetry."""
        return {"defaultProvider": self.provider, "defaultModel": self.model,
                "telemetry": {"enabled": False, "noticeShown": True}}

    def command(self, prompts: List[str], *, gate: Optional[str] = None, resume: Optional[str] = None) -> List[str]:
        """Return the command of one headless session answering `prompts` in turn (a prompt starting with `@` names a
        file): autonomous until `gate` (a shell command run in its working directory) passes or a limit is reached,
        or a `resume`d session's next prompts."""
        command = [str(self.binary), "--mode", "json", "--provider", self.provider, "--model", self.model,
                   "--thinking", self.thinking]
        if resume is not None:
            command += ["--resume", resume]
        if gate is not None:
            command += ["--autonomous", "--autonomous-gate", gate, "--autonomous-max-turns", str(self.max_turns),
                        "--autonomous-max-tokens", str(self.max_tokens), "--autonomous-timeout-ms",
                        str(int(self.step_wall_seconds * 1000))]
        return [*command, "-p", *prompts]

    def environment(self, agent_dir: Path, base: Mapping[str, str]) -> Dict[str, str]:
        """Return what a session's environment adds to `base`: the run's agent directory as its state and home, the
        REPL's Python environment, no network service of Prime Agent's own, and the local hosts among those reached
        without a proxy."""
        direct = {name: ",".join(filter(None, [base.get(name), LOCAL_HOSTS])) for name in ("NO_PROXY", "no_proxy")}
        return {**OFFLINE, **direct, "PRIME_AGENT_CODING_AGENT_DIR": str(agent_dir), "HOME": str(agent_dir),
                "PRIME_AGENT_KERNEL_VENV": self.kernel_venv}

    def record(self) -> Dict[str, Any]:
        """Return the settings as a trace records them."""
        return asdict(self)


__all__ = ["LOCAL_HOSTS", "OFFLINE", "PROVIDER", "PrimeAgentSettings", "THINKING_LEVELS"]
