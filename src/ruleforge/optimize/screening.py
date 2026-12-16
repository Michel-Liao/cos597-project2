from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Collection, Dict, List, Mapping, Optional, Sequence

from ruleforge.core.artifacts import compute_scenario_id
from ruleforge.core.constants import SCREEN_SCENARIO_SET_FNAME, SCREENED_SCENARIO_SET_FNAME
from ruleforge.core.files import process_jsonl_file
from ruleforge.optimize.config import RAConfig
from ruleforge.optimize.input_output import save_data_to_jsonl
from ruleforge.tasks.history import format_gate_failure, passes_intent_gate

_DEFAULTS = RAConfig()


@dataclass(frozen=True)
class Screening:
    """How a rule-amendment step screens its candidates: all are scored on a dev subset of `size` scenarios of the
    step's set, and the `top_k` that score highest there go on to the whole set."""

    size: int
    top_k: int

    def __post_init__(self) -> None:
        for name in ("size", "top_k"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                key = "screen_size" if name == "size" else "screen_top_k"
                raise ValueError(f"rule_amendment.{key}={value!r}: it must be a whole number of at least 1")

    @classmethod
    def from_config(cls, ra_cfg: Any) -> Optional["Screening"]:
        """Return the screening a `rule_amendment` config (a DictConfig or a mapping) holds, or None when its
        `screen_size` is 0 or absent."""
        size = ra_cfg.get("screen_size", _DEFAULTS.screen_size)
        if size is None or (not isinstance(size, bool) and size == 0):
            return None
        top_k = ra_cfg.get("screen_top_k")
        return cls(size=size, top_k=_DEFAULTS.screen_top_k if top_k is None else top_k)

    def applies(self, scenarios: int, candidates: int) -> bool:
        """Return whether a step of `candidates` candidates on `scenarios` scenarios is screened: only when the dev
        subset is smaller than the set and the screen can leave a candidate out."""
        return scenarios > self.size and candidates > self.top_k

    def plan(self, scenario_set_path: Path, directory: Path, *, candidates: int, seed: int,
             skipped: Collection[str] = frozenset()) -> Optional["ScreenPlan"]:
        """Return how a step of `candidates` candidates on the scenarios at `scenario_set_path` is screened, its two
        scenario files written to `directory`, or None for a step that is not (`applies`, over the scenarios not in
        `skipped`). The dev subset is drawn with `seed`."""
        rows = list(process_jsonl_file(scenario_set_path))
        judged = sum(1 for row in rows if compute_scenario_id(row) not in skipped)
        if not self.applies(judged, candidates):
            return None
        ordered, dev_count = dev_first(rows, self.size, seed, skipped)
        plan = ScreenPlan(self, seed, directory / SCREEN_SCENARIO_SET_FNAME, directory / SCREENED_SCENARIO_SET_FNAME,
                          [compute_scenario_id(row) for row in ordered[:dev_count]], judged)
        save_data_to_jsonl(ordered[:dev_count], plan.dev_path)
        save_data_to_jsonl(ordered, plan.ordered_path)
        return plan


@dataclass(frozen=True)
class ScreenPlan:
    """A screened step's scenarios: its screening and seed, the dev subset's file, the step's set with that subset
    first, the subset's scenario ids and how many scenarios the step judges."""

    screening: Screening
    seed: int
    dev_path: Path
    ordered_path: Path
    dev_ids: List[str]
    judged: int

    def record(self, rewards: Mapping[int, Mapping[str, Any]], chosen: Sequence[int]) -> Dict[str, Any]:
        """Return what `screen.json` records: the screen's size and finalist count, the seed, the dev subset, each
        candidate's reward on it and the finalists, best first; and, when the intent gate turned any away
        (`gate_rejected`), the candidates it kept from the whole set, each with why in its reward's row
        (`gate_failure`, as `format_gate_failure` words it)."""
        rejected = gate_rejected(rewards)
        return {**self._record(rewards, chosen), **({"gate_rejected": rejected} if rejected else {})}

    def _record(self, rewards: Mapping[int, Mapping[str, Any]], chosen: Sequence[int]) -> Dict[str, Any]:
        return {"size": self.screening.size, "top_k": self.screening.top_k, "seed": self.seed,
                "dev_subset": self.dev_ids,
                "rewards": {str(index): {"effective_reward": reward["effective_reward"],
                                         "entropy_reward": reward["entropy_reward"],
                                         "regularization_penalty": reward["regularization_penalty"],
                                         "scored": len(reward["per_scenario_rewards"]),
                                         **_gate_failure(reward)}
                            for index, reward in rewards.items()},
                "finalists": list(chosen)}


def _gate_failure(reward: Mapping[str, Any]) -> Dict[str, str]:
    failure = format_gate_failure(reward)
    return {} if failure is None else {"gate_failure": failure}


def _rank(seed: int, scenario_id: str) -> str:
    return hashlib.sha256(f"ruleforge-screen|{seed}|{scenario_id}".encode("utf-8")).hexdigest()


def dev_subset(scenario_ids: Sequence[str], size: int, seed: int) -> List[str]:
    """Return the dev subset of a scenario set: the `size` scenarios whose digest with the run's seed sorts first, in
    the set's order. It does not depend on the set's order, and as the set grows a scenario leaves it only for a new
    one that sorts before it."""
    chosen = set(sorted(set(scenario_ids), key=lambda scenario_id: _rank(seed, scenario_id))[:size])
    found: List[str] = []
    for scenario_id in scenario_ids:
        if scenario_id in chosen:
            chosen.discard(scenario_id)
            found.append(scenario_id)
    return found


def dev_first(rows: Sequence[Mapping[str, Any]], size: int, seed: int,
              left_out: Collection[str] = frozenset()) -> tuple[List[Mapping[str, Any]], int]:
    """Return a scenario set's rows with its dev subset first, each part in the set's order, and how many rows that
    subset holds. The scenarios in `left_out` (ids) are never in the dev subset."""
    ids = [compute_scenario_id(row) for row in rows]
    dev = set(dev_subset([scenario_id for scenario_id in ids if scenario_id not in left_out], size, seed))
    first, rest, seen = [], [], set()
    for row, scenario_id in zip(rows, ids):
        if scenario_id in dev and scenario_id not in seen:
            seen.add(scenario_id)
            first.append(row)
        else:
            rest.append(row)
    return [*first, *rest], len(first)


def gate_rejected(rewards: Mapping[int, Mapping[str, Any]]) -> List[int]:
    """Return the candidates whose reward failed the run's intent gate (`passes_intent_gate`), in index order: none
    of them may be kept, whatever it scored."""
    return sorted(index for index, reward in rewards.items() if not passes_intent_gate(reward))


def finalists(rewards: Mapping[int, Mapping[str, Any]], top_k: int) -> List[int]:
    """Return the `top_k` candidates with the highest effective reward on the dev subset, best first; a tie goes to
    the lower index. A candidate that failed the intent gate is not among them: it cannot be kept, so the whole set
    is not judged for it."""
    rejected = set(gate_rejected(rewards))
    ranked = sorted((index for index in rewards if index not in rejected),
                    key=lambda index: (-rewards[index]["effective_reward"], index))
    return ranked[:top_k]


__all__ = ["ScreenPlan", "Screening", "dev_first", "dev_subset", "finalists", "gate_rejected"]
