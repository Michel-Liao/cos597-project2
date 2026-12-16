from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List

from ruleforge.core.artifacts import compute_scenario_id
from ruleforge.core.constants import DEDUPLICATION_FNAME, GENERATION_ROUNDS_FNAME
from ruleforge.core.files import write_json_sidecar
from ruleforge.tasks.history import SGSingleExperience

logger = logging.getLogger(__name__)

#: Why a scenario was passed over: the accumulated set holds it, or the step selected it already.
ACCUMULATED, SELECTED = "accumulated", "selected"


@dataclass
class Deduplication:
    """One scenario generation step's selection. With ``enabled``, it never takes a scenario (by scenario id) the
    accumulated set holds (``held``) or one the step selected already, and ``dropped`` records each passed over in the
    pass that made the selection. Without it, it takes the ranked scenarios as they come."""

    held: frozenset[str]
    enabled: bool = True
    dropped: List[Dict[str, Any]] = field(default_factory=list)

    @classmethod
    def over(cls, accumulated: Iterable[SGSingleExperience], enabled: bool) -> "Deduplication":
        if not enabled:
            return cls(frozenset(), enabled=False)
        return cls(frozenset(compute_scenario_id(experience["scenario"]) for experience in accumulated))

    def take(self, ranked: Iterable[SGSingleExperience], selected: List[SGSingleExperience], count: int) -> None:
        """Append to ``selected`` the scenarios of ``ranked``, best first, until it holds ``count``."""
        chosen = {compute_scenario_id(experience["scenario"]) for experience in selected} if self.enabled else set()
        for experience in ranked:
            if len(selected) >= count:
                break
            if self.enabled:
                scenario_id = compute_scenario_id(experience["scenario"])
                reason = ACCUMULATED if scenario_id in self.held else SELECTED if scenario_id in chosen else None
                if reason is not None:
                    self.dropped.append({"scenario_id": scenario_id, "duplicate_of": reason,
                                         "entropy_reward": experience["entropy_reward"]})
                    continue
                chosen.add(scenario_id)
            selected.append(experience)

    def record(self, sg_dir: Path, selected: List[SGSingleExperience], target: int) -> Path:
        """Write the step's record into ``sg_dir`` and log what was dropped, and any shortfall the pool's duplicates
        left."""
        short = len(selected) < target
        logger.info("Scenario generation: %d duplicate scenarios passed over, %d selected", len(self.dropped),
                    len(selected))
        if short:
            logger.warning("Scenario generation: the pool held only %d unique scenarios the accumulated set does not "
                           "hold, below the target of %d", len(selected), target)
        return write_json_sidecar(Path(sg_dir) / DEDUPLICATION_FNAME, {
            "target": target, "selected": len(selected), "dropped": len(self.dropped), "pool_exhausted": short,
            "dropped_scenarios": self.dropped})


@dataclass
class GenerationRounds:
    """A scenario generation step's rounds of batches. For each round it records the batches, the scenarios scored and
    how many of them the run skips, the rest new to the step and to the accumulated set (``held``, by scenario id, with
    deduplication on or off), how many of those reached the threshold, and the step's selection above the threshold
    when the round ended, which alone decides a second round."""

    held: frozenset[str]
    threshold: float
    target: int
    rounds: List[Dict[str, Any]] = field(default_factory=list)
    seen: set[str] = field(default_factory=set)

    @classmethod
    def over(cls, accumulated: Iterable[SGSingleExperience], threshold: float, target: int) -> "GenerationRounds":
        return cls(frozenset(compute_scenario_id(experience["scenario"]) for experience in accumulated), threshold,
                   target)

    def add(self, batches: range, scored: List[SGSingleExperience], kept: List[SGSingleExperience],
            selected_above: int) -> None:
        """Record a round of ``batches`` that scored ``scored``, of which the run keeps ``kept`` (the rest it skips),
        and ended with ``selected_above`` selected."""
        unique = []
        for experience in kept:
            scenario_id = compute_scenario_id(experience["scenario"])
            if scenario_id not in self.held and scenario_id not in self.seen:
                self.seen.add(scenario_id)
                unique.append(experience)
        self.rounds.append({
            "round": len(self.rounds) + 1, "batches": list(batches), "candidates": len(scored),
            "skipped": len(scored) - len(kept), "unique": len(unique),
            "unique_above_threshold": sum(experience["entropy_reward"] >= self.threshold for experience in unique),
            "selected_above_threshold": selected_above})

    def record(self, sg_dir: Path, selected: List[SGSingleExperience]) -> Path:
        """Write the step's rounds and its final selection into ``sg_dir``."""
        below = sum(experience["entropy_reward"] < self.threshold for experience in selected)
        return write_json_sidecar(Path(sg_dir) / GENERATION_ROUNDS_FNAME, {
            "target": self.target, "entropy_threshold": self.threshold, "second_round": len(self.rounds) > 1,
            "selected": len(selected), "selected_below_threshold": below, "rounds": self.rounds})


__all__ = ["ACCUMULATED", "SELECTED", "Deduplication", "GenerationRounds"]
