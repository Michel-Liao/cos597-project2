from __future__ import annotations

from typing import Any, Mapping

#: Ruleset sizes the console summary and the frozen tests report.
LANDMARK_SIZES = (2, 10, 30, 57)

#: The per-scenario penalty: the full-ruleset verdict differs from the strongest single-rule verdict.
CONTRADICTION = "contradiction"

#: A curve's ``mean``: the inconsistency rate, the mean of the contradiction penalty.
INCONSISTENCY_RATE = "inconsistency_rate"


def landmark_table(curve: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return the curve's points at the landmark sizes."""
    by_size = {point["size"]: point for point in curve["points"]}
    return [by_size[size] for size in LANDMARK_SIZES if size in by_size]
