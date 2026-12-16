from __future__ import annotations

from typing import Dict, List

PHI_MAP: Dict[str, float] = {"yes": 1.0, "unsure": 0.5, "no": 0.0}
# In the order every class-indexed feature uses: no, unsure, yes.
PHI_CLASSES = (0.0, 0.5, 1.0)


def calculate_inconsistency(
    full_judgment: str,
    rule_judgments: List[str],
) -> Dict[str, float]:
    """Return ``{"contradiction", "penalty"}`` comparing the full-set judgment to the strongest per-rule judgment;
    raise ValueError with no rules."""
    if not rule_judgments:
        raise ValueError("no per-rule judgments to compare the full-set judgment with")

    phi_full = PHI_MAP[full_judgment]
    max_rule_phi = max(PHI_MAP[j] for j in rule_judgments)
    return {
        "contradiction": float(phi_full != max_rule_phi),
        "penalty": abs(phi_full - max_rule_phi),
    }
