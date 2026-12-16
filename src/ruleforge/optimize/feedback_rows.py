from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from ruleforge.core.artifacts import compute_scenario_id
from ruleforge.tasks.history import (InconsistencyFeedback, RewardDict, RewardWeights, ScenarioInconsistency,
                                     draw_reasons, intent_reasons_shown)

# A reward as an agent's REPL holds it: the rows of its history, its candidates and its judging tool's results.


def _reading(reading: ScenarioInconsistency) -> Dict[str, Any]:
    return {key: reading[key] for key in ("indicator", "full", "strongest", "yes", "unsure", "read")}


def reward_row(reward: RewardDict, weights: RewardWeights) -> Dict[str, Any]:
    """Return a reward as the REPL holds it: the overall and entropy rewards, the scenarios scored and each weighed
    penalty, with the intent rubric's score of each rule (`intent_per_rule`). A reward scored under an intent gate
    also holds the gate's verdict (`intent_gate`), and one whose reasons the plain history shows
    (`intent_reasons_shown`: under a gate, or the changed-rules method) holds, for each rule scored above 0, the
    judge's reason for each draw (`intent_reasons`); its intent penalty is held only when the penalty is weighed."""
    row: Dict[str, Any] = {"effective": reward["effective_reward"], "entropy": reward["entropy_reward"],
                           "scored": len(reward.get("per_scenario_rewards", []))}
    breakdown = reward.get("penalty_breakdown", {})
    if weights.intent_judged and "intent" in breakdown:
        details = breakdown["intent"].get("details", {})
        scores = details.get("per_rule_scores", [])
        if weights.intent > 0:
            row["intent"] = breakdown["intent"]["value"]
        row["intent_per_rule"] = [[score["id"], score["score"]] for score in scores]
        if "gate" in details:
            row["intent_gate"] = dict(details["gate"])
        if intent_reasons_shown(details.get("method"), "gate" in details):
            row["intent_reasons"] = {score["id"]: draw_reasons(score) for score in scores if score["score"] > 0}
        if details.get("rule_deletion_detected"):
            row["rule_deletion_detected"] = True
    if weights.inconsistency > 0 and "inconsistency" in breakdown:
        row["inconsistency"] = breakdown["inconsistency"]["value"]
        row["inconsistency_scored"] = breakdown["inconsistency"].get("details", {}).get("scored")
    return row


def scenario_rows(reward: RewardDict, feedback: Optional[InconsistencyFeedback], scenarios: Dict[str, Dict[str, str]],
                  fields: Sequence[str]) -> List[Dict[str, Any]]:
    """Return a reward's per-scenario rows (each scenario's id and entropy reward, and with `feedback` its reading),
    adding each scenario's `fields` to `scenarios`."""
    readings: Dict[str, List[ScenarioInconsistency]] = {}
    for reading in (feedback or {}).get("per_scenario", []):
        readings.setdefault(reading["scenario_id"], []).append(reading)
    rows = []
    for experience in reward.get("per_scenario_rewards", []):
        scenario = experience["scenario"]
        scenario_id = compute_scenario_id(scenario)
        scenarios.setdefault(scenario_id, {key: scenario[key] for key in fields if key in scenario})
        row: Dict[str, Any] = {"id": scenario_id, "entropy_reward": experience["entropy_reward"]}
        if feedback is not None:
            queue = readings.get(scenario_id)
            row["inconsistency"] = _reading(queue.pop(0)) if queue else None
        rows.append(row)
    return rows


def feedback_counts(feedback: Optional[InconsistencyFeedback]) -> Dict[str, Any]:
    """Return a scored ruleset's inconsistent scenarios counted by rule, as the REPL holds them; nothing without the
    term's feedback."""
    if feedback is None:
        return {}
    return {"yes_rules": [[rule_id, count] for rule_id, count in feedback["yes_rules"]], "no_yes": feedback["no_yes"]}


__all__ = ["feedback_counts", "reward_row", "scenario_rows"]
