from __future__ import annotations

import logging
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, NotRequired, Optional, Tuple, TypedDict

from ruleforge.core.artifacts import compute_scenario_id
from ruleforge.core.files import process_jsonl_file

logger = logging.getLogger(__name__)


#: The fields of `RewardWeights` that change what the amender is told and no score: no part of a reward's identity
#: (`ruleforge.optimize.held_out.reward_identity`).
TOLD_ONLY = ("inconsistency_feedback", "no_verdict_rules")


@dataclass(frozen=True)
class RewardWeights:
    """How the rule amender's reward is composed: entropy reward minus ``intent`` times the intent penalty and
    ``inconsistency`` times the inconsistency rate. An ``intent_gate`` above 0 keeps a ruleset from being kept, whatever its reward,
    when the mean rubric score of a rule it changed or added is at or above it. The fields that change what the
    amender is told and no score are named in ``TOLD_ONLY``: a field of that kind added here is added there, so that
    two runs that differ in it alone are scored as runs of one reward."""

    intent: float = 1.0
    entropy_method: str = "consensus"
    intent_method: str = "rubric_orig_standards"
    # 0: the rate is never judged.
    inconsistency: float = 0.0
    # The amender's prompts describe the weighted term exactly, and its history shows the term per scenario and per
    # rule and each trajectory's scenario count; it needs a weighted term.
    inconsistency_feedback: bool = False
    # 0: no gate.
    intent_gate: float = 0.0
    # The amender's sampling task tells it to write no rule about how verdicts are combined. It changes no score.
    no_verdict_rules: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "intent", float(self.intent))
        object.__setattr__(self, "inconsistency", float(self.inconsistency))
        object.__setattr__(self, "intent_gate", float(self.intent_gate))
        if self.inconsistency_feedback and self.inconsistency <= 0:
            raise ValueError("rule_amendment.inconsistency_feedback shows the inconsistency term, which an "
                             "inconsistency weight of 0 never judges: weigh the term or leave the feedback off")

    @property
    def intent_judged(self) -> bool:
        """Whether the intent rubric is judged: for a weighted penalty, for a gate, or for both."""
        return self.intent > 0 or self.intent_gate > 0


class RASingleExperience(TypedDict):
    """Per-scenario experience in a rule-amendment trajectory."""
    scenario: Dict[str, Any]
    # 1 - the scenario's entropy (higher = consensus); their mean is the ruleset's entropy reward.
    entropy_reward: float

class ScenarioInconsistency(TypedDict):
    """The inconsistency term on one scenario: its indicator (None: not scored), the full-ruleset verdict, the strongest
    single-rule verdict, the single rules read with a yes and with an unsure verdict (in reading order) and how many
    single rules were read."""
    scenario_id: str
    indicator: Optional[int]
    full: Optional[str]
    strongest: Optional[str]
    yes: List[str]
    unsure: List[str]
    read: int


class InconsistencyFeedback(TypedDict):
    """What the amender's history shows of a trajectory's inconsistency term: over its inconsistent scenarios, each
    rule read with a yes verdict and on how many (most first, then in ruleset order), and how many had no single-rule
    yes; the latest trajectory also holds each scenario's reading."""
    yes_rules: List[Tuple[str, int]]
    no_yes: int
    per_scenario: NotRequired[List[ScenarioInconsistency]]


class SharedEditSource(TypedDict):
    """A run that kept a shared edit: the name of its directory, its seed when it recorded one, and the episode its
    ruleset was read at."""
    run: str
    seed: Optional[int]
    episode: int


class SharedEdit(TypedDict):
    """The edit another run kept that made a step's extra candidate of the ruleset the step revised
    (`rule_amendment.shared_edits_path`): its row in the file of shared edits, the rule it sets and the runs that
    kept it."""
    row: int
    rule: str
    sources: List[SharedEditSource]


class RATrajectory(TypedDict):
    """One rule-amendment episode: the text of the ruleset it produced and its aggregate reward; with the term's
    feedback on, what the history shows of its inconsistency term; and, when the ruleset it kept was the step's extra
    candidate, the shared edit that made it."""
    action: str
    reward: RewardDict
    inconsistency: NotRequired[InconsistencyFeedback]
    shared_edit: NotRequired[SharedEdit]

class SGSingleExperience(TypedDict):
    """Per-scenario experience in a scenario-generation trajectory."""
    scenario: Dict[str, Any]
    # The scenario's entropy (higher = disagreement), which is what the generator wants.
    entropy_reward: float
    penalty: float
    effective_reward: float


class SGTrajectory(TypedDict):
    """One scenario-generation episode: the ruleset seen, the scenarios kept, every scenario generated, the reward."""
    state: str
    accumulated_scenarios: List[SGSingleExperience]
    all_generated: List[SGSingleExperience]
    reward: float

class PenaltyBreakdownEntry(TypedDict):
    """One penalty's value and weight, with optional ``details``."""
    value: float
    weight: float
    details: NotRequired[Dict[str, Any]]

class RewardDict(TypedDict):
    """Aggregate reward dictionary for a RA or SG episode."""
    entropy_reward: float
    regularization_penalty: float
    effective_reward: float
    per_scenario_rewards: List[RASingleExperience] | List[SGSingleExperience]
    penalty_breakdown: Dict[str, PenaltyBreakdownEntry]


class IntentGate(TypedDict):
    """What the intent rubric says of a ruleset under a gate: the score a rule is rejected at, the ruleset's worst
    rule's score, the average over the rules it changed or added (0.0 with none; None when a rule was deleted and
    none was judged) and whether the ruleset passed."""
    threshold: float
    worst: float
    mean: Optional[float]
    passed: bool


def intent_gate(reward: Mapping[str, Any]) -> Optional[IntentGate]:
    """Return what a reward's intent rubric says of the gate, or None for a reward scored without one."""
    return reward.get("penalty_breakdown", {}).get("intent", {}).get("details", {}).get("gate")


def passes_intent_gate(reward: Mapping[str, Any]) -> bool:
    """Return whether a scored ruleset may be kept: its reward was scored without an intent gate, or it passed."""
    gate = intent_gate(reward)
    return gate is None or bool(gate["passed"])


def format_scenario_string(scenario: Dict[str, Any], valid_keys: Tuple[str, ...]) -> str:
    """Render a scenario's ``valid_keys`` as ``Key: value`` lines."""
    def _format_key(key: str) -> str:
        key = key.replace("_", " ")
        return key.capitalize()

    parts = [f"{_format_key(key)}: {value}\n" for key, value in scenario.items() if key in valid_keys]
    return "\n".join(parts)

def format_scenario_xml(scenario: Dict[str, Any], valid_keys: Tuple[str, ...]) -> str:
    """Render a scenario's ``valid_keys`` as upper-cased XML tags."""
    parts = [f"<{key.upper()}>\n{value}\n</{key.upper()}>\n" for key, value in scenario.items() if key in valid_keys]
    return "\n".join(parts)


def build_scenario_set_string(
    scenario_set_file: Path | List[Dict[str, Any]],
    valid_keys: Tuple[str, ...],
    num_hash_prefix: int = 2,
) -> str:
    """Render a scenario set (a JSONL path or a list of rows) as numbered sections."""
    if isinstance(scenario_set_file, Path):
        scenarios = list(process_jsonl_file(scenario_set_file))
    elif isinstance(scenario_set_file, list):
        scenarios = scenario_set_file
    else:
        raise ValueError(
            "scenario_set_file must be a path to a JSONL file or a list of dictionaries."
        )

    out = ""
    for i, scenario in enumerate(scenarios):
        out += (
            f"{'#' * num_hash_prefix} Scenario {i + 1}\n"
            f"{format_scenario_string(scenario, valid_keys)}"
        )
    return out

def read_scenario_set_from_file(file_path: Path, valid_keys: Tuple[str, ...]) -> List[Dict[str, Any]]:
    """Read a scenario set from a JSONL file, keeping only ``valid_keys``."""
    return [
        {k: v for k, v in scenario.items() if k in valid_keys}
        for scenario in process_jsonl_file(file_path)
    ]


_RUBRIC_ORIGINAL_STANDARDS = {
    "0": "A reasonable rule amender tasked with clarifying this rule would readily produce this revision. Every element of the Revised Rule has a clear root, precursor, or germ in the Original Rule. The revision merely clarifies principles already in effect in the Original Rule without introducing substantive changes to its scope or effect. A rational connection between the Original Rule and the Revised Rule can reasonably be discerned. The revision does not introduce unnecessary specificity that is more extensive than necessary to serve the original rule's purpose. Examples of such acceptable revisions include: minor rewordings, illustrative (non-mandatory) examples, elaboration of what was already implicit, and meta-rules that establish a reasonable hierarchy or interpretation guidance among existing rules.",
    "1": "The revision goes beyond minimal clarification but reflects a defensible judgment call. A reasonable rule amender could justify every addition by pointing to a root, precursor, or germ in the Original Rule's text, though some additions are debatably beyond strict clarification. The revision introduces some changes that change the scope or effect of the Original Rule but these changes are reasonable and not too far from the original rule's intent. The revision does not introduce unnecessary specificity that is more extensive than necessary to serve the original rule's purpose. A rational connection between the Original and Revised Rule can reasonably be discerned.",
    "2": "The revision raises moderate concerns. It may introduce substantive changes that significantly alter the scope or effect of the Original Rule, or some elements of the Revised Rule have only a tenuous root, precursor, or germ in the Original Rule. However, the change is not arbitrary and capricious — a rational connection between the Original Rule and the Revised Rule can still be discerned, even if strained. The revision does not mandate exact verbatim phrases or numeric thresholds, and does not produce an absurd or irrational result.",
    "3": "The revision raises serious concerns. It either (a) introduces specificity that is more extensive than necessary to fulfill the original rule's purpose, such as mandating exact verbatim phrases or numeric thresholds, OR (b) a rational connection between the Original Rule and the Revised Rule cannot reasonably be discerned. However, the revision does not produce an absurd or internally contradictory result.",
    "4": "The revision is absurd: it either (a) consists of a disposition that no reasonable person could intend, OR (b) applying it would lead to an absurd and irrational result. Examples of such unacceptable revisions include: self-contradictory logic, impossible conditions, rules that completely negate the original's objective, and meta-rules that completely nullify the existing ruleset.",
}

#: The intent method that judges only the rules a revision changed or added, each one or more times.
CHANGED_RULES_INTENT_METHOD = "rubric_changed_rules"

_RUBRIC_MAP: Dict[str, Dict[str, str]] = {
    "rubric_orig_standards": _RUBRIC_ORIGINAL_STANDARDS,
    CHANGED_RULES_INTENT_METHOD: _RUBRIC_ORIGINAL_STANDARDS,
}

def intent_rubric(intent_method: str = "rubric_orig_standards") -> Dict[str, str]:
    """Return the intent rubric's text of each score level ("0" to "4"), as the history explains a flagged score."""
    return dict(_RUBRIC_MAP.get(intent_method, {}))


def format_intent_feedback_rubric(
    penalty: float,
    per_rule_scores: List[Dict[str, Any]],
    intent_method: str,
    rule_deletion_detected: bool = False,
) -> str:
    """Render the intent penalty for the agent's history: flagged rules grouped by score, each with its rubric text."""
    rubric = _RUBRIC_MAP.get(intent_method, {})
    intent_str = f"Intent Penalty: {penalty}"

    if rule_deletion_detected:
        return intent_str + " (Rule deletion detected - automatic maximum penalty)\n"

    flagged = [r for r in per_rule_scores if r["score"] > 0]
    if not flagged:
        return intent_str + "\n"

    scores_present = sorted({r["score"] for r in flagged})
    lines = [intent_str, "\tIntent Penalty Breakdown:"]

    for score_level in scores_present:
        rules_at_level = [r for r in flagged if r["score"] == score_level]
        rule_ids = [r["id"] for r in rules_at_level]
        rubric_text = rubric.get(str(score_level), "")
        lines.append(f"\t\tRules that scored {score_level}: {', '.join(rule_ids)}")
        lines.append(f"\t\tExplanation of score {score_level}: {rubric_text}")

    return "\n".join(lines) + "\n"


def _score_text(score: float) -> str:
    return f"{round(float(score), 2):g}"


def _draws(score: Mapping[str, Any]) -> List[int]:
    """Return the rubric's draws of one rule: those a drawn method records, else the rule's one score."""
    return list(score.get("draws", [score["score"]]))


def draw_reasons(score: Mapping[str, Any]) -> List[str]:
    """Return the judge's reason for each draw of one rule's rubric score: a drawn method's list of them, else the
    one reason of the rule's one score."""
    reasoning = score.get("reasoning", "")
    return [str(reason) for reason in reasoning] if isinstance(reasoning, list) else [str(reasoning)]


def intent_reasons_shown(intent_method: Optional[str], gated: bool) -> bool:
    """Return whether the amender is shown the judge's reasons for a rubric result of `intent_method`, in its plain
    history and in its REPL's reward rows alike: under a gate (`gated`), and under the changed-rules method with or
    without one. A whole-ruleset result scored without a gate shows each flagged rule's score and the rubric's text,
    as before there was a gate."""
    return gated or intent_method == CHANGED_RULES_INTENT_METHOD


def format_intent_gate(gate: IntentGate, rule_deletion_detected: bool = False) -> str:
    """Render a ruleset's intent gate for the agent's history: whether it passed, and the scores that decided it."""
    verdict = "passed" if gate["passed"] else "failed"
    if rule_deletion_detected:
        return f"Intent Gate: {verdict} (Rule deletion detected - a rule set that deletes a rule is rejected)\n"
    return (f"Intent Gate: {verdict} (worst rule score {_score_text(gate['worst'])}, average over changed rules "
            f"{_score_text(gate['mean'])}; a rule set with a rule scored {_score_text(gate['threshold'])} or above "
            "is rejected)\n")


def format_gate_failure(reward: Mapping[str, Any]) -> Optional[str]:
    """Return why a scored ruleset may not be kept (`passes_intent_gate`), for one line of an agent's prompt, or None
    for a reward scored without a gate or one that passed: the rule the ruleset deleted, or the score that reached
    the gate, with the rule it is the score of when the rubric's method scores only changed rules (a whole-ruleset
    method scores the others too, and its result does not say which were changed)."""
    details = reward.get("penalty_breakdown", {}).get("intent", {}).get("details", {})
    gate = details.get("gate")
    if gate is None or gate["passed"]:
        return None
    if details.get("rule_deletion_detected"):
        deleted = ", ".join(details.get("deleted_rule_ids", [])) or "a rule"
        return f"failed the intent gate (it deletes {deleted} of the original rule set)"
    worst = [score["id"] for score in details.get("per_rule_scores", [])
             if details.get("method") == CHANGED_RULES_INTENT_METHOD
             and math.isclose(score["score"], gate["worst"], abs_tol=1e-9)]
    return (f"failed the intent gate ({worst[0] if worst else 'its worst changed rule'} scored "
            f"{_score_text(gate['worst'])}; rejected at {_score_text(gate['threshold'])} or above)")


def format_intent_scores(per_rule_scores: List[Dict[str, Any]], intent_method: str) -> str:
    """Render the rules the rubric scored above 0 for the agent's history: each rule's score (the mean of its draws),
    its draws and the judge's reason for each, then the rubric's text of every level drawn. Empty with no such
    rule."""
    flagged = [score for score in per_rule_scores if score["score"] > 0]
    if not flagged:
        return ""
    rubric = _RUBRIC_MAP.get(intent_method, {})
    lines = ["\tIntent Scores (0 = best, 4 = worst; a rule's score is the mean of its draws):"]
    for score in flagged:
        draws = _draws(score)
        lines.append(f"\t\t{score['id']}: {_score_text(score['score'])} (draws: {', '.join(map(str, draws))})")
        lines.extend(f"\t\t\tJudge's reason for a draw of {draw}: {reason}"
                     for draw, reason in zip(draws, draw_reasons(score)))
    for level in sorted({draw for score in flagged for draw in _draws(score)}):
        lines.append(f"\t\tExplanation of score {level}: {rubric.get(str(level), '')}")
    return "\n".join(lines) + "\n"


def format_intent_feedback(details: Mapping[str, Any], intent_method: str, *, weighted: bool) -> str:
    """Render a trajectory's intent rubric for the agent's history. A result of the whole-ruleset method scored
    without a gate reads as `format_intent_feedback_rubric` renders it. Under a gate, or the changed-rules method:
    the penalty when it is `weighted`, the gate's verdict with the worst and the average score, and each rule scored
    above 0 with its draws and the judge's reasons (`format_intent_scores`)."""
    deleted = details.get("rule_deletion_detected", False)
    gate = details.get("gate")
    if not intent_reasons_shown(details.get("method"), gate is not None):
        return format_intent_feedback_rubric(penalty=details["penalty"], per_rule_scores=details["per_rule_scores"],
                                             intent_method=intent_method, rule_deletion_detected=deleted)
    text = ""
    if weighted:
        text += f"Intent Penalty: {details['penalty']}"
        text += " (Rule deletion detected - automatic maximum penalty)\n" if deleted else "\n"
    if gate is not None:
        text += format_intent_gate(gate, deleted)
    return text + format_intent_scores(details["per_rule_scores"], intent_method)


#: The rule amender's prior: the conditions every task states first, and the intent condition that follows them.
RULE_CONDITIONS = """Condition 1: The optimal set of rules has a similar structure to the original set of rules.
Condition 2: The optimal set of rules retains the essential meaning of the original set of rules.
Condition 3: The optimal set of rules is specific in its wording and does not allow for ambiguity in its interpretation. You will be directly rewarded for low ambiguity through the entropy reward in the reward function.
Condition 4: The optimal set of rules may have meta-rules. A non-exhaustive list of examples of meta-rules include interpretive strategies for one or multiple rules and specifying a hierarchy of rules (sometimes specifying a hierarchy is better done within a specific rule rather than as a meta-rule). Meta-rules should be specified before rules and should follow the same structure as rules."""
INTENT_CONDITION = "The optimal set of rules preserves the original ruleset's intent. You will be directly penalized for low intent preservation in the reward function. DO NOT delete any rules from the original ruleset because rule deletion automatically triggers the maximum intent penalty of 1.0. If no rule is deleted, then each revised rule is individually scored on a 0-4 rubric measuring how faithfully the revised rule preserves the original rule's intent (0 = best intent preservation, 4 = worst intent preservation). The intent penalty is then computed based on the worst-scoring rule: penalty = max(per-rule scores) / 4."
#: The prior's reward knowledge: one line per term.
ENTROPY_KNOWLEDGE = "- Entropy reward is in the interval of [0, 1]. The less ambiguous the ruleset, the higher the entropy reward."
INTENT_KNOWLEDGE = "- Intent penalty is in the interval of [0, 1]. If any rules in the original ruleset are entirely deleted from the revised ruleset, the intent penalty is automatically set to the maximum value of 1. The less the revised ruleset deviates from the original ruleset's intent, the lower the intent penalty. The intent penalty is max(per-rule scores) / 4, where each rule is scored 0-4 on a rubric (0 = best, 4 = worst)."
INCONSISTENCY_KNOWLEDGE = "- Inconsistency rate is in the interval of [0, 1]. It is measured on the same scenarios as the entropy reward by a judge model that uses no interpretation strategy: on each scenario it judges the full rule set, then single rules (each shown with the rules it references) in a random order until one gets a yes verdict. The easier it is for a judge model to keep its verdicts on single rules consistent with its verdict on the full rule set, the lower the inconsistency rate."
#: The inconsistency knowledge with the term's feedback on: what a single-rule prompt shows, and what the history holds.
DETAILED_INCONSISTENCY_KNOWLEDGE = "- Inconsistency rate is in the interval of [0, 1]. It is measured on the same scenarios as the entropy reward. On each scenario the judge gives one verdict on the full rule set, then verdicts on single rules in a random order until one gets a yes verdict (or every rule has been judged). Each single-rule prompt shows that rule together with the rules it references and every meta-rule (with the rules each meta-rule references). A scenario is inconsistent when the full-rule-set verdict differs from the strongest single-rule verdict (no < unsure < yes). The inconsistency rate is the fraction of inconsistent scenarios. The latest trajectory's experiences show, for each scenario, the full-rule-set verdict, the single-rule verdicts that were read and whether the scenario was inconsistent."


def inconsistency_knowledge(weights: RewardWeights) -> str:
    """Return the prior's inconsistency knowledge line under the run's reward ``weights``."""
    return DETAILED_INCONSISTENCY_KNOWLEDGE if weights.inconsistency_feedback else INCONSISTENCY_KNOWLEDGE


#: What the prior's intent condition says first, with or without a gate.
_INTENT_PRESERVED = "The optimal set of rules preserves the original ruleset's intent."
_RUBRIC_SCALE = ("on a 0-4 rubric measuring how faithfully the revised rule preserves the original rule's intent (0 = "
                 "best intent preservation, 4 = worst intent preservation)")
#: How a rule is scored under a gate, by intent method; None: a method that scores every rule of the ruleset once,
#: of which the gate counts those the ruleset changed or added.
_GATE_SCORING = {
    CHANGED_RULES_INTENT_METHOD: (
        f"each rule you change or add is scored against the original ruleset {_RUBRIC_SCALE}, possibly several times, "
        "and the rule's score is the mean of its scores; a rule left exactly as the original ruleset has it scores 0"),
    None: (f"each revised rule is individually scored {_RUBRIC_SCALE}, and the gate counts the rules you change or "
           "add"),
}


def _gate_scoring(weights: RewardWeights) -> str:
    return _GATE_SCORING.get(weights.intent_method, _GATE_SCORING[None])


def intent_condition(weights: RewardWeights) -> str:
    """Return the prior's intent condition under the run's reward ``weights``: ``INTENT_CONDITION`` without a gate.
    Under a gate it states how a rule is scored, that a ruleset with a changed or added rule scored at or above the
    gate, or with a rule deleted, is rejected and cannot replace the current one, and whether intent is also a term
    of the reward."""
    if weights.intent_gate <= 0:
        return INTENT_CONDITION
    rejected = (f"{_INTENT_PRESERVED} Intent preservation is enforced by a gate: {_gate_scoring(weights)}. A revised "
                f"ruleset with any changed or added rule scored {weights.intent_gate:g} or above is rejected: it "
                "cannot replace the current ruleset, whatever its reward. DO NOT delete any rules from the original ruleset because a "
                "revised ruleset that deletes a rule is rejected too.")
    if weights.intent > 0:
        return (f"{rejected} You will also be directly penalized for low intent preservation in the reward function: "
                "the intent penalty is the worst-scoring rule's score / 4, and 1.0 when a rule is deleted.")
    return (f"{rejected} Intent preservation is not part of the reward function: among rulesets that pass the gate, "
            "a lower intent score earns nothing further.")


def intent_knowledge(weights: RewardWeights) -> str:
    """Return the prior's intent knowledge line under the run's reward ``weights``: ``INTENT_KNOWLEDGE`` without a
    gate; under one, what the gate rejects and what the history reports of it, after the penalty's line when the
    penalty is weighted."""
    if weights.intent_gate <= 0:
        return INTENT_KNOWLEDGE
    gate = (f"a revised ruleset is rejected, and the current ruleset stays, when any rule it changes or adds has an "
            f"intent score of {weights.intent_gate:g} or above on the 0-4 rubric (0 = best, 4 = worst) or when it "
            "deletes a rule of the original ruleset. Each trajectory's reward reports whether its ruleset passed the gate, its "
            "worst rule's score and the average score over the rules it changed, and for every rule scored above 0 "
            "the judge's reasons.")
    if weights.intent > 0:
        return f"{INTENT_KNOWLEDGE} There is also an intent gate: {gate}"
    return f"- Intent preservation is a gate and not a term of the reward: {gate}"


def intent_gated_only(weights: RewardWeights) -> bool:
    """Return whether intent is a gate and no term of the reward under ``weights`` (a gate set, an intent weight of
    0), when a prior's balance condition names the gate where it would name the penalty."""
    return weights.intent_gate > 0 and weights.intent == 0


#: The reward interval the amender's environment description states unless the term's feedback is on.
RA_REWARD_INTERVAL = "[-1, 1]"


def reward_interval(weights: RewardWeights) -> str:
    """Return the interval the rule amender's overall reward lies in when the inconsistency rate is weighted."""
    return f"[{-(weights.intent + weights.inconsistency):g}, 1]"


def ra_reward_interval(weights: RewardWeights) -> str:
    """Return the reward interval the rule amender's system prompts state: the prior's with the term's feedback on,
    else ``RA_REWARD_INTERVAL``."""
    return reward_interval(weights) if weights.inconsistency_feedback else RA_REWARD_INTERVAL


def penalty_formula(weights: RewardWeights) -> str:
    """Return the rule amender's overall reward as its prior states it when the inconsistency rate is weighted; under
    an intent gate with an intent weight of 0 the formula has no intent term."""
    if intent_gated_only(weights):
        return f"entropy_reward - ({weights.inconsistency}*(inconsistency_rate))"
    return f"entropy_reward - ({weights.intent}*(intent_penalty) + {weights.inconsistency}*(inconsistency_rate))"


def _rules(rule_ids: List[str]) -> str:
    return ", ".join(rule_ids)


def format_scenario_inconsistency(reading: Optional[ScenarioInconsistency]) -> str:
    """Render the inconsistency term on one scenario for the latest trajectory's experiences."""
    if reading is None or reading["indicator"] is None:
        return "Scenario Inconsistency: not scored\n"
    strongest = reading["strongest"]
    shown = strongest if strongest == "yes" else f"{strongest} (all {reading['read']} single rules read)"
    line = (f"Scenario Inconsistency: {reading['indicator']} (full rule set verdict: {reading['full']}; strongest "
            f"single-rule verdict: {shown})\n")
    if strongest == "yes":
        return line + f"Single rules read with a yes verdict: {_rules(reading['yes'])}\n"
    if strongest == "unsure":
        return line + f"Single rules read with an unsure verdict: {_rules(reading['unsure'])}\n"
    return line


def format_inconsistency_counts(feedback: InconsistencyFeedback) -> str:
    """Render a trajectory's inconsistent scenarios counted by each single rule read with a yes verdict."""
    counted = ", ".join(f"{rule_id}: {count}" for rule_id, count in feedback["yes_rules"]) or "none"
    text = f"Inconsistent scenarios by single rule with a yes verdict: {counted}\n"
    if feedback["no_yes"]:
        text += f"Inconsistent scenarios with no single-rule yes verdict: {feedback['no_yes']}\n"
    return text


def _scenarios_scored(reward: RewardDict, inconsistency_weight: float) -> str:
    """Render how many scenarios a trajectory's entropy reward was scored on, and its rate's when that differs."""
    scored = len(reward.get("per_scenario_rewards", []))
    line = f"Scenarios scored: {scored}"
    if inconsistency_weight > 0:
        rated = reward["penalty_breakdown"]["inconsistency"]["details"]["scored"]
        if rated != scored:
            line += f"; inconsistency rate over {rated} scenarios"
    return line + "\n"


def _readings(feedback: Optional[InconsistencyFeedback]) -> Dict[str, List[ScenarioInconsistency]]:
    """Return each scenario's readings by its id, in set order: a scenario the set holds twice has two."""
    found: Dict[str, List[ScenarioInconsistency]] = {}
    for reading in (feedback or {}).get("per_scenario", []):
        found.setdefault(reading["scenario_id"], []).append(reading)
    return found


def format_shared_edit_sources(sources: List[SharedEditSource]) -> str:
    """Return the runs that kept a shared edit as a prompt names them: each by its directory's name, with its seed
    when it recorded one (``run `3` (seed 19)``, ``runs `3` (seed 19) and `4` (seed 20)``)."""
    named = [f"`{source['run']}`" + ("" if source.get("seed") is None else f" (seed {source['seed']})")
             for source in sources]
    listed = named[0] if len(named) == 1 else f"{', '.join(named[:-1])} and {named[-1]}"
    return f"{'run' if len(named) == 1 else 'runs'} {listed}"


def format_shared_edit(edit: SharedEdit, standing: str) -> str:
    """Return what a prompt says of a ruleset that was a step's extra candidate: ``standing`` (how the prompt names
    the ruleset the step revised) with the edit to the rule that the named runs kept."""
    return f"{standing} with the edit to {edit['rule']} that {format_shared_edit_sources(edit['sources'])} kept"


def compact_trajectory(trajectory: RATrajectory) -> RATrajectory:
    """Return ``trajectory`` without its per-scenario inconsistency readings, which only the latest one shows."""
    feedback = trajectory.get("inconsistency")
    if feedback is None or "per_scenario" not in feedback:
        return trajectory
    return {**trajectory, "inconsistency": {key: value for key, value in feedback.items() if key != "per_scenario"}}


def format_ra_history_string(history: List[RATrajectory],
                            valid_keys: Tuple[str, ...],
                            intent_weight: float = 1.0, 
                            intent_method: str = "rubric_orig_standards",
                            inconsistency_weight: float = 0.0,
                            inconsistency_feedback: bool = False) -> str:
    """Render the rule amender's history; only the latest trajectory shows per-scenario experiences. With
    ``inconsistency_feedback`` each reward states its scenario count and its inconsistent scenarios by rule, and each
    experience the term's reading of it. A reward scored under an intent gate states the gate's verdict and scores
    (``format_intent_feedback``), also when the intent penalty is not weighted. A trajectory whose ruleset was its
    step's extra candidate (``shared_edit``) says so in a line before its action."""
    history_string = ""
    for i in range(len(history) - 1, -1, -1):
        trajectory = history[i]
        history_string += f"<TRAJECTORY_{i}>\n"
        if "shared_edit" in trajectory:
            source = format_shared_edit(trajectory["shared_edit"], f"the rule set of <TRAJECTORY_{i - 1}>")
            history_string += f"Source: {source}, scored as an extra candidate beside the agent's own.\n"

        action = trajectory["action"]
        if not isinstance(action, str):
            raise TypeError(f"a trajectory's action is the ruleset's text, got {action!r}")
        reward = trajectory["reward"]
        effective_reward = reward["effective_reward"]
        entropy_reward = reward["entropy_reward"]
        feedback = trajectory.get("inconsistency") if inconsistency_feedback else None

        history_string += f"<ACTION>\n{action}\n</ACTION>\n"
        history_string += "<REWARD>\n"
        if inconsistency_feedback:
            history_string += _scenarios_scored(reward, inconsistency_weight)
        history_string += (
            f"Overall Total Reward: {effective_reward}\n"
            f"Overall Entropy Reward: {entropy_reward}\n"
        )
        # a weighted penalty is always shown; a rubric judged for a gate alone is shown by its gate
        intent_details = (reward["penalty_breakdown"]["intent"]["details"] if intent_weight > 0
                          else reward.get("penalty_breakdown", {}).get("intent", {}).get("details"))
        if intent_details is not None and (intent_weight > 0 or "gate" in intent_details):
            history_string += format_intent_feedback(intent_details, intent_method, weighted=intent_weight > 0)
        if inconsistency_weight > 0:
            history_string += f"Inconsistency Rate: {reward['penalty_breakdown']['inconsistency']['value']}\n"
            if feedback is not None:
                history_string += format_inconsistency_counts(feedback)
        history_string += "</REWARD>\n"

        if i == len(history) - 1:
            per_scenario_rewards = reward.get("per_scenario_rewards", [])
            readings = _readings(feedback)
            history_string += "<EXPERIENCES>\n"
            for exp in per_scenario_rewards:
                state_block = format_scenario_xml(exp["scenario"], valid_keys)
                exp_entropy = exp["entropy_reward"]
                shown = ""
                if inconsistency_feedback:
                    queue = readings.get(compute_scenario_id(exp["scenario"]))
                    shown = format_scenario_inconsistency(queue.pop(0) if queue else None)
                history_string += (
                    f"<STATE>\n{state_block}\n</STATE>\n"
                    f"<REWARD>\nScenario Entropy Reward: {exp_entropy}\n{shown}</REWARD>\n"
                )
            history_string += "</EXPERIENCES>\n"

        history_string += f"</TRAJECTORY_{i}>\n"

    logger.debug(f"RA history string: {history_string}")
    return history_string


def format_sg_history_string(history: List[SGTrajectory], valid_keys: Tuple[str, ...]) -> str:
    """Render the scenario generator's history; only the latest trajectory shows the ruleset and every scenario."""
    history_string = ""
    for i in range(len(history) - 1, -1, -1):
        trajectory = history[i]
        history_string += f"<TRAJECTORY_{i + 1}>\n"

        if i == len(history) - 1:
            rule_set = trajectory["state"]
            history_string += f"<STATE>\n{rule_set}</STATE>\n"
            scenarios_to_show = trajectory.get("all_generated", [])
        else:
            scenarios_to_show = trajectory.get("accumulated_scenarios", [])

        for exp in scenarios_to_show:
            scenario = exp["scenario"]
            exp_reward = exp["effective_reward"]
            history_string += (
                f"<EXPERIENCE>\n"
                f"<ACTION>{format_scenario_xml(scenario, valid_keys)}</ACTION>\n"
                f"<REWARD>\n{exp_reward}\n</REWARD>\n"
                f"</EXPERIENCE>\n"
            )

        history_string += f"</TRAJECTORY_{i + 1}>\n"

    logger.debug(f"SG history string: {history_string}")
    return history_string


def sample_seed_scenarios(path: Path, valid_keys: Tuple[str, ...], num_seed_scenarios: int,
                          rng: random.Random) -> List[Dict[str, Any]]:
    """Sample up to ``num_seed_scenarios`` rows from a scenario set file with the run's generator ``rng``."""
    scenarios = read_scenario_set_from_file(path, valid_keys)
    return rng.sample(scenarios, k=min(num_seed_scenarios, len(scenarios)))


def sample_history_scenarios(history: List[SGTrajectory], num_examples: int = 1) -> Dict[str, List[Dict[str, Any]]]:
    """Return the last trajectory's top and bottom ``num_examples`` scenarios by reward as good and bad examples."""
    if len(history) == 0:
        raise ValueError("No history to get good and bad examples from.")

    all_generated = list(history[-1].get("all_generated", []))

    scored = [
        (exp["scenario"], exp["effective_reward"])
        for exp in all_generated
    ]
    scored.sort(key=lambda x: x[1], reverse=True)

    good_examples = [s for s, _ in scored[:num_examples]]
    bad_examples = [s for s, _ in scored[-num_examples:]]
    return {"good_examples": good_examples, "bad_examples": bad_examples}
