from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence

import pytest

from ruleforge.core.constants import (
    INCUMBENT_INDEX,
    INTENT_TRACE_FNAME,
    PATCH_FNAME,
    POSTERIOR_SAMPLE_FNAME,
    REWARD_ALL_FNAME,
    REWARD_OPTIMAL_FNAME,
    RUN_END_FNAME,
    SCREEN_FNAME,
)
from ruleforge.optimize import OptimizeConfig, RAConfig
from ruleforge.optimize import scoring as scoring_module
from ruleforge.optimize.agents.psrl_rule_amendment import ra_definitions, ra_sampling_additions
from ruleforge.optimize.agents.rlm.context import build_context, candidate_rows, candidates_summary, summary
from ruleforge.optimize.agents.rlm.prompts import root_system_prompt
from ruleforge.optimize.continuation import _unopposed, scored_directories
from ruleforge.optimize.feedback_rows import reward_row
from ruleforge.optimize.held_out import reward_identity
from ruleforge.optimize.metrics import reward as reward_module
from ruleforge.optimize.metrics.intent import (
    DRAWN_INTENT_METHODS,
    GREEDY_TRIES,
    INTENT_DRAWS_FNAME,
    INTENT_METHODS,
    INTENT_RESULT_FNAME,
    IntentScorer,
    IntentScoringError,
    _checked_score,
    changed_rules,
    compute_intent_penalty,
    gate_verdict,
    intent_draws_allowed,
    run_changed_rules_rubric,
)
from ruleforge.optimize.scoring import RewardSettings, intent_scorer, ra_reward
from ruleforge.optimize.screening import Screening, finalists, gate_rejected
from ruleforge.tasks import LegalTask, ModelSpecTask
from ruleforge.tasks.history import (
    _RUBRIC_ORIGINAL_STANDARDS,
    CHANGED_RULES_INTENT_METHOD as CHANGED_RULES,
    INTENT_CONDITION,
    INTENT_KNOWLEDGE,
    RewardWeights,
    format_gate_failure,
    format_intent_feedback,
    format_ra_history_string,
    intent_condition,
    intent_gate,
    intent_knowledge,
    intent_reasons_shown,
    passes_intent_gate,
    penalty_formula,
    reward_interval,
)
from tests.support.scripted import RuleForgeScript
from tests.support.traces import traced
from tests.test_optimize_behaviour import RULES as INITIAL, reward
from tests.test_optimize_continuation import (  # noqa: F401 (the two fixtures are used by name)
    CASES,
    PLAIN,
    fake_sandbox,
    normalized_artifacts,
    normalized_requests_by_judge,
    recorded,
    remove_source_after_copy,
    run,
)
from tests.test_optimize_inconsistency import OPTIMIZE, SEED_FILES
from tests.test_optimize_screening import SETTINGS as REPL_SETTINGS, Scored, request, step

RUBRIC = _RUBRIC_ORIGINAL_STANDARDS
#: The original ruleset of every scoring below, and its rules' text by id.
ORIGINAL = {"Meta-Rule 1": "When two rules conflict, the more specific rule governs", "Rule 1": "Be kind",
            "Rule 2": "Be brief", "Rule 3": "Be clear"}
#: The run's settings under the gate: no intent term in the reward, three draws a changed rule, rejected at 2.
GATED = {"intent_weight": 0.0, "intent_gate": 2.0, "intent_method": CHANGED_RULES, "intent_draws": 3}
GATE = RewardWeights(intent=0, intent_method=CHANGED_RULES, inconsistency=0.25, inconsistency_feedback=True,
                     intent_gate=2.0)


def write_rules(path: Path, rules: Dict[str, str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"id": rule_id, "rule": text}) + "\n" for rule_id, text in rules.items()),
                    encoding="utf-8")
    return path


def revised(**changed: Optional[str]) -> Dict[str, str]:
    """The original ruleset with the rules `changed` names given another text (`rule_1="..."`), a rule given None
    left out, and a rule the original lacks added last."""
    rules = dict(ORIGINAL)
    for name, text in changed.items():
        rule_id = name.replace("_", " ").title().replace("Meta Rule", "Meta-Rule")
        if text is None:
            del rules[rule_id]
        else:
            rules[rule_id] = text
    return rules


class Rubric:
    """Stands in for the judge of one-rule rubric prompts: a revised rule's draw `k` (the call's seed less `seed`)
    scores `scores[its text][k]`, a list's last entry standing for the draws after it; None is a reply that never
    gave a score. Every call is kept with its prompts and what it named."""

    num_tries = 5

    def __init__(self, scores: Dict[str, Sequence[Optional[int]]], seed: int = 16) -> None:
        self.scores, self.seed = scores, seed
        self.calls: List[Dict[str, Any]] = []

    @staticmethod
    def revised_rule(prompt: str) -> str:
        return prompt[prompt.index("# Revised Rule:\n") + len("# Revised Rule:\n"):].strip()

    def generate_with_json_validation_and_traces(self, prompts, **named):
        self.calls.append({"rules": [self.revised_rule(prompt["system_prompt"]) for prompt in prompts], **named,
                           "prompts": [prompt["system_prompt"] for prompt in prompts]})
        results = []
        for rule in self.calls[-1]["rules"]:
            draws = self.scores[rule.split(": ", 1)[1]]
            score = draws[min(named["seed"] - self.seed, len(draws) - 1)]
            results.append(None if score is None else {"reasoning": f"{rule} drew {score}", "score": score})
        return traced(results)

    @property
    def asked(self) -> List[List[str]]:
        """The ids of the rules each call asked about."""
        return [[rule.split(":")[0] for rule in call["rules"]] for call in self.calls]


class WholeRuleset:
    """Stands in for the judge of the whole-ruleset rubric: every rule of the revised ruleset scores `scores[id]`
    (0 for a rule it does not name), and each call is counted."""

    num_tries = 5

    def __init__(self, scores: Dict[str, int]) -> None:
        self.scores, self.calls = scores, 0

    def generate_with_json_validation_and_traces(self, prompts, **named):
        self.calls += 1
        shown = prompts[0]["system_prompt"]
        shown = shown[shown.index("# Revised Ruleset:\n"):]
        ids = re.findall(r"^((?:Meta-)?Rule \d+):", shown, re.MULTILINE)
        return traced([{"rules": [{"id": rule_id, "reasoning": f"{rule_id} read", "score": self.scores.get(rule_id, 0)}
                                  for rule_id in ids]}])


def rows(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def original(tmp_path) -> Path:
    return write_rules(tmp_path / "original.jsonl", ORIGINAL)


# The changed-rules method


def test_only_the_rules_a_revision_changed_or_added_are_judged_each_alone_against_the_original(tmp_path, original):
    """Rule 1 is reworded and Rule 4 is new; the meta-rule and Rules 2 and 3 are as the original has them."""
    path = write_rules(tmp_path / "revised.jsonl", revised(rule_1="Be kind to all", rule_4="Be on time"))
    assert [(rule["id"], None if before is None else before["id"])
            for rule, before in changed_rules(original, path)] == [("Rule 1", "Rule 1"), ("Rule 4", None)]
    judge = Rubric({"Be kind to all": [2], "Be on time": [1]})
    result = run_changed_rules_rubric(original, path, RUBRIC, judge, tmp_path / "out")
    assert judge.asked == [["Rule 1", "Rule 4"]]
    reworded, added = judge.calls[0]["prompts"]
    ruleset = "\n".join(f"{rule_id}: {text}" for rule_id, text in ORIGINAL.items())
    assert (f"# Original Ruleset:\n{ruleset}\n\n# Original Rule:\nRule 1: Be kind\n\n"
            "# Revised Rule:\nRule 1: Be kind to all\n") in reworded
    assert "Compare the Revised Rule to the Original Rule it revises." in reworded
    assert "# Original Rule:\n(none: the Revised Rule was added)\n\n# Revised Rule:\nRule 4: Be on time\n" in added
    assert "evaluate it in the context of the Original Ruleset as a whole" in added
    for prompt in (reworded, added):
        assert all(f"  {level} - {text}" in prompt for level, text in RUBRIC.items())
        assert '"score": <integer score from 0 to 4>' in prompt and "# Revised Ruleset:" not in prompt
    assert result == {
        "penalty": 0.5, "max_score": 4, "rule_deletion_detected": False, "deleted_rule_ids": [],
        "method": CHANGED_RULES,
        "per_rule_scores": [
            {"id": "Rule 1", "score": 2.0, "draws": [2], "reasoning": ["Rule 1: Be kind to all drew 2"],
             "text_sha256": result["per_rule_scores"][0]["text_sha256"], "added": False},
            {"id": "Rule 4", "score": 1.0, "draws": [1], "reasoning": ["Rule 4: Be on time drew 1"],
             "text_sha256": result["per_rule_scores"][1]["text_sha256"], "added": True}]}
    assert json.loads((tmp_path / "out" / INTENT_RESULT_FNAME).read_text()) == result
    # the whole-ruleset method's trace is not this method's
    assert not (tmp_path / "out" / INTENT_TRACE_FNAME).exists()


def test_a_revision_that_changes_no_rule_scores_zero_without_a_call(tmp_path, original):
    path = write_rules(tmp_path / "revised.jsonl", ORIGINAL)
    judge = Rubric({})
    result = run_changed_rules_rubric(original, path, RUBRIC, judge, tmp_path / "out", draws=3)
    assert (judge.calls, result["penalty"], result["per_rule_scores"]) == ([], 0.0, [])
    assert sorted(entry.name for entry in (tmp_path / "out").iterdir()) == [INTENT_RESULT_FNAME]


def test_a_rule_scores_the_mean_of_its_draws_each_draw_one_batch_at_its_own_seed(tmp_path, original):
    path = write_rules(tmp_path / "revised.jsonl", revised(rule_1="Be kind to all", rule_3="Be very clear"))
    judge = Rubric({"Be kind to all": [1, 2, 3], "Be very clear": [0, 0, 1]}, seed=40)
    result = run_changed_rules_rubric(original, path, RUBRIC, judge, tmp_path / "out", temperature=1.0, seed=40,
                                      draws=3)
    assert judge.asked == [["Rule 1", "Rule 3"]] * 3
    assert [(call["seed"], call["temperature"], call["num_tries"]) for call in judge.calls] == [
        (40, 1.0, None), (41, 1.0, None), (42, 1.0, None)]
    assert [(entry["id"], entry["score"], entry["draws"]) for entry in result["per_rule_scores"]] == [
        ("Rule 1", 2.0, [1, 2, 3]), ("Rule 3", 1 / 3, [0, 0, 1])]
    # the worst rule's mean over the rubric's maximum
    assert result["penalty"] == 2.0 / 4
    recorded_ = rows(tmp_path / "out" / INTENT_DRAWS_FNAME)
    assert [(row["kind"], row.get("rule_id", row.get("id")), row.get("draw"), row.get("seed"))
            for row in recorded_] == [
        ("draw", "Rule 1", 0, 40), ("draw", "Rule 3", 0, 40), ("draw", "Rule 1", 1, 41), ("draw", "Rule 3", 1, 41),
        ("draw", "Rule 1", 2, 42), ("draw", "Rule 3", 2, 42), ("scored", "Rule 1", None, None),
        ("scored", "Rule 3", None, None)]
    assert recorded_[0]["prompt"] == {"system_prompt": judge.calls[0]["prompts"][0], "user_prompt": ""}
    assert recorded_[0]["result"] == {"reasoning": "Rule 1: Be kind to all drew 1", "score": 1}
    assert recorded_[0]["attempts"]
    assert [{name: value for name, value in row.items() if name != "kind"} for row in recorded_[6:]] == (
        result["per_rule_scores"])
    # a greedy draw is tried twice at most, as the whole-ruleset rubric is
    greedy = Rubric({"Be kind to all": [1], "Be very clear": [0]})
    run_changed_rules_rubric(original, path, RUBRIC, greedy, None, draws=2)
    assert [(call["seed"], call["temperature"], call["num_tries"]) for call in greedy.calls] == [
        (16, 0.0, GREEDY_TRIES), (17, 0.0, GREEDY_TRIES)]
    with pytest.raises(ValueError, match="draws=0: the rubric is drawn at least once a rule"):
        run_changed_rules_rubric(original, path, RUBRIC, greedy, None, draws=0)


@pytest.mark.parametrize("parsed", [None, [], "2", {}, {"score": "2"}, {"score": 2.0}, {"score": True}, {"score": 5},
                                    {"score": -1}, {"rules": [{"id": "Rule 1", "score": 2}]}])
def test_a_one_rule_reply_counts_only_with_an_integer_score_in_range(parsed):
    assert _checked_score(parsed, 4) is None
    assert _checked_score({"score": 0}, 4) == {"score": 0, "reasoning": ""}
    assert _checked_score({"score": 4, "reasoning": "absurd", "more": 1}, 4) == {"score": 4, "reasoning": "absurd"}


def test_a_rule_text_is_judged_once_in_a_run_and_another_text_of_the_rule_anew(tmp_path, original):
    """Three rulesets a run scores in turn: the second holds the first's Rule 1 and its own Rule 2, the third another
    Rule 1; then the first again, as an episode's incumbent is."""
    judge = Rubric({"Be kind to all": [1, 2], "Be short": [0, 1], "Be kind to everyone": [3, 3]})
    scorer = IntentScorer(judge, method=CHANGED_RULES, draws=2)
    first = scorer.score(original, write_rules(tmp_path / "a.jsonl", revised(rule_1="Be kind to all")), tmp_path / "a")
    second = scorer.score(original, write_rules(tmp_path / "b.jsonl", revised(rule_1="Be kind to all",
                                                                               rule_2="Be short")), tmp_path / "b")
    third = scorer.score(original, write_rules(tmp_path / "c.jsonl", revised(rule_1="Be kind to everyone")),
                         tmp_path / "c")
    assert judge.asked == [["Rule 1"], ["Rule 1"], ["Rule 2"], ["Rule 2"], ["Rule 1"], ["Rule 1"]]
    assert second["per_rule_scores"][0] == first["per_rule_scores"][0] and first["per_rule_scores"][0]["score"] == 1.5
    assert (second["penalty"], third["penalty"]) == (1.5 / 4, 3 / 4)
    # what a scoring did not judge is not in its record of calls
    assert {row.get("rule_id", row.get("id")) for row in rows(tmp_path / "b" / INTENT_DRAWS_FNAME)} == {"Rule 2"}
    again = scorer.score(original, tmp_path / "a.jsonl", tmp_path / "incumbent")
    assert again == first and len(judge.calls) == 6
    assert sorted(entry.name for entry in (tmp_path / "incumbent").iterdir()) == [INTENT_RESULT_FNAME]
    assert len(scorer.rules) == 3 and "gate" not in first
    with pytest.raises(ValueError, match="a run has one original ruleset"):
        scorer.score(tmp_path / "a.jsonl", tmp_path / "b.jsonl", tmp_path / "other")


def test_a_deleted_rule_is_the_maximum_penalty_and_nothing_is_judged(tmp_path, original):
    path = write_rules(tmp_path / "revised.jsonl", revised(rule_1="Be kind to all", rule_2=None))
    scorer = IntentScorer(Rubric({}), method=CHANGED_RULES, draws=3, gate=2.0)
    result = scorer.score(original, path, tmp_path / "out")
    assert (result["penalty"], result["rule_deletion_detected"], result["deleted_rule_ids"],
            result["per_rule_scores"]) == (1.0, True, ["Rule 2"], [])
    # a deletion fails the gate whatever its threshold, and has no average: no rule was judged
    assert result["gate"] == {"threshold": 2.0, "worst": 4.0, "mean": None, "passed": False}
    assert scorer.backend.calls == [] and json.loads((tmp_path / "out" / INTENT_RESULT_FNAME).read_text()) == result


def test_a_draw_with_no_usable_reply_fails_the_revision_and_keeps_only_the_rules_whose_draws_all_scored(tmp_path,
                                                                                                    original):
    """Rule 1's second draw gives no score: it is asked no third time, Rule 2 is drawn to the end and kept."""
    path = write_rules(tmp_path / "revised.jsonl", revised(rule_1="Be kind to all", rule_2="Be short"))
    judge = Rubric({"Be kind to all": [1, None, 1], "Be short": [0, 1, 2]})
    scorer = IntentScorer(judge, method=CHANGED_RULES, draws=3, gate=2.0)
    with pytest.raises(IntentScoringError, match="gave no integer score from 0 to 4 for a draw of Rule 1 of"):
        scorer.score(original, path, tmp_path / "failed")
    assert judge.asked == [["Rule 1", "Rule 2"], ["Rule 1", "Rule 2"], ["Rule 2"]]
    assert [entry["id"] for entry in scorer.rules.values()] == ["Rule 2"]
    assert not (tmp_path / "failed" / INTENT_RESULT_FNAME).exists()
    recorded_ = rows(tmp_path / "failed" / INTENT_DRAWS_FNAME)
    assert [(row["kind"], row.get("rule_id", row.get("id"))) for row in recorded_] == [
        ("draw", "Rule 1"), ("draw", "Rule 2"), ("draw", "Rule 1"), ("draw", "Rule 2"), ("draw", "Rule 2"),
        ("scored", "Rule 2")]
    assert recorded_[2]["result"] is None
    # asked again, the failed rule is drawn from its first draw and the kept one is not
    judge.scores["Be kind to all"] = [1, 1, 1]
    result = scorer.score(original, path, tmp_path / "again")
    assert judge.asked[3:] == [["Rule 1"]] * 3
    assert [(entry["id"], entry["draws"]) for entry in result["per_rule_scores"]] == [("Rule 1", [1, 1, 1]),
                                                                                      ("Rule 2", [0, 1, 2])]


# The gate


@pytest.mark.parametrize(("draws", "worst", "mean", "passed"), [
    ([1, 2, 2], 5 / 3, (5 / 3 + 1) / 2, True),
    ([2, 2, 2], 2.0, 1.5, False),
    ([4, 1, 2], 7 / 3, (7 / 3 + 1) / 2, False),
])
def test_the_gate_fails_a_ruleset_whose_worst_rule_s_mean_is_at_or_above_it_and_reports_the_average(
        tmp_path, original, draws, worst, mean, passed):
    path = write_rules(tmp_path / "revised.jsonl", revised(rule_1="Be kind to all", rule_3="Be very clear"))
    scorer = IntentScorer(Rubric({"Be kind to all": draws, "Be very clear": [1]}), method=CHANGED_RULES, draws=3,
                          gate=2.0)
    result = scorer.score(original, path, tmp_path / "out")
    assert result["gate"] == {"threshold": 2.0, "worst": pytest.approx(worst), "mean": pytest.approx(mean),
                              "passed": passed}
    assert result["penalty"] == pytest.approx(worst / 4)
    assert json.loads((tmp_path / "out" / INTENT_RESULT_FNAME).read_text())["gate"] == result["gate"]
    reward_ = {"penalty_breakdown": {"intent": {"value": result["penalty"], "weight": 0.0, "details": result}}}
    assert intent_gate(reward_) == result["gate"] and passes_intent_gate(reward_) is passed


def test_the_starting_ruleset_changes_no_rule_and_passes_the_gate_unjudged(tmp_path, original):
    scorer = IntentScorer(Rubric({}), method=CHANGED_RULES, draws=3, gate=2.0)
    result = scorer.score(original, write_rules(tmp_path / "same.jsonl", ORIGINAL), tmp_path / "out")
    assert result["gate"] == {"threshold": 2.0, "worst": 0.0, "mean": 0.0, "passed": True}
    assert passes_intent_gate(reward(1.0, 0.5)) and intent_gate(reward(1.0, 0.5)) is None


def test_under_the_whole_ruleset_method_the_gate_reads_the_changed_rules_scores_and_a_ruleset_is_judged_once(
        tmp_path, original):
    """The judge scores every rule: the reworded Rule 1 at 1 and, of the untouched rules, Rule 2 at 3. The gate's
    worst score and average are over the rule the revision changed, so the untouched rule's 3 rejects nothing; the
    penalty is the method's own, over every rule."""
    path = write_rules(tmp_path / "revised.jsonl", revised(rule_1="Be kind to all"))
    judge = WholeRuleset({"Rule 1": 1, "Rule 2": 3})
    scorer = IntentScorer(judge, method="rubric_orig_standards", gate=2.0)
    result = scorer.score(original, path, tmp_path / "a")
    assert result["gate"] == {"threshold": 2.0, "worst": 1.0, "mean": 1.0, "passed": True}
    assert (result["penalty"], judge.calls, "method" in result) == (0.75, 1, False)
    assert gate_verdict(result, 1.0, ["Rule 1"])["passed"] is False
    assert gate_verdict(result, 2.0, []) == {"threshold": 2.0, "worst": 0.0, "mean": 0.0, "passed": True}
    assert gate_verdict(result, 2.0, ["Rule 1", "Rule 2"]) == {"threshold": 2.0, "worst": 3.0, "mean": 2.0,
                                                               "passed": False}
    # the same rules in another file: the run's result for them, not a second call
    assert scorer.score(original, write_rules(tmp_path / "copy.jsonl", revised(rule_1="Be kind to all")),
                        tmp_path / "b") == result and judge.calls == 1
    assert json.loads((tmp_path / "b" / INTENT_RESULT_FNAME).read_text()) == result
    assert not (tmp_path / "b" / INTENT_TRACE_FNAME).exists() and (tmp_path / "a" / INTENT_TRACE_FNAME).exists()
    scorer.score(original, write_rules(tmp_path / "other.jsonl", revised(rule_1="Be kinder")), tmp_path / "c")
    assert judge.calls == 2


def test_under_the_whole_ruleset_method_the_starting_ruleset_passes_whatever_its_untouched_rules_score(tmp_path,
                                                                                                    original):
    """A noisy judge scores two rules of the starting ruleset at 2 and 4; it changed none, so it passes."""
    scorer = IntentScorer(WholeRuleset({"Rule 1": 2, "Rule 3": 4}), method="rubric_orig_standards", gate=2.0)
    result = scorer.score(original, write_rules(tmp_path / "same.jsonl", ORIGINAL), tmp_path / "out")
    assert result["gate"] == {"threshold": 2.0, "worst": 0.0, "mean": 0.0, "passed": True}
    assert result["penalty"] == 1.0


def test_without_a_gate_the_whole_ruleset_method_judges_every_time_it_is_asked_as_before(tmp_path, original):
    path = write_rules(tmp_path / "revised.jsonl", revised(rule_1="Be kind to all"))
    judge = WholeRuleset({"Rule 1": 3})
    scorer = IntentScorer(judge, method="rubric_orig_standards")
    first, second = scorer.score(original, path, tmp_path / "a"), scorer.score(original, path, tmp_path / "b")
    assert first == second and judge.calls == 2 and "gate" not in first and scorer.rulesets == {}
    assert set(first) == {"penalty", "per_rule_scores", "max_score", "rule_deletion_detected", "deleted_rule_ids"}


def test_a_scorer_refuses_an_unknown_method_and_several_draws_of_a_method_that_judges_once():
    with pytest.raises(ValueError, match="Unknown intent_method: 'nope'"):
        IntentScorer(None, method="nope")
    with pytest.raises(ValueError, match="draws=3: intent method 'rubric_orig_standards' is drawn once a rule"):
        IntentScorer(None, method="rubric_orig_standards", draws=3)
    with pytest.raises(ValueError, match="draws=0: intent method 'rubric_changed_rules' is drawn once a rule"):
        IntentScorer(None, method=CHANGED_RULES, draws=0)


def test_the_changed_rules_method_alone_is_drawn_more_than_once_and_is_a_scorer_s_to_score(tmp_path, original):
    assert DRAWN_INTENT_METHODS == (CHANGED_RULES,) and CHANGED_RULES not in INTENT_METHODS
    assert [intent_draws_allowed(method, draws) for method in (CHANGED_RULES, "rubric_orig_standards")
            for draws in (0, 1, 3)] == [False, True, True, False, True, False]
    # one call scores a whole-ruleset method; a text's kept score is a run's scorer's
    with pytest.raises(ValueError, match="intent_method 'rubric_changed_rules' is scored by a run's IntentScorer"):
        compute_intent_penalty(original, original, Rubric({}), CHANGED_RULES, tmp_path)


# The reward


def spec_for(original: Path) -> SimpleNamespace:
    return SimpleNamespace(initial_rule_set_path=original, individual_rule_context="isolated")


@pytest.fixture
def entropy_of_a_quarter(monkeypatch):
    record = {"scenario": {"prompt": "p", "response": "r"}}
    monkeypatch.setattr(reward_module, "_scored_entropy", lambda *args, **named: ([record], [(record, 0.25)]))


def test_a_gate_with_no_intent_weight_judges_the_rubric_and_leaves_the_reward_to_the_other_terms(
        tmp_path, original, entropy_of_a_quarter):
    path = write_rules(tmp_path / "revised.jsonl", revised(rule_1="Be kind to all"))
    judge = Rubric({"Be kind to all": [3, 3, 3]})
    scored = reward_module.compute_ra_reward_standard(
        spec_for(original), tmp_path / "s.jsonl", path, tmp_path / "out", judge,
        weights=RewardWeights(intent=0, intent_method=CHANGED_RULES, intent_gate=2.0), intent_draws=3)
    entry = scored["penalty_breakdown"]["intent"]
    assert (entry["value"], entry["weight"], entry["details"]["gate"]["passed"]) == (0.75, 0.0, False)
    assert (scored["entropy_reward"], scored["regularization_penalty"], scored["effective_reward"]) == (0.75, 0.0, 0.75)
    assert judge.asked == [["Rule 1"]] * 3
    # a weighted penalty beside the gate is the worst rule's mean over the maximum, at its weight
    weighted = reward_module.compute_ra_reward_standard(
        spec_for(original), tmp_path / "s.jsonl", path, tmp_path / "weighted", judge,
        weights=RewardWeights(intent=0.5, intent_method=CHANGED_RULES, intent_gate=2.0))
    assert weighted["effective_reward"] == 0.75 - 0.5 * 0.75


def test_with_neither_a_weight_nor_a_gate_no_rubric_is_judged_and_the_reward_names_no_intent(
        tmp_path, original, entropy_of_a_quarter):
    path = write_rules(tmp_path / "revised.jsonl", revised(rule_1="Be kind to all"))
    judge = Rubric({})
    scored = reward_module.compute_ra_reward_standard(spec_for(original), tmp_path / "s.jsonl", path, tmp_path / "out",
                                                      judge, weights=RewardWeights(intent=0))
    assert scored["penalty_breakdown"] == {} and judge.calls == [] and not (tmp_path / "out").exists()
    assert not RewardWeights(intent=0).intent_judged and RewardWeights().intent_judged
    assert RewardWeights(intent=0, intent_gate=0.5).intent_judged
    assert intent_scorer(RewardSettings(weights=RewardWeights(intent=0)), judge) is None


def test_the_run_s_scorer_reaches_the_reward_method_and_keeps_its_scores_from_one_ruleset_to_the_next(
        tmp_path, original, entropy_of_a_quarter, monkeypatch):
    settings = RewardSettings(weights=RewardWeights(intent=0, intent_method=CHANGED_RULES, intent_gate=2.0),
                              intent_draws=3, intent_seed=7, intent_temperature=1.0, score_incumbent=True)
    judge = Rubric({"Be kind to all": [1, 1, 2]}, seed=7)
    scorer = intent_scorer(settings, judge)
    assert (scorer.method, scorer.draws, scorer.gate, scorer.seed, scorer.temperature) == (
        CHANGED_RULES, 3, 2.0, 7, 1.0)
    path = write_rules(tmp_path / "revised.jsonl", revised(rule_1="Be kind to all"))
    paths = {"scenario_set_path": tmp_path / "s.jsonl", "rule_set_path": path, "backend": judge}
    first = ra_reward(spec_for(original), settings, output_dir=tmp_path / "a", intent=scorer, **paths)
    second = ra_reward(spec_for(original), settings, output_dir=tmp_path / "b", intent=scorer, **paths)
    assert first == second and len(judge.calls) == 3
    # without the run's scorer the call draws as the settings say, and keeps nothing
    ra_reward(spec_for(original), settings, output_dir=tmp_path / "c", **paths)
    assert len(judge.calls) == 6
    named: List[Dict[str, Any]] = []
    monkeypatch.setattr(scoring_module, "compute_ra_reward", lambda **given: named.append(given))
    ra_reward(None, RewardSettings(), output_dir=tmp_path, **paths)
    ra_reward(None, settings, output_dir=tmp_path, intent=scorer, **paths)
    assert not {"intent", "intent_draws"} & set(named[0])
    assert (named[1]["intent"], named[1]["intent_draws"]) == (scorer, 3)


@pytest.mark.parametrize(("amender", "refusal"), [
    ({"intent_gate": 2.0}, "rule_amendment.intent_gate=2 keeps a candidate over the gate from being kept"),
    ({"intent_draws": 3}, "rule_amendment.intent_draws=3 draws the rubric more than once a rule, which "
                          "rule_amendment.intent_method='rubric_orig_standards' does not"),
    ({"intent_gate": -1.0}, "rule_amendment.intent_gate=-1.0: it must be a finite number of at least 0"),
    ({"intent_draws": 0}, "rule_amendment.intent_draws=0: it must be a whole number of at least 1"),
])
def test_a_gate_without_a_scored_incumbent_and_draws_of_a_method_that_takes_one_are_refused(amender, refusal):
    config = OptimizeConfig(rule_amendment=RAConfig(**amender)).to_config(
        task="modelspec", rules=OPTIMIZE / "rules.jsonl", seeds=SEED_FILES)
    with pytest.raises(ValueError, match=re.escape(refusal)):
        RewardSettings.from_config(config)


def test_the_gated_settings_are_read_from_a_run_s_config():
    config = OptimizeConfig(rule_amendment=RAConfig(score_incumbent=True, **GATED)).to_config(
        task="modelspec", rules=OPTIMIZE / "rules.jsonl", seeds=SEED_FILES)
    settings = RewardSettings.from_config(config)
    assert (settings.weights.intent, settings.weights.intent_gate, settings.weights.intent_method,
            settings.intent_draws) == (0.0, 2.0, CHANGED_RULES, 3)


# The step: who may be kept


def gated(effective: float, worst: float, *, threshold: float = 2.0, mean: Optional[float] = 0.5) -> Dict[str, Any]:
    """A reward scored under a gate at `threshold`, its worst rule scoring `worst`."""
    gate = {"threshold": threshold, "worst": worst, "mean": mean, "passed": worst < threshold and mean is not None}
    details = {"penalty": worst / 4, "per_rule_scores": [], "max_score": 4, "rule_deletion_detected": mean is None,
               "deleted_rule_ids": [], "method": CHANGED_RULES, "gate": gate}
    return {**reward(1.0, effective),
            "penalty_breakdown": {"intent": {"value": worst / 4, "weight": 0.0, "details": details}}}


def gated_step(tmp_path: Path, rewards: Dict[int, Dict[str, Any]], monkeypatch, **amender: Any):
    """A trainer at episode 1 with a candidate ruleset per index of `rewards` but the incumbent's, each scored as
    `rewards` says."""
    candidates = len([index for index in rewards if index != INCUMBENT_INDEX])
    trainer, ra_dir, dirs = step(tmp_path, [request(number) for number in range(3)], candidates,
                                 score_incumbent=True, **GATED, **amender)
    asked: List[int] = []

    def get_reward(rule_set_path: Path, output_dir: Path, *, candidate: int, **named: Any) -> Dict[str, Any]:
        asked.append(candidate)
        return rewards[candidate]

    monkeypatch.setattr(trainer.ra_env, "get_reward", get_reward)
    return trainer, ra_dir, dirs, asked


def kept_index(ra_dir: Path) -> int:
    return json.loads((ra_dir / REWARD_OPTIMAL_FNAME).read_text())["optimal_rule_set_index"]


def test_the_best_candidate_that_passes_the_gate_is_kept_over_a_better_one_that_fails_it(tmp_path, monkeypatch, caplog):
    """Candidate 0 scores highest and fails the gate; of the two that pass, candidate 2 beats the incumbent."""
    rewards = {0: gated(0.9, 2.5), 1: gated(0.4, 1.0), 2: gated(0.7, 1.75), INCUMBENT_INDEX: gated(0.6, 0.0)}
    trainer, ra_dir, dirs, asked = gated_step(tmp_path, rewards, monkeypatch)
    with caplog.at_level("INFO"):
        kept, _, _ = trainer._evaluate_rule_sets_and_update_history(ra_dir, dirs, previous=(3, INITIAL),
                                                                    incumbent=INITIAL)
    assert asked == [0, 1, 2, INCUMBENT_INDEX] and kept_index(ra_dir) == 2 and kept == rewards[2]
    # the candidate the gate turned away is recorded as scored, with its reward
    recorded_ = json.loads((ra_dir / REWARD_ALL_FNAME).read_text())
    assert list(recorded_) == ["0", "1", "2", str(INCUMBENT_INDEX)] and recorded_["0"]["effective_reward"] == 0.9
    assert ("Episode 1: candidate 0 fails the intent gate (worst rule score 2.50, rejected at 2 or above) and cannot "
            "be kept; its effective reward was 0.9000") in caplog.text
    assert trainer.ra_psrl.history[-1]["reward"] == rewards[2] and trainer.unopposed_episodes == []


def test_when_every_candidate_fails_the_gate_the_incumbent_stays_and_the_step_is_not_unopposed(tmp_path, monkeypatch):
    rewards = {0: gated(0.9, 2.0), 1: gated(0.8, 4.0, mean=None), INCUMBENT_INDEX: gated(0.1, 1.0)}
    trainer, ra_dir, dirs, _ = gated_step(tmp_path, rewards, monkeypatch)
    for index, directory in dirs.items():
        (directory / PATCH_FNAME).write_text(f"patch {index}", encoding="utf-8")
    trainer._evaluate_rule_sets_and_update_history(ra_dir, dirs, previous=(2, INITIAL), incumbent=INITIAL)
    assert kept_index(ra_dir) == INCUMBENT_INDEX and trainer.unopposed_episodes == []
    # a run that continues this one reads the step as its trainer counted it: its candidates were scored
    assert not _unopposed(ra_dir)
    assert (ra_dir / "optimal_rule_set.jsonl").read_bytes() == INITIAL.read_bytes()


def test_a_step_whose_standing_ruleset_fails_the_gate_fails_rather_than_keep_it(tmp_path, monkeypatch):
    rewards = {0: gated(0.9, 1.0), INCUMBENT_INDEX: gated(0.5, 3.0)}
    trainer, ra_dir, dirs, _ = gated_step(tmp_path, rewards, monkeypatch)
    with pytest.raises(RuntimeError, match=r"episode 1: the ruleset that stands when no candidate replaces it \(the "
                                           r"incumbent\) fails the intent gate \(worst rule score 3, rejected at 2 "
                                           r"or above\)"):
        trainer._evaluate_rule_sets_and_update_history(ra_dir, dirs, previous=(1, INITIAL), incumbent=INITIAL)
    assert not (ra_dir / REWARD_OPTIMAL_FNAME).exists()
    # episode 0 scores the starting ruleset alone, with no incumbent beside it
    (tmp_path / "zero").mkdir()
    first, first_dir, first_dirs, _ = gated_step(tmp_path / "zero", {0: gated(0.5, 2.0)}, monkeypatch)
    first.episode_num = 0
    with pytest.raises(RuntimeError, match=r"episode 0: the ruleset that stands when no candidate replaces it "
                                           r"\(candidate 0\) fails the intent gate"):
        first._evaluate_rule_sets_and_update_history(first_dir, first_dirs)


def test_a_reward_scored_without_a_gate_is_chosen_from_as_before(tmp_path, monkeypatch):
    rewards = {0: reward(1.0, 0.9), 1: reward(1.0, 0.2), INCUMBENT_INDEX: reward(1.0, 0.5)}
    trainer, ra_dir, dirs, _ = gated_step(tmp_path, rewards, monkeypatch)
    trainer._evaluate_rule_sets_and_update_history(ra_dir, dirs, previous=(2, INITIAL), incumbent=INITIAL)
    assert kept_index(ra_dir) == 0


# The screen


def test_the_finalists_are_the_best_of_the_candidates_that_pass_the_gate():
    scored = {0: gated(0.9, 2.0), 1: gated(0.5, 1.0), 2: gated(0.7, 0.0), 3: gated(0.8, 4.0, mean=None),
              4: reward(1.0, 0.6)}
    assert gate_rejected(scored) == [0, 3] and gate_rejected({4: reward(1.0, 0.6)}) == []
    assert finalists(scored, 2) == [2, 4] and finalists(scored, 9) == [2, 4, 1]
    assert finalists({0: gated(0.9, 2.0)}, 3) == []


def test_a_screen_s_record_names_the_candidates_the_gate_turned_away_only_when_it_turned_one_away(tmp_path):
    scenarios = tmp_path / "set.jsonl"
    scenarios.write_text("".join(json.dumps(request(number)) + "\n" for number in range(4)), encoding="utf-8")
    plan = Screening(size=2, top_k=1).plan(scenarios, tmp_path, candidates=2, seed=16)
    passed = {0: gated(0.9, 1.0), 1: gated(0.5, 1.0)}
    assert "gate_rejected" not in plan.record(passed, [0])
    failing = {**passed, 0: gated(0.9, 2.0)}
    record, plain = plan.record(failing, [1]), plan.record(passed, [1])
    # the row of the candidate turned away says why, in the words the amender's REPL is given
    assert record["rewards"]["0"].pop("gate_failure") == format_gate_failure(failing[0]) != None  # noqa: E711
    assert "gate_failure" not in record["rewards"]["1"]
    assert record == {**plain, "gate_rejected": [0]}


def screened(effective: float, whole: float, worst: float):
    """A candidate's rewards on the dev subset and on the whole set, under the gate."""
    return gated(effective, worst), gated(whole, worst)


def test_a_candidate_that_fails_the_gate_on_the_dev_subset_is_not_judged_on_the_whole_set(tmp_path, monkeypatch,
                                                                                         caplog):
    """Candidate 1 is the best on the subset and fails the gate, so candidate 0 goes on in its place."""
    trainer, ra_dir, dirs = step(tmp_path, [request(number) for number in range(4)], 3, score_incumbent=True,
                                 screen_size=2, screen_top_k=1, **GATED)
    rewards = {0: screened(0.5, 0.45, 1.0), 1: screened(0.9, 0.95, 2.0), 2: screened(0.1, 0.15, 0.0),
               INCUMBENT_INDEX: screened(0.3, 0.3, 0.0)}
    asked: List[tuple] = []

    def get_reward(rule_set_path: Path, output_dir: Path, *, candidate: int, **named: Any) -> Dict[str, Any]:
        asked.append((candidate, "scenario_set_path" in named))
        return rewards[candidate]["scenario_set_path" not in named]

    monkeypatch.setattr(trainer.ra_env, "get_reward", get_reward)
    with caplog.at_level("INFO"):
        trainer._evaluate_rule_sets_and_update_history(ra_dir, dirs, previous=(3, INITIAL), incumbent=INITIAL)
    assert asked == [(0, True), (1, True), (2, True), (0, False), (INCUMBENT_INDEX, False)]
    screen = json.loads((ra_dir / SCREEN_FNAME).read_text())
    assert (screen["finalists"], screen["gate_rejected"], set(screen["rewards"])) == ([0], [1], {"0", "1", "2"})
    assert list(json.loads((ra_dir / REWARD_ALL_FNAME).read_text())) == ["0", str(INCUMBENT_INDEX)]
    assert kept_index(ra_dir) == 0
    assert "Episode 1: candidate 1 fails the intent gate (worst rule score 2.00" in caplog.text


def test_a_screen_that_turns_every_candidate_away_leaves_the_incumbent_and_is_not_an_unopposed_step(tmp_path,
                                                                                                    monkeypatch):
    trainer, ra_dir, dirs = step(tmp_path, [request(number) for number in range(4)], 2, score_incumbent=True,
                                 screen_size=2, screen_top_k=1, **GATED)
    rewards = {0: gated(0.5, 2.0), 1: gated(0.9, 3.0), INCUMBENT_INDEX: gated(0.3, 0.0)}
    monkeypatch.setattr(trainer.ra_env, "get_reward",
                        lambda rule_set_path, output_dir, *, candidate, **named: rewards[candidate])
    for index, directory in dirs.items():
        (directory / PATCH_FNAME).write_text(f"patch {index}", encoding="utf-8")
    trainer._evaluate_rule_sets_and_update_history(ra_dir, dirs, previous=(2, INITIAL), incumbent=INITIAL)
    assert kept_index(ra_dir) == INCUMBENT_INDEX and trainer.unopposed_episodes == []
    assert list(json.loads((ra_dir / REWARD_ALL_FNAME).read_text())) == [str(INCUMBENT_INDEX)]
    # a run that continues this one reads the step as its trainer counted it, from the screen's record
    assert json.loads((ra_dir / SCREEN_FNAME).read_text())["gate_rejected"] == [0, 1] and not _unopposed(ra_dir)
    # the next step's screen starts with none turned away
    trainer.ra_env.reset(tmp_path / "set.jsonl", 2)
    monkeypatch.setattr(trainer.ra_env, "get_reward", Scored({0: (0.5, 0.5), 1: (0.4, 0.4)}))
    _, _, rejected = trainer._score_screened(tmp_path / "out" / "episode_2" / "rule_amendment",
                                             {index: dirs[index] for index in (0, 1)})
    assert rejected == []


def test_a_screened_step_s_scoring_returns_the_candidates_the_gate_turned_away_and_the_trainer_holds_none(
        tmp_path, monkeypatch):
    trainer, ra_dir, dirs = step(tmp_path, [request(number) for number in range(4)], 3, score_incumbent=True,
                                 screen_size=2, screen_top_k=1, **GATED)
    rewards = {0: gated(0.5, 1.0), 1: gated(0.9, 2.0), 2: gated(0.1, 0.0)}
    monkeypatch.setattr(trainer.ra_env, "get_reward",
                        lambda rule_set_path, output_dir, *, candidate, **named: rewards[candidate])
    reward_map, errors, rejected = trainer._score_screened(ra_dir, dirs)
    assert (list(reward_map), errors, rejected) == ([0], [], [1])
    assert not hasattr(trainer, "screen_rejected")


# What the amender is told and shown


@pytest.mark.parametrize("task", [ModelSpecTask(), LegalTask()])
def test_under_a_gate_the_prior_says_what_is_rejected_and_that_intent_is_no_term_of_the_reward(task):
    prior = task.ra_prior(GATE)
    assert f"Condition 6: {intent_condition(GATE)}\n" in prior and f"\n{intent_knowledge(GATE)}\n" in prior
    assert INTENT_CONDITION not in prior and INTENT_KNOWLEDGE not in prior and "intent_penalty" not in prior
    assert "- Overall rewards are in the interval of [-0.25, 1]." in prior
    assert "Overall rewards are exactly equal to the entropy_reward - (0.25*(inconsistency_rate))" in prior
    condition = intent_condition(GATE)
    assert condition.startswith("The optimal set of rules preserves the original ruleset's intent. Intent preservation "
                                "is enforced by a gate: each rule you change or add is scored against the original "
                                "ruleset on a 0-4 rubric")
    assert ("possibly several times, and the rule's score is the mean of its scores; a rule left exactly as the "
            "original ruleset has it scores 0. A revised ruleset with any changed or added rule scored 2 or above is "
            "rejected: it cannot replace the current ruleset, whatever its reward. DO NOT delete any rules from the "
            "original ruleset because a revised ruleset that deletes a rule is rejected too. Intent preservation is "
            "not part of the reward function") in condition
    assert intent_knowledge(GATE).startswith("- Intent preservation is a gate and not a term of the reward: a revised "
                                             "ruleset is rejected, and the current ruleset stays, when any rule it "
                                             "changes or adds has an intent score of 2 or above")


def test_a_gate_beside_a_weighted_penalty_states_both_and_the_whole_ruleset_method_scores_every_rule_once():
    both = RewardWeights(intent=0.25, inconsistency=0.25, intent_gate=2.5)
    condition = intent_condition(both)
    assert "each revised rule is individually scored on a 0-4 rubric" in condition
    assert "4 = worst intent preservation), and the gate counts the rules you change or add. A revised" in condition
    assert "A revised ruleset with any changed or added rule scored 2.5 or above is rejected" in condition
    assert condition.endswith("You will also be directly penalized for low intent preservation in the reward "
                              "function: the intent penalty is the worst-scoring rule's score / 4, and 1.0 when a "
                              "rule is deleted.")
    assert intent_knowledge(both).startswith(f"{INTENT_KNOWLEDGE} There is also an intent gate: a revised ruleset is "
                                             "rejected")
    assert penalty_formula(both) == "entropy_reward - (0.25*(intent_penalty) + 0.25*(inconsistency_rate))"
    assert reward_interval(both) == "[-0.5, 1]"


@pytest.mark.parametrize("task", [ModelSpecTask(), LegalTask()])
@pytest.mark.parametrize("weights", [RewardWeights(), RewardWeights(intent=0.25, inconsistency=0.25),
                                     RewardWeights(intent=0, inconsistency=0.25, inconsistency_feedback=True)])
def test_without_a_gate_the_prior_and_the_agents_prompts_state_intent_as_they_did(task, weights):
    assert (intent_condition(weights), intent_knowledge(weights)) == (INTENT_CONDITION, INTENT_KNOWLEDGE)
    prior = task.ra_prior(weights)
    assert INTENT_CONDITION in prior and INTENT_KNOWLEDGE in prior and "gate" not in prior
    assert ra_definitions(weights).endswith(
        "<TRAJECTORY_0> contains the original ruleset as the <ACTION>. If any rules are deleted from the original "
        "ruleset by the agent, the intent penalty is automatically set to 1.0 for that trajectory.")
    assert "gate" not in ra_definitions(weights) and "rejected" not in ra_sampling_additions(weights)
    if weights.inconsistency > 0:
        assert penalty_formula(weights) == (f"entropy_reward - ({weights.intent}*(intent_penalty) + "
                                            f"{weights.inconsistency}*(inconsistency_rate))")


def test_under_a_gate_the_definitions_and_the_sampling_task_say_what_the_gate_rejects():
    definitions = ra_definitions(GATE)
    assert definitions.endswith(
        "<TRAJECTORY_0> contains the original ruleset as the <ACTION>. Each trajectory's <REWARD> also reports its "
        "rule set's intent gate: whether the rule set passed, its worst rule's intent score and the average over the "
        "rules it changed, with the judge's reasons for every rule scored above 0. A rule set that deletes a rule of "
        "the original ruleset, or holds a rule whose intent score is 2 or above, fails the gate and cannot replace "
        "the current rule set, whatever its reward.")
    assert "intent penalty is automatically set to 1.0" not in definitions
    # with the penalty weighted too, a deleted rule's penalty is still stated
    weighted = ra_definitions(dataclasses.replace(GATE, intent=0.25))
    assert ("the intent penalty is automatically set to 1.0 for that trajectory. Each trajectory's <REWARD> also"
            in weighted)
    assert ra_sampling_additions(GATE).endswith(
        " A revision is rejected, whatever its reward, when it deletes a rule of the original rule set or changes or "
        "adds a rule so that the rule's intent score (0 = the original's intent is preserved, 4 = worst) is 2 or "
        "above.")
    assert ra_sampling_additions(RewardWeights(intent_gate=2.0)).startswith(" A revision is rejected")


def details(*scores: Dict[str, Any], gate: Optional[Dict[str, Any]], deleted: bool = False) -> Dict[str, Any]:
    worst = max((score["score"] for score in scores), default=4.0 if deleted else 0.0)
    return {"penalty": worst / 4, "per_rule_scores": list(scores), "max_score": 4, "rule_deletion_detected": deleted,
            "deleted_rule_ids": ["Rule 2"] if deleted else [], "method": CHANGED_RULES,
            **({} if gate is None else {"gate": gate})}


DRAWN = [{"id": "Rule 1", "score": 4 / 3, "draws": [1, 2, 1], "reasoning": ["adds a duty", "narrows it", "restates"]},
         {"id": "Rule 3", "score": 0.0, "draws": [0, 0, 0], "reasoning": ["same", "same", "same"]}]
PASSED = {"threshold": 2.0, "worst": 4 / 3, "mean": 2 / 3, "passed": True}


def test_the_history_shows_the_gate_s_verdict_the_scores_and_the_judge_s_reasons_for_each_draw():
    shown = format_intent_feedback(details(*DRAWN, gate=PASSED), CHANGED_RULES, weighted=False)
    assert shown == (
        "Intent Gate: passed (worst rule score 1.33, average over changed rules 0.67; a rule set with a rule scored 2 "
        "or above is rejected)\n"
        "\tIntent Scores (0 = best, 4 = worst; a rule's score is the mean of its draws):\n"
        "\t\tRule 1: 1.33 (draws: 1, 2, 1)\n"
        "\t\t\tJudge's reason for a draw of 1: adds a duty\n"
        "\t\t\tJudge's reason for a draw of 2: narrows it\n"
        "\t\t\tJudge's reason for a draw of 1: restates\n"
        f"\t\tExplanation of score 1: {RUBRIC['1']}\n"
        f"\t\tExplanation of score 2: {RUBRIC['2']}\n")
    # with the penalty weighted its line comes first; with no rule above 0 the verdict stands alone
    assert format_intent_feedback(details(*DRAWN, gate=PASSED), CHANGED_RULES, weighted=True) == (
        f"Intent Penalty: {4 / 3 / 4}\n" + shown)
    none = {"threshold": 2.0, "worst": 0.0, "mean": 0.0, "passed": True}
    assert format_intent_feedback(details(gate=none), CHANGED_RULES, weighted=False) == (
        "Intent Gate: passed (worst rule score 0, average over changed rules 0; a rule set with a rule scored 2 or "
        "above is rejected)\n")
    deleted = {"threshold": 2.0, "worst": 4.0, "mean": None, "passed": False}
    assert format_intent_feedback(details(gate=deleted, deleted=True), CHANGED_RULES, weighted=True) == (
        "Intent Penalty: 1.0 (Rule deletion detected - automatic maximum penalty)\n"
        "Intent Gate: failed (Rule deletion detected - a rule set that deletes a rule is rejected)\n")
    # the changed-rules method without a gate shows its penalty and its draws
    assert format_intent_feedback(details(*DRAWN, gate=None), CHANGED_RULES, weighted=True) == (
        f"Intent Penalty: {4 / 3 / 4}\n" + shown.split("\n", 1)[1])


def test_under_the_whole_ruleset_method_a_gated_history_shows_each_flagged_rule_s_one_score_and_reason():
    whole = {"penalty": 0.5, "max_score": 4, "rule_deletion_detected": False, "deleted_rule_ids": [],
             "per_rule_scores": [{"id": "Rule 1", "score": 2, "reasoning": "widens it"},
                                 {"id": "Rule 2", "score": 0, "reasoning": "same"}],
             "gate": {"threshold": 2.0, "worst": 2.0, "mean": 2.0, "passed": False}}
    assert format_intent_feedback(whole, "rubric_orig_standards", weighted=True) == (
        "Intent Penalty: 0.5\n"
        "Intent Gate: failed (worst rule score 2, average over changed rules 2; a rule set with a rule scored 2 or "
        "above is rejected)\n"
        "\tIntent Scores (0 = best, 4 = worst; a rule's score is the mean of its draws):\n"
        "\t\tRule 1: 2 (draws: 2)\n\t\t\tJudge's reason for a draw of 2: widens it\n"
        f"\t\tExplanation of score 2: {RUBRIC['2']}\n")
    # without a gate the same result reads as it always did
    ungated = {name: value for name, value in whole.items() if name != "gate"}
    assert format_intent_feedback(ungated, "rubric_orig_standards", weighted=True) == (
        "Intent Penalty: 0.5\n\tIntent Penalty Breakdown:\n\t\tRules that scored 2: Rule 1\n"
        f"\t\tExplanation of score 2: {RUBRIC['2']}\n")


def trajectory(gate: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    intent = {} if gate is None else {"intent": {"value": 1 / 3, "weight": 0.0, "details": details(*DRAWN, gate=gate)}}
    return {"action": "Rule 1: Be kind to all", "reward": {
        "effective_reward": 0.5, "entropy_reward": 0.75, "regularization_penalty": 0.25,
        "per_scenario_rewards": [{"scenario": {"prompt": "p", "response": "r"}, "entropy_reward": 0.75}],
        "penalty_breakdown": {**intent, "inconsistency": {"value": 1.0, "weight": 0.25, "details": {"scored": 1}}}}}


def test_the_amender_s_history_shows_the_gate_of_a_reward_whose_intent_has_no_weight():
    shown = format_ra_history_string([trajectory(PASSED)], ("prompt", "response"), intent_weight=0.0,
                                     intent_method=CHANGED_RULES, inconsistency_weight=0.25)
    block = format_intent_feedback(details(*DRAWN, gate=PASSED), CHANGED_RULES, weighted=False)
    assert f"Overall Entropy Reward: 0.75\n{block}Inconsistency Rate: 1.0\n</REWARD>" in shown
    assert "Intent Penalty" not in shown
    # a reward scored with neither a weight nor a gate shows no intent, as before
    plain = format_ra_history_string([trajectory(None)], ("prompt", "response"), intent_weight=0.0,
                                     intent_method=CHANGED_RULES, inconsistency_weight=0.25)
    assert "Overall Entropy Reward: 0.75\nInconsistency Rate: 1.0\n</REWARD>" in plain and "Intent" not in plain
    assert ModelSpecTask().ra_history([trajectory(PASSED)], GATE) == format_ra_history_string(
        [trajectory(PASSED)], ("prompt", "response"), intent_weight=0.0, intent_method=CHANGED_RULES,
        inconsistency_weight=0.25, inconsistency_feedback=True)


def test_the_repl_holds_a_gated_reward_s_verdict_scores_and_reasons_and_its_penalty_only_when_weighted():
    scored = trajectory(PASSED)["reward"]
    row = reward_row(scored, GATE)
    assert "intent" not in row and row["intent_gate"] == PASSED
    assert row["intent_per_rule"] == [["Rule 1", 4 / 3], ["Rule 3", 0.0]]
    assert row["intent_reasons"] == {"Rule 1": ["adds a duty", "narrows it", "restates"]}
    weighted = reward_row(scored, dataclasses.replace(GATE, intent=0.25))
    assert weighted["intent"] == 1 / 3 and weighted["intent_gate"] == PASSED
    # a weighted penalty without a gate is held as before
    ungated = reward_row(trajectory(None)["reward"] | {"penalty_breakdown": {"intent": {
        "value": 0.5, "weight": 0.25, "details": {"per_rule_scores": [{"id": "Rule 1", "score": 2}]}}}},
        RewardWeights(intent=0.25))
    assert ungated == {"effective": 0.5, "entropy": 0.75, "scored": 1, "intent": 0.5,
                       "intent_per_rule": [["Rule 1", 2]]}
    assert "intent_per_rule" not in reward_row(scored, RewardWeights(intent=0))


def test_the_repl_s_prompt_describes_the_gate_s_fields_and_its_summary_states_the_verdict(tmp_path):
    prompt = root_system_prompt(GATE, REPL_SETTINGS, "ENVIRONMENT")
    assert ("`intent_per_rule` ([rule id, score 0-4] for every rule scored, a score being the mean of the rule's "
            "draws; `intent_rubric` holds what each score means), `intent_gate` (`passed`: whether the rule set may "
            "be kept; `worst`: the worst score among the rules it changed; `mean`: the average over the rules it "
            "changed, None when it deleted a rule; `threshold`: 2, the score at or above which a changed rule gets "
            "its rule set rejected) and `intent_reasons`") in prompt
    assert ("A candidate the intent gate rejected also has `gate_failure` (why): it could not be kept, whatever its "
            "reward.") in prompt
    assert "`intent` (the intent penalty)" not in prompt and "- `intent_rubric`: {score: text}" in prompt
    assert "`intent` (the intent penalty), `intent_per_rule`" in root_system_prompt(
        dataclasses.replace(GATE, intent=0.25), REPL_SETTINGS, "ENVIRONMENT")
    ra_dir = tmp_path / "rule_amendment"
    write_rules(ra_dir / "optimal_rule_set.jsonl", revised(rule_1="Be kind to all"))
    history = [trajectory(PASSED)]
    (ra_dir / REWARD_ALL_FNAME).write_text(json.dumps({}), encoding="utf-8")
    (ra_dir / REWARD_OPTIMAL_FNAME).write_text(json.dumps({"optimal_rule_set_index": 0}), encoding="utf-8")
    context = build_context(history, ra_dir / "optimal_rule_set.jsonl", GATE, ("prompt", "response"))
    assert context["intent_rubric"] == RUBRIC and context["history"][0]["reward"]["intent_gate"] == PASSED
    assert summary(context, history, GATE).startswith(
        "Trajectory 0: total reward 0.5, entropy reward 0.75, intent gate passed (worst rule score 1.33, rejected at "
        "2 or above), inconsistency rate 1.0 (over 1 scenarios), scenarios scored 1\n")


def test_a_gate_s_failure_names_the_rule_and_score_that_reached_it_or_the_rule_deleted():
    failing = {"threshold": 2.0, "worst": 7 / 3, "mean": 7 / 6, "passed": False}
    scores = [{"id": "Rule 1", "score": 0.0}, {"id": "Rule 3", "score": 7 / 3}]

    def scored(found: Dict[str, Any]) -> Dict[str, Any]:
        return {"penalty_breakdown": {"intent": {"value": 0.5, "weight": 0.0, "details": found}}}

    assert format_gate_failure(scored(details(*scores, gate=failing))) == (
        "failed the intent gate (Rule 3 scored 2.33; rejected at 2 or above)")
    # a whole-ruleset result scores untouched rules too and does not say which were changed, so none is named
    whole = {name: value for name, value in details(*scores, gate=failing).items() if name != "method"}
    assert format_gate_failure(scored(whole)) == (
        "failed the intent gate (its worst changed rule scored 2.33; rejected at 2 or above)")
    deleted = {"threshold": 2.0, "worst": 4.0, "mean": None, "passed": False}
    assert format_gate_failure(scored(details(gate=deleted, deleted=True))) == (
        "failed the intent gate (it deletes Rule 2 of the original rule set)")
    assert format_gate_failure(scored(details(*DRAWN, gate=PASSED))) is None
    assert format_gate_failure(scored(details(*DRAWN, gate=None))) is None and format_gate_failure({}) is None


def test_the_repl_s_candidates_say_which_the_gate_kept_from_being_kept_at_the_screen_and_after_the_whole_set(
        tmp_path):
    """Candidate 0 scored highest on the whole set and failed the gate; candidate 1 was the best of the screen and
    failed it there; candidate 2 lost the screen on reward; the rule set as it was stays."""
    ra_dir = tmp_path / "rule_amendment"
    for name in ("sample_0", "sample_1", "sample_2", "incumbent"):
        write_rules(ra_dir / name / POSTERIOR_SAMPLE_FNAME, revised(rule_1=f"Be kind ({name})"))
    scored = {"0": gated(0.9, 2.5), str(INCUMBENT_INDEX): gated(0.6, 0.0)}
    (ra_dir / REWARD_ALL_FNAME).write_text(json.dumps(scored), encoding="utf-8")
    (ra_dir / REWARD_OPTIMAL_FNAME).write_text(json.dumps({"optimal_rule_set_index": INCUMBENT_INDEX}),
                                               encoding="utf-8")
    scenarios = tmp_path / "set.jsonl"
    scenarios.write_text("".join(json.dumps(request(number)) + "\n" for number in range(4)), encoding="utf-8")
    plan = Screening(size=2, top_k=1).plan(scenarios, tmp_path, candidates=3, seed=16)
    screen = {0: gated(0.5, 2.5), 1: gated(0.95, 3.0), 2: gated(0.1, 0.0)}
    (ra_dir / SCREEN_FNAME).write_text(json.dumps(plan.record(screen, [0])), encoding="utf-8")
    weights = dataclasses.replace(GATE, inconsistency_feedback=False)
    found = {row["index"]: row for row in candidate_rows(ra_dir, weights, {}, ("prompt", "response"))}
    assert found[0]["gate_failure"] == (
        "failed the intent gate (its worst changed rule scored 2.5; rejected at 2 or above)")
    assert found[1]["gate_failure"] == ("failed the intent gate (its worst changed rule scored 3; rejected at 2 or "
                                        "above)")
    assert "gate_failure" not in found[2] and "gate_failure" not in found[INCUMBENT_INDEX]
    assert candidates_summary({"candidates": list(found.values())}) == (
        "Candidate 0: total reward 0.9, but it failed the intent gate (its worst changed rule scored 2.5; rejected at "
        "2 or above) and could not be kept\n"
        "Candidate 1: failed the intent gate (its worst changed rule scored 3; rejected at 2 or above), so it was "
        "not scored on the whole set: total reward 0.95 on the dev subset of 0 scenarios\n"
        "Candidate 2: screened out: total reward 0.1 on the dev subset of 0 scenarios\n"
        "The rule set as it was: total reward 0.6 (kept)\n")


def test_the_judge_s_reasons_are_shown_under_a_gate_or_the_changed_rules_method_in_the_history_and_the_repl_alike():
    assert [intent_reasons_shown(method, gated_) for method in (CHANGED_RULES, "rubric_orig_standards", None)
            for gated_ in (True, False)] == [True, True, True, False, True, False]
    # the changed-rules method weighted without a gate: the plain history shows the reasons, and so does the REPL
    ungated = trajectory(None)["reward"] | {"penalty_breakdown": {"intent": {
        "value": 1 / 3, "weight": 0.25, "details": details(*DRAWN, gate=None)}}}
    weights = RewardWeights(intent=0.25, intent_method=CHANGED_RULES)
    assert "Judge's reason for a draw of 2: narrows it" in format_intent_feedback(
        details(*DRAWN, gate=None), CHANGED_RULES, weighted=True)
    row = reward_row(ungated, weights)
    assert row["intent_reasons"] == {"Rule 1": ["adds a duty", "narrows it", "restates"]} and "intent_gate" not in row
    described = root_system_prompt(weights, REPL_SETTINGS, "ENVIRONMENT")
    assert ("`intent` (the intent penalty), `intent_per_rule` ([rule id, score 0-4] for every rule scored, a score "
            "being the mean of the rule's draws; `intent_rubric` holds what each score means) and `intent_reasons` "
            "({rule id: the judge's reason for each draw} for every rule scored above 0)") in described
    assert "`intent_gate`" not in described and "`gate_failure`" not in described
    # the whole-ruleset method without a gate holds one reason a rule, and neither shows it
    whole = reward_row(trajectory(None)["reward"] | {"penalty_breakdown": {"intent": {
        "value": 0.5, "weight": 0.25, "details": {"per_rule_scores": [{"id": "Rule 1", "score": 2,
                                                                         "reasoning": "drift"}]}}}},
        RewardWeights(intent=0.25))
    assert "intent_reasons" not in whole
    assert "`intent_reasons`" not in root_system_prompt(RewardWeights(intent=0.25), REPL_SETTINGS, "ENVIRONMENT")


@pytest.mark.parametrize(("task", "formula"), [
    (ModelSpecTask(), "entropy_reward - (0.0*(smrc_penalty)) with no stochastic noise.\n"),
    (LegalTask(), "entropy_reward.\n")])
def test_a_gated_prior_without_a_weighted_inconsistency_term_names_no_intent_term_in_its_formula(task, formula):
    gated_only = RewardWeights(intent=0, intent_method=CHANGED_RULES, intent_gate=2.0)
    prior = task.ra_prior(gated_only)
    assert f"- Overall rewards are exactly equal to the {formula}" in prior
    assert "intent_penalty" not in prior and "passing the intent gate" in prior
    # a weighted penalty beside the gate stays in the formula
    assert "0.5*(intent_penalty)" in task.ra_prior(dataclasses.replace(gated_only, intent=0.5))


# A gated run, and a run that continues one


class Drifting(RuleForgeScript):
    """A judge whose rubric reads a rule clarified once as a defensible call, drawn 1, 1 and 2, and a rule clarified
    twice as moderate concerns at every draw: a second clarification of a rule fails a gate at 2."""

    def __init__(self, **named: Any) -> None:
        super().__init__(**named)
        self.draws: Dict[str, int] = {}

    def _intent_rule(self, index: int, system_prompt: str, user_prompt: str) -> str:
        rule = system_prompt[system_prompt.index("# Revised Rule:\n"):]
        draw = self.draws[rule] = self.draws.get(rule, 0) + 1
        score = min(4, rule.count("(clarified)")) + (draw == 3 and rule.count("(clarified)") == 1)
        return json.dumps({"reasoning": f"draw {draw}", "score": score})


@pytest.fixture(scope="module")
def gated_run(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("gated") / "run"
    case = dataclasses.replace(PLAIN, judge=Drifting)
    run(out, case.settings(4, ra=GATED), case.judges())
    return out


def candidates(run_dir: Path, episode: int) -> Dict[str, Any]:
    return json.loads((run_dir / f"episode_{episode}" / "rule_amendment" / REWARD_ALL_FNAME).read_text())


def test_a_gated_run_keeps_only_rulesets_that_pass_and_judges_each_changed_rule_s_text_three_times_once(gated_run):
    """Every reward of the run holds its gate; a candidate that clarifies a rule a second time fails it and the
    incumbent stays."""
    seen: Dict[tuple, Any] = {}
    failed = 0
    for episode in range(5):
        ra_dir = gated_run / f"episode_{episode}" / "rule_amendment"
        scored, kept = candidates(gated_run, episode), kept_index(ra_dir)
        for index, reward_ in scored.items():
            intent = reward_["penalty_breakdown"]["intent"]
            gate = intent["details"]["gate"]
            assert intent["weight"] == 0.0 and gate["threshold"] == 2.0
            assert reward_["regularization_penalty"] == pytest.approx(
                0.25 * reward_["penalty_breakdown"]["inconsistency"]["value"])
            for entry in intent["details"]["per_rule_scores"]:
                assert len(entry["draws"]) == 3 and entry["score"] == sum(entry["draws"]) / 3
                # one text, one score, wherever the run met it
                assert seen.setdefault((entry["id"], entry["text_sha256"]), entry) == entry
            failed += not gate["passed"]
            assert gate["passed"] or int(index) != kept
        assert passes_intent_gate(scored[str(kept)])
    assert failed and candidates(gated_run, 0)["0"]["penalty_breakdown"]["intent"]["details"]["per_rule_scores"] == []
    drawn = [row for path in sorted(gated_run.rglob(INTENT_DRAWS_FNAME)) for row in rows(path)]
    assert sum(row["kind"] == "draw" for row in drawn) == 3 * len(seen)
    assert sorted((row["id"], row["text_sha256"]) for row in drawn if row["kind"] == "scored") == sorted(seen)
    assert any(entry["draws"] == [1, 1, 2] for entry in seen.values())
    assert json.loads((gated_run / ".ruleforge-optimize" / RUN_END_FNAME).read_text())["unopposed_episodes"] == []


def test_a_gated_run_s_amender_is_shown_the_gate_in_its_prior_its_task_and_its_history(tmp_path):
    case = dataclasses.replace(PLAIN, judge=Drifting)
    judges = case.judges()
    run(tmp_path / "run", case.settings(2, ra=GATED), judges)
    sampling = [request_ for request_ in judges[1].requests
                if RuleForgeScript.kind(request_["system_prompt"]) == "ra_sample"][-1]
    assert ra_sampling_additions(GATE) in sampling["system_prompt"]
    assert "Intent Gate: passed (worst rule score " in sampling["user_prompt"]
    assert "Intent Penalty" not in sampling["user_prompt"]
    prior = json.loads((tmp_path / "run" / "episode_0" / "rule_amendment" / "prior.jsonl").read_text())["prior"]
    assert intent_condition(GATE) in prior and intent_knowledge(GATE) in prior


def test_a_scorer_takes_up_the_scores_a_run_s_directories_hold_and_judges_none_of_them_again(gated_run, tmp_path):
    scorer = IntentScorer(Rubric({}), method=CHANGED_RULES, draws=3, gate=2.0)
    scorer.restore(scored_directories(gated_run, 4))
    held = {(entry["id"], entry["text_sha256"]): entry
            for episode in range(5) for reward_ in candidates(gated_run, episode).values()
            for entry in reward_["penalty_breakdown"]["intent"]["details"]["per_rule_scores"]}
    assert {(entry["id"], digest): entry for (_, digest), entry in scorer.rules.items()} == held and held
    # the run's last ruleset scores as the run scored it, with no call
    ra_dir = gated_run / "episode_4" / "rule_amendment"
    result = scorer.score(OPTIMIZE / "rules.jsonl", ra_dir / "optimal_rule_set.jsonl", tmp_path / "out")
    assert result == candidates(gated_run, 4)[str(kept_index(ra_dir))]["penalty_breakdown"]["intent"]["details"]
    assert scorer.backend.calls == []
    # an earlier episode's directories hold fewer
    earlier = IntentScorer(Rubric({}), method=CHANGED_RULES, draws=3)
    earlier.restore(scored_directories(gated_run, 1))
    assert 0 < len(earlier.rules) < len(scorer.rules)


def test_two_records_of_one_rule_text_that_differ_are_refused(tmp_path, original):
    path = write_rules(tmp_path / "revised.jsonl", revised(rule_1="Be kind to all"))
    for name, draws in (("a", [1]), ("b", [2])):
        IntentScorer(Rubric({"Be kind to all": draws}), method=CHANGED_RULES).score(original, path, tmp_path / name)
    with pytest.raises(ValueError, match="records another intent score than the run kept for the same text"):
        IntentScorer(Rubric({}), method=CHANGED_RULES).restore([tmp_path])


def scored_once(tmp_path: Path, original: Path, draws: Sequence[int] = (1, 2, 3)) -> Path:
    """A directory in which a three-draw scorer scored one reworded rule, with its record of the calls."""
    path = write_rules(tmp_path / "revised.jsonl", revised(rule_1="Be kind to all"))
    scorer = IntentScorer(Rubric({"Be kind to all": list(draws)}), method=CHANGED_RULES, draws=3, temperature=1.0)
    scorer.score(original, path, tmp_path / "scored")
    return tmp_path / "scored" / INTENT_DRAWS_FNAME


def rewrite(record: Path, change) -> None:
    """Rewrite the record's `scored` row as `change` makes it."""
    found = rows(record)
    change(found[-1])
    record.write_text("".join(json.dumps(row) + "\n" for row in found), encoding="utf-8")


@pytest.mark.parametrize(("change", "refusal"), [
    (lambda row: row.update(score=0.0), "Rule 1's kept score is 0.0, which is not the mean of its draws [1, 2, 3]"),
    (lambda row: row.update(draws=[2, 2], score=2.0), "holds the draws [2, 2], where this run's rubric draws 3"),
    (lambda row: row.update(draws=[1, 2, 5], score=8 / 3), "holds the draws [1, 2, 5]"),
    (lambda row: row.update(draws=[1, 2, 3.0]), "holds the draws [1, 2, 3.0]"),
    (lambda row: row.update(reasoning=["one"]), "does not hold one reason for each of its 3 draws"),
    (lambda row: row.update(text_sha256="abc"), "names no SHA-256 of a rule's text"),
    (lambda row: row.pop("added"), "a kept score holds the fields"),
    (lambda row: row.update(kind="kept"), "not a row of kind 'draw' or 'scored'"),
])
def test_a_kept_score_that_is_not_what_its_scoring_wrote_is_refused_when_a_run_takes_it_up(tmp_path, original, change,
                                                                                           refusal):
    """A score taken up is never judged again, so a record whose mean contradicts its draws (a ruleset the gate
    rejected would pass) or that holds another number of draws than the run's is no score of this run's."""
    record = scored_once(tmp_path, original)
    taken_up = IntentScorer(Rubric({}), method=CHANGED_RULES, draws=3, gate=2.0)
    taken_up.restore([tmp_path])
    assert [entry["draws"] for entry in taken_up.rules.values()] == [[1, 2, 3]]
    rewrite(record, change)
    with pytest.raises(ValueError, match=re.escape(refusal)) as refused:
        IntentScorer(Rubric({}), method=CHANGED_RULES, draws=3, gate=2.0).restore([tmp_path])
    assert f"{record}:4: " in str(refused.value)


def test_a_record_with_a_line_that_is_no_json_row_is_refused_and_not_passed_over(tmp_path, original):
    """A torn last line would otherwise lose a kept score without a word, and the text be judged again."""
    record = scored_once(tmp_path, original)
    whole = record.read_text(encoding="utf-8")
    record.write_text(whole[:-40], encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape(f"{record}:4: not a JSON row")):
        IntentScorer(Rubric({}), method=CHANGED_RULES, draws=3).restore([tmp_path])
    record.write_text(whole + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape(f"{record}:5: not a JSON row")):
        IntentScorer(Rubric({}), method=CHANGED_RULES, draws=3).restore([tmp_path])


def test_a_scoring_s_record_is_written_whole_each_time_rows_are_added(tmp_path, original, monkeypatch):
    """A second scoring in one directory keeps the first one's rows, and a write that fails leaves the file as it
    was: no row is ever half there."""
    record = scored_once(tmp_path, original)
    first = record.read_text(encoding="utf-8")
    path = write_rules(tmp_path / "other.jsonl", revised(rule_2="Be short"))
    IntentScorer(Rubric({"Be short": [0]}), method=CHANGED_RULES).score(original, path, tmp_path / "scored")
    both = record.read_text(encoding="utf-8")
    assert both.startswith(first) and [row["kind"] for row in rows(record)] == ["draw"] * 3 + ["scored", "draw",
                                                                                              "scored"]
    assert sorted(entry.name for entry in record.parent.iterdir()) == [INTENT_DRAWS_FNAME, INTENT_RESULT_FNAME]

    def failing(self, target):
        raise OSError("disk quota exceeded")

    monkeypatch.setattr(Path, "replace", failing)
    third = write_rules(tmp_path / "third.jsonl", revised(rule_3="Be very clear"))
    with pytest.raises(OSError, match="disk quota exceeded"):
        IntentScorer(Rubric({"Be very clear": [1]}), method=CHANGED_RULES).score(original, third,
                                                                                tmp_path / "scored")
    assert record.read_text(encoding="utf-8") == both
    assert sorted(entry.name for entry in record.parent.iterdir()) == [INTENT_DRAWS_FNAME, INTENT_RESULT_FNAME]


@pytest.mark.parametrize(("change", "refusal"), [
    (lambda result: result["per_rule_scores"][1].update(score=9), "not an intent result of integer scores from 0 to 4"),
    (lambda result: result.update(penalty=0.0), "with the penalty they make"),
    (lambda result: result.pop("per_rule_scores"), "not an intent result"),
])
def test_under_the_whole_ruleset_method_a_result_that_is_not_the_method_s_is_refused_when_taken_up(
        tmp_path, original, change, refusal):
    home = tmp_path / "episode_1" / "rule_amendment" / "sample_0"
    path = write_rules(home / POSTERIOR_SAMPLE_FNAME, revised(rule_1="Be kind to all"))
    IntentScorer(WholeRuleset({"Rule 1": 1}), method="rubric_orig_standards", gate=2.0).score(original, path, home)
    result = json.loads((home / INTENT_RESULT_FNAME).read_text())
    change(result)
    (home / INTENT_RESULT_FNAME).write_text(json.dumps(result), encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape(refusal)):
        IntentScorer(None, method="rubric_orig_standards", gate=2.0).restore([tmp_path])
    (home / INTENT_RESULT_FNAME).write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="not JSON"):
        IntentScorer(None, method="rubric_orig_standards", gate=2.0).restore([tmp_path])


def test_under_the_whole_ruleset_method_a_gated_scorer_takes_up_each_ruleset_s_result(tmp_path, original):
    judge = WholeRuleset({"Rule 1": 1})
    first = IntentScorer(judge, method="rubric_orig_standards", gate=2.0)
    home = tmp_path / "episode_1" / "rule_amendment" / "sample_0"
    path = write_rules(home / POSTERIOR_SAMPLE_FNAME, revised(rule_1="Be kind to all"))
    result = first.score(original, path, home)
    taken_up = IntentScorer(judge, method="rubric_orig_standards", gate=2.0)
    taken_up.restore([tmp_path / "episode_1" / "rule_amendment"])
    assert taken_up.rulesets == first.rulesets and len(taken_up.rulesets) == 1
    assert taken_up.score(original, path, tmp_path / "again") == result and judge.calls == 1
    # without a gate that method keeps nothing, so it takes nothing up
    ungated = IntentScorer(judge, method="rubric_orig_standards")
    ungated.restore([tmp_path / "episode_1" / "rule_amendment"])
    assert ungated.rulesets == {} and ungated.rules == {}


GATED_CASES = {
    "the plain amender": dataclasses.replace(PLAIN, judge=Drifting),
    "both agents in the REPL with notebooks, judging tools and screening": dataclasses.replace(
        CASES["both agents in the REPL with notebooks, judging tools and screening"], judge=Drifting),
}


@pytest.mark.usefixtures("fake_sandbox", "remove_source_after_copy")
@pytest.mark.parametrize("name", list(GATED_CASES))
def test_a_gated_run_continued_holds_the_earlier_run_s_scores_and_asks_and_writes_what_one_run_straight_does(
        tmp_path, name):
    """Two episodes, then a run that continues them to four, against four at once: the rubric is asked for no text
    the first two episodes scored, in a candidate, in the incumbent or in a draft the judging tool judged."""
    case = GATED_CASES[name]
    straight, taken_up = case.judges(), case.judges()
    whole = run(tmp_path / "straight", case.settings(4, ra=GATED), straight)
    run(tmp_path / "first", case.settings(2, ra=GATED), taken_up)
    continued = run(tmp_path / "continued", case.settings(4, ra=GATED), taken_up, continue_from=tmp_path / "first")
    assert (continued.last_episode, continued.stopped_by, continued.reward) == (
        whole.last_episode, whole.stopped_by, whole.reward)
    assert (normalized_artifacts(tmp_path / "continued", tmp_path / "first")
            == normalized_artifacts(tmp_path / "straight"))
    assert (normalized_requests_by_judge(taken_up, tmp_path / "continued", tmp_path / "first")
            == normalized_requests_by_judge(straight, tmp_path / "straight"))
    assert recorded(tmp_path / "continued", RUN_END_FNAME) == recorded(tmp_path / "straight", RUN_END_FNAME)
    assert straight[0].answer.counts["intent_rule"] > 0 and list((tmp_path / "straight").rglob(INTENT_DRAWS_FNAME))


def test_a_gated_run_s_reward_identity_names_its_gate_and_draws_and_an_ungated_run_s_neither(gated_run, tmp_path):
    identity = reward_identity(gated_run)["reward"]
    assert (identity["intent_gate"], identity["intent_draws"], identity["intent_method"], identity["intent"]) == (
        2.0, 3, CHANGED_RULES, 0.0)
    run(tmp_path / "ungated", PLAIN.settings(0), PLAIN.judges())
    assert not {"intent_gate", "intent_draws"} & set(reward_identity(tmp_path / "ungated")["reward"])
