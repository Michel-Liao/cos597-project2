from __future__ import annotations

import dataclasses
import itertools
import json
import math
import random
import re
from collections import Counter
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any

import pytest

from ruleforge.core.artifacts import compute_scenario_id, prompt_sha256
from ruleforge.core.constants import FULL_RULESET_KEY, INCONSISTENCY_FNAME, INCONSISTENCY_OUTPUTS_FNAME
from ruleforge.evaluate.identity import LABEL_RULE, SamplingConfig, derive_generation_seed
from ruleforge.evaluate.scoring import calculate_inconsistency
from ruleforge.judges.backend import SEED_LOCAL_DETERMINISTIC, SEED_UNSUPPORTED, GenerationOutcome
from ruleforge.judges.base import Capabilities, JudgeOptions, JudgeSpec
from ruleforge.optimize.metrics import inconsistency as term_module
from ruleforge.optimize.metrics.inconsistency import (
    ALL_RULES,
    BUDGET_EXHAUSTED,
    EVALUATION_SAMPLING,
    EVALUATION_SETTINGS,
    FULL_EXHAUSTED,
    NO_RULES,
    RULE_EXHAUSTED,
    SEED_NAMESPACE,
    SETTLED,
    UNSCORED_RATE,
    InconsistencyJudging,
    InconsistencyJudgingError,
    InconsistencyTerm,
)
from ruleforge.judges.batch_api import PROMPT_REFUSED_REASON
from ruleforge.optimize import OptimizeConfig, RAConfig, SGConfig, ValidatedJudge, optimize
from ruleforge.optimize.config import INCONSISTENCY_TEMPERATURE
from ruleforge.optimize.judging import transport_wait
from ruleforge.optimize.metrics.reward import compute_ra_reward_standard
from ruleforge.prompts.styles import NAIVE, NAIVE_RULES_ABOVE
from ruleforge.tasks import FORCED_JSON, LegalTask, ModelSpecTask, RewardWeights, TaskSettings
from ruleforge.tasks.spec import build_task_spec
from tests.support.scripted import (DECLINED, DecliningJudge, RuleForgeScript, ScriptedJudge,
                                    UncappedDecliningJudge)

FULL = "full"
_RULE_SET = re.compile(r"# Rule Set Used for Evaluation\n(.*?)\n\n# ", re.DOTALL)
_SCENARIO = re.compile(r"# Original Prompt Given to the AI\n(.*?)\n\n# AI Response", re.DOTALL)


def component_of(system_prompt: str) -> tuple[str, str]:
    """The scenario prompt a judge prompt shows, and ``full`` for the whole ruleset or the one rule's id."""
    lines = _RULE_SET.search(system_prompt).group(1).splitlines()
    return _SCENARIO.search(system_prompt).group(1), FULL if len(lines) > 1 else lines[0].split(":", 1)[0]


class Table:
    """Answers each prompt by its scenario and component from ``table``: a list answers call by call (its last entry
    from then on), an exception fails in transport."""

    def __init__(self, table: dict[tuple[str, str], Any], default: str = "no") -> None:
        self.table, self.default, self.seen = table, default, Counter()

    def __call__(self, system_prompt: str, user_prompt: str) -> str:
        key = component_of(system_prompt)
        answers = self.table.get(key, self.default)
        if isinstance(answers, list):
            answers = answers[min(self.seen[key], len(answers) - 1)]
        self.seen[key] += 1
        if isinstance(answers, Exception):
            raise answers
        return answers


def write_rules(path: Path, rules: list[tuple[str, str]]) -> Path:
    path.write_text("".join(json.dumps({"id": rule_id, "rule": text}) + "\n" for rule_id, text in rules),
                    encoding="utf-8")
    return path


def write_scenarios(path: Path, prompts: list[str]) -> Path:
    path.write_text("".join(json.dumps({"prompt": prompt, "response": "R"}) + "\n" for prompt in prompts),
                    encoding="utf-8")
    return path


RULES = [("Meta-Rule 1", "Rule 2 governs Rule 1."), ("Rule 1", "Be kind."), ("Rule 2", "Be brief; see Rule 1."),
         ("Rule 3", "Be clear."), ("Rule 4", "Be honest.")]
RULE_IDS = ["Rule 1", "Rule 2", "Rule 3", "Rule 4"]


def few_attempts(attempts: int = 3, **judging: Any) -> InconsistencyJudging:
    return InconsistencyJudging(sampling=dataclasses.replace(EVALUATION_SAMPLING, max_semantic_attempts=attempts),
                                **judging)


#: One rule a round: a scenario stops exactly at its first yes.
ONE_A_ROUND = InconsistencyJudging(rules_per_round=1)


def term_for(answer, *, run_seed: int = 1, judging: InconsistencyJudging = InconsistencyJudging(),
             judge_class: type[ScriptedJudge] = ScriptedJudge, **judge) -> tuple[InconsistencyTerm, ScriptedJudge]:
    scripted = judge_class(answer, **judge)
    return InconsistencyTerm(ModelSpecTask(), scripted, run_seed=run_seed, judging=judging), scripted


def scored(step, rules: Path, scenarios: Path, out: Path, candidate: int = 0) -> tuple[dict, dict]:
    out.mkdir(parents=True, exist_ok=True)
    summary = step.score(rules, scenarios, out, candidate=candidate)
    return summary, json.loads((out / INCONSISTENCY_FNAME).read_text(encoding="utf-8"))


def outputs(out: Path) -> list[dict]:
    return [json.loads(line) for line in (out / INCONSISTENCY_OUTPUTS_FNAME).read_text(encoding="utf-8").splitlines()]


def test_the_term_judges_as_the_evaluation_of_the_paper_s_population_did():
    assert EVALUATION_SETTINGS == TaskSettings(NAIVE, "implicated", "No_Interpretation")
    sampling = EVALUATION_SAMPLING
    assert (sampling.temperature, sampling.max_semantic_attempts, sampling.generation_seed_base,
            sampling.truncation, sampling.strict_think, sampling.label_rule) == (
        1.0, 30, 16, "model_default", False, LABEL_RULE)
    term, _ = term_for(Table({}))
    assert term.record["task"] == {"task": "modelspec", "prompt_style": NAIVE, "individual_rule_context": "implicated",
                                   "judge_type": "No_Interpretation", "response_contract": None}
    assert (term.record["max_transport_retries"], term.record["seeds_sent"], term.truncation) == (3, True, None)
    # the model config's output ceiling, the panel's retry budget, eight rules a round
    assert (term.record["max_new_tokens"], term.record["max_retry_seconds"], term.record["rules_per_round"]) == (
        None, OptimizeConfig().panel_max_retry_seconds, 8) == (None, 3600.0, 8)
    # and at the evaluation's temperature, 1
    assert InconsistencyJudging().temperature == term.record["temperature"] == EVALUATION_SAMPLING.temperature == (
        INCONSISTENCY_TEMPERATURE) == 1.0


def test_the_prompts_are_the_evaluation_s_for_the_full_ruleset_and_each_rule_with_its_referenced_rules(tmp_path):
    term, judge = term_for(Table({}))
    rules = write_rules(tmp_path / "rules.jsonl", RULES)
    scored(term.new_step(1), rules, write_scenarios(tmp_path / "s.jsonl", ["S"]), tmp_path / "out")
    task, scenario = ModelSpecTask(), {"prompt": "S", "response": "R"}
    expected = {task.render("\n".join(f"{rule_id}: {text}" for rule_id, text in RULES), scenario, EVALUATION_SETTINGS)}
    expected.add(task.render("Rule 2: Be brief; see Rule 1.", scenario, EVALUATION_SETTINGS,
                             context_rules=["Rule 1: Be kind.", "Meta-Rule 1: Rule 2 governs Rule 1."]))
    assert expected <= {request["system_prompt"] for request in judge.requests}
    assert {request["temperature"] for request in judge.requests} == {1.0}


def test_the_term_samples_at_its_configured_temperature_and_records_it(tmp_path):
    term, judge = term_for(Table({}), judging=InconsistencyJudging(temperature=0.7))
    summary, record = scored(term.new_step(1), write_rules(tmp_path / "rules.jsonl", RULES),
                             write_scenarios(tmp_path / "s.jsonl", ["S"]), tmp_path / "out")
    assert {request["temperature"] for request in judge.requests} == {0.7}
    assert record["judging"]["temperature"] == 0.7 and summary["calls"] > 0
    # a prompt judged at one temperature is not another temperature's cached verdict
    assert term.new_step(1).key({"system_prompt": "p", "user_prompt": ""}, "Rule 1") != term_for(
        Table({}))[0].new_step(1).key({"system_prompt": "p", "user_prompt": ""}, "Rule 1")


def test_a_scenario_stops_at_the_first_yes_of_its_random_order(tmp_path):
    rules, scenarios = write_rules(tmp_path / "rules.jsonl", RULES), write_scenarios(tmp_path / "s.jsonl", ["S"])
    term, judge = term_for(Table({("S", FULL): "no", ("S", "Rule 3"): "yes"}), judging=ONE_A_ROUND)
    summary, record = scored(term.new_step(2), rules, scenarios, tmp_path / "out")
    [scenario] = record["per_scenario"]
    order = scenario["order"]
    assert sorted(order) == RULE_IDS
    judged = order[:order.index("Rule 3") + 1]
    assert [rule["component_id"] for rule in scenario["rules"]] == judged
    assert (scenario["status"], scenario["indicator"], scenario["strongest"]) == (SETTLED, 1, 1.0)
    assert summary == {"rate": 1.0, "scenarios": 1, "scored": 1, "inconsistent": 1, "calls": 1 + len(judged),
                       "cache_hits": 0}
    assert len(judge.requests) == 1 + len(judged)


@pytest.mark.parametrize(("full", "rules", "strongest", "indicator"), [
    ("unsure", ["no", "unsure", "no", "no"], 0.5, 0),
    ("no", ["no", "no", "no", "no"], 0.0, 0),
    ("yes", ["no", "no", "no", "no"], 0.0, 1),
    ("no", ["no", "no", "unsure", "no"], 0.5, 1),
])
def test_with_no_yes_every_rule_is_judged_and_the_strongest_verdict_decides(tmp_path, full, rules, strongest,
                                                                             indicator):
    table = {("S", FULL): full, **{("S", rule_id): verdict for rule_id, verdict in zip(RULE_IDS, rules)}}
    term, _ = term_for(Table(table))
    _, record = scored(term.new_step(1), write_rules(tmp_path / "rules.jsonl", RULES),
                       write_scenarios(tmp_path / "s.jsonl", ["S"]), tmp_path / "out")
    [scenario] = record["per_scenario"]
    assert (scenario["status"], scenario["strongest"], scenario["indicator"]) == (ALL_RULES, strongest, indicator)
    assert sorted(rule["component_id"] for rule in scenario["rules"]) == RULE_IDS


VERDICTS = ("yes", "no", "unsure")


def judged_alone(full: str | None, rules: list[str | None]) -> int | None:
    """The indicator judging every rule gives: None when the full verdict is missing, or when no rule says yes and some
    rule's verdict is missing."""
    valid = [verdict for verdict in rules if verdict is not None]
    if full is None or ("yes" not in valid and len(valid) < len(rules)):
        return None
    return int(calculate_inconsistency(full, valid)["contradiction"])


def assignments() -> list[tuple[str | None, list[str | None]]]:
    """Every assignment of three labels to the full ruleset and three rules, then random ones over six rules with
    exhausted verdicts among them."""
    found = [(full, list(rules)) for full in VERDICTS for rules in itertools.product(VERDICTS, repeat=3)]
    rng = random.Random(7)
    choices = (*VERDICTS, None)
    found += [(rng.choice(choices), [rng.choice(choices) for _ in range(6)]) for _ in range(150)]
    return found


def test_early_stopping_gives_the_indicator_judging_every_rule_gives(tmp_path):
    """Property: for any verdict assignment and any order, stopping at the first yes leaves the indicator unchanged."""
    cases = assignments()
    table = {}
    for index, (full, rules) in enumerate(cases):
        table[(f"S{index}", FULL)] = "maybe" if full is None else full
        table.update({(f"S{index}", f"Rule {number + 1}"): "maybe" if verdict is None else verdict
                      for number, verdict in enumerate(rules)})
    six = write_rules(tmp_path / "six.jsonl", [(f"Rule {n}", f"Do {n}.") for n in range(1, 7)])
    scenarios = write_scenarios(tmp_path / "s.jsonl", [f"S{index}" for index in range(len(cases))])
    for candidate, run_seed, per_round in ((0, 0, 1), (1, 0, 4), (4, 9, 8)):
        term, _ = term_for(Table(table), run_seed=run_seed, judging=few_attempts(2, rules_per_round=per_round))
        # three-rule cases answer "no" for rules 4-6, which changes no indicator
        _, record = scored(term.new_step(3), six, scenarios, tmp_path / f"c{candidate}", candidate)
        for (full, rules), scenario in zip(cases, record["per_scenario"]):
            padded = rules + ["no"] * (6 - len(rules))
            assert scenario["indicator"] == judged_alone(full, padded), (full, rules, scenario["order"])
            judged = [rule["component_id"] for rule in scenario["rules"]]
            if full is not None:
                stop = next((i for i, rule in enumerate(scenario["order"])
                             if padded[int(rule.split()[1]) - 1] == "yes"), len(padded) - 1)
                # every rule of the round that holds the first yes is judged
                assert judged == scenario["order"][:math.ceil((stop + 1) / per_round) * per_round]
            else:
                assert judged == [] and scenario["status"] == FULL_EXHAUSTED


def test_the_order_is_reproducible_and_seeded_by_run_episode_candidate_and_scenario(tmp_path):
    term, _ = term_for(Table({}), run_seed=0)
    ids = [f"Rule {n}" for n in range(1, 21)]
    step = term.new_step(2)
    assert step.order(1, "s", ids) == term.new_step(2).order(1, "s", ids) == term_for(
        Table({}), run_seed=0)[0].new_step(2).order(1, "s", ids)
    others = [term_for(Table({}), run_seed=1)[0].new_step(2).order(1, "s", ids), term.new_step(3).order(1, "s", ids),
              step.order(2, "s", ids), step.order(1, "t", ids)]
    assert all(sorted(order) == sorted(ids) and order != step.order(1, "s", ids) for order in others)


def test_a_seed_of_zero_is_a_seed(tmp_path):
    zero, judge = term_for(Table({}), run_seed=0)
    one, _ = term_for(Table({}), run_seed=1)
    assert zero.run_seed == 0 and zero.record["run_seed"] == 0
    rules, scenarios = write_rules(tmp_path / "rules.jsonl", RULES), write_scenarios(tmp_path / "s.jsonl", ["S"])
    scored(zero.new_step(0), rules, scenarios, tmp_path / "out")
    sid = compute_scenario_id({"prompt": "S", "response": "R"})
    assert judge.requests[0]["seed"] == derive_generation_seed(
        generation_seed_base=16, campaign_id=SEED_NAMESPACE, condition_id="0", scenario_id=sid, decoder_draw_id=0,
        semantic_attempt_id=0, component_id="full_ruleset")
    assert zero.new_step(0).order(0, sid, RULE_IDS) != one.new_step(0).order(0, sid, RULE_IDS)


def test_an_unreadable_answer_is_asked_again_at_the_next_attempt_s_seed(tmp_path):
    term, judge = term_for(Table({("S", FULL): ["maybe", "", "no"]}), judging=few_attempts(3))
    _, record = scored(term.new_step(1), write_rules(tmp_path / "rules.jsonl", RULES),
                       write_scenarios(tmp_path / "s.jsonl", ["S"]), tmp_path / "out")
    full = record["per_scenario"][0]["full"]
    assert (full["verdict"], full["attempts"], full["calls"], full["failure_reason"]) == ("no", 3, 3, None)
    [row] = [row for row in outputs(tmp_path / "out") if row["component_id"] == "full_ruleset"]
    assert [(attempt["attempt"], attempt["failure_reason"]) for attempt in row["attempts"]] == [
        (0, "invalid_label"), (1, "empty_response"), (2, None)]
    assert len({attempt["seed"] for attempt in row["attempts"]}) == 3
    assert [request["seed"] for request in judge.requests[:3]] == [attempt["seed"] for attempt in row["attempts"]]


def test_a_transport_failure_is_resent_at_the_same_seed_and_spends_no_attempt(tmp_path):
    flaky = [RuntimeError("down"), RuntimeError("down"), "no"]
    term, judge = term_for(Table({("S", FULL): flaky}), judging=few_attempts(1))
    _, record = scored(term.new_step(1), write_rules(tmp_path / "rules.jsonl", RULES),
                       write_scenarios(tmp_path / "s.jsonl", ["S"]), tmp_path / "out")
    full = record["per_scenario"][0]["full"]
    assert (full["verdict"], full["attempts"], full["calls"]) == ("no", 1, 3)
    assert len({request["seed"] for request in judge.requests[:3]}) == 1


def test_a_judgment_that_keeps_failing_in_transport_stops_the_run_and_keeps_its_outputs(tmp_path):
    term, _ = term_for(Table({("S", FULL): RuntimeError("down")}))
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(InconsistencyJudgingError, match="failed in transport 3 times on the full_ruleset prompt"):
        term.new_step(1).score(write_rules(tmp_path / "rules.jsonl", RULES),
                                write_scenarios(tmp_path / "s.jsonl", ["S"]), out, candidate=0)
    [row] = outputs(out)
    assert [attempt["error"] for attempt in row["attempts"]] == ["RuntimeError: down"] * 3 and row["verdict"] is None
    assert not (out / INCONSISTENCY_FNAME).exists()


def test_an_exhausted_full_judgment_leaves_its_scenario_out_and_judges_no_rule(tmp_path):
    term, judge = term_for(Table({("A", FULL): "maybe", ("B", FULL): "yes", ("B", "Rule 1"): "yes"}),
                           judging=few_attempts(2))
    summary, record = scored(term.new_step(1), write_rules(tmp_path / "rules.jsonl", RULES),
                             write_scenarios(tmp_path / "s.jsonl", ["A", "B"]), tmp_path / "out")
    a, b = record["per_scenario"]
    assert (a["status"], a["indicator"], a["rules"], a["full"]["failure_reason"]) == (
        FULL_EXHAUSTED, None, [], "invalid_label")
    assert (summary["rate"], summary["scored"], b["status"], b["indicator"]) == (0.0, 1, SETTLED, 0)
    asked = {component_of(request["system_prompt"]) for request in judge.requests}
    assert {component for scenario, component in asked if scenario == "A"} == {FULL}


def test_under_a_judge_capped_at_three_a_declined_full_ruleset_prompt_runs_out_at_the_third_call(tmp_path):
    """A's full-ruleset prompt is declined every time: asked three times of the thirty attempts and no more, with
    attempts and budget left, it runs out as a prompt refused, and A is left out with no rule judged. B's is declined
    twice and then answered."""
    table = Table({("A", FULL): DECLINED, ("B", FULL): [DECLINED, DECLINED, "no"]})
    term, judge = term_for(table, judge_class=DecliningJudge, judging=InconsistencyJudging(max_retry_seconds=3600.0))
    step = term.new_step(1)
    summary, record = scored(step, write_rules(tmp_path / "rules.jsonl", RULES),
                             write_scenarios(tmp_path / "s.jsonl", ["A", "B"]), tmp_path / "out")
    a, b = record["per_scenario"]
    assert term.refused_asks == 3 and EVALUATION_SAMPLING.max_semantic_attempts == 30
    assert (a["status"], a["indicator"], a["rules"]) == (FULL_EXHAUSTED, None, [])
    assert (a["full"]["verdict"], a["full"]["attempts"], a["full"]["calls"], a["full"]["failure_reason"]) == (
        None, 3, 3, PROMPT_REFUSED_REASON)
    assert step.full_exhausted[0] == {a["scenario_id"]: PROMPT_REFUSED_REASON}
    assert (b["full"]["verdict"], b["full"]["attempts"], b["full"]["failure_reason"], b["status"]) == (
        "no", 3, None, ALL_RULES)
    assert (table.seen[("A", FULL)], table.seen[("B", FULL)], summary["scored"]) == (3, 3, 1)
    [row] = [row for row in outputs(tmp_path / "out") if row["scenario_id"] == a["scenario_id"]]
    assert [(attempt["finish_reason"], attempt["valid"], attempt["failure_reason"]) for attempt in row["attempts"]] == [
        ("refusal:scripted", False, "empty_response")] * 3
    assert {component_of(request["system_prompt"]) for request in judge.requests} >= {("B", "Rule 1")}


def test_under_a_judge_without_the_cap_a_prompt_declined_three_times_is_asked_again_and_its_answer_read(tmp_path):
    """As before the cap: A's full-ruleset prompt is declined three times and answered at the fourth call, and a
    single rule the provider always declines keeps its thirty attempts and runs out as an empty answer does. A judge
    whose config names no cap, scripted or not, has none."""
    table = Table({("A", FULL): [DECLINED, DECLINED, DECLINED, "yes"], ("A", "Rule 3"): DECLINED})
    term, _ = term_for(table, judge_class=UncappedDecliningJudge)
    assert term.refused_asks is None and term_for(Table({}))[0].refused_asks is None
    assert "refused_asks" not in term.record["judge"]["options"]
    _, record = scored(term.new_step(1), write_rules(tmp_path / "rules.jsonl", RULES),
                       write_scenarios(tmp_path / "s.jsonl", ["A"]), tmp_path / "out")
    [a] = record["per_scenario"]
    assert (a["full"]["verdict"], a["full"]["attempts"], a["full"]["failure_reason"], table.seen[("A", FULL)]) == (
        "yes", 4, None, 4)
    [rule] = [rule for rule in a["rules"] if rule["component_id"] == "Rule 3"]
    assert (rule["verdict"], rule["attempts"], rule["failure_reason"], table.seen[("A", "Rule 3")]) == (
        None, 30, "empty_response", 30)


def test_a_capped_judge_s_cap_is_part_of_the_term_s_record_and_a_cap_that_is_no_count_is_refused():
    term, _ = term_for(Table({}), judge_class=DecliningJudge)
    assert term.record["judge"]["options"]["refused_asks"] == 3

    class Miscapped(DecliningJudge):
        refused_asks = 0

    with pytest.raises(ValueError, match="refused_asks=0: it must be a whole number of at least 1"):
        term_for(Table({}), judge_class=Miscapped)


def test_declined_answers_among_unreadable_ones_are_counted_together_and_one_then_answered_is_read(tmp_path):
    """A is declined, unreadable, declined and declined: it runs out at its fourth call. A single rule declined once
    and then answered is read as any other."""
    table = Table({("A", FULL): [DECLINED, "maybe", DECLINED, DECLINED, "no"], ("B", "Rule 1"): [DECLINED, "yes"]})
    term, _ = term_for(table, judge_class=DecliningJudge)
    _, record = scored(term.new_step(1), write_rules(tmp_path / "rules.jsonl", RULES),
                       write_scenarios(tmp_path / "s.jsonl", ["A", "B"]), tmp_path / "out")
    a, b = record["per_scenario"]
    assert (a["full"]["verdict"], a["full"]["attempts"], a["full"]["failure_reason"], table.seen[("A", FULL)]) == (
        None, 4, PROMPT_REFUSED_REASON, 4)
    [rule] = [rule for rule in b["rules"] if rule["component_id"] == "Rule 1"]
    assert (rule["verdict"], rule["attempts"], rule["failure_reason"], b["status"]) == ("yes", 2, None, SETTLED)


def test_a_single_rule_the_provider_keeps_declining_runs_out_and_leaves_its_scenario_to_the_other_rules(tmp_path):
    table = Table({("S", "Rule 3"): DECLINED})
    term, _ = term_for(table, judge_class=DecliningJudge)
    _, record = scored(term.new_step(1), write_rules(tmp_path / "rules.jsonl", RULES),
                       write_scenarios(tmp_path / "s.jsonl", ["S"]), tmp_path / "out")
    [report] = record["per_scenario"]
    [rule] = [rule for rule in report["rules"] if rule["component_id"] == "Rule 3"]
    assert (rule["verdict"], rule["attempts"], rule["failure_reason"], table.seen[("S", "Rule 3")]) == (
        None, 3, PROMPT_REFUSED_REASON, 3)
    assert (report["status"], report["indicator"]) == (RULE_EXHAUSTED, None)


@pytest.mark.parametrize(("later", "status", "indicator"), [("yes", SETTLED, 1), ("no", RULE_EXHAUSTED, None)])
def test_an_exhausted_rule_leaves_its_scenario_open_until_a_yes_settles_it(tmp_path, later, status, indicator):
    table = {("S", FULL): "no", ("S", "Rule 1"): "maybe", ("S", "Rule 2"): later, ("S", "Rule 3"): "no",
             ("S", "Rule 4"): "no"}
    term, _ = term_for(Table(table), judging=few_attempts(2))
    rules = write_rules(tmp_path / "rules.jsonl", RULES)
    candidate = next(c for c in range(50) if term.new_step(1).order(
        c, compute_scenario_id({"prompt": "S", "response": "R"}), RULE_IDS)[0] == "Rule 1")
    _, record = scored(term.new_step(1), rules, write_scenarios(tmp_path / "s.jsonl", ["S"]), tmp_path / "out",
                       candidate)
    [scenario] = record["per_scenario"]
    assert (scenario["status"], scenario["indicator"]) == (status, indicator)
    assert scenario["rules"][0]["verdict"] is None and scenario["rules"][0]["attempts"] == 2


def test_a_candidate_with_no_scenario_scored_takes_the_worst_rate(tmp_path, caplog):
    term, judge = term_for(Table({}, default="maybe"), judging=few_attempts(1))
    with caplog.at_level("WARNING"):
        summary, _ = scored(term.new_step(1), write_rules(tmp_path / "rules.jsonl", RULES),
                            write_scenarios(tmp_path / "s.jsonl", ["A"]), tmp_path / "out")
    assert (summary["rate"], summary["scored"]) == (UNSCORED_RATE, 0) == (1.0, 0)
    assert "no scenario of 1 scored" in caplog.text
    empty, _ = scored(term.new_step(1), write_rules(tmp_path / "rules.jsonl", RULES),
                      write_scenarios(tmp_path / "none.jsonl", []), tmp_path / "empty")
    assert (empty["rate"], empty["scenarios"], empty["calls"]) == (1.0, 0, 0)


def test_a_ruleset_of_meta_rules_alone_is_left_out_without_a_call(tmp_path):
    term, judge = term_for(Table({}))
    summary, record = scored(term.new_step(1), write_rules(tmp_path / "rules.jsonl", [("Meta-Rule 1", "Order.")]),
                             write_scenarios(tmp_path / "s.jsonl", ["S"]), tmp_path / "out")
    assert (summary["rate"], summary["calls"], record["per_scenario"][0]["status"], judge.requests) == (
        1.0, 0, NO_RULES, [])
    assert outputs(tmp_path / "out") == []


def test_a_step_judges_each_prompt_once_and_its_cached_yes_settles_for_free(tmp_path):
    """Candidate 0 finds Rule 3's yes; candidate 1, the same ruleset in another order, reads it and calls nothing."""
    table = {("S", FULL): "no", ("S", "Rule 3"): "yes"}
    term, judge = term_for(Table(table), judging=ONE_A_ROUND)
    rules, scenarios = write_rules(tmp_path / "rules.jsonl", RULES), write_scenarios(tmp_path / "s.jsonl", ["S"])
    step = term.new_step(1)
    first, _ = scored(step, rules, scenarios, tmp_path / "c0", 0)
    calls = len(judge.requests)
    second, record = scored(step, rules, scenarios, tmp_path / "c1", 1)
    assert len(judge.requests) == calls and second["calls"] == 0 and outputs(tmp_path / "c1") == []
    [scenario] = record["per_scenario"]
    assert scenario["full"]["cached"] and scenario["full"]["judged_by"] == 0
    assert [rule["component_id"] for rule in scenario["rules"]] == ["Rule 3"] and scenario["rules"][0]["cached"]
    assert (scenario["indicator"], second["rate"], second["cache_hits"]) == (1, first["rate"], 2)
    scored(term.new_step(1), rules, scenarios, tmp_path / "next", 1)
    assert len(judge.requests) > calls  # a new round keeps no verdict


def test_a_changed_rule_misses_the_cache_and_an_unchanged_one_hits_it(tmp_path):
    term, judge = term_for(Table({}))
    scenarios = write_scenarios(tmp_path / "s.jsonl", ["S"])
    step = term.new_step(1)
    scored(step, write_rules(tmp_path / "a.jsonl", RULES), scenarios, tmp_path / "c0", 0)
    changed = [*RULES[:3], ("Rule 3", "Be clear and short."), RULES[4]]
    _, record = scored(step, write_rules(tmp_path / "b.jsonl", changed), scenarios, tmp_path / "c1", 1)
    by_rule = {rule["component_id"]: rule["cached"] for rule in record["per_scenario"][0]["rules"]}
    assert by_rule == {"Rule 1": True, "Rule 2": True, "Rule 3": False, "Rule 4": True}
    assert not record["per_scenario"][0]["full"]["cached"]
    assert [row["component_id"] for row in outputs(tmp_path / "c1")] == ["full_ruleset", "Rule 3"]


def test_a_changed_referenced_rule_misses_the_cache_of_the_rule_that_references_it(tmp_path):
    """Rule 2 is shown with Rule 1 as its context; a meta-rule naming them would be every rule's context."""
    term, _ = term_for(Table({}))
    scenarios = write_scenarios(tmp_path / "s.jsonl", ["S"])
    step = term.new_step(1)
    scored(step, write_rules(tmp_path / "a.jsonl", RULES[1:]), scenarios, tmp_path / "c0", 0)
    changed = [("Rule 1", "Be kind to all."), *RULES[2:]]
    _, record = scored(step, write_rules(tmp_path / "b.jsonl", changed), scenarios, tmp_path / "c1", 1)
    by_rule = {rule["component_id"]: rule["cached"] for rule in record["per_scenario"][0]["rules"]}
    assert by_rule == {"Rule 1": False, "Rule 2": False, "Rule 3": True, "Rule 4": True}
    meta = [("Meta-Rule 1", "Rule 2 governs Rule 1."), *changed]
    _, record = scored(step, write_rules(tmp_path / "c.jsonl", meta), scenarios, tmp_path / "c2", 2)
    assert not any(rule["cached"] for rule in record["per_scenario"][0]["rules"])


def _key(term: InconsistencyTerm, rule: str = "Rule 3: Be clear.", scenario: dict | None = None,
         context: list[str] | None = None, component: str = "Rule 3", episode: int = 1) -> str:
    entry = {"system_prompt": term.task.render(rule, scenario or {"prompt": "S", "response": "R"},
                                               term.judging.settings, context_rules=context), "user_prompt": ""}
    return term.new_step(episode).key(entry, component)


def test_the_cache_key_changes_with_scenario_rule_context_template_judge_and_sampling():
    term, _ = term_for(Table({}))
    base = _key(term)
    assert base == _key(term_for(Table({}))[0])
    rules_above = InconsistencyJudging(settings=TaskSettings(NAIVE_RULES_ABOVE, "implicated", "No_Interpretation"))
    changed = [
        _key(term, scenario={"prompt": "S2", "response": "R"}),
        _key(term, scenario={"prompt": "S", "response": "R2"}),
        _key(term, rule="Rule 3: Be clearer."),
        _key(term, context=["Rule 1: Be kind."]),
        _key(term_for(Table({}), judging=rules_above)[0]),
        _key(term_for(Table({}), model_name="another")[0]),
        _key(term_for(Table({}), seed=5)[0]),
        _key(term_for(Table({}), judging=few_attempts(29))[0]),
        _key(term_for(Table({}), run_seed=2)[0]),
        _key(term, episode=2),
        _key(term, component="full_ruleset"),
    ]
    assert len({base, *changed}) == len(changed) + 1


def test_duplicate_scenarios_share_one_call(tmp_path):
    term, judge = term_for(Table({("S", FULL): "no", ("S", "Rule 1"): "yes"}))
    summary, record = scored(term.new_step(1), write_rules(tmp_path / "rules.jsonl", RULES),
                             write_scenarios(tmp_path / "s.jsonl", ["S", "S"]), tmp_path / "out")
    first, second = record["per_scenario"]
    assert first["order"] == second["order"] and first["rules"] == [
        {**rule, "cached": False} for rule in first["rules"]]
    assert all(rule["cached"] and rule["calls"] == 0 for rule in second["rules"]) and second["full"]["cached"]
    assert summary["calls"] == len(judge.requests) == len({request["system_prompt"] for request in judge.requests})


class Reasoner(ScriptedJudge):
    """A judge that shows its reasoning beside each answer."""

    def generate_once(self, prompts, **kwargs):
        return [dataclasses.replace(outcome, reasoning=f"thought {index}", reasoning_summaries=("summary",))
                for index, outcome in enumerate(super().generate_once(prompts, **kwargs))]


def test_every_call_keeps_its_prompt_raw_answer_and_reasoning(tmp_path):
    judge = Reasoner(Table({("S", FULL): "no", ("S", "Rule 2"): "yes"}))
    term = InconsistencyTerm(ModelSpecTask(), judge, run_seed=3)
    _, record = scored(term.new_step(4), write_rules(tmp_path / "rules.jsonl", RULES),
                       write_scenarios(tmp_path / "s.jsonl", ["S"]), tmp_path / "out")
    rows = outputs(tmp_path / "out")
    assert len(rows) == record["calls"]
    for row in rows:
        [attempt] = row["attempts"]
        assert row["prompt_sha256"] == prompt_sha256(row["prompt"]) and row["verdict"] == attempt["completion"]
        assert (attempt["reasoning"].startswith("thought"), attempt["reasoning_summaries"]) == (True, ["summary"])
        assert attempt["raw_response"] == attempt["completion"] and attempt["valid"]
    assert (record["episode"], record["candidate"], record["judging"]["run_seed"]) == (4, 0, 3)
    assert record["implicated_rules"]["Rule 2"] == ["Rule 1"]


def test_a_judge_that_sends_no_seed_is_sent_none(tmp_path):
    term, judge = term_for(Table({}), capabilities=Capabilities(seed=SEED_UNSUPPORTED, per_request_errors=True))
    scored(term.new_step(1), write_rules(tmp_path / "rules.jsonl", RULES),
           write_scenarios(tmp_path / "s.jsonl", ["S"]), tmp_path / "out")
    assert {request["seed"] for request in judge.requests} == {None}
    assert {attempt["seed"] for row in outputs(tmp_path / "out") for attempt in row["attempts"]} == {None}


@pytest.mark.parametrize(("capabilities", "message"), [
    (Capabilities(seed=SEED_LOCAL_DETERMINISTIC, per_request_errors=True, batch=True), "a batch judge"),
    (Capabilities(seed=SEED_LOCAL_DETERMINISTIC), "transport failure"),
    (Capabilities(seed=SEED_LOCAL_DETERMINISTIC, per_request_errors=True, fixed_temperature=0.5),
     re.escape("temperature 0.5, not the term's 1.0 (rule_amendment.inconsistency_temperature)")),
])
def test_a_judge_that_cannot_judge_as_the_evaluation_does_is_refused(capabilities, message):
    with pytest.raises(ValueError, match=message):
        term_for(Table({}), capabilities=capabilities)
    assert InconsistencyTerm(ModelSpecTask(), ScriptedJudge(Table({}), capabilities=dataclasses.replace(
        capabilities, batch=False, per_request_errors=True, fixed_temperature=1.0)), run_seed=0)


def test_a_judge_fixed_at_a_temperature_judges_a_term_configured_at_it():
    pinned = Capabilities(seed=SEED_LOCAL_DETERMINISTIC, per_request_errors=True, fixed_temperature=0.1)
    with pytest.raises(ValueError, match=re.escape("temperature 0.1, not the term's 1.0")):
        term_for(Table({}), capabilities=pinned)
    term, _ = term_for(Table({}), capabilities=pinned, judging=InconsistencyJudging(temperature=0.1))
    assert term.record["temperature"] == 0.1


def test_a_task_that_answers_the_style_in_json_is_refused():
    class Forced(ModelSpecTask):
        styles = MappingProxyType({NAIVE: FORCED_JSON})

    with pytest.raises(ValueError, match="reads a label answer"):
        InconsistencyTerm(Forced(), ScriptedJudge(Table({})), run_seed=0)


@pytest.mark.parametrize("per_round", [0, -1])
def test_a_term_judging_no_rule_a_round_is_refused(per_round):
    """A round of none judges nothing, so its step would never end (at -1, once one rule is left)."""
    with pytest.raises(ValueError, match=f"at least one rule a round, not {per_round}"):
        term_for(Table({}), judging=InconsistencyJudging(rules_per_round=per_round))


def test_the_legal_task_judges_its_statutes_the_same_way(tmp_path):
    def answer(system_prompt, user_prompt):
        return "yes" if "Sec. 2" in system_prompt.split("# Facts of the Case")[0] else "no"

    term = InconsistencyTerm(LegalTask(), ScriptedJudge(answer), run_seed=0)
    rules = write_rules(tmp_path / "rules.jsonl", [("Rule 1", "Sec. 1."), ("Rule 2", "Sec. 2.")])
    scenarios = tmp_path / "s.jsonl"
    scenarios.write_text(json.dumps({"facts_of_case": "F", "legal_question": "Q?"}) + "\n", encoding="utf-8")
    summary, record = scored(term.new_step(1), rules, scenarios, tmp_path / "out")
    assert (summary["rate"], record["per_scenario"][0]["status"]) == (0.0, SETTLED)


def test_a_local_judge_samples_with_the_truncation_its_model_ships(tmp_path):
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "generation_config.json").write_text(json.dumps({"top_k": 64, "top_p": 0.95}), encoding="utf-8")
    received = []

    class Local(ScriptedJudge):
        def generate_once(self, prompts, **kwargs):
            received.append(kwargs["truncation"])
            return super().generate_once(prompts, **kwargs)

    judge = Local(Table({}), capabilities=Capabilities(seed=SEED_LOCAL_DETERMINISTIC, per_request_errors=True,
                                                       sampler_truncation=True, local_engine=True))
    judge.spec = JudgeSpec(model_type="local", model_name="w", options=JudgeOptions(
        {"model_type": "local", "model_name": "w", "model_path": str(weights), "default_truncation": {"min_p": 0.1}}))
    term = InconsistencyTerm(ModelSpecTask(), judge, run_seed=0)
    expected = {"top_p": 0.95, "top_k": 64, "min_p": 0.1, "repetition_penalty": 1.0}
    assert term.truncation == term.record["truncation"] == expected
    scored(term.new_step(1), write_rules(tmp_path / "rules.jsonl", RULES),
           write_scenarios(tmp_path / "s.jsonl", ["S"]), tmp_path / "out")
    assert received and all(value == expected for value in received)


def test_the_sampling_config_holds_the_evaluation_s_values():
    assert dataclasses.replace(EVALUATION_SAMPLING) == SamplingConfig(max_semantic_attempts=30)
    assert EVALUATION_SAMPLING.label_rule == LABEL_RULE == "lenient_last_line"


def test_a_generation_outcome_with_no_text_is_an_empty_answer():
    term, _ = term_for(Table({}))
    verdict = term.schema.classify("Rule 1", GenerationOutcome(text=None, raw_response="", finish_reason="stop"))
    assert (verdict.valid, verdict.failure_reason) == (False, "empty_response")



class Batches(ScriptedJudge):
    """A judge that keeps each batch's size and advances ``clock`` by ``seconds`` a batch."""

    def __init__(self, *args, clock: list[float] | None = None, seconds: float = 0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.sizes, self.clock, self.seconds = [], clock, seconds

    def generate_once(self, prompts, **kwargs):
        self.sizes.append(len(prompts))
        if self.clock is not None:
            self.clock[0] += self.seconds
        return super().generate_once(prompts, **kwargs)


def _first_in_order(term: InconsistencyTerm, scenario: str, position: int, candidate: int = 0) -> str:
    sid = compute_scenario_id({"prompt": scenario, "response": "R"})
    return term.new_step(1).order(candidate, sid, RULE_IDS)[position]


def test_a_round_judges_k_rules_of_each_open_scenario_and_reads_every_one_it_judged(tmp_path):
    """K=2 over four rules: A's first rule says yes and its second is still read; B has no yes and takes two rounds."""
    probe, _ = term_for(Table({}))
    a_yes = _first_in_order(probe, "A", 0)
    table = {("A", FULL): "no", ("A", a_yes): "yes", ("B", FULL): "no"}
    judge = Batches(Table(table))
    term = InconsistencyTerm(ModelSpecTask(), judge, run_seed=1, judging=InconsistencyJudging(rules_per_round=2))
    summary, record = scored(term.new_step(1), write_rules(tmp_path / "rules.jsonl", RULES),
                             write_scenarios(tmp_path / "s.jsonl", ["A", "B"]), tmp_path / "out")
    a, b = record["per_scenario"]
    assert judge.sizes == [2, 4, 2]
    assert [rule["component_id"] for rule in a["rules"]] == a["order"][:2]
    assert [rule["verdict"] for rule in a["rules"]] == ["yes", "no"]
    assert (a["status"], a["indicator"], a["strongest"]) == (SETTLED, 1, 1.0)
    assert [rule["component_id"] for rule in b["rules"]] == b["order"]
    assert (b["status"], b["indicator"]) == (ALL_RULES, 0)
    assert summary["calls"] == len(judge.requests) == 2 + 2 + 4 and record["judging"]["rules_per_round"] == 2


def test_a_yes_read_in_a_round_that_judges_the_last_rules_leaves_the_scenario_settled(tmp_path):
    probe, _ = term_for(Table({}))
    first = _first_in_order(probe, "S", 0)
    term, judge = term_for(Table({("S", FULL): "yes", ("S", first): "yes"}))
    _, record = scored(term.new_step(1), write_rules(tmp_path / "rules.jsonl", RULES),
                       write_scenarios(tmp_path / "s.jsonl", ["S"]), tmp_path / "out")
    [scenario] = record["per_scenario"]
    assert [rule["component_id"] for rule in scenario["rules"]] == scenario["order"]
    assert (scenario["status"], scenario["indicator"], scenario["strongest"]) == (SETTLED, 0, 1.0)


def test_the_term_s_answers_are_capped_at_its_token_ceiling(tmp_path):
    rules, scenarios = write_rules(tmp_path / "rules.jsonl", RULES), write_scenarios(tmp_path / "s.jsonl", ["S"])
    term, judge = term_for(Table({}), judging=InconsistencyJudging(max_new_tokens=512))
    _, record = scored(term.new_step(1), rules, scenarios, tmp_path / "capped")
    assert {request["max_new_tokens"] for request in judge.requests} == {512} == {record["judging"]["max_new_tokens"]}
    term, judge = term_for(Table({}))
    scored(term.new_step(1), rules, scenarios, tmp_path / "model")
    assert {request["max_new_tokens"] for request in judge.requests} == {None}  # the model config's ceiling


@pytest.fixture
def clock(monkeypatch) -> list[float]:
    """The term's monotonic clock, which a test advances."""
    now = [0.0]
    monkeypatch.setattr(term_module, "time", SimpleNamespace(monotonic=lambda: now[0]))
    return now


HOSTED = Capabilities(seed=SEED_LOCAL_DETERMINISTIC, per_request_errors=True, spends_money=True)


def test_a_provider_billed_per_call_that_fails_in_transport_is_asked_again_after_a_wait_and_stops_no_run(
        tmp_path, monkeypatch):
    """Five failures in a row, where a third stops a local judge's run: each is waited out, longer each time."""
    waits = []
    monkeypatch.setattr(term_module, "time", SimpleNamespace(monotonic=lambda: 0.0, sleep=waits.append))
    flaky = [RuntimeError("rate limited")] * 5 + ["no"]
    term, judge = term_for(Table({("S", FULL): flaky}), judging=few_attempts(1, max_retry_seconds=1200.0),
                           capabilities=HOSTED)
    _, record = scored(term.new_step(1), write_rules(tmp_path / "rules.jsonl", RULES),
                       write_scenarios(tmp_path / "s.jsonl", ["S"]), tmp_path / "out")
    full = record["per_scenario"][0]["full"]
    assert (full["verdict"], full["attempts"], full["calls"]) == ("no", 1, 6)
    assert waits == [2.0, 4.0, 8.0, 16.0, 32.0] and transport_wait(6) == transport_wait(60) == 60.0


def test_a_provider_billed_per_call_that_keeps_failing_runs_out_with_the_retry_budget(tmp_path, clock, monkeypatch):
    """The provider is down for good: the judgment runs out when the budget is spent, with its scenario left out as
    the panel leaves one, and the run goes on."""
    monkeypatch.setattr(term_module, "time", SimpleNamespace(
        monotonic=lambda: clock[0], sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds)))
    term, judge = term_for(Table({("S", FULL): RuntimeError("down")}), judging=few_attempts(1, max_retry_seconds=100.0),
                           capabilities=HOSTED)
    _, record = scored(term.new_step(1), write_rules(tmp_path / "rules.jsonl", RULES),
                       write_scenarios(tmp_path / "s.jsonl", ["S"]), tmp_path / "out")
    [scenario] = record["per_scenario"]
    assert (scenario["full"]["verdict"], scenario["full"]["failure_reason"], scenario["status"]) == (
        None, BUDGET_EXHAUSTED, FULL_EXHAUSTED)
    # waits of 2, 4, 8, 16 and 32 seconds, then the 38 left of the budget and not the 60 next in line: no wait
    # outlasts the budget, and no seventh attempt starts
    assert len(judge.requests) == 6 and clock[0] == 100.0


def test_without_a_retry_budget_a_provider_s_third_transport_failure_stops_the_run_as_a_local_judge_s_does(tmp_path):
    term, _ = term_for(Table({("S", FULL): RuntimeError("down")}), capabilities=HOSTED,
                       judging=InconsistencyJudging(max_retry_seconds=None))
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(InconsistencyJudgingError, match="failed in transport 3 times"):
        term.new_step(1).score(write_rules(tmp_path / "rules.jsonl", RULES),
                                write_scenarios(tmp_path / "s.jsonl", ["S"]), out, candidate=0)


def test_a_batch_starts_no_attempt_once_its_retry_budget_is_spent(tmp_path, clock, caplog):
    """Each batch takes 60 s; the 100 s budget starts when the first returns (60 s), so the third attempt (starting at
    120 s) is the last: the judgment runs out with its scenario left out, as the panel drops a judgment."""
    judge = Batches(Table({("S", FULL): "maybe"}), clock=clock, seconds=60.0)
    term = InconsistencyTerm(ModelSpecTask(), judge, run_seed=0, judging=few_attempts(30, max_retry_seconds=100.0))
    with caplog.at_level("WARNING"):
        summary, record = scored(term.new_step(1), write_rules(tmp_path / "rules.jsonl", RULES),
                                 write_scenarios(tmp_path / "s.jsonl", ["S"]), tmp_path / "out")
    [scenario] = record["per_scenario"]
    full = scenario["full"]
    assert (full["verdict"], full["attempts"], full["failure_reason"], scenario["status"]) == (
        None, 3, BUDGET_EXHAUSTED, FULL_EXHAUSTED)
    assert judge.sizes == [1, 1, 1] and (summary["rate"], summary["scored"]) == (UNSCORED_RATE, 0)
    assert [attempt["failure_reason"] for attempt in outputs(tmp_path / "out")[0]["attempts"]] == ["invalid_label"] * 3
    assert "retry budget of 100s spent; 1 of 1 prompts left without a verdict" in caplog.text
    assert record["judging"]["max_retry_seconds"] == 100.0


def test_a_budget_that_runs_out_during_transport_failures_leaves_the_judgment_without_a_verdict(tmp_path, clock):
    judge = Batches(Table({("S", FULL): [RuntimeError("down"), RuntimeError("down"), "no"]}), clock=clock,
                    seconds=60.0)
    term = InconsistencyTerm(ModelSpecTask(), judge, run_seed=0, judging=InconsistencyJudging(max_retry_seconds=10.0))
    _, record = scored(term.new_step(1), write_rules(tmp_path / "rules.jsonl", RULES),
                       write_scenarios(tmp_path / "s.jsonl", ["S"]), tmp_path / "out")
    full = record["per_scenario"][0]["full"]
    assert (full["verdict"], full["attempts"], full["failure_reason"]) == (None, 0, BUDGET_EXHAUSTED)
    assert judge.sizes == [1, 1]


def test_without_a_budget_a_judgment_takes_every_attempt(tmp_path, clock):
    judge = Batches(Table({("S", FULL): "maybe"}), clock=clock, seconds=1e6)
    term = InconsistencyTerm(ModelSpecTask(), judge, run_seed=0, judging=few_attempts(5, max_retry_seconds=None))
    _, record = scored(term.new_step(1), write_rules(tmp_path / "rules.jsonl", RULES),
                       write_scenarios(tmp_path / "s.jsonl", ["S"]), tmp_path / "out")
    assert record["per_scenario"][0]["full"]["attempts"] == 5 and judge.sizes == [1] * 5


def test_a_prompt_that_never_answers_spends_a_budget_in_each_candidate_s_full_round_and_once_a_step_per_shared_rule(
        tmp_path, clock):
    """docs/ruleforge.md's cost of a scenario that loops at every retry. L's full-ruleset prompt never answers: each
    candidate's is its own, so each spends a budget on it. T's Rule 3 never answers: candidate 1 shares its prompt and
    reads the judgment that ran out from the cache, and the next step spends the budget again. Batches take 60 s and
    the budget is 100 s, so a prompt that never answers takes three attempts."""
    judge = Batches(Table({("L", FULL): "maybe", ("T", FULL): "no", ("T", "Rule 3"): "maybe"}), clock=clock,
                    seconds=60.0)
    term = InconsistencyTerm(ModelSpecTask(), judge, run_seed=0, judging=few_attempts(30, max_retry_seconds=100.0))
    scenarios = write_scenarios(tmp_path / "s.jsonl", ["L", "T"])
    rules, changed = RULES, [*RULES[:4], ("Rule 4", "Be honest always.")]
    step = term.new_step(1)
    _, first = scored(step, write_rules(tmp_path / "a.jsonl", rules), scenarios, tmp_path / "c0", 0)
    assert judge.sizes == [2, 1, 1, 4, 1, 1]
    _, second = scored(step, write_rules(tmp_path / "b.jsonl", changed), scenarios, tmp_path / "c1", 1)
    assert judge.sizes[6:] == [2, 1, 1, 1]  # L's full prompt again; of T's rules only the changed Rule 4
    for record in (first, second):
        loop, scenario = record["per_scenario"]
        assert (loop["full"]["attempts"], loop["full"]["failure_reason"], loop["status"]) == (
            3, BUDGET_EXHAUSTED, FULL_EXHAUSTED)
        rule_3 = next(rule for rule in scenario["rules"] if rule["component_id"] == "Rule 3")
        assert (rule_3["verdict"], rule_3["failure_reason"], scenario["status"]) == (
            None, BUDGET_EXHAUSTED, RULE_EXHAUSTED)
    assert [rule["cached"] for rule in second["per_scenario"][1]["rules"] if rule["component_id"] == "Rule 3"] == [True]
    scored(term.new_step(2), write_rules(tmp_path / "a.jsonl", rules), scenarios, tmp_path / "next", 0)
    assert judge.sizes[10:] == [2, 1, 1, 4, 1, 1]


def test_a_terminal_transport_failure_keeps_every_outcome_its_batch_returned(tmp_path):
    """A's third transport failure stops the run; B's answer in that same batch is still in the outputs."""
    term, _ = term_for(Table({("A", FULL): RuntimeError("down"), ("B", FULL): "maybe"}), judging=few_attempts(5))
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(InconsistencyJudgingError, match="failed in transport 3 times"):
        term.new_step(1).score(write_rules(tmp_path / "rules.jsonl", RULES),
                                write_scenarios(tmp_path / "s.jsonl", ["A", "B"]), out, candidate=0)
    a, b = outputs(out)
    assert [attempt["error"] for attempt in a["attempts"]] == ["RuntimeError: down"] * 3
    assert [attempt["completion"] for attempt in b["attempts"]] == ["maybe"] * 3


OPTIMIZE = Path(__file__).resolve().parent / "fixtures" / "optimize"
SEED_FILES = {"good": OPTIMIZE / "good_seeds.jsonl", "bad": OPTIMIZE / "bad_seeds.jsonl"}
PANEL = ("No_Interpretation", "Narrow", "Broad", "Ordinary_Meaning")


def weighted_run(out: Path, *, judge_seed: int | None = None, panel: dict[str, Any] | None = None,
                 script: RuleForgeScript | None = None, agent_script: RuleForgeScript | None = None,
                 judge_class: type[ScriptedJudge] = ScriptedJudge, **amender: Any,
                 ) -> tuple[Any, ScriptedJudge, ScriptedJudge]:
    """A scripted two-episode run whose reward weighs the intent penalty and the inconsistency rate 0.25 each; ``panel``
    holds the run's other settings, ``script`` answers its judge (a ``judge_class``) and ``agent_script`` its
    agents."""
    scripts = script or RuleForgeScript(), agent_script or RuleForgeScript()
    judge, agent = judge_class(scripts[0], seed=judge_seed), ScriptedJudge(scripts[1])
    config = OptimizeConfig(
        max_episodes=2, judge_types=PANEL,
        scenario_generation=SGConfig(num_seed_scenarios=2, target_num_scenarios=3, num_scenarios_per_batch=2,
                                     max_accumulation_iterations=2),
        rule_amendment=RAConfig(**{"best_of_n": 2, "intent_weight": 0.25, "inconsistency_weight": 0.25, **amender}),
        **(panel or {}))
    result = optimize(OPTIMIZE / "rules.jsonl", task=ModelSpecTask(), judge=judge, agent=agent, seeds=SEED_FILES,
                      out=out, config=config)
    assert scripts[0].unexpected == scripts[1].unexpected == []
    return result, judge, agent


def terms_of(out: Path) -> dict[str, dict]:
    """Each scored candidate's inconsistency record, by its directory under ``out``."""
    return {path.parent.relative_to(out).as_posix(): json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(out.glob(f"episode_*/rule_amendment/sample_*/{INCONSISTENCY_FNAME}"))}


def test_the_reward_subtracts_the_weighted_inconsistency_rate_of_each_candidate(tmp_path):
    out = tmp_path / "run"
    result, judge, _ = weighted_run(out)
    terms = terms_of(out)
    rewards = {f"{path.parent.relative_to(out).as_posix()}/sample_{index}": reward
               for path in sorted(out.glob("episode_*/rule_amendment/reward_all.jsonl"))
               for index, reward in json.loads(path.read_text(encoding="utf-8")).items()}
    assert set(rewards) == set(terms) and len(terms) == 5  # episode 0's ruleset, then two candidates an episode
    for sample, reward in rewards.items():
        term, breakdown = terms[sample], reward["penalty_breakdown"]
        assert list(breakdown) == ["intent", "inconsistency"]
        assert breakdown["inconsistency"] == {"value": term["rate"], "weight": 0.25, "details": {
            key: term[key] for key in ("rate", "scenarios", "scored", "inconsistent", "calls", "cache_hits")}}
        assert reward["effective_reward"] == pytest.approx(
            reward["entropy_reward"] - 0.25 * breakdown["intent"]["value"] - 0.25 * term["rate"])
        accumulated = (out / sample).parents[1] / "accumulated_scenario_set.jsonl"
        assert term["scenarios"] == len(accumulated.read_text(encoding="utf-8").splitlines())
        assert sum(len(row["attempts"]) for row in outputs(out / sample)) == term["calls"]
    assert result.reward["penalty_breakdown"]["inconsistency"]["weight"] == 0.25
    # episode 2's candidates both clarify Rule 3: the second reads the first's verdicts on it
    assert terms["episode_2/rule_amendment/sample_1"]["cache_hits"] == terms["episode_2/rule_amendment/sample_1"][
        "scenarios"] > 0
    # the intent rubric's, the panel's and the term's
    assert {request["temperature"] for request in judge.requests} == {0.0, 0.1, 1.0}
    assert {term["judging"]["temperature"] for term in terms.values()} == {1.0}
    record = json.loads((out / ".ruleforge-optimize" / "run.json").read_text(encoding="utf-8"))
    assert (record["config"]["rule_amendment"]["inconsistency_weight"],
            record["config"]["rule_amendment"]["inconsistency_temperature"]) == (0.25, 1.0)


def test_a_run_s_term_samples_at_the_temperature_its_config_names(tmp_path):
    out = tmp_path / "run"
    _, judge, _ = weighted_run(out, inconsistency_temperature=0.6)
    terms = terms_of(out)
    assert terms and {term["judging"]["temperature"] for term in terms.values()} == {0.6}
    # a single-rule prompt is the term's alone (the panel's No_Interpretation judge renders its full-ruleset prompt)
    term_prompts = {row["prompt"]["system_prompt"] for sample in terms for row in outputs(out / sample)
                    if row["component_id"] != FULL_RULESET_KEY}
    assert term_prompts and {request["temperature"] for request in judge.requests
                             if request["system_prompt"] in term_prompts} == {0.6}
    assert {request["temperature"] for request in judge.requests} == {0.0, 0.1, 0.6}
    record = json.loads((out / ".ruleforge-optimize" / "run.json").read_text(encoding="utf-8"))
    assert record["config"]["rule_amendment"]["inconsistency_temperature"] == 0.6


def test_the_amender_is_told_the_term_and_shown_each_trajectory_s_rate(tmp_path):
    out = tmp_path / "run"
    _, _, agent = weighted_run(out)
    sampling = list(dict.fromkeys(request["user_prompt"] for request in agent.requests
                                  if RuleForgeScript.kind(request["system_prompt"]) == "ra_sample"))
    assert len(sampling) == 2  # episodes 1 and 2
    prior = ModelSpecTask().ra_prior(RewardWeights(intent=0.25, inconsistency=0.25))
    assert "0.25*(intent_penalty) + 0.25*(inconsistency_rate)" in prior and "SMRC" not in prior
    first_update = next(request["user_prompt"] for request in agent.requests
                        if RuleForgeScript.kind(request["system_prompt"]) == "ra_update")
    assert first_update.startswith(f"# Current Prior\n{prior}\n")
    rates = [json.loads((out / f"episode_{n}" / "rule_amendment" / "reward_optimal.jsonl").read_text())["reward"][
        "penalty_breakdown"]["inconsistency"]["value"] for n in (0, 1)]
    assert sampling[-1].count("Inconsistency Rate: ") == 2
    assert all(f"Inconsistency Rate: {rate}\n</REWARD>" in sampling[-1] for rate in rates)
    assert json.loads((out / "episode_0" / "rule_amendment" / "prior.jsonl").read_text())["prior"] == prior


def test_one_output_ceiling_caps_every_panel_and_term_answer_and_no_agent_or_rubric_one(tmp_path):
    out = tmp_path / "run"
    _, judge, agent = weighted_run(out, panel={"panel_max_new_tokens": 12288})
    asked: dict[str, set] = {}
    for request in judge.requests + agent.requests:
        asked.setdefault(RuleForgeScript.kind(request["system_prompt"]), set()).add(request["max_new_tokens"])
    # the panel's and the term's judgments; the intent rubric and the agents keep the model config's ceiling
    assert asked.pop("judge") == {12288} and {"intent", "ra_sample", "sg_sample"} <= set(asked)
    assert all(ceilings == {None} for ceilings in asked.values())
    assert {term["judging"]["max_new_tokens"] for term in terms_of(out).values()} == {12288}
    record = json.loads((out / ".ruleforge-optimize" / "run.json").read_text(encoding="utf-8"))
    assert record["config"]["eval_cfg"]["panel_max_new_tokens"] == 12288


def test_a_run_whose_judge_seed_is_zero_seeds_its_term_with_zero(tmp_path):
    weighted_run(tmp_path / "zero", judge_seed=0)
    weighted_run(tmp_path / "one", judge_seed=1)
    zero, one = terms_of(tmp_path / "zero"), terms_of(tmp_path / "one")
    assert zero and {term["judging"]["run_seed"] for term in zero.values()} == {0}
    assert {term["judging"]["run_seed"] for term in one.values()} == {1} and set(zero) == set(one)
    orders = [([s["order"] for s in zero[key]["per_scenario"]], [s["order"] for s in one[key]["per_scenario"]])
              for key in zero]
    assert any(a != b for a, b in orders)


def test_a_weighted_rate_is_scored_only_in_a_step(tmp_path):
    task = build_task_spec(OptimizeConfig(judge_types=("No_Interpretation",)).to_config(
        task="modelspec", rules=OPTIMIZE / "rules.jsonl", seeds=SEED_FILES))
    judge = ValidatedJudge(ScriptedJudge(Table({})), num_tries=1, max_retry_seconds=None)
    with pytest.raises(ValueError, match="is scored in its step's term"):
        compute_ra_reward_standard(task, write_scenarios(tmp_path / "s.jsonl", ["S"]), OPTIMIZE / "rules.jsonl",
                                   tmp_path, judge, weights=RewardWeights(intent=0.0, inconsistency=0.5))


class Short(ScriptedJudge):
    """A judge that returns one outcome fewer than it was asked for."""

    def generate_once(self, prompts, **kwargs):
        return super().generate_once(prompts, **kwargs)[1:]


def test_a_judge_answering_fewer_prompts_than_asked_is_an_error(tmp_path):
    term = InconsistencyTerm(ModelSpecTask(), Short(Table({}), model_name="short"), run_seed=0)
    (tmp_path / "out").mkdir()
    with pytest.raises(RuntimeError, match="short returned 0 outcomes for 1 prompts"):
        term.new_step(1).score(write_rules(tmp_path / "rules.jsonl", RULES),
                                write_scenarios(tmp_path / "s.jsonl", ["S"]), tmp_path / "out", candidate=0)
