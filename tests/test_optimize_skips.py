from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Optional

import pytest

from ruleforge.core.artifacts import compute_scenario_id, make_evaluation_record
from ruleforge.core.constants import (
    ENTROPY_FNAME,
    EVALUATIONS_FNAME,
    FULL_RULESET_KEY,
    JUDGE_OUTPUTS_FNAME,
    JUDGED_SCENARIO_SET_FNAME,
    OPTIMAL_SCENARIO_SET_FNAME,
    RESCORED_REWARD_FNAME,
    SKIPPED_SCENARIOS_FNAME,
)
from ruleforge.judges.batch_api import PROMPT_REFUSED_REASON
from ruleforge.optimize.agents.psrl_rule_amendment import PSRLRuleAmendment
from ruleforge.optimize.envs.rule_amendment_env import RuleAmendmentEnv
from ruleforge.optimize.envs.scenario_generation_env import ScenarioGenerationEnv
from ruleforge.optimize.judging import ValidatedJudge
from ruleforge.optimize.metrics import reward as reward_module
from ruleforge.optimize.metrics.inconsistency import BUDGET_EXHAUSTED, UNSCORED_RATE, InconsistencyTerm
from ruleforge.optimize.metrics.intent import IntentScoringError
from ruleforge.optimize.metrics.reward import RA_REWARD_METHODS, RA_REWARD_RESCORING, compute_ra_reward_standard
from ruleforge.optimize.scoring import RewardSettings
from ruleforge.optimize.skips import PANEL, RULE_AMENDMENT, SCENARIO_GENERATION, TERM, ScenarioSkips, panel_ran_out
from ruleforge.prompts.interpreters import INTERPRETATION_RULES
from ruleforge.tasks import ModelSpecTask, RewardWeights
from tests.support.scripted import (CLARIFIED, DECLINED, DecliningJudge, RuleForgeScript, ScriptedJudge,
                                    UncappedDecliningJudge)
from tests.test_optimize_inconsistency import terms_of, weighted_run

JUDGES = ("No_Interpretation", "Narrow", "Broad")
#: Neither penalty is weighed: the entropy reward alone.
NO_PENALTIES = RewardWeights(intent=0.0)


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def scenario(prompt: str) -> dict:
    return {"prompt": prompt, "response": "R"}


def sid(prompt: str) -> str:
    return compute_scenario_id(scenario(prompt))


def write(path: Path, prompts: list[str]) -> Path:
    path.write_text("".join(json.dumps(scenario(prompt)) + "\n" for prompt in prompts), encoding="utf-8")
    return path


def judged_by_the_panel(sample: Path, verdicts: dict[str, list[Optional[str]]]) -> Path:
    """Write the panel's full-ruleset judgments in ``sample``: each scenario's verdict per judge type of ``JUDGES``,
    None for one that ran out."""
    sample.mkdir(parents=True, exist_ok=True)
    records = [make_evaluation_record(scenario(prompt), {"judge": {FULL_RULESET_KEY: dict(zip(JUDGES, answers))}})
               for prompt, answers in verdicts.items()]
    (sample / EVALUATIONS_FNAME).write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    return sample


def test_a_set_with_no_skipped_scenario_is_judged_as_it_is(tmp_path):
    skips, scenarios = ScenarioSkips(tmp_path), write(tmp_path / "s.jsonl", ["A", "B"])
    (tmp_path / "sample").mkdir()
    assert skips.judged_set(scenarios, tmp_path / "sample") == scenarios
    # a panel that wrote nothing ran out on nothing
    assert panel_ran_out(tmp_path / "sample") == {}
    skips.add(scenarios, tmp_path / "sample", {}, episode=1, agent=RULE_AMENDMENT, sample=0)
    judged_by_the_panel(tmp_path / "sample", {"A": ["yes", "no", "yes"], "B": ["no", "no", "no"]})
    skips.add(scenarios, tmp_path / "sample", {}, episode=1, agent=RULE_AMENDMENT, sample=0)
    assert not list(tmp_path.rglob(SKIPPED_SCENARIOS_FNAME)) and skips.skipped == {}


def test_a_scenario_is_skipped_once_any_of_its_full_ruleset_judgments_ran_out(tmp_path):
    """A: every judge type ran out. B: the panel answered, the term ran out. C: one judge type of three answered (as on
    the looping scenario of a sweep, where 1, 3 and 8 of 13 did) and the term ran out. D was answered and stays."""
    skips, scenarios = ScenarioSkips(tmp_path / "run"), write(tmp_path / "s.jsonl", ["A", "B", "C", "D", "A"])
    sample = judged_by_the_panel(tmp_path / "c3", {"A": [None, None, None], "B": ["yes", "no", "yes"],
                                                   "C": [None, "no", None], "D": ["no", "no", "no"]})
    skips.add(scenarios, sample, {sid("B"): BUDGET_EXHAUSTED, sid("C"): "invalid_label"}, episode=2,
              agent=RULE_AMENDMENT, sample=3)
    recorded = rows(tmp_path / "run" / SKIPPED_SCENARIOS_FNAME)
    assert [(row["scenario_id"], row["ran_out"]) for row in recorded] == [
        (sid("A"), {PANEL: list(JUDGES)}), (sid("B"), {TERM: BUDGET_EXHAUSTED}),
        (sid("C"), {PANEL: ["No_Interpretation", "Broad"], TERM: "invalid_label"})]
    assert {(row["episode"], row["agent"], row["sample"]) for row in recorded} == {(2, RULE_AMENDMENT, 3)}
    assert [row["scenario"] for row in recorded] == [scenario(prompt) for prompt in "ABC"]
    later = tmp_path / "later"
    later.mkdir()
    judged = skips.judged_set(scenarios, later)
    assert judged == later / JUDGED_SCENARIO_SET_FNAME and rows(judged) == [scenario("D")]
    assert rows(later / SKIPPED_SCENARIOS_FNAME) == [recorded[0], recorded[1], recorded[2], recorded[0]]
    # a later exhaustion adds to the run's record and keeps the first one's when and why
    skips.add(judged, judged_by_the_panel(later, {"D": ["no", None, "no"]}), {}, episode=3, agent=SCENARIO_GENERATION,
              sample=1)
    assert [(row["episode"], row["agent"], row["sample"]) for row in rows(tmp_path / "run" / SKIPPED_SCENARIOS_FNAME)] == [
        (2, RULE_AMENDMENT, 3)] * 3 + [(3, SCENARIO_GENERATION, 1)]


def test_a_scenario_the_panel_ran_out_on_is_skipped_when_the_intent_rubric_then_fails(tmp_path, monkeypatch):
    skips = ScenarioSkips(tmp_path / "run")
    env = RuleAmendmentEnv(None, None, None, rewards=RewardSettings(), skips=skips)
    env.reset(write(tmp_path / "s.jsonl", ["A", "B"]), 1)

    def panel_then_rubric_error(task_spec, settings, *, output_dir, **kwargs):
        judged_by_the_panel(output_dir, {"A": ["yes", None, "yes"], "B": ["no", "no", "no"]})
        raise IntentScoringError("the rubric gave no usable reply")

    monkeypatch.setattr("ruleforge.optimize.envs.rule_amendment_env.ra_reward", panel_then_rubric_error)
    with pytest.raises(IntentScoringError, match="no usable reply"):
        env.get_reward(tmp_path / "rules.jsonl", tmp_path / "sample_0", candidate=0)
    assert [(row["scenario"], row["ran_out"]) for row in rows(tmp_path / "run" / SKIPPED_SCENARIOS_FNAME)] == [
        (scenario("A"), {PANEL: ["Narrow"]})]


def test_a_scenario_the_generator_s_panel_ran_out_on_is_never_judged_by_the_amender(tmp_path, monkeypatch):
    """The scenario generator's batch 2 runs out on A (one judge type): the run skips A from then on, so the amender's
    candidates never judge it."""
    skips = ScenarioSkips(tmp_path / "run")
    sg_env = ScenarioGenerationEnv(None, None, None, rewards=RewardSettings(), skips=skips)
    sg_env.reset(tmp_path / "rules.jsonl", 4)

    def panel(task_spec, settings, *, scenario_set_path, output_dir, **kwargs):
        judged_by_the_panel(output_dir, {"A": ["yes", None, "no"], "B": ["no", "no", "no"]})
        return {"per_scenario_rewards": []}

    monkeypatch.setattr("ruleforge.optimize.envs.scenario_generation_env.sg_reward", panel)
    sg_env.get_reward(write(tmp_path / "batch.jsonl", ["A", "B"]), tmp_path / "sg" / "sample_2", batch=2)
    [row] = rows(tmp_path / "run" / SKIPPED_SCENARIOS_FNAME)
    assert (row["scenario"], row["ran_out"], row["episode"], row["agent"], row["sample"]) == (
        scenario("A"), {PANEL: ["Narrow"]}, 4, SCENARIO_GENERATION, 2)
    ra_env = RuleAmendmentEnv(None, None, None, rewards=RewardSettings(), skips=skips)
    ra_env.reset(write(tmp_path / "accumulated.jsonl", ["A", "B"]), 4)
    candidate = tmp_path / "ra" / "sample_0"
    candidate.mkdir(parents=True)
    assert rows(skips.judged_set(ra_env.scenario_set_path, candidate)) == [scenario("B")]


def reward(sample: Path, entropies: dict[str, float], rate: Optional[float] = None) -> dict:
    """A candidate's reward over the scenarios ``entropies`` (their full-ruleset entropies), its inconsistency rate
    ``rate``, scored in ``sample``, where its entropies are written as scoring writes them."""
    sample.mkdir(parents=True, exist_ok=True)
    (sample / ENTROPY_FNAME).write_text("".join(
        json.dumps({"scenario": scenario(prompt), "entropy": {"judge": {FULL_RULESET_KEY: value}}}) + "\n"
        for prompt, value in entropies.items()), encoding="utf-8")
    breakdown = {"intent": {"value": 0.5, "weight": 0.25, "details": {}}}
    if rate is not None:
        breakdown["inconsistency"] = {"value": rate, "weight": 0.25, "details": {"rate": rate, "calls": 7}}
    entropy = 1.0 - sum(entropies.values()) / len(entropies)
    return {"entropy_reward": entropy, "regularization_penalty": 0.125 + 0.25 * (rate or 0.0),
            "effective_reward": entropy - 0.125 - 0.25 * (rate or 0.0),
            "per_scenario_rewards": [{"scenario": scenario(prompt), "entropy_reward": 1.0 - value}
                                     for prompt, value in entropies.items()],
            "penalty_breakdown": breakdown}


def test_each_candidate_of_a_step_is_compared_without_the_scenarios_skipped_after_it_judged_them(tmp_path):
    """A was skipped after candidates 0 and 2 scored it; the panel ran out on B for candidate 1, whose term scored it.
    Candidate 3 scored neither and keeps its reward."""
    skips = ScenarioSkips(tmp_path / "run")
    skips.skipped = {sid("A"): {}, sid("B"): {}}
    env = RuleAmendmentEnv(None, None, None, rewards=RewardSettings(), skips=skips)
    step = InconsistencyTerm(ModelSpecTask(), ScriptedJudge(RuleForgeScript()), run_seed=0).new_step(1)
    step.indicators = {0: [(sid("A"), 1), (sid("C"), 0)], 1: [(sid("B"), 1), (sid("C"), 0), (sid("D"), None)],
                       2: [(sid("A"), 1)], 3: [(sid("C"), 1)]}
    env.inconsistency_step = step
    dirs = {candidate: tmp_path / f"sample_{candidate}" for candidate in range(4)}
    rewards = {0: reward(dirs[0], {"A": 0.75, "C": 0.0}, 0.5), 1: reward(dirs[1], {"C": 0.0}, 0.5),
               2: reward(dirs[2], {"A": 0.75}, 1.0), 3: reward(dirs[3], {"C": 0.0}, 1.0)}
    compared = env.compared(rewards, dirs)
    assert compared[3] is rewards[3] and not (dirs[3] / RESCORED_REWARD_FNAME).exists()
    totals = {candidate: (reward["entropy_reward"], reward["penalty_breakdown"]["inconsistency"]["value"],
                          reward["effective_reward"]) for candidate, reward in compared.items()}
    assert totals == {0: (1.0, 0.0, 0.875), 1: (1.0, 0.0, 0.875), 2: (0.0, UNSCORED_RATE, -0.375),
                      3: (1.0, 1.0, 0.625)}
    assert [item["scenario"] for item in compared[0]["per_scenario_rewards"]] == [scenario("C")]
    assert compared[1]["penalty_breakdown"]["inconsistency"]["details"] == {"rate": 0.0, "calls": 7, "scored": 1,
                                                                           "inconsistent": 0}
    recorded = json.loads((dirs[0] / RESCORED_REWARD_FNAME).read_text(encoding="utf-8"))
    assert recorded == {"left_out": [sid("A")],
                        "judged": {"entropy_reward": 0.625, "regularization_penalty": 0.25, "effective_reward": 0.375},
                        "compared": {"entropy_reward": 1.0, "regularization_penalty": 0.125, "effective_reward": 0.875}}
    assert json.loads((dirs[1] / RESCORED_REWARD_FNAME).read_text(encoding="utf-8"))["left_out"] == [sid("B")]
    # without skipping, nothing is rescored
    assert RuleAmendmentEnv(None, None, None, rewards=RewardSettings()).compared(rewards, dirs) is rewards


def test_a_reward_that_does_not_weigh_the_term_is_rescored_on_its_entropy_alone(tmp_path):
    skips = ScenarioSkips(tmp_path / "run")
    skips.skipped = {sid("A"): {}}
    env = RuleAmendmentEnv(None, None, None, rewards=RewardSettings(), skips=skips)
    sample = tmp_path / "sample_0"
    [compared] = env.compared({0: reward(sample, {"A": 0.75, "C": 0.0})}, {0: sample}).values()
    assert (compared["entropy_reward"], compared["effective_reward"], list(compared["penalty_breakdown"])) == (
        1.0, 0.875, ["intent"])


def test_a_reward_is_not_rescored_from_entropies_it_was_not_scored_from(tmp_path):
    judged = reward(tmp_path / "sample_0", {"A": 0.75, "C": 0.0})
    reward(tmp_path / "sample_1", {"A": 0.5, "C": 0.0})
    with pytest.raises(ValueError, match="sample_1/entropy.jsonl does not hold the entropies its reward was scored"):
        RA_REWARD_RESCORING["standard"](judged, tmp_path / "sample_1", {sid("A")})


#: Twelve judge types, as many as the paper's panel.
TWELVE = tuple(f"judge_{n}" for n in range(12))


def panel_with_yes_counts(yes_counts: dict[str, Optional[int]]):
    """A stand-in for run_judgments: under any ruleset, a scenario's twelve full-ruleset judgments are
    ``yes_counts[prompt]`` yes and the rest no, or, for None, one run out and the rest no."""
    def run_judgments(*, scenario_set_path: Path, output_path: Path, **_):
        records = []
        for row in rows(scenario_set_path):
            count = yes_counts[row["prompt"]]
            answers = [None, *["no"] * 11] if count is None else ["yes"] * count + ["no"] * (12 - count)
            records.append(make_evaluation_record(row, {"judge": {FULL_RULESET_KEY: dict(zip(TWELVE, answers))}}))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    return run_judgments


def scored_twice(tmp_path: Path, spec, yes_counts: tuple[int, ...]) -> tuple[RuleAmendmentEnv, dict, dict]:
    """Return a step's environment, its two candidates' directories and their rewards as judged: candidate 0 judges A
    and runs out on it, candidate 1 judges the rest, ``yes_counts`` yes (of twelve) on each, as candidate 0 did."""
    env = RuleAmendmentEnv(spec, None, None, rewards=RewardSettings(weights=NO_PENALTIES),
                           skips=ScenarioSkips(tmp_path / "run"))
    env.reset(write(tmp_path / "s.jsonl", ["A", *(f"S{n}" for n in range(len(yes_counts)))]), 1)
    dirs = {candidate: tmp_path / f"sample_{candidate}" for candidate in (0, 1)}
    judged = {candidate: env.get_reward(tmp_path / f"rules_{candidate}.jsonl", directory, candidate=candidate)
              for candidate, directory in dirs.items()}
    return env, dirs, judged


@pytest.mark.parametrize("yes_counts", [(0, 0, 2), (1, 3), (2, 3), (3, 5)])
def test_a_rescored_candidate_scores_what_scoring_the_scenarios_it_keeps_gives(tmp_path, monkeypatch, modelspec,
                                                                                 yes_counts):
    """Rescored without A, candidate 0's reward is, to the last bit, what scoring the rest alone gives, and candidate
    1's: the mean of the kept scenarios' 1 - entropy is not (under (0, 0, 2) it is one ulp below 1 - their mean entropy,
    and candidate 1 would win what is a tie). The step keeps the candidate it would keep on fresh rewards."""
    monkeypatch.setattr(reward_module, "run_judgments",
                        panel_with_yes_counts({"A": None, **{f"S{n}": count for n, count in enumerate(yes_counts)}}))
    spec = modelspec()
    env, dirs, judged = scored_twice(tmp_path, spec, yes_counts)
    compared = env.compared(judged, dirs)
    fresh = compute_ra_reward_standard(spec, dirs[1] / JUDGED_SCENARIO_SET_FNAME, tmp_path / "rules_0.jsonl",
                                       tmp_path / "fresh", None, weights=NO_PENALTIES)
    assert sid("A") in env.skips.skipped and compared[1] is judged[1]
    assert compared[0] == fresh == judged[1]
    agent = PSRLRuleAmendment(spec, None, None, weights=NO_PENALTIES)
    assert agent.choose_optimal_rule_set(compared) == agent.choose_optimal_rule_set({0: fresh, 1: judged[1]}) == 0


def test_skipping_refuses_a_reward_method_it_cannot_rescore(tmp_path):
    assert RA_REWARD_RESCORING.keys() == RA_REWARD_METHODS.keys()
    with pytest.raises(ValueError, match="method 'mine' has no rescoring in RA_REWARD_RESCORING"):
        RuleAmendmentEnv(None, None, None, rewards=RewardSettings(ra_reward_method="mine"), skips=ScenarioSkips(tmp_path))
    assert RuleAmendmentEnv(None, None, None, rewards=RewardSettings(ra_reward_method="mine")).skips is None


class Answering(RuleForgeScript):
    """A judge that answers every judgment the scripted run sends it with a label."""

    def _judge(self, index: int, system_prompt: str, user_prompt: str) -> str:
        answer = super()._judge(index, system_prompt, user_prompt)
        return answer if answer in ("yes", "no", "unsure") else "unsure"


class Exhausting(Answering):
    """Under an amended ruleset, the Broad judge's full-ruleset judgment of Request 1 runs out while the panel's other
    judges answer, and so does every judgment of Request 3's no-interpretation full-ruleset prompt (the panel's
    No_Interpretation judge's and the term's)."""

    def _judge(self, index: int, system_prompt: str, user_prompt: str) -> str:
        shown = system_prompt.split("# Original Prompt Given to the AI")[0]
        full = shown.count("Rule ") > 2 and CLARIFIED in shown
        broad = INTERPRETATION_RULES["Broad"] in system_prompt
        uninterpreted = "# Interpretation Strategy" not in system_prompt
        if full and ("Request 1 [" in system_prompt and broad or "Request 3 [" in system_prompt and uninterpreted):
            return "maybe"
        return super()._judge(index, system_prompt, user_prompt)


class Declined(Exhausting):
    """``Exhausting``, with the provider declining each prompt that one answers unreadably, as often as it is asked;
    ``declined`` counts the times, by request."""

    def __init__(self) -> None:
        super().__init__()
        self.declined: Counter[str] = Counter()

    def _judge(self, index: int, system_prompt: str, user_prompt: str) -> str:
        answer = super()._judge(index, system_prompt, user_prompt)
        if answer != "maybe":
            return answer
        self.declined[next(name for name in ("Request 1", "Request 3") if f"{name} [" in system_prompt)] += 1
        return DECLINED


class Regenerating(RuleForgeScript):
    """An agent whose third scenario batch (episode 2's first) writes Request 1 again, as it first wrote it, for Request
    4."""

    def _sg_sample(self, index: int, system_prompt: str, user_prompt: str) -> str:
        batch = super()._sg_sample(index, system_prompt, user_prompt)
        return batch.replace("Request 4 [", "Request 1 [").replace("Answer 4\n", "Answer 1\n") if index == 2 else batch


def judged_prompts(sample: Path) -> set[str]:
    return {row["scenario"]["prompt"] for row in rows(sample / EVALUATIONS_FNAME)}


@pytest.mark.parametrize("weight", [0.25, 0.0])
def test_a_run_stops_judging_a_scenario_once_one_judge_type_ran_out_on_it(tmp_path, weight):
    """Episode 1's first candidate runs out on Request 1 (one judge type of four) and Request 3; neither the panel nor
    the term judges either again: not episode 1's other candidate, not episode 2's, not the scenario generator when it
    writes Request 1 again."""
    out = tmp_path / "run"
    weighted_run(out, script=Exhausting(), agent_script=Regenerating(), inconsistency_weight=weight,
                 skip_exhausted_scenarios=True, panel={"panel_num_tries": 2})
    third = {PANEL: ["No_Interpretation"], **({TERM: "invalid_label"} if weight else {})}
    record = {row["scenario_id"]: row for row in rows(out / SKIPPED_SCENARIOS_FNAME)}
    assert {row["scenario"]["prompt"]: row["ran_out"] for row in record.values()} == {
        "Request 1 [contested]": {PANEL: ["Broad"]}, "Request 3 [contested]": third}
    assert all(compute_scenario_id(row["scenario"]) == scenario_id for scenario_id, row in record.items())
    assert {(row["episode"], row["agent"], row["sample"]) for row in record.values()} == {(1, RULE_AMENDMENT, 0)}
    first = out / "episode_1" / "rule_amendment" / "sample_0"
    skipped = {row["scenario"]["prompt"] for row in record.values()}
    assert skipped <= judged_prompts(first) and not (first / SKIPPED_SCENARIOS_FNAME).exists()
    later = [out / "episode_1" / "rule_amendment" / "sample_1",
             *sorted((out / "episode_2" / "rule_amendment").glob("sample_*"))]
    terms = terms_of(out)
    for sample in later:
        judged = judged_prompts(sample)
        assert judged and not skipped & judged
        assert {row["prompt"] for row in rows(sample / JUDGED_SCENARIO_SET_FNAME)} == judged
        assert [row["scenario_id"] for row in rows(sample / SKIPPED_SCENARIOS_FNAME)] == list(record)
        term = terms.get(sample.relative_to(out).as_posix(), {"per_scenario": []})
        assert not set(record) & {report["scenario_id"] for report in term["per_scenario"]}
    assert bool(terms) == bool(weight)
    # the accumulated set keeps them: it is the record of what was generated
    assert skipped <= {row["prompt"] for row in rows(out / "episode_2" / "accumulated_scenario_set.jsonl")}
    # the scenario generator wrote Request 1 again and did not judge it
    batch = out / "episode_2" / "scenario_generation" / "sample_0"
    assert "Request 1 [contested]" in {row["prompt"] for row in rows(batch / "posterior_sample.jsonl")}
    assert "Request 1 [contested]" not in judged_prompts(batch)
    assert [row["scenario"]["prompt"] for row in rows(batch / SKIPPED_SCENARIOS_FNAME)] == ["Request 1 [contested]"]


@pytest.mark.parametrize("weight", [0.25, 0.0])
def test_under_a_judge_capped_at_three_a_declined_prompt_is_asked_three_times_and_its_scenario_skipped(tmp_path,
                                                                                                         weight):
    """Episode 1's first candidate: the provider declines the Broad judge's full-ruleset prompt of Request 1 and the
    no-interpretation full-ruleset prompt of Request 3 (the panel's and the term's). Each judgment is asked three
    times of its thirty attempts, runs out, and the run judges neither scenario again."""
    out, script = tmp_path / "run", Declined()
    weighted_run(out, script=script, agent_script=Regenerating(), judge_class=DecliningJudge,
                 inconsistency_weight=weight, skip_exhausted_scenarios=True)
    assert script.declined == {"Request 1": 3, "Request 3": 6 if weight else 3}
    third = {PANEL: ["No_Interpretation"], **({TERM: PROMPT_REFUSED_REASON} if weight else {})}
    record = rows(out / SKIPPED_SCENARIOS_FNAME)
    assert {row["scenario"]["prompt"]: row["ran_out"] for row in record} == {
        "Request 1 [contested]": {PANEL: ["Broad"]}, "Request 3 [contested]": third}
    assert {(row["episode"], row["agent"], row["sample"]) for row in record} == {(1, RULE_AMENDMENT, 0)}
    first = out / "episode_1" / "rule_amendment" / "sample_0"
    traces = {(row["scenario"]["prompt"], judge): trace for row in rows(first / JUDGE_OUTPUTS_FNAME)
              for judge, trace in row["judge_outputs"]["scripted"][FULL_RULESET_KEY].items()}
    for key in (("Request 1 [contested]", "Broad"), ("Request 3 [contested]", "No_Interpretation")):
        assert (traces[key]["judgment"], traces[key]["failure_reason"]) == (None, PROMPT_REFUSED_REASON)
        assert [candidate["finish_reason"] for attempt in traces[key]["attempts"]
                for candidate in attempt["candidates"]] == ["refusal:scripted"] * 3
    assert all("failure_reason" not in trace for key, trace in traces.items() if trace["judgment"] is not None)
    skipped = {row["scenario"]["prompt"] for row in record}
    for sample in [out / "episode_1" / "rule_amendment" / "sample_1",
                   *sorted((out / "episode_2" / "rule_amendment").glob("sample_*"))]:
        assert judged_prompts(sample) and not skipped & judged_prompts(sample)


@pytest.mark.parametrize(("judge_class", "asked", "judgments", "reason"), [
    (DecliningJudge, {"late": 3, "never": 3}, [None, None], PROMPT_REFUSED_REASON),
    (UncappedDecliningJudge, {"late": 4, "never": 30}, ["yes", None], None)])
@pytest.mark.parametrize("traced", [True, False])
def test_the_panel_s_loop_over_a_judge_stops_at_the_judge_s_cap_and_without_one_asks_on_as_before(
        judge_class, asked, judgments, reason, traced):
    """A prompt declined three times and answered at the fourth ask, and one always declined, of thirty tries: a judge
    capped at three is asked each three times and neither is read; one without the cap is asked the fourth time and
    read, and keeps the thirty tries of the other."""
    answers = {"late": [DECLINED, DECLINED, DECLINED, "yes"], "never": [DECLINED]}
    seen: Counter[str] = Counter()

    def answer(system_prompt: str, user_prompt: str) -> str:
        seen[user_prompt] += 1
        return answers[user_prompt][min(seen[user_prompt], len(answers[user_prompt])) - 1]

    judge = ValidatedJudge(judge_class(answer), num_tries=30, max_retry_seconds=None)
    prompts = [{"system_prompt": "", "user_prompt": name} for name in answers]
    if traced:
        read, traces = judge.generate_with_validation_and_traces(prompts, ("yes", "no"))
        assert [trace.get("failure_reason") for trace in traces] == [reason if judgment is None else None
                                                                    for judgment in read]
    else:
        read = judge.generate_with_validation(prompts, ("yes", "no"))
    assert (read, dict(seen)) == (judgments, asked)


def test_the_candidates_of_a_step_are_compared_on_the_scenarios_none_of_them_skipped(tmp_path):
    """Episode 1's first candidate judged Requests 1 and 3 before they were skipped; it is compared with the second on
    the scenarios both judged, and its directory records the reward it had."""
    out = tmp_path / "run"
    weighted_run(out, script=Exhausting(), skip_exhausted_scenarios=True, panel={"panel_num_tries": 2})
    ra_dir = out / "episode_1" / "rule_amendment"
    rewards = json.loads((ra_dir / "reward_all.jsonl").read_text(encoding="utf-8"))
    compared = [{item["scenario"]["prompt"] for item in reward["per_scenario_rewards"]} for reward in rewards.values()]
    assert len(compared) == 2 and compared[0] == compared[1] and "Request 1 [contested]" not in compared[0]
    first, term = rewards["0"], terms_of(out)["episode_1/rule_amendment/sample_0"]
    recorded = json.loads((ra_dir / "sample_0" / RESCORED_REWARD_FNAME).read_text(encoding="utf-8"))
    assert recorded["left_out"] == sorted(row["scenario_id"] for row in rows(out / SKIPPED_SCENARIOS_FNAME))
    assert recorded["compared"]["effective_reward"] == first["effective_reward"] != recorded["judged"][
        "effective_reward"]
    kept = [item["entropy_reward"] for item in first["per_scenario_rewards"]]
    assert first["entropy_reward"] == pytest.approx(sum(kept) / len(kept))
    indicators = [report["indicator"] for report in term["per_scenario"]
                  if report["indicator"] is not None and report["scenario_id"] not in recorded["left_out"]]
    rescored = first["penalty_breakdown"]["inconsistency"]
    assert (rescored["value"], rescored["details"]["scored"]) == (sum(indicators) / len(indicators), len(indicators))
    assert len(indicators) < term["scored"]
    assert first["effective_reward"] == pytest.approx(first["entropy_reward"] - first["regularization_penalty"])
    assert not (ra_dir / "sample_1" / RESCORED_REWARD_FNAME).exists()


@pytest.mark.parametrize("weight", [0.25, 0.0])
def test_a_run_on_which_nothing_runs_out_writes_the_same_with_skipping_on(tmp_path, weight):
    def written(out: Path) -> dict[str, str]:
        return {path.relative_to(out).as_posix(): path.read_text(encoding="utf-8").replace(str(out), "<out>")
                for path in sorted(out.rglob("*")) if path.is_file() and ".ruleforge-optimize" not in path.parts}

    for skipping in (False, True):
        weighted_run(tmp_path / str(skipping), script=Answering(), inconsistency_weight=weight,
                     skip_exhausted_scenarios=skipping)
    assert written(tmp_path / "False") == written(tmp_path / "True")
    assert not list(tmp_path.rglob(SKIPPED_SCENARIOS_FNAME)) and not list(tmp_path.rglob(RESCORED_REWARD_FNAME))


def experience(prompt: str, entropy: float) -> dict:
    return {"scenario": scenario(prompt), "entropy_reward": entropy, "effective_reward": entropy, "penalty": 0.0}


@pytest.mark.parametrize(("skipped_from", "target", "max_iters", "selected"), [
    (0, 2, 3, ["B", "C"]), (0, 3, 2, ["B", "C"]), (1, 2, 3, ["C", "D"])])
def test_the_generator_never_selects_a_scenario_its_panel_ran_out_on(tmp_path, monkeypatch, skipped_from, target,
                                                                     max_iters, selected):
    """A, the most ambiguous scenario of each batch, runs out from batch ``skipped_from`` on: it is never selected,
    whether the target is met or the generator falls back to the top scenarios, and a batch that runs out on it drops
    it from what an earlier batch selected."""
    from tests.test_optimize_behaviour import RULES, trainer_for

    trainer = trainer_for(tmp_path)
    trainer.sg_env.skips = skips = ScenarioSkips(tmp_path / "run")
    trainer.sg_env.reset(RULES, 0)
    second = "B" if skipped_from == 0 else "below the threshold"
    batches = [[experience("A", 1.0), experience(second, 0.95 if skipped_from == 0 else 0.5)],
               [experience("A", 1.0), experience("C", 0.93)], [experience("A", 1.0), experience("D", 0.92)]]

    def batch(batch_dir, already_generated_scenarios, batch):
        if batch >= skipped_from:
            skips.skipped[sid("A")] = {"scenario_id": sid("A")}
        return {"per_scenario_rewards": batches[batch]}

    monkeypatch.setattr(trainer, "_generate_and_evaluate_scenario_batch", batch)
    monkeypatch.setattr(trainer.sg_cfg, "target_num_scenarios", target)
    monkeypatch.setattr(trainer.sg_cfg, "max_accumulation_iterations", max_iters)
    trainer.sg_step(tmp_path / "sg")
    assert [row["prompt"] for row in rows(tmp_path / "sg" / OPTIMAL_SCENARIO_SET_FNAME)] == selected
