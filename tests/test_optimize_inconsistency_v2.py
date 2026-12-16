from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from ruleforge.cli.optimize import UNNAMED_SETTINGS
from ruleforge.core.artifacts import compute_scenario_id
from ruleforge.core.constants import (
    DEDUPLICATION_FNAME,
    INCONSISTENCY_FNAME,
    INCUMBENT_DIRNAME,
    INCUMBENT_INDEX,
    OPTIMAL_RULE_SET_FNAME,
    OPTIMAL_SCENARIO_SET_FNAME,
    PATCH_ERROR_FNAME,
    POSTERIOR_SAMPLE_FNAME,
    RESCORED_REWARD_FNAME,
    REWARD_ALL_FNAME,
    REWARD_OPTIMAL_FNAME,
)
from ruleforge.optimize import OptimizeConfig, RAConfig, SGConfig, optimize
from ruleforge.optimize.accumulation import ACCUMULATED, SELECTED
from ruleforge.optimize.agents.psrl_rule_amendment import PSRLRuleAmendment, ra_definitions, ra_sampling_additions
from ruleforge.optimize.metrics.inconsistency import InconsistencyStep
from ruleforge.optimize.metrics.intent import IntentScoringError
from ruleforge.optimize.replay import candidate_dir, main, recorded_feedback, render, run_config, sampling_prompt
from ruleforge.optimize.scoring import RewardSettings
from ruleforge.rulesets.rules import build_rule_set_string_from_file
from ruleforge.tasks import LegalTask, ModelSpecTask, RewardWeights
from ruleforge.tasks.history import (
    DETAILED_INCONSISTENCY_KNOWLEDGE,
    INCONSISTENCY_KNOWLEDGE,
    compact_trajectory,
    format_ra_history_string,
    format_scenario_inconsistency,
)
from ruleforge.tasks.spec import build_task_spec
from tests.support.scripted import RuleForgeScript, ScriptedJudge
from tests.test_optimize_inconsistency import (
    FULL,
    OPTIMIZE,
    PANEL,
    RULES,
    SEED_FILES,
    Table,
    few_attempts,
    term_for,
    write_rules,
    write_scenarios,
)
from tests.test_optimize_skips import Exhausting, Regenerating

REPO = Path(__file__).resolve().parents[1]
KEYS = ("prompt", "response")
#: The term weighed, without and with its feedback.
TERM = RewardWeights(intent=0.25, inconsistency=0.25)
FEEDBACK = RewardWeights(intent=0.25, inconsistency=0.25, inconsistency_feedback=True)
#: The named config's scenario-generation settings, on.
GENERATION_ON = {"dedupe_accumulated_scenarios": True, "show_step_candidates": True, "second_round": True}
#: The prior's knowledge line with the feedback on, as the sweep's specification words it.
SPECIFIED_KNOWLEDGE = (
    "- Inconsistency rate is in the interval of [0, 1]. It is measured on the same scenarios as the entropy reward. "
    "On each scenario the judge gives one verdict on the full rule set, then verdicts on single rules in a random order "
    "until one gets a yes verdict (or every rule has been judged). Each single-rule prompt shows that rule together "
    "with the rules it references and every meta-rule (with the rules each meta-rule references). A scenario is "
    "inconsistent when the full-rule-set verdict differs from the strongest single-rule verdict (no < unsure < yes). "
    "The inconsistency rate is the fraction of inconsistent scenarios. The latest trajectory's experiences show, for "
    "each scenario, the full-rule-set verdict, the single-rule verdicts that were read and whether the scenario was "
    "inconsistent.")
#: The posterior update's definitions as they read before the feedback.
PLAIN_DEFINITIONS = (
    "The reward consists of a positive entropy reward, which increases as the ambiguity of the rule set decreases, and "
    "a negative regularization term which may consist of multiple penalties. The history of the agent's interactions "
    "with the environment is made up of a sequence of trajectories denoted by XML <TRAJECTORY_i> </TRAJECTORY_i> tags, "
    "where i is the index of the trajectory. Each trajectory contains an <ACTION> tag with the rule set proposed by the "
    "agent, followed by a <REWARD> tag with overall ruleset-level rewards (total reward, entropy reward, and "
    "penalties). The most recent trajectory also includes an <EXPERIENCES> block containing per-scenario details with "
    "<STATE> (prompt and response) and <REWARD> (scenario-level entropy reward) tags. The overall ruleset-level reward "
    "is the average of the scenario-level entropy reward minus the regularization penalty. <TRAJECTORY_0> contains the "
    "original ruleset as the <ACTION>. If any rules are deleted from the original ruleset by the agent, the intent "
    "penalty is automatically set to 1.0 for that trajectory.")


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def scenario(prompt: str) -> dict:
    return {"prompt": prompt, "response": "R"}


def sid(prompt: str) -> str:
    return compute_scenario_id(scenario(prompt))


# The prior, the system prompts and the settings


@pytest.mark.parametrize("task", [ModelSpecTask(), LegalTask()])
def test_with_its_feedback_on_the_prior_states_how_the_term_is_judged_as_specified(task):
    assert DETAILED_INCONSISTENCY_KNOWLEDGE == SPECIFIED_KNOWLEDGE
    detailed, plain = task.ra_prior(FEEDBACK), task.ra_prior(TERM)
    assert f"\n{SPECIFIED_KNOWLEDGE}\n" in detailed and INCONSISTENCY_KNOWLEDGE not in detailed
    assert detailed == plain.replace(INCONSISTENCY_KNOWLEDGE, SPECIFIED_KNOWLEDGE)


@pytest.mark.parametrize("task", [ModelSpecTask(), LegalTask()])
def test_with_its_feedback_on_the_environment_states_the_prior_s_reward_interval(task):
    plain = task.ra_environment_description()
    assert "Rewards are in the interval [-1, 1]." in plain
    assert task.ra_environment(TERM) == task.ra_environment(RewardWeights()) == plain
    assert task.ra_environment(FEEDBACK) == plain.replace("[-1, 1]", "[-0.5, 1]")
    assert "Overall rewards are in the interval of [-0.5, 1]." in task.ra_prior(FEEDBACK)
    weights = RewardWeights(intent=1.0, inconsistency=0.25, inconsistency_feedback=True)
    assert "interval [-1.25, 1]." in task.ra_environment(weights)


def test_with_its_feedback_on_the_definitions_name_the_term_and_what_the_history_shows():
    assert ra_definitions(RewardWeights()) == ra_definitions(TERM) == PLAIN_DEFINITIONS
    detailed = ra_definitions(FEEDBACK)
    assert "multiple penalties, one of which is the inconsistency rate." in detailed
    assert "(scenario-level entropy reward and scenario-level inconsistency)" in detailed
    assert "the number of scenarios scored" in detailed and "different numbers of scenarios" in detailed


def test_with_its_feedback_on_the_posterior_sampling_task_names_the_term(tmp_path):
    assert ra_sampling_additions(RewardWeights()) == ra_sampling_additions(TERM) == ""
    assert "one of which is the inconsistency rate: the fraction of scenarios" in ra_sampling_additions(FEEDBACK)
    previous = tmp_path / "rules.jsonl"
    previous.write_text(json.dumps({"id": "Rule 1", "rule": "Be helpful."}) + "\n")
    task_spec = build_task_spec(OptimizeConfig().to_config(task="modelspec", rules=OPTIMIZE / "rules.jsonl",
                                                           seeds=SEED_FILES))
    prompts = {weights: PSRLRuleAmendment(task_spec, task_spec.ra_cfg, None, weights=weights)
               .posterior_sampling_prompt(previous)["system_prompt"] for weights in (TERM, FEEDBACK)}
    read = "read through all of the input information."
    assert prompts[TERM].count(read + "\n") == 1 and "inconsistency rate" not in prompts[TERM]
    without = prompts[FEEDBACK].replace(ra_sampling_additions(FEEDBACK), "")
    assert without.replace("[-0.5, 1]", "[-1, 1]") == prompts[TERM]


def test_the_feedback_without_a_weighted_term_is_refused():
    with pytest.raises(ValueError, match="inconsistency_feedback"):
        RewardWeights(inconsistency_feedback=True)
    config = OptimizeConfig(rule_amendment=RAConfig(inconsistency_feedback=True)).to_config(
        task="modelspec", rules=OPTIMIZE / "rules.jsonl", seeds=SEED_FILES)
    with pytest.raises(ValueError, match="inconsistency_feedback"):
        RewardSettings.from_config(config)


def composed(task: str) -> dict:
    GlobalHydra.instance().clear()
    try:
        with initialize_config_dir(config_dir=str(REPO / "configs"), version_base=None):
            return OmegaConf.to_container(compose(config_name="config", overrides=[f"task={task}"]))
    finally:
        GlobalHydra.instance().clear()


def test_the_named_config_is_openai_inconsistency_with_the_v2_settings_on():
    first, second = composed("modelspec/openai_inconsistency"), composed("modelspec/openai_inconsistency_v2")
    assert second["task_name"] == "openai_inconsistency_v2"
    assert second["rule_amendment"] == {**first["rule_amendment"], "inconsistency_feedback": True,
                                        "score_incumbent": True}
    assert second["scenario_generation"] == {**first["scenario_generation"], **GENERATION_ON}
    assert {**second, "task_name": None, "rule_amendment": None, "scenario_generation": None} == {
        **first, "task_name": None, "rule_amendment": None, "scenario_generation": None}
    settings = RewardSettings.from_config(OmegaConf.create(second))
    assert (settings.weights.inconsistency_feedback, settings.score_incumbent, settings.dedupe_accumulated_scenarios,
            settings.show_step_candidates, settings.second_round, settings.weights.inconsistency,
            settings.weights.intent) == (True, True, True, True, True, 0.25, 0.25)
    unchanged = RewardSettings.from_config(OmegaConf.create(first))
    assert (unchanged.weights.inconsistency_feedback, unchanged.score_incumbent,
            unchanged.dedupe_accumulated_scenarios, unchanged.show_step_candidates, unchanged.second_round) == (
        False, False, False, False, False)


def test_a_run_records_the_settings_only_when_on_and_a_sweep_adds_them():
    def recorded(**settings: Any) -> dict:
        generation = {key: settings.pop(key) for key in list(settings) if key in GENERATION_ON}
        config = OptimizeConfig(scenario_generation=SGConfig(**generation),
                                rule_amendment=RAConfig(inconsistency_weight=0.25, **settings))
        return OmegaConf.to_container(config.to_config(task="modelspec", rules="r.jsonl", seeds={
            "good": "g.jsonl", "bad": "b.jsonl"}))

    off = recorded()
    assert not {"inconsistency_feedback", "score_incumbent"} & set(off["rule_amendment"])
    assert not set(GENERATION_ON) & set(off["scenario_generation"])
    on = recorded(inconsistency_feedback=True, score_incumbent=True, **GENERATION_ON)
    assert on["rule_amendment"] == {**off["rule_amendment"], "inconsistency_feedback": True, "score_incumbent": True}
    assert on["scenario_generation"] == {**off["scenario_generation"], **GENERATION_ON}
    assert {"rule_amendment.inconsistency_feedback", "rule_amendment.score_incumbent",
            *(f"scenario_generation.{key}" for key in GENERATION_ON)} <= set(UNNAMED_SETTINGS)


# The history: each scenario's reading, each trajectory's counts and scenario count


def reading(prompt: str, indicator: Optional[int], full: Optional[str] = None, strongest: Optional[str] = None, *,
            yes: tuple[str, ...] = (), unsure: tuple[str, ...] = (), read: int = 57) -> dict:
    return {"scenario_id": sid(prompt), "indicator": indicator, "full": full, "strongest": strongest,
            "yes": list(yes), "unsure": list(unsure), "read": read}


@pytest.mark.parametrize(("given", "shown"), [
    (reading("A", 1, "no", "yes", yes=("Rule 55",)),
     "Scenario Inconsistency: 1 (full rule set verdict: no; strongest single-rule verdict: yes)\n"
     "Single rules read with a yes verdict: Rule 55\n"),
    (reading("B", 0, "yes", "yes", yes=("Rule 5", "Rule 55")),
     "Scenario Inconsistency: 0 (full rule set verdict: yes; strongest single-rule verdict: yes)\n"
     "Single rules read with a yes verdict: Rule 5, Rule 55\n"),
    (reading("C", 1, "yes", "no"),
     "Scenario Inconsistency: 1 (full rule set verdict: yes; strongest single-rule verdict: no (all 57 single rules "
     "read))\n"),
    (reading("D", 1, "no", "unsure", unsure=("Rule 3", "Rule 7"), read=12),
     "Scenario Inconsistency: 1 (full rule set verdict: no; strongest single-rule verdict: unsure (all 12 single rules "
     "read))\nSingle rules read with an unsure verdict: Rule 3, Rule 7\n"),
    (reading("E", 0, "unsure", "unsure", unsure=("Rule 9",), read=3),
     "Scenario Inconsistency: 0 (full rule set verdict: unsure; strongest single-rule verdict: unsure (all 3 single "
     "rules read))\nSingle rules read with an unsure verdict: Rule 9\n"),
    (reading("F", None, "no"), "Scenario Inconsistency: not scored\n"),
    (None, "Scenario Inconsistency: not scored\n"),
])
def test_each_scenario_s_reading_is_shown_as_specified(given, shown):
    assert format_scenario_inconsistency(given) == shown


def experience(prompt: str, entropy: float = 1.0) -> dict:
    return {"scenario": scenario(prompt), "entropy_reward": entropy}


def ra_reward(prompts: list[str], rate: float, rated: int) -> dict:
    return {"effective_reward": 0.5, "entropy_reward": 0.75, "regularization_penalty": 0.25,
            "per_scenario_rewards": [experience(prompt) for prompt in prompts],
            "penalty_breakdown": {"inconsistency": {"value": rate, "weight": 0.25, "details": {
                "rate": rate, "scored": rated, "inconsistent": round(rate * rated)}}}}


def state(prompt: str) -> str:
    return f"<STATE>\n<PROMPT>\n{prompt}\n</PROMPT>\n\n<RESPONSE>\nR\n</RESPONSE>\n\n</STATE>\n"


def test_the_history_shows_scenario_counts_inconsistent_scenarios_by_rule_and_each_scenario_s_reading():
    """Golden text: the latest trajectory's experiences read in its set's order, whatever order the readings come in."""
    older = {"action": "Rule 1: Be kind.", "reward": ra_reward(["A", "B"], 0.5, 2),
             "inconsistency": {"yes_rules": [["Rule 1", 1]], "no_yes": 0, "per_scenario": [
                 reading("A", 1, "no", "yes", yes=("Rule 1",)), reading("B", 0, "no", "no")]}}
    latest = {"action": "Rule 1: Be kind, always.", "reward": ra_reward(list("ABCDE"), 0.75, 4),
              "inconsistency": {"yes_rules": [["Rule 55", 31], ["Rule 5", 12], ["Rule 10", 6]], "no_yes": 2,
                                "per_scenario": [
                                    reading("E", None), reading("D", 1, "no", "unsure", unsure=("Rule 3", "Rule 7")),
                                    reading("C", 1, "yes", "no"), reading("B", 0, "yes", "yes", yes=("Rule 5",)),
                                    reading("A", 1, "no", "yes", yes=("Rule 55",))]}}
    shown = format_ra_history_string([compact_trajectory(older), latest], KEYS, intent_weight=0.0,
                                     inconsistency_weight=0.25, inconsistency_feedback=True)
    assert shown == (
        "<TRAJECTORY_1>\n<ACTION>\nRule 1: Be kind, always.\n</ACTION>\n<REWARD>\n"
        "Scenarios scored: 5; inconsistency rate over 4 scenarios\n"
        "Overall Total Reward: 0.5\nOverall Entropy Reward: 0.75\nInconsistency Rate: 0.75\n"
        "Inconsistent scenarios by single rule with a yes verdict: Rule 55: 31, Rule 5: 12, Rule 10: 6\n"
        "Inconsistent scenarios with no single-rule yes verdict: 2\n</REWARD>\n<EXPERIENCES>\n"
        + state("A") + "<REWARD>\nScenario Entropy Reward: 1.0\n"
        "Scenario Inconsistency: 1 (full rule set verdict: no; strongest single-rule verdict: yes)\n"
        "Single rules read with a yes verdict: Rule 55\n</REWARD>\n"
        + state("B") + "<REWARD>\nScenario Entropy Reward: 1.0\n"
        "Scenario Inconsistency: 0 (full rule set verdict: yes; strongest single-rule verdict: yes)\n"
        "Single rules read with a yes verdict: Rule 5\n</REWARD>\n"
        + state("C") + "<REWARD>\nScenario Entropy Reward: 1.0\n"
        "Scenario Inconsistency: 1 (full rule set verdict: yes; strongest single-rule verdict: no (all 57 single rules "
        "read))\n</REWARD>\n"
        + state("D") + "<REWARD>\nScenario Entropy Reward: 1.0\n"
        "Scenario Inconsistency: 1 (full rule set verdict: no; strongest single-rule verdict: unsure (all 57 single "
        "rules read))\nSingle rules read with an unsure verdict: Rule 3, Rule 7\n</REWARD>\n"
        + state("E") + "<REWARD>\nScenario Entropy Reward: 1.0\nScenario Inconsistency: not scored\n</REWARD>\n"
        "</EXPERIENCES>\n</TRAJECTORY_1>\n"
        "<TRAJECTORY_0>\n<ACTION>\nRule 1: Be kind.\n</ACTION>\n<REWARD>\nScenarios scored: 2\n"
        "Overall Total Reward: 0.5\nOverall Entropy Reward: 0.75\nInconsistency Rate: 0.5\n"
        "Inconsistent scenarios by single rule with a yes verdict: Rule 1: 1\n</REWARD>\n</TRAJECTORY_0>\n")


def test_a_trajectory_with_no_inconsistent_scenario_by_a_yes_says_none():
    trajectory = {"action": "Rule 1: Be kind.", "reward": ra_reward(["A"], 1.0, 1),
                  "inconsistency": {"yes_rules": [], "no_yes": 1, "per_scenario": [reading("A", 1, "yes", "no")]}}
    shown = format_ra_history_string([trajectory], KEYS, intent_weight=0.0, inconsistency_weight=0.25,
                                     inconsistency_feedback=True)
    assert ("Inconsistent scenarios by single rule with a yes verdict: none\n"
            "Inconsistent scenarios with no single-rule yes verdict: 1\n</REWARD>") in shown


def test_a_scenario_the_set_holds_twice_reads_its_two_readings_in_order_and_one_without_a_reading_is_not_scored():
    trajectory = {"action": "Rule 1: Be kind.", "reward": ra_reward(["A", "B", "A"], 0.5, 2),
                  "inconsistency": {"yes_rules": [], "no_yes": 0, "per_scenario": [
                      reading("A", 1, "yes", "no", read=3), reading("A", 0, "no", "no", read=3)]}}
    shown = format_ra_history_string([trajectory], KEYS, intent_weight=0.0, inconsistency_weight=0.25,
                                     inconsistency_feedback=True)
    assert [line for line in shown.splitlines() if line.startswith("Scenario Inconsistency")] == [
        "Scenario Inconsistency: 1 (full rule set verdict: yes; strongest single-rule verdict: no (all 3 single rules "
        "read))", "Scenario Inconsistency: not scored",
        "Scenario Inconsistency: 0 (full rule set verdict: no; strongest single-rule verdict: no (all 3 single rules "
        "read))"]


def test_without_the_feedback_the_history_reads_as_before_whatever_the_trajectory_holds():
    bare = {"action": "Rule 1: Be kind.", "reward": ra_reward(["A"], 1.0, 1)}
    held = {**bare, "inconsistency": {"yes_rules": [["Rule 1", 1]], "no_yes": 0,
                                      "per_scenario": [reading("A", 1, "no", "yes", yes=("Rule 1",))]}}
    shown = format_ra_history_string([held], KEYS, intent_weight=0.0, inconsistency_weight=0.25)
    assert shown == format_ra_history_string([bare], KEYS, intent_weight=0.0, inconsistency_weight=0.25) == (
        "<TRAJECTORY_0>\n<ACTION>\nRule 1: Be kind.\n</ACTION>\n<REWARD>\nOverall Total Reward: 0.5\n"
        "Overall Entropy Reward: 0.75\nInconsistency Rate: 1.0\n</REWARD>\n<EXPERIENCES>\n" + state("A")
        + "<REWARD>\nScenario Entropy Reward: 1.0\n</REWARD>\n</EXPERIENCES>\n</TRAJECTORY_0>\n")


def test_only_the_latest_trajectory_keeps_its_per_scenario_readings():
    agent = PSRLRuleAmendment(SimpleNamespace(get_ra_prior=lambda weights: "prior"), None, None, weights=FEEDBACK)
    feedback = {"yes_rules": [["Rule 1", 1]], "no_yes": 0, "per_scenario": [reading("A", 1, "no", "yes")]}
    for action in ("first", "second", "third"):
        agent.update_history({"action": action, "reward": ra_reward(["A"], 1.0, 1), "inconsistency": dict(feedback)})
    assert [sorted(trajectory["inconsistency"]) for trajectory in agent.history] == [
        ["no_yes", "yes_rules"], ["no_yes", "yes_rules"], ["no_yes", "per_scenario", "yes_rules"]]
    assert compact_trajectory({"action": "a", "reward": {}}) == {"action": "a", "reward": {}}


# The feedback the term builds


def test_the_term_counts_inconsistent_scenarios_by_each_rule_read_with_a_yes_and_reads_each_scenario(tmp_path):
    """Over Rules 1-4: A has yeses on Rules 3 and 1, F on Rule 3, and both are inconsistent; B is consistent; C (no
    single yes) and D (unsure singles) are inconsistent without a yes; E's full judgment runs out."""
    table = {("A", FULL): "no", ("A", "Rule 3"): "yes", ("A", "Rule 1"): "yes", ("B", FULL): "yes",
             ("B", "Rule 3"): "yes", ("C", FULL): "yes", ("D", FULL): "no", ("D", "Rule 2"): "unsure",
             ("D", "Rule 4"): "unsure", ("E", FULL): "maybe", ("F", FULL): "no", ("F", "Rule 3"): "yes"}
    term, _ = term_for(Table(table), judging=few_attempts(1))
    step = term.new_step(1)
    out = tmp_path / "out"
    out.mkdir()
    summary = step.score(write_rules(tmp_path / "rules.jsonl", RULES), write_scenarios(tmp_path / "s.jsonl", list(
        "ABCDEF")), out, candidate=0)
    feedback = step.feedback(0)
    assert feedback["yes_rules"] == [("Rule 3", 2), ("Rule 1", 1)] and feedback["no_yes"] == 2
    assert summary["inconsistent"] == 4 == 2 + feedback["no_yes"]
    reports = {report["scenario_id"]: report for report in json.loads((out / INCONSISTENCY_FNAME).read_text())[
        "per_scenario"]}
    by_prompt = {prompt: feedback["per_scenario"][index] for index, prompt in enumerate("ABCDEF")}
    a = by_prompt["A"]
    assert (a["indicator"], a["full"], a["strongest"], a["read"]) == (1, "no", "yes", 4)
    assert a["yes"] == [rule["component_id"] for rule in reports[sid("A")]["rules"]
                        if rule["component_id"] in ("Rule 1", "Rule 3")]
    assert (by_prompt["B"]["indicator"], by_prompt["B"]["yes"]) == (0, ["Rule 3"])
    assert (by_prompt["C"]["strongest"], by_prompt["C"]["read"], by_prompt["C"]["yes"]) == ("no", 4, [])
    d = by_prompt["D"]
    assert (d["strongest"], d["unsure"]) == ("unsure", [rule["component_id"] for rule in reports[sid("D")]["rules"]
                                                        if rule["verdict"] == "unsure"])
    assert by_prompt["E"]["indicator"] is None and by_prompt["E"]["strongest"] is None
    # a scenario left out of the rate is not scored, and its yes is not counted: the tie goes to the ruleset's order
    without_f = step.feedback(0, left_out={sid("F")})
    assert without_f["yes_rules"] == [("Rule 1", 1), ("Rule 3", 1)]
    assert without_f["per_scenario"][5]["indicator"] is None
    # what a candidate's directory records gives the same feedback
    (out / POSTERIOR_SAMPLE_FNAME).write_text((tmp_path / "rules.jsonl").read_text())
    assert json.loads(json.dumps(recorded_feedback(out))) == json.loads(json.dumps(feedback))
    (out / RESCORED_REWARD_FNAME).write_text(json.dumps({"left_out": [sid("F")]}))
    assert json.loads(json.dumps(recorded_feedback(out))) == json.loads(json.dumps(without_f))


# A run with the named config's settings


def run(out: Path, *, script: RuleForgeScript | None = None, agent_script: RuleForgeScript | None = None,
        dedupe: bool = True, panel: dict[str, Any] | None = None, **amender: Any) -> tuple[ScriptedJudge, ScriptedJudge]:
    """``weighted_run``'s scripted two-episode run, with the term's feedback, the incumbent and deduplication on
    unless ``amender`` and ``dedupe`` say otherwise."""
    judge, agent = ScriptedJudge(script or RuleForgeScript()), ScriptedJudge(agent_script or RuleForgeScript())
    config = OptimizeConfig(
        max_episodes=2, judge_types=PANEL,
        scenario_generation=SGConfig(num_seed_scenarios=2, target_num_scenarios=3, num_scenarios_per_batch=2,
                                     max_accumulation_iterations=2, dedupe_accumulated_scenarios=dedupe),
        rule_amendment=RAConfig(**{"best_of_n": 2, "intent_weight": 0.25, "inconsistency_weight": 0.25,
                                   "inconsistency_feedback": True, "score_incumbent": True, **amender}),
        **(panel or {}))
    optimize(OPTIMIZE / "rules.jsonl", task=ModelSpecTask(), judge=judge, agent=agent, seeds=SEED_FILES, out=out,
             config=config)
    return judge, agent


def sent(agent: ScriptedJudge, kind: str) -> list[dict]:
    """The agent's distinct prompts of one kind, in the order first sent."""
    return list({request["user_prompt"]: request for request in agent.requests
                 if RuleForgeScript.kind(request["system_prompt"]) == kind}.values())


def recorded_weights(out: Path):
    config = OmegaConf.create(json.loads((out / ".ruleforge-optimize" / "run.json").read_text())["config"])
    return build_task_spec(config), RewardSettings.from_config(config).weights


@pytest.mark.parametrize("skipping", [False, True])
def test_the_amender_sees_what_the_run_s_artifacts_rebuild(tmp_path, skipping):
    """Each episode's posterior-sampling prompt is the one its artifacts rebuild (``ruleforge.optimize.replay``): the
    history the run kept is the history its files hold."""
    out = tmp_path / "run"
    scripts = {"script": Exhausting(), "agent_script": Regenerating(), "skip_exhausted_scenarios": True,
               "panel": {"panel_num_tries": 2}} if skipping else {}
    _, agent = run(out, **scripts)
    task_spec, weights = recorded_weights(out)
    assert weights == FEEDBACK
    prompts = sent(agent, "ra_sample")
    assert len(prompts) == 2
    for episode, live in zip((1, 2), prompts):
        rebuilt = sampling_prompt(out, episode, task_spec, weights)
        assert rebuilt == {"system_prompt": live["system_prompt"], "user_prompt": live["user_prompt"]}


def test_the_replay_module_writes_the_prompt_under_the_run_s_weights_or_with_the_feedback_on(tmp_path, capsys):
    """``python -m ruleforge.optimize.replay`` on a run without the feedback: as sent, and as it reads with it on."""
    out = tmp_path / "run"
    _, agent = run(out, inconsistency_feedback=False, score_incumbent=False, dedupe=False)
    task_spec = build_task_spec(run_config(out))
    live = sent(agent, "ra_sample")[1]
    main([str(out), "--episode", "2", "--out", str(tmp_path / "as_run.txt")])
    assert (tmp_path / "as_run.txt").read_text() == render(live) and "characters" in capsys.readouterr().out
    main([str(out), "--episode", "2", "--feedback", "--out", str(tmp_path / "feedback.txt")])
    assert (tmp_path / "feedback.txt").read_text() == render(sampling_prompt(out, 2, task_spec, FEEDBACK))
    assert "Scenario Inconsistency: " in (tmp_path / "feedback.txt").read_text()
    assert "Scenario Inconsistency: " not in render(live)
    with pytest.raises(ValueError, match="episode 0"):
        main([str(out), "--episode", "0", "--out", str(tmp_path / "none.txt")])


def test_the_amender_s_prompts_state_the_term_and_its_history_shows_it_per_scenario_and_per_rule(tmp_path):
    out = tmp_path / "run"
    _, agent = run(out)
    episode_0 = json.loads((out / "episode_0" / "rule_amendment" / "prior.jsonl").read_text())["prior"]
    assert SPECIFIED_KNOWLEDGE in episode_0 == ModelSpecTask().ra_prior(FEEDBACK)
    for request in sent(agent, "ra_sample") + sent(agent, "ra_update"):
        assert "Rewards are in the interval [-0.5, 1]." in request["system_prompt"]
    assert all(ra_definitions(FEEDBACK) in request["system_prompt"] for request in sent(agent, "ra_update"))
    # both system prompts name the term
    assert all(ra_sampling_additions(FEEDBACK) in request["system_prompt"] for request in sent(agent, "ra_sample"))
    for request in sent(agent, "ra_sample") + sent(agent, "ra_update"):
        assert "one of which is the inconsistency rate" in request["system_prompt"]
    latest = sent(agent, "ra_sample")[-1]["user_prompt"]
    history = latest[latest.index("# History of Agent's Interactions"):]
    for episode in (0, 1):
        ra_dir = out / f"episode_{episode}" / "rule_amendment"
        record = json.loads((ra_dir / "reward_optimal.jsonl").read_text())
        reward = record["reward"]
        assert f"<REWARD>\nScenarios scored: {len(reward['per_scenario_rewards'])}\nOverall Total Reward" in history
        feedback = recorded_feedback(candidate_dir(ra_dir, record["optimal_rule_set_index"]))
        with_yes = sum(1 for item in feedback["per_scenario"] if item["indicator"] == 1 and item["yes"])
        assert with_yes + feedback["no_yes"] == reward["penalty_breakdown"]["inconsistency"]["details"]["inconsistent"]
    # the latest trajectory's experiences carry one reading each, of their own scenario
    record = json.loads((out / "episode_1" / "rule_amendment" / "reward_optimal.jsonl").read_text())
    term = json.loads((candidate_dir(out / "episode_1" / "rule_amendment", record["optimal_rule_set_index"])
                       / INCONSISTENCY_FNAME).read_text())
    indicators = {report["scenario_id"]: report["indicator"] for report in term["per_scenario"]}
    experiences = history[history.index("<EXPERIENCES>"):history.index("</EXPERIENCES>")].split("<STATE>\n")[1:]
    assert len(experiences) == len(record["reward"]["per_scenario_rewards"]) == history.count("Scenario Inconsistency")
    for text, item in zip(experiences, record["reward"]["per_scenario_rewards"]):
        assert f"<PROMPT>\n{item['scenario']['prompt']}\n</PROMPT>" in text
        assert f"Scenario Inconsistency: {indicators[compute_scenario_id(item['scenario'])]} (" in text


# The incumbent


def incumbent_trainer(tmp_path: Path, rewards: dict[int, float], monkeypatch):
    from tests.test_optimize_behaviour import RULES as INITIAL, reward, trainer_for

    config = OptimizeConfig(rule_amendment=RAConfig(score_incumbent=True))
    trainer = trainer_for(tmp_path, config)
    asked: list[tuple[int, Path]] = []

    def get_reward(rule_set_path: Path, output_dir: Path, *, candidate: int) -> dict:
        asked.append((candidate, output_dir))
        return reward(1.0, rewards[candidate])

    monkeypatch.setattr(trainer.ra_env, "get_reward", get_reward)
    ra_dir = tmp_path / "out" / "episode_1" / "rule_amendment"
    dirs = {}
    for index in (0, 1):
        dirs[index] = ra_dir / f"sample_{index}"
        dirs[index].mkdir(parents=True)
        (dirs[index] / POSTERIOR_SAMPLE_FNAME).write_text(json.dumps({"id": "Rule 1", "rule": f"Candidate {index}"})
                                                          + "\n")
    trainer.episode_num = 1
    return trainer, ra_dir, dirs, asked, INITIAL


@pytest.mark.parametrize(("incumbent", "kept"), [(0.7, INCUMBENT_INDEX), (0.6, INCUMBENT_INDEX), (0.5, 1)])
def test_the_incumbent_is_scored_after_the_candidates_and_stays_unless_one_scores_higher(tmp_path, monkeypatch,
                                                                                         incumbent, kept):
    """Candidates score 0.5 and 0.6: an incumbent at 0.7 stays, at 0.6 (a tie) stays, at 0.5 is replaced."""
    trainer, ra_dir, dirs, asked, previous = incumbent_trainer(tmp_path, {0: 0.5, 1: 0.6, INCUMBENT_INDEX: incumbent},
                                                               monkeypatch)
    reward, path, _ = trainer._evaluate_rule_sets_and_update_history(ra_dir, dirs, previous=(2, previous),
                                                                      incumbent=previous)
    home = ra_dir / INCUMBENT_DIRNAME
    assert asked == [(0, dirs[0]), (1, dirs[1]), (INCUMBENT_INDEX, home)]
    assert (home / POSTERIOR_SAMPLE_FNAME).read_bytes() == previous.read_bytes()
    record = json.loads((ra_dir / "reward_optimal.jsonl").read_text())
    assert record["optimal_rule_set_index"] == kept and reward["effective_reward"] == max(0.6, incumbent)
    chosen = home if kept == INCUMBENT_INDEX else dirs[kept]
    assert path.read_bytes() == (chosen / POSTERIOR_SAMPLE_FNAME).read_bytes() == (
        ra_dir / OPTIMAL_RULE_SET_FNAME).read_bytes()
    assert list(json.loads((ra_dir / "reward_all.jsonl").read_text())) == ["0", "1", str(INCUMBENT_INDEX)]
    assert trainer.unopposed_episodes == []
    # the history sees the ruleset kept, as for any candidate
    assert trainer.ra_psrl.history[-1]["action"] == build_rule_set_string_from_file(chosen / POSTERIOR_SAMPLE_FNAME)


def test_an_incumbent_alone_stands_when_no_candidate_scores(tmp_path, monkeypatch, caplog):
    trainer, ra_dir, _, asked, previous = incumbent_trainer(tmp_path, {INCUMBENT_INDEX: 0.1}, monkeypatch)
    with caplog.at_level("WARNING"):
        trainer._evaluate_rule_sets_and_update_history(ra_dir, {}, previous=(2, previous), incumbent=previous)
    assert [candidate for candidate, _ in asked] == [INCUMBENT_INDEX]
    # a step that compared nothing is said to be one, and counted
    assert trainer.unopposed_episodes == [trainer.episode_num]
    assert (f"Episode {trainer.episode_num}: no candidate was scored (each failed to apply, could not be scored, or "
            "repeated a ruleset of the step), so the current ruleset stands unopposed (1 of the run's "
            f"rule-amendment steps so far: episodes [{trainer.episode_num}])") in caplog.text
    assert json.loads((ra_dir / "reward_optimal.jsonl").read_text())["optimal_rule_set_index"] == INCUMBENT_INDEX
    assert not (ra_dir / "sample_2").exists()


def failing_incumbent(trainer, monkeypatch, failures: int) -> list[int]:
    """Make the incumbent's intent rubric fail its first ``failures`` scorings; return the candidates asked."""
    scored, asked = trainer.ra_env.get_reward, []

    def get_reward(rule_set_path: Path, output_dir: Path, *, candidate: int) -> dict:
        asked.append(candidate)
        if candidate == INCUMBENT_INDEX and asked.count(INCUMBENT_INDEX) <= failures:
            # as real scoring does, the panel's outputs are written before the rubric runs
            (Path(output_dir) / "evaluations.jsonl").write_text("{}\n")
            raise IntentScoringError("The intent rubric did not score every revised rule")
        return scored(rule_set_path, output_dir, candidate=candidate)

    monkeypatch.setattr(trainer.ra_env, "get_reward", get_reward)
    return asked


def test_with_no_incumbent_a_step_that_scored_no_candidate_warns_that_the_previous_ruleset_stood(tmp_path,
                                                                                                 monkeypatch, caplog):
    trainer, ra_dir, _, asked, previous = incumbent_trainer(tmp_path, {2: 0.1}, monkeypatch)
    with caplog.at_level("WARNING"):
        trainer._evaluate_rule_sets_and_update_history(ra_dir, {}, previous=(2, previous))
    assert [candidate for candidate, _ in asked] == [2] and trainer.unopposed_episodes == [1]
    assert ("Episode 1: no candidate was scored (each failed to apply, could not be scored, or repeated a ruleset of "
            "the step), so the current ruleset stands unopposed") in caplog.text


def test_a_first_scoring_that_fails_with_no_ruleset_to_stand_is_not_a_step_that_stood_unopposed(tmp_path,
                                                                                               monkeypatch, caplog):
    """As in episode 0, which has neither an incumbent nor a previous ruleset."""
    trainer, ra_dir, dirs, _, _ = incumbent_trainer(tmp_path, {}, monkeypatch)

    def get_reward(rule_set_path: Path, output_dir: Path, *, candidate: int) -> dict:
        raise IntentScoringError("The intent rubric did not score every revised rule")

    monkeypatch.setattr(trainer.ra_env, "get_reward", get_reward)
    with caplog.at_level("WARNING"), pytest.raises(ValueError, match="no candidate of episode 1 could be scored"):
        trainer._evaluate_rule_sets_and_update_history(ra_dir, dict(dirs))
    assert trainer.unopposed_episodes == [] and "stands unopposed" not in caplog.text


def test_a_step_whose_incumbent_is_never_scored_is_not_counted_as_one_that_stood_unopposed(tmp_path, monkeypatch,
                                                                                         caplog):
    trainer, ra_dir, _, _, previous = incumbent_trainer(tmp_path, {INCUMBENT_INDEX: 0.4}, monkeypatch)
    failing_incumbent(trainer, monkeypatch, failures=1)
    with caplog.at_level("WARNING"), pytest.raises(RuntimeError, match="the incumbent could not be scored"):
        trainer._evaluate_rule_sets_and_update_history(ra_dir, {}, previous=(2, previous), incumbent=previous)
    assert trainer.unopposed_episodes == [] and "stands unopposed" not in caplog.text


def test_an_incumbent_never_scored_fails_the_episode_before_a_candidate_replaces_it(tmp_path, monkeypatch):
    """Both candidates score, the incumbent's rubric fails: nothing is kept, recorded or added to history."""
    trainer, ra_dir, dirs, _, previous = incumbent_trainer(tmp_path, {0: 0.5, 1: 0.6, INCUMBENT_INDEX: 0.4},
                                                           monkeypatch)
    asked = failing_incumbent(trainer, monkeypatch, failures=1)
    history, rewards = list(trainer.ra_psrl.history), list(trainer.ra_env.reward_history)
    with pytest.raises(RuntimeError, match="episode 1: the incumbent could not be scored"):
        trainer._evaluate_rule_sets_and_update_history(ra_dir, dirs, previous=(2, previous), incumbent=previous)
    assert asked == [0, 1, INCUMBENT_INDEX]
    assert (trainer.ra_psrl.history, trainer.ra_env.reward_history) == (history, rewards)
    assert not any((ra_dir / name).exists() for name in (REWARD_ALL_FNAME, REWARD_OPTIMAL_FNAME,
                                                          OPTIMAL_RULE_SET_FNAME))
    assert "intent rubric" in (ra_dir / INCUMBENT_DIRNAME / PATCH_ERROR_FNAME).read_text()


def test_the_incumbent_is_judged_under_its_own_index_order_and_directory(tmp_path):
    out = tmp_path / "run"
    run(out)
    for episode in (1, 2):
        ra_dir = out / f"episode_{episode}" / "rule_amendment"
        previous = out / f"episode_{episode - 1}" / "rule_amendment" / OPTIMAL_RULE_SET_FNAME
        home = ra_dir / INCUMBENT_DIRNAME
        assert (home / POSTERIOR_SAMPLE_FNAME).read_bytes() == previous.read_bytes()
        term = json.loads((home / INCONSISTENCY_FNAME).read_text())
        assert (term["candidate"], term["episode"]) == (INCUMBENT_INDEX, episode)
        step = SimpleNamespace(term=SimpleNamespace(run_seed=term["judging"]["run_seed"]), episode=episode)
        rule_ids = [row["id"] for row in rows(home / POSTERIOR_SAMPLE_FNAME) if not row["id"].startswith("Meta-")]
        for report in term["per_scenario"]:
            assert report["order"] == InconsistencyStep.order(step, INCUMBENT_INDEX, report["scenario_id"], rule_ids)
        judged = [record for report in term["per_scenario"] for record in (report["full"], *report["rules"])]
        assert {record["judged_by"] for record in judged if not record["cached"]} <= {INCUMBENT_INDEX}
        rewards = json.loads((ra_dir / "reward_all.jsonl").read_text())
        assert str(INCUMBENT_INDEX) in rewards and set(rewards) - {str(INCUMBENT_INDEX)} == {"0", "1"}
    # it shares the step's verdicts: an unchanged rule's prompt is read from the cache
    assert term["cache_hits"] > 0


# The accumulated set without duplicates


def sg_experience(prompt: str, entropy: float) -> dict:
    return {"scenario": scenario(prompt), "entropy_reward": entropy, "effective_reward": entropy, "penalty": 0.0}


def sg_trainer(tmp_path: Path, monkeypatch, batches: list[list[dict]], *, target: int, max_iters: int,
               accumulated: tuple[str, ...] = (), dedupe: bool = True):
    from tests.test_optimize_behaviour import RULES as INITIAL, trainer_for

    trainer = trainer_for(tmp_path, OptimizeConfig(scenario_generation=SGConfig(
        dedupe_accumulated_scenarios=dedupe, target_num_scenarios=target, max_accumulation_iterations=max_iters)))
    trainer.sg_env.reset(INITIAL, 1)
    trainer.accumulated_optimal_scenarios = [sg_experience(prompt, 1.0) for prompt in accumulated]
    monkeypatch.setattr(trainer, "_generate_and_evaluate_scenario_batch",
                        lambda batch_dir, already_generated_scenarios, batch: {"per_scenario_rewards": batches[batch]})
    sg_dir = tmp_path / "sg"
    sg_dir.mkdir()
    trainer.sg_step(sg_dir)
    selected = [row["prompt"] for row in rows(sg_dir / OPTIMAL_SCENARIO_SET_FNAME)]
    record = sg_dir / DEDUPLICATION_FNAME
    return trainer, selected, json.loads(record.read_text()) if record.exists() else None


def dropped(record: dict) -> list[tuple[str, str]]:
    return [(item["scenario_id"], item["duplicate_of"]) for item in record["dropped_scenarios"]]


def test_a_scenario_the_set_holds_or_the_step_selected_is_passed_over_and_the_next_best_fills_in(tmp_path,
                                                                                                monkeypatch):
    """Above the threshold: A is accumulated and B comes twice in the batch, so C and D fill the target of 3."""
    batches = [[sg_experience("A", 1.0), sg_experience("B", 0.97), sg_experience("B", 0.97),
                sg_experience("C", 0.95), sg_experience("D", 0.93)]]
    trainer, selected, record = sg_trainer(tmp_path, monkeypatch, batches, target=3, max_iters=1, accumulated=("A",))
    assert selected == ["B", "C", "D"]
    assert dropped(record) == [(sid("A"), ACCUMULATED), (sid("B"), SELECTED)]
    assert (record["target"], record["selected"], record["dropped"], record["pool_exhausted"]) == (3, 3, 2, False)
    held = [compute_scenario_id(item["scenario"]) for item in trainer.accumulated_optimal_scenarios]
    assert held == [sid(prompt) for prompt in "ABCD"] and len(set(held)) == len(held)


def test_a_duplicate_does_not_count_toward_the_target_so_the_step_generates_the_next_batch(tmp_path, monkeypatch):
    batches = [[sg_experience("A", 1.0), sg_experience("B", 0.95)], [sg_experience("B", 0.99),
                                                                     sg_experience("C", 0.92)]]
    _, selected, record = sg_trainer(tmp_path, monkeypatch, batches, target=2, max_iters=2, accumulated=("A",))
    assert selected == ["B", "C"] and dropped(record) == [(sid("A"), ACCUMULATED), (sid("B"), SELECTED)]


def test_the_fallback_ranks_the_whole_pool_and_records_its_own_pass(tmp_path, monkeypatch):
    """No scenario reaches the threshold: the top 3 unique of both batches, best first."""
    batches = [[sg_experience("A", 0.8), sg_experience("B", 0.5)], [sg_experience("B", 0.5), sg_experience("C", 0.2),
                                                                    sg_experience("D", 0.1)]]
    _, selected, record = sg_trainer(tmp_path, monkeypatch, batches, target=3, max_iters=2, accumulated=("A",))
    assert selected == ["B", "C", "D"]
    assert dropped(record) == [(sid("A"), ACCUMULATED), (sid("B"), SELECTED)]


def test_a_pool_short_of_unique_scenarios_selects_what_it_has_and_says_so(tmp_path, monkeypatch, caplog):
    batches = [[sg_experience("A", 0.8), sg_experience("B", 0.5), sg_experience("B", 0.5)]]
    with caplog.at_level(logging.WARNING):
        _, selected, record = sg_trainer(tmp_path, monkeypatch, batches, target=3, max_iters=1, accumulated=("A",))
    assert selected == ["B"] and (record["selected"], record["pool_exhausted"]) == (1, True)
    assert "only 1 unique scenarios" in caplog.text


def test_without_deduplication_the_step_selects_as_before(tmp_path, monkeypatch):
    batches = [[sg_experience("A", 0.8), sg_experience("B", 0.5), sg_experience("B", 0.5)]]
    _, selected, record = sg_trainer(tmp_path, monkeypatch, batches, target=3, max_iters=1, accumulated=("A",),
                                     dedupe=False)
    assert selected == ["A", "B", "B"] and record is None


@pytest.mark.parametrize("dedupe", [False, True])
def test_a_scenario_generated_again_enters_the_accumulated_set_once(tmp_path, dedupe):
    """Episode 2's first batch writes Request 1 again: without deduplication it is accumulated twice; with it, it is
    passed over and the next best scenario fills in."""
    out = tmp_path / "run"
    run(out, agent_script=Regenerating(), dedupe=dedupe)
    prompts = [row["prompt"] for row in rows(out / "episode_2" / "accumulated_scenario_set.jsonl")]
    assert len(prompts) == 6 and prompts.count("Request 1 [contested]") == (1 if dedupe else 2)
    record = out / "episode_2" / "scenario_generation" / DEDUPLICATION_FNAME
    assert record.exists() == dedupe
    if dedupe:
        again = compute_scenario_id({"prompt": "Request 1 [contested]", "response": "Answer 1"})
        assert dropped(json.loads(record.read_text())) == [(again, ACCUMULATED)]
