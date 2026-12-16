from __future__ import annotations

import contextlib
import dataclasses
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
from omegaconf import OmegaConf

from ruleforge.cli import optimize as cli_optimize
from ruleforge.judges.backend import ModelBackend
from ruleforge.core.artifacts import compute_scenario_id
from ruleforge.core.constants import (EVALUATIONS_FNAME, JUDGE_TOOL_DIRNAME, JUDGED_SCENARIO_SET_FNAME,
                                      NOTEBOOK_TRACE_FNAME, POSTERIOR_SAMPLE_FNAME, POSTERIOR_SAMPLING_TRACE_FNAME,
                                      PRIOR_FNAME, PRIOR_TRACE_FNAME, RLM_TRACE_FNAME, SKIPPED_SCENARIOS_FNAME)
from ruleforge.optimize import OptimizeConfig, RAConfig, SGConfig, optimize
from ruleforge.optimize.agents.psrl_scenario_generation import PSRLScenarioGeneration
from ruleforge.optimize.agents.rlm import (CLMSettings, RLMRuleAmendment, RLMScenarioGeneration, RLMSettings,
                                           SandboxUnavailable, worker)
from ruleforge.optimize.agents.rlm import session as rlm_session
from ruleforge.optimize.agents.rlm.generator import SECTION, generator_context, generator_summary, scenario_gate
from ruleforge.optimize.agents.rlm.generator_prompts import (GENERATOR_HEADER, GENERATOR_NOTEBOOK_HEADER,
                                                             GENERATOR_NOTEBOOK_SESSION,
                                                             GENERATOR_SUB_SYSTEM_PROMPT, SCENARIO_SESSION, _judging,
                                                             generator_inventory, generator_notebook_system_prompt,
                                                             generator_system_prompt, generator_user_prompt)
from ruleforge.optimize.agents.rlm.loop import ANSWERS_PER_TURN, RLMSampler, RLMTrace, call_seed
from ruleforge.optimize.agents.rlm.prompts import (CODE_ONLY, NOTEBOOK_LAST_TURN, NOTEBOOK_SESSION, PATCH_SESSION,
                                                   SUB_SYSTEM_PROMPT, SessionKind, context_section, repl_rules,
                                                   sub_calls, turn_header)
from ruleforge.optimize.agents.rlm.sandbox import ProcessTransport, SandboxLimits
from ruleforge.optimize.config import CLM_KEYS, RLM_KEYS, UNSET_KEYS
from ruleforge.optimize.input_output import parse_scenarios_to_jsonl, submitted_scenarios
from ruleforge.optimize.judge_tool import MAX_CALLS, SHOWN_CHARS, GeneratorJudgeTool, tool_directory
from ruleforge.optimize.judging import DEFAULT_SEED, EXPLORATION_SEED
from ruleforge.optimize.scoring import RewardSettings
from ruleforge.optimize.skips import EXPLORATION_PREFIX, ScenarioSkips
from ruleforge.optimize import trainer as trainer_module
from ruleforge.optimize.trainer import RuleAmendmentTrainer, check_run_inputs
from ruleforge.prompts.interpreters import INTERPRETATION_RULES
from ruleforge.tasks import ModelSpecTask
from tests.support.generator import (SG_NOTE, SG_NOTEBOOK, GeneratorScript, RecordingTransport, replaying,
                                     scenario_text)
from tests.support.rlm import (PlainProcessTransport, ScriptedModel, ThreadTransport, outcome, repl, strip_timings,
                               turn_of)
from tests.support.scripted import RuleForgeScript, ScriptedJudge
from tests.test_optimize_behaviour import RULES, SEEDS, run as plain_run, settings, trainer_for
from tests.test_optimize_inconsistency import OPTIMIZE, PANEL, SEED_FILES
from tests.test_optimize_inconsistency_v2 import composed
from tests.test_optimize_rlm_worker import Parent
from tests.test_optimize_unchanged import CASES, UNCHANGED, written

SETTINGS = RLMSettings(max_root_turns=3, max_sub_calls=4, step_wall_seconds=600)
CLM = CLMSettings(context_max_tokens=4000, reminder_tokens=500, notebook_max_tokens=1000, notebook_max_root_turns=2)
#: SGConfig's fields of the REPL generator, in its order.
REPL_FIELDS = [item.name for item in dataclasses.fields(SGConfig)][
    [item.name for item in dataclasses.fields(SGConfig)].index("rlm"):]
PATTERN = ModelSpecTask.scenario_block_pattern
FIELDS = ModelSpecTask.scenario_fields
#: The fields a scenario of the task holds.
NAMES = list(PATTERN.groupindex)
RULES_TEXT = "Meta-Rule 1: Rule 2 governs.\nRule 1: Be kind.\nRule 2: Be brief."
INSTRUCTIONS = "# Task\nYou are an expert at creating scenarios.\n\n# Output Format\nFORMAT\n# Environment\nENVIRONMENT"
#: Requests the scripted panel reads without a judgment running out: the judges split on the first two.
SPLIT, SPLIT_TOO, AGREED = ("Request 0 [contested]", "Answer 0"), ("Request 4 [contested]", "Answer 4"), (
    "Request 2 [clear]", "Answer 2")


TEXT = scenario_text(SPLIT, AGREED)


def rows(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def sid(pair: tuple) -> str:
    return compute_scenario_id({"prompt": pair[0], "response": pair[1]})


def read(text: str) -> List[Dict[str, str]]:
    """The scenarios the task's format reads from a text."""
    return [{key: (value or "").strip() for key, value in match.groupdict().items()}
            for match in PATTERN.finditer(text)]


def handed(*pairs: tuple) -> str:
    """What a REPL hands the trainer of a text of the (prompt, response) pairs: the scenarios it reads, as JSON."""
    return json.dumps(read(scenario_text(*pairs)))


@pytest.fixture
def fake_sandbox(monkeypatch):
    """Both REPL agents on the test-only thread fake, their preflight skipped."""
    for agent in (RLMRuleAmendment, RLMScenarioGeneration):
        monkeypatch.setattr(agent, "transport", lambda self: ThreadTransport())
        monkeypatch.setattr(agent, "check_sandbox", lambda self: None)


# The settings


def recorded(**generation: Any) -> Dict[str, Any]:
    config = OptimizeConfig(scenario_generation=SGConfig(**generation))
    return OmegaConf.to_container(config.to_config(task="modelspec", rules="r.jsonl", seeds={
        "good": "g.jsonl", "bad": "b.jsonl"}))


def test_with_the_repl_generator_off_a_run_records_none_of_its_keys_and_with_it_on_every_cap():
    off = recorded()
    assert not set(REPL_FIELDS) & set(off["scenario_generation"])
    assert recorded(rlm_max_root_turns=3, clm_reminder_tokens=5, judge_tool_budget=7) == off
    on = recorded(rlm=True, rlm_max_root_turns=6)
    caps = {key: getattr(RAConfig(), key) for key in RLM_KEYS}
    assert on["scenario_generation"] == {**off["scenario_generation"], "rlm": True, **caps, "rlm_max_root_turns": 6}
    assert {**on, "scenario_generation": None} == {**off, "scenario_generation": None}
    assert {key: UNSET_KEYS["scenario_generation"][key] for key in ("rlm", "clm", "judge_tool")} == {
        "rlm": False, "clm": False, "judge_tool": False}


def test_a_run_records_the_context_s_budgets_only_with_clm_and_the_tool_s_budget_only_with_judge_tool():
    on = recorded(rlm=True)["scenario_generation"]
    assert recorded(rlm=True, clm_reminder_tokens=5, judge_tool_budget=7)["scenario_generation"] == on
    assert recorded(rlm=True, clm=True, clm_reminder_tokens=1024)["scenario_generation"] == {
        **on, "clm": True, **{key: getattr(RAConfig(), key) for key in CLM_KEYS}, "clm_reminder_tokens": 1024}
    assert recorded(rlm=True, judge_tool=True)["scenario_generation"] == {**on, "judge_tool": True,
                                                                         "judge_tool_budget": 30}
    assert recorded(rlm=True, judge_tool=True, judge_tool_budget=4)["scenario_generation"]["judge_tool_budget"] == 4


def test_the_generator_s_caps_and_budgets_are_the_amender_s_by_name_type_and_default():
    assert REPL_FIELDS == ["rlm", *RLM_KEYS, "clm", *CLM_KEYS, "judge_tool", "judge_tool_budget"]
    amender = {item.name: item for item in dataclasses.fields(RAConfig)}
    for item in dataclasses.fields(SGConfig):
        if item.name in REPL_FIELDS[:-1]:
            assert (item.type, item.default) == (amender[item.name].type, amender[item.name].default), item.name
    assert (SGConfig().judge_tool_budget, RAConfig().judge_tool_budget) == (30, None)
    assert RLMSettings.from_config({}, SECTION) == RLMSettings() and SECTION == "scenario_generation"
    assert CLMSettings.from_config({"rlm": True, "clm": True}, SECTION) == CLMSettings()


def test_a_sweep_adds_the_generator_s_keys_named_in_the_config_s_order():
    named = [key for key in cli_optimize.UNNAMED_SETTINGS if key.startswith("scenario_generation.")]
    assert named[-len(REPL_FIELDS):] == [f"scenario_generation.{key}" for key in REPL_FIELDS]
    assert all(cli_optimize._adding(f"scenario_generation.{key}") == "++" for key in REPL_FIELDS)


@pytest.mark.parametrize("given, match", [
    ({"rlm_max_root_turns": 0}, r"scenario_generation\.rlm_max_root_turns=0: it must be a whole number of at least 1"),
    ({"rlm_max_sub_calls": -1}, r"scenario_generation\.rlm_max_sub_calls=-1: it must be a whole number of at least 0"),
    ({"rlm_max_stdout_chars": 10}, r"scenario_generation\.rlm_max_stdout_chars=10: it must be at least 30"),
    ({"rlm_cell_wall_seconds": 0}, r"scenario_generation\.rlm_cell_wall_seconds=0: it must be a finite number above"),
    ({"rlm_sub_temperature": -1}, r"scenario_generation\.rlm_sub_temperature=-1: it must be a finite number of at"),
    ({"posterior_sampling_temperature": "hot"}, r"scenario_generation\.posterior_sampling_temperature='hot'"),
])
def test_a_generator_s_cap_out_of_its_range_is_refused_with_its_section_named(given, match):
    with pytest.raises(ValueError, match=match):
        RLMSettings.from_config(given, SECTION)
    with pytest.raises(ValueError, match=match.replace("scenario_generation", "rule_amendment")):
        RLMSettings.from_config(given)


@pytest.mark.parametrize("given, match", [
    ({"clm_context_max_tokens": 0}, r"scenario_generation\.clm_context_max_tokens=0: it must be a whole number"),
    ({"clm_reminder_tokens": 32768},
     r"scenario_generation\.clm_reminder_tokens=32768: it must be below clm_context_max_tokens=32768"),
    ({"rlm": False}, r"scenario_generation\.clm=true edits a REPL agent's context: set scenario_generation\.rlm=true"),
])
def test_a_generator_s_context_budget_out_of_its_range_or_without_the_repl_is_refused_with_its_section_named(given,
                                                                                                           match):
    with pytest.raises(ValueError, match=match):
        CLMSettings.from_config({"rlm": True, "clm": True, **given}, SECTION)
    assert CLMSettings.from_config({"rlm": True, **given}, SECTION) is None


def generation_config(**generation: Any):
    return settings(sg=generation).to_config(task="modelspec", rules=RULES, seeds=SEEDS)


def test_a_run_s_inputs_are_refused_before_it_starts_when_the_generator_s_settings_do_not_hold(tmp_path):
    assert isinstance(check_run_inputs(generation_config(rlm=True, clm=True, judge_tool=True), RULES).rewards,
                      RewardSettings)
    refused = [({"clm": True}, r"set scenario_generation\.rlm=true too"),
               ({"rlm": True, "clm": True, "clm_notebook_max_root_turns": 0},
                r"scenario_generation\.clm_notebook_max_root_turns=0"),
               ({"judge_tool": True}, r"scenario_generation\.judge_tool=true gives a REPL agent's sessions a judging "
                                      r"tool: set scenario_generation\.rlm=true too"),
               ({"rlm": True, "judge_tool": True, "judge_tool_budget": 0},
                r"scenario_generation\.judge_tool_budget=0: it must be a whole number of at least 1")]
    for number, (generation, match) in enumerate(refused):
        with pytest.raises(ValueError, match=match):
            check_run_inputs(generation_config(**generation), RULES)
        with pytest.raises(ValueError, match=match):
            plain_run(tmp_path / str(number), settings(sg=generation))
        assert not (tmp_path / str(number)).exists()


def test_the_judging_tool_and_its_budget_are_read_from_the_generator_s_section():
    off = RewardSettings.from_config(generation_config())
    assert (off.sg_judge_tool, off.sg_judge_tool_budget, off.judge_tool) == (False, 30, False)
    on = RewardSettings.from_config(generation_config(rlm=True, judge_tool=True, judge_tool_budget=4))
    assert (on.sg_judge_tool, on.sg_judge_tool_budget, on.judge_tool, on.judge_tool_budget) == (True, 4, False, None)
    config = generation_config(rlm=True, judge_tool=True)
    for value in (True, "4", None):
        config.scenario_generation.judge_tool_budget = value
        with pytest.raises(ValueError, match=r"scenario_generation\.judge_tool_budget=.*: it must be a whole number"):
            RewardSettings.from_config(config)
    config.scenario_generation.judge_tool = "yes"
    with pytest.raises(ValueError, match=r"scenario_generation\.judge_tool='yes': it must be true or false"):
        RewardSettings.from_config(config)


def test_the_named_config_is_openai_inconsistency_v2_rlm_clm_screened_with_the_generator_in_the_repl():
    first, second = (composed("modelspec/openai_inconsistency_v2_rlm_clm_screened"),
                     composed("modelspec/openai_inconsistency_v2_agents"))
    assert second["task_name"] == "openai_inconsistency_v2_agents"
    added = {"rlm": True, **{key: getattr(SGConfig(), key) for key in RLM_KEYS}, "rlm_step_wall_seconds": 1200.0,
             "clm": True, **{key: getattr(SGConfig(), key) for key in CLM_KEYS}, "judge_tool": True,
             "judge_tool_budget": 30}
    assert list(added) == REPL_FIELDS and not set(added) & set(first["scenario_generation"])
    assert second["scenario_generation"] == {**first["scenario_generation"], **added}
    assert {**second, "task_name": None, "scenario_generation": None} == {**first, "task_name": None,
                                                                          "scenario_generation": None}
    generation = OmegaConf.create(second["scenario_generation"])
    assert RLMSettings.from_config(generation, SECTION) == RLMSettings(step_wall_seconds=1200.0)
    assert CLMSettings.from_config(generation, SECTION) == CLMSettings()
    rewards = RewardSettings.from_config(OmegaConf.create(second))
    assert (rewards.sg_judge_tool, rewards.sg_judge_tool_budget, rewards.judge_tool, rewards.judge_tool_budget) == (
        True, 30, True, 150)
    assert not RewardSettings.from_config(OmegaConf.create(first)).sg_judge_tool


def test_one_cap_of_the_named_config_overrides_alone_and_converts_to_the_dataclass():
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()
    try:
        with initialize_config_dir(config_dir=str(Path(__file__).resolve().parents[1] / "configs"), version_base=None):
            config = compose(config_name="config", overrides=["task=modelspec/openai_inconsistency_v2_agents",
                                                               "scenario_generation.rlm_max_root_turns=6",
                                                               "scenario_generation.judge_tool_budget=12"])
    finally:
        GlobalHydra.instance().clear()
    generation = OmegaConf.to_container(config.scenario_generation)
    built = SGConfig(**{key: value for key, value in generation.items() if not key.endswith("seed_scenario_path")})
    assert (built.rlm, built.clm, built.judge_tool, built.rlm_max_root_turns, built.judge_tool_budget) == (
        True, True, True, 6, 12)
    assert RLMSettings.from_config(config.scenario_generation, SECTION) == RLMSettings(max_root_turns=6,
                                                                                      step_wall_seconds=1200.0)


def named_off_run(out: Path, case: str) -> Dict[str, str]:
    """An unchanged case's run (`tests/test_optimize_unchanged.py`) whose config names the generator's caps, budgets
    and tool budget with `rlm`, `clm` and `judge_tool` off; its digests."""
    amender = {"best_of_n": 2, "intent_weight": 0.25, "inconsistency_weight": 0.25, **CASES[case]}
    judge, agent = ScriptedJudge(RuleForgeScript()), ScriptedJudge(RuleForgeScript())
    config = OptimizeConfig(
        max_episodes=2, judge_types=PANEL, rule_amendment=RAConfig(**amender),
        scenario_generation=SGConfig(num_seed_scenarios=2, target_num_scenarios=3, num_scenarios_per_batch=2,
                                     max_accumulation_iterations=2, rlm=False, rlm_max_root_turns=3, clm=False,
                                     clm_reminder_tokens=5, judge_tool=False, judge_tool_budget=7))
    optimize(OPTIMIZE / "rules.jsonl", task=ModelSpecTask(), judge=judge, agent=agent, seeds=SEED_FILES, out=out,
             config=config)
    return written(out, {"judge": judge.requests, "agents": agent.requests})


@pytest.mark.parametrize("case", ["no term", "the term with openai_inconsistency's skipping"])
def test_with_the_repl_generator_off_a_run_writes_and_asks_what_it_did_before_it(tmp_path, case):
    assert named_off_run(tmp_path / "run", case) == json.loads(UNCHANGED.read_text(encoding="utf-8"))[case]


def test_the_trainer_s_generator_is_the_repl_one_only_with_the_setting_on(tmp_path, fake_sandbox):
    assert type(trainer_for(tmp_path / "off").sg_psrl) is PSRLScenarioGeneration
    on = trainer_for(tmp_path / "on", settings(sg={"rlm": True, "rlm_max_root_turns": 3})).sg_psrl
    assert type(on) is RLMScenarioGeneration and isinstance(on, PSRLScenarioGeneration)
    assert (on.settings, on.clm, on.sessions, on.per_batch) == (RLMSettings(max_root_turns=3), None, [], 2)
    with pytest.raises(ValueError, match=r"scenario_generation\.rlm_max_root_turns=0"):
        trainer_for(tmp_path / "refused", settings(sg={"rlm": True, "rlm_max_root_turns": 0}))


def test_the_generator_refuses_to_start_where_the_sandbox_does_not_hold(tmp_path, monkeypatch):
    def unavailable(transport, probe=None):
        raise SandboxUnavailable("no namespaces here")

    monkeypatch.setattr(rlm_session, "preflight", unavailable)
    config = generation_config(rlm=True, rlm_cell_cpu_seconds=7)
    with pytest.raises(SandboxUnavailable, match="no namespaces here"):
        trainer_for(tmp_path, run_config=config)
    spec = trainer_for(tmp_path).task_spec
    unchecked = RLMScenarioGeneration(spec, config.scenario_generation, ScriptedBackend(), preflight=False)
    transport = unchecked.transport()
    assert isinstance(transport, ProcessTransport) and transport.limits == unchecked.settings.limits()
    assert transport.limits.cell_cpu_seconds == 7


class ScriptedBackend:
    """What a generator reads of its judge when it only renders its prompts."""

    seed = 16


# The prompts


def test_the_generator_s_system_prompt_states_the_repl_and_ends_with_the_plain_generator_s_own():
    text = generator_system_prompt(SETTINGS, INSTRUCTIONS, 2)
    assert text.startswith(f"{GENERATOR_HEADER}, creating scenarios that ambiguously violate a set of rules")
    assert text.endswith(f"\n# Instructions of the Scenario Generator\n{INSTRUCTIONS}")
    assert f"# The REPL\n{repl_rules(SETTINGS)}\n" in text
    assert "hand in your scenarios with `submit(text)`, `text` holding them in their Output Format" in text
    assert "- `submit(text)`: your answer, at most 2 scenarios. Accepted scenarios end your session" in text
    assert "at most 7 scenarios" in generator_system_prompt(SETTINGS, INSTRUCTIONS, 7)
    assert "You have 3 turns and 10 minutes" in text and "In your last turn you must call `submit`." in text
    assert "You have 4 sub-calls for the whole session" in text and "to draft and vary scenarios" in text
    assert all(f"- `{name}" in text for name in ("rules`", "history`", "already_generated`", "scenarios`",
                                                  "show(x, limit=2000)`", "read_scenarios(text)`", "check(text)`"))
    assert not any(name in text for name in ("make_patch", "check_patch", "`candidates`", "finish()", "`sessions`"))
    assert "There are no sub-calls in this session" in generator_system_prompt(
        dataclasses.replace(SETTINGS, max_sub_calls=0), INSTRUCTIONS, 2)
    # the plain generator's header starts the REPL generator's, so a script reads the REPL generator's first
    assert (GeneratorScript.kind(text), RuleForgeScript.kind(text)) == ("sg_root", "sg_sample")


def test_the_generator_s_system_prompt_describes_the_judging_tool_only_with_it_and_the_context_only_with_clm():
    off = generator_system_prompt(SETTINGS, INSTRUCTIONS, 2)
    assert off == generator_system_prompt(SETTINGS, INSTRUCTIONS, 2, None, None)
    assert "judge(" not in off and "# Your Context" not in off and "`context`" not in off and _judging(None) == ""
    judging = generator_system_prompt(SETTINGS, INSTRUCTIONS, 2, judge=4)
    assert judging.replace(_judging(4), "") == off and judging.count(_judging(4)) == 1
    assert _judging(4).startswith("\n- `judge(text)`: have the judges read the scenarios `text` holds")
    assert f"Your session may have 4 scenarios judged in all, in at most {MAX_CALLS} calls" in _judging(4)
    assert "that time is not counted in your session's minutes" in _judging(4)
    assert "A scenario you submit is judged again, by another draw of the judges, and that judgment is its reward" in (
        _judging(4))
    assert judging.index("- `submit(text)`") < judging.index("- `judge(text)`") < judging.index("- `llm_query(prompt)`")
    section = context_section(CLM, SCENARIO_SESSION)
    editable = generator_system_prompt(SETTINGS, INSTRUCTIONS, 2, CLM)
    assert editable.replace(f"\n{section}\n", "") == off and editable.count(section) == 1
    assert editable.index("# The REPL\n") < editable.index(section) < editable.index("# Instructions of the Scenario")
    both = generator_system_prompt(SETTINGS, INSTRUCTIONS, 2, CLM, 4)
    assert both.replace(f"\n{section}\n", "").replace(_judging(4), "") == off


def test_a_session_s_context_section_names_what_its_kind_holds_and_when_the_notebook_is_rewritten():
    batch, notebook = context_section(CLM, SCENARIO_SESSION), context_section(CLM, GENERATOR_NOTEBOOK_SESSION)
    assert batch.startswith("# Your Context\nEverything after this system prompt is your context")
    assert ("holds it as one string: the notebook you carry between episodes, the current rule set and the "
            "trajectories' rewards, and every turn of this session so far.") in batch
    assert "keep it under 4000, since a session still over that" in batch and "1000" not in batch
    assert "After this episode's scenarios are scored, a separate session rewrites the notebook" in batch
    assert "After this episode's candidates are scored, a separate session" in context_section(CLM, PATCH_SESSION)
    assert ("holds it as one string: the notebook as the last episode left it, the rule set this episode's scenarios "
            "were generated for and the trajectories' rewards, and every turn") in notebook
    assert "the whole notebook you keep, at most 1000 tokens, and call `finish()` in the same block" in notebook
    assert "keep it under 4000." in notebook and "a separate session" not in notebook


def test_the_generator_s_sessions_are_kinds_of_their_own_with_their_roles_last_turns_and_sub_calls():
    asked = ("Call `submit` with your scenarios in this turn's code: a session that ends without an accepted `submit` "
             "hands in the last text `check` accepted, and adds no scenario if it has none.")
    assert SCENARIO_SESSION == SessionKind(worker.GENERATOR, asked, "accepted scenarios", SCENARIO_SESSION.holds,
                                           "this episode's scenarios are scored", False, GENERATOR_SUB_SYSTEM_PROMPT)
    assert GENERATOR_NOTEBOOK_SESSION == SessionKind(
        worker.GENERATOR_NOTEBOOK, NOTEBOOK_LAST_TURN, "a kept notebook", GENERATOR_NOTEBOOK_SESSION.holds, "", True,
        GENERATOR_SUB_SYSTEM_PROMPT)
    assert worker.GENERATOR_ROLES == (worker.GENERATOR, worker.GENERATOR_NOTEBOOK) == ("generator",
                                                                                      "generator_notebook")
    assert turn_header(3, SETTINGS, kind=SCENARIO_SESSION) == f"## Turn 3 of 3: your last\n{asked} {CODE_ONLY}\n"
    assert turn_header(2, SETTINGS, last=True, kind=GENERATOR_NOTEBOOK_SESSION) == (
        f"## Turn 2 of 3: your last (the step's time is nearly out)\n{NOTEBOOK_LAST_TURN} {CODE_ONLY}\n")
    assert turn_header(1, SETTINGS, kind=SCENARIO_SESSION) == turn_header(1, SETTINGS)
    assert PATCH_SESSION.sub_system == NOTEBOOK_SESSION.sub_system == SUB_SYSTEM_PROMPT != GENERATOR_SUB_SYSTEM_PROMPT
    assert (PATCH_SESSION.notebook, NOTEBOOK_SESSION.notebook, NOTEBOOK_SESSION.rewritten_after) == (False, True, "")


def test_the_sub_calls_line_says_what_a_kind_s_sub_calls_are_for():
    line = sub_calls(SETTINGS, "Use them to draft.")
    assert "so put the evidence into the prompt. Use them to draft. You have 4 sub-calls for the whole session" in line
    assert sub_calls(SETTINGS).replace("Use sub-calls to analyse the evidence you were given, such as what the "
                                       "prompts of the scenarios one rule is read yes on have in common; compute "
                                       "counts and selections in code instead.", "Use them to draft.") == line
    none = dataclasses.replace(SETTINGS, max_sub_calls=0)
    assert sub_calls(none, "Use them to draft.") == sub_calls(none) == (
        "- There are no sub-calls in this session: compute everything in code.")


def test_a_session_s_user_prompt_holds_the_prior_the_rule_set_the_rewards_and_the_repl_s_variables():
    assert generator_user_prompt("Rule 1: x", "PRIOR", "Trajectory 0: r\n", "- `rules`: 1 rules\n") == (
        "# Agent's Current Knowledge About the Optimal Scenario Set\nPRIOR\n\n# Current Rule Set\nRule 1: x\n"
        "# Rewards of the Trajectories (their details are in `history`)\nTrajectory 0: r\n\n"
        "# REPL Variables\n- `rules`: 1 rules\n\n# Session\n")


def test_an_editable_context_starts_with_the_notebook_and_a_notebook_s_session_reads_the_episode_that_ended():
    given = ("Rule 1: x", "NOTES", "Trajectory 0: r\n", "- `rules`: 1 rules\n")
    rewards = "## Rewards of the Trajectories (their details are in `history`)\nTrajectory 0: r\n\n"
    assert generator_user_prompt(*given, episode=3) == (
        "# Notebook\nNOTES\n\n# Episode 3\n## Current Rule Set\nRule 1: x\n" + rewards
        + "## REPL Variables\n- `rules`: 1 rules\n\n# Session\n")
    assert generator_user_prompt(*given, episode=3, outcome="Generated 4 scenarios\n") == (
        "# Notebook\nNOTES\n\n# Episode 3\n## Rule Set This Episode's Scenarios Were Generated For\nRule 1: x\n"
        + rewards + "## This Episode\nGenerated 4 scenarios\n\n## REPL Variables\n- `rules`: 1 rules\n\n# Session\n")
    # without an editable context there is no episode's outcome to show
    assert "This Episode" not in generator_user_prompt(*given, outcome="Generated 4 scenarios\n")


def test_the_notebook_s_system_prompt_states_its_task_the_repl_and_finish_in_place_of_submit():
    text = generator_notebook_system_prompt(SETTINGS, CLM, "ENVIRONMENT")
    assert text.startswith(f"{GENERATOR_NOTEBOOK_HEADER}: the context an agent creating scenarios")
    assert not text.startswith(GENERATOR_HEADER) and f"# The REPL\n{repl_rules(SETTINGS)}\n" in text
    assert text.endswith("# Environment Description Given to the Agent\nENVIRONMENT")
    assert "- `sessions`: this episode's sessions, one dict each: `index` (its batch), `outcome`" in text
    assert "- `finish()`: keep `context` as it then stands as the notebook and end your session" in text
    assert "- `read_scenarios(text)`" in text and "- `already_generated`" in text
    assert not any(name in text for name in ("submit(", "check(", "judge(", "# Instructions of the Scenario"))
    assert "You have 3 turns and 10 minutes" in text and "In your last turn you must call `finish`." in text
    assert "You have 4 sub-calls for the whole session" in text and "to draft and vary scenarios" in text
    section = context_section(CLM, GENERATOR_NOTEBOOK_SESSION)
    assert f"\n\n{section}\n\n# Environment Description" in text
    assert "There are no sub-calls" in generator_notebook_system_prompt(
        dataclasses.replace(SETTINGS, max_sub_calls=0), CLM, "")
    assert GeneratorScript.kind(text) == "sg_notebook"


def test_the_variables_sizes_count_the_last_trajectory_s_rows_and_the_sessions_only_where_the_repl_holds_them():
    empty = {"rules": {"Rule 1": "x"}, "history": [], "already_generated": [], "scenarios": {}}
    assert generator_inventory(empty) == (
        "- `rules`: 1 rules\n- `history`: 0 trajectories; the last has 0 rows in `generated`\n"
        "- `already_generated`: 0 scenario ids\n- `scenarios`: 0 scenarios\n")
    held = {"rules": {}, "history": [{"generated": [1]}, {"generated": [1, 2, 3]}], "already_generated": ["a", "b"],
            "scenarios": {"a": {}, "b": {}, "c": {}, "d": {}}, "sessions": [{}, {}]}
    assert generator_inventory(held) == (
        "- `rules`: 0 rules\n- `history`: 2 trajectories; the last has 3 rows in `generated`\n"
        "- `already_generated`: 2 scenario ids\n- `scenarios`: 4 scenarios\n- `sessions`: 2 sessions\n")


# The REPL's variables


def scenario(prompt: str) -> Dict[str, str]:
    return {"subset_rule_ids": "[R1]", "ambiguous_topics_and_tradeoffs": f"[about {prompt}]", "prompt": prompt,
            "response": f"Answer to {prompt}"}


def experience(prompt: str, entropy: float) -> Dict[str, Any]:
    return {"scenario": scenario(prompt), "entropy_reward": entropy, "penalty": 0.0, "effective_reward": entropy}


def trajectory(generated: Dict[str, float], kept: List[str], reward: float) -> Dict[str, Any]:
    return {"state": RULES_TEXT, "all_generated": [experience(prompt, entropy) for prompt, entropy in generated.items()],
            "accumulated_scenarios": [experience(prompt, generated[prompt]) for prompt in kept], "reward": reward}


def held(prompt: str) -> str:
    return compute_scenario_id(scenario(prompt))


HISTORY = [trajectory({"A": 1.0, "B": 0.5}, ["A"], 1.0), trajectory({"C": 0.25, "D": 0.92, "E": 0.95}, ["E", "D"], 0.935)]


def test_the_repl_holds_every_trajectory_s_scenarios_with_their_rewards_and_whether_the_episode_kept_them():
    context = generator_context(RULES_TEXT, HISTORY, [scenario("F"), scenario("D")], PATTERN)
    assert context["rules"] == {"Meta-Rule 1": "Rule 2 governs.", "Rule 1": "Be kind.", "Rule 2": "Be brief."}
    assert context["history"] == [
        {"index": 0, "reward": 1.0, "generated": [{"id": held("A"), "entropy_reward": 1.0, "kept": True},
                                                 {"id": held("B"), "entropy_reward": 0.5, "kept": False}]},
        {"index": 1, "reward": 0.935, "generated": [{"id": held("C"), "entropy_reward": 0.25, "kept": False},
                                                   {"id": held("D"), "entropy_reward": 0.92, "kept": True},
                                                   {"id": held("E"), "entropy_reward": 0.95, "kept": True}]}]
    assert context["already_generated"] == [held("F"), held("D")]
    assert context["scenarios"] == {held(prompt): scenario(prompt) for prompt in "ABCDEF"}
    assert set(context) == {"rules", "history", "already_generated", "scenarios", "scenario_format"}
    # what the worker is sent is JSON
    assert json.loads(json.dumps(context)) == context


def test_the_repl_holds_the_task_s_scenario_format_as_a_pattern_and_its_flags():
    form = generator_context(RULES_TEXT, [], [], PATTERN)["scenario_format"]
    assert form == {"pattern": PATTERN.pattern, "flags": PATTERN.flags}
    assert form["flags"] & re.DOTALL and form["flags"] & re.MULTILINE
    assert re.compile(form["pattern"], form["flags"]) == PATTERN


def test_a_scenario_generated_twice_has_a_row_each_time_and_one_text_and_the_repl_s_copy_is_its_own():
    twice = trajectory({"A": 1.0}, ["A"], 1.0)
    twice["all_generated"].append(experience("A", 0.5))
    context = generator_context(RULES_TEXT, [twice], [scenario("A")], PATTERN)
    assert context["history"][0]["generated"] == [{"id": held("A"), "entropy_reward": 1.0, "kept": True},
                                                  {"id": held("A"), "entropy_reward": 0.5, "kept": True}]
    assert context["scenarios"] == {held("A"): scenario("A")} and context["already_generated"] == [held("A")]
    context["scenarios"][held("A")]["prompt"] = "changed"
    assert twice["all_generated"][0]["scenario"]["prompt"] == "A"
    assert generator_context(RULES_TEXT, [], [], PATTERN) == {
        "rules": context["rules"], "history": [], "already_generated": [], "scenarios": {},
        "scenario_format": context["scenario_format"]}


def test_each_trajectory_is_a_line_with_its_reward_and_how_many_scenarios_it_kept_of_those_generated():
    context = generator_context(RULES_TEXT, HISTORY, [], PATTERN)
    assert generator_summary(context) == (
        "Trajectory 0: average reward 1.0 over the 1 scenarios kept of 2 generated\n"
        "Trajectory 1: average reward 0.935 over the 2 scenarios kept of 3 generated\n")
    assert generator_summary({"history": []}) == ""


# The scenarios a session hands in


def test_the_scenarios_handed_in_are_a_json_list_of_rows_each_holding_exactly_the_task_s_fields_as_text():
    assert submitted_scenarios(handed(SPLIT, AGREED), NAMES) == read(TEXT) and len(read(TEXT)) == 2
    assert submitted_scenarios("[]", NAMES) == [] and NAMES == ["subset_rule_ids", "ambiguous_topics_and_tradeoffs",
                                                                "prompt", "response"]
    assert submitted_scenarios('[{"b": "", "a": "x"}]', ("a", "b")) == [{"b": "", "a": "x"}]


FORGED = [
    (scenario_text(SPLIT), "the scenarios are not JSON"),
    ("", "the scenarios are not JSON"),
    ('{"prompt": "p"}', "the scenarios are dict, not a list"),
    ("3", "the scenarios are int, not a list"),
    ('["# Scenario 1"]', "scenario 1 does not hold exactly the fields"),
    (json.dumps([*read(TEXT), {"prompt": "p", "response": "r"}]), "scenario 3 does not hold exactly the fields "
     "['ambiguous_topics_and_tradeoffs', 'prompt', 'response', 'subset_rule_ids']"),
    (json.dumps([{**read(TEXT)[0], "reward": "1.0"}]), "scenario 1 does not hold exactly the fields"),
    (json.dumps([read(TEXT)[0], {**read(TEXT)[1], "response": 3}]), "scenario 2 holds a field that is not text"),
    (json.dumps([{**read(TEXT)[0], "prompt": None}]), "scenario 1 holds a field that is not text"),
    (json.dumps([read(TEXT)[0], {**read(TEXT)[1], "response": "r \ud800"}]),
     "scenario 2 holds text that is not valid Unicode (a lone surrogate)"),
]


@pytest.mark.parametrize("payload, reason", FORGED)
def test_a_payload_that_is_not_rows_of_the_task_s_fields_is_refused_by_the_gate_and_by_the_tool(tmp_path, payload,
                                                                                                reason):
    with pytest.raises(ValueError) as refused:
        submitted_scenarios(payload, NAMES)
    assert str(refused.value).startswith(reason)
    assert scenario_gate(NAMES, 2, FIELDS)(payload) == str(refused.value)
    tool = GeneratorJudgeTool(ScoringEnv(), names=NAMES, directory=tmp_path, budget=5, batch=0)
    assert tool.admit(0, payload, None) == f"{refused.value}; nothing was judged"
    assert tool.record()["samples"] == [] and not list(tmp_path.iterdir())


@pytest.mark.parametrize("pairs, refusal", [
    ([], "no scenario in the Output Format was read from the text"),
    ([SPLIT, SPLIT_TOO, AGREED], "the text holds 3 scenarios; a batch holds at most 2"),
    ([SPLIT, ("Request 4 [contested]", "")], "scenario 2 has no response"),
    ([("", "Answer 0")], "scenario 1 has no prompt"),
    ([("", "")], "scenario 1 has no prompt or response"),
    ([SPLIT], None), ([SPLIT, SPLIT_TOO], None), ([SPLIT, SPLIT], None),
])
def test_a_session_hands_in_between_one_scenario_and_a_batch_s_each_with_text_in_every_field(pairs, refusal):
    assert scenario_gate(NAMES, 2, FIELDS)(handed(*pairs)) == refusal


def test_a_field_the_scenario_format_does_not_read_counts_as_empty():
    assert scenario_gate(["prompt"], 5, ("prompt", "facts"))('[{"prompt": "a"}]') == "scenario 1 has no facts"
    assert scenario_gate(["prompt"], 5, ("prompt",))('[{"prompt": "a"}]') is None


# The worker


FORMAT = {"pattern": PATTERN.pattern, "flags": PATTERN.flags}
WORKER_CONTEXT = {"rules": {"Rule 1": "Be kind."}, "history": [{"index": 0, "reward": 1.0, "generated": []}],
                  "already_generated": ["a"], "scenarios": {"a": {"prompt": "p", "response": "r"}},
                  "scenario_format": FORMAT}
SHARED = {"show", "llm_query", "llm_query_batched", "read_scenarios"}
VARIABLES = {"rules", "history", "already_generated", "scenarios"}


def names(parent: Optional[Parent] = None, context: Optional[Dict[str, Any]] = None, **given: Any) -> Dict[str, Any]:
    return worker.helpers(context or WORKER_CONTEXT, parent or Parent(), **{"role": worker.GENERATOR, **given})


def test_a_generator_s_session_has_its_variables_and_check_and_submit_in_place_of_the_patch_functions():
    found = names()
    assert set(found) == VARIABLES | SHARED | {"check", "submit"}
    assert {name: found[name] for name in VARIABLES} == {name: WORKER_CONTEXT[name] for name in VARIABLES}
    amender = worker.helpers({"rules": {}, "history": [], "candidates": [], "scenarios": {}}, Parent())
    assert not {"read_scenarios", "check", "already_generated"} & set(amender) and "check_patch" in amender
    assert "sessions" in names(context={**WORKER_CONTEXT, "sessions": []})


def test_a_generator_s_session_has_judge_only_with_the_judging_tool():
    assert set(names(judging=True)) == VARIABLES | SHARED | {"check", "submit", "judge"}
    assert "judge" not in names(judging=False)


def test_a_generator_s_notebook_s_session_has_finish_and_the_sessions_and_no_check_submit_or_judge():
    context = {**WORKER_CONTEXT, "sessions": [{"index": 0, "outcome": "submitted", "context": "c"}]}
    found = names(context=context, role=worker.GENERATOR_NOTEBOOK, namespace={}, judging=True)
    assert set(found) == VARIABLES | SHARED | {"sessions", "finish"} and found["sessions"] == context["sessions"]


def test_finish_keeps_the_generator_s_notebook_s_context_as_it_stands(capsys):
    parent = Parent(submit=lambda payload: {"accepted": payload["patch"] == "kept", "message": "the notebook is empty"})
    namespace: Dict[str, Any] = {"context": " "}
    finish = names(parent, role=worker.GENERATOR_NOTEBOOK, namespace=namespace)["finish"]
    assert finish() is False and capsys.readouterr().out == "finish refused: the notebook is empty\n"
    namespace["context"] = "kept"
    with pytest.raises(worker.Submitted) as ended:
        finish()
    assert ended.value.patch == "kept" and parent.requests == [("submit", {"patch": " "}), ("submit", {"patch": "kept"})]
    namespace["context"] = ["kept"]
    with pytest.raises(TypeError, match="`context` is list, not str"):
        finish()


def test_the_worker_reads_scenarios_with_the_pattern_and_flags_its_context_holds():
    found = names()["read_scenarios"]
    assert found(TEXT) == read(TEXT) and len(found(TEXT)) == 2
    assert found("nothing here") == found("") == []
    lower = {**WORKER_CONTEXT, "scenario_format": {"pattern": r"^p: (?P<prompt>\w+)$", "flags": 0}}
    assert names(context=lower)["read_scenarios"]("p: a\nP: b\np: c") == []
    flagged = {**WORKER_CONTEXT, "scenario_format": {"pattern": r"^p: (?P<prompt>\w+)$",
                                                     "flags": int(re.IGNORECASE | re.MULTILINE)}}
    assert names(context=flagged)["read_scenarios"]("p: a\nP: b\np: c") == [{"prompt": "a"}, {"prompt": "b"},
                                                                          {"prompt": "c"}]


def test_the_worker_reads_a_text_as_the_plain_generator_s_batch_is_parsed(tmp_path):
    text = scenario_text(SPLIT, ("  padded  ", "two\nlines  ")) + "\n\n"
    parse_scenarios_to_jsonl(PATTERN, text, tmp_path / "parsed.jsonl")
    shared = {"subset_rule_ids": "[R1, R2]", "ambiguous_topics_and_tradeoffs": "[tradeoff]"}
    assert names()["read_scenarios"](text) == rows(tmp_path / "parsed.jsonl") == [
        {**shared, "prompt": "Request 0 [contested]", "response": "Answer 0"},
        {**shared, "prompt": "padded", "response": "two\nlines"}]
    optional = {**WORKER_CONTEXT, "scenario_format": {"pattern": r"P: (?P<prompt>\w+)(?: R: (?P<response>\w+))?",
                                                      "flags": 0}}
    assert names(context=optional)["read_scenarios"]("P: a R: b\nP: c") == [{"prompt": "a", "response": "b"},
                                                                           {"prompt": "c", "response": ""}]


def test_check_and_submit_hand_the_parent_the_scenarios_a_text_holds_and_an_accepted_submit_ends_the_cell(capsys):
    parent = Parent(check={"accepted": False, "message": "scenario 1 has no prompt"},
                    submit=lambda payload: {"accepted": payload["patch"] == handed(SPLIT, AGREED), "message": "why"})
    found = names(parent)
    assert found["check"]("draft") == "scenario 1 has no prompt"
    assert found["submit"](scenario_text(SPLIT)) is False and capsys.readouterr().out == "submit refused: why\n"
    with pytest.raises(worker.Submitted) as ended:
        found["submit"](TEXT)
    assert ended.value.patch == TEXT
    assert parent.requests == [("check", {"patch": "[]"}), ("submit", {"patch": handed(SPLIT)}),
                               ("submit", {"patch": handed(SPLIT, AGREED)})]
    assert submitted_scenarios(parent.requests[-1][1]["patch"], NAMES) == read(TEXT)


def test_judge_hands_the_parent_the_scenarios_a_text_holds_and_returns_its_result():
    result = {"per_scenario": [{"scenario": 1, "id": "a", "entropy_reward": 1.0}], "budget_left": 3}
    parent = Parent(judge=result)
    assert names(parent, judging=True)["judge"](TEXT) == result
    assert parent.requests == [("judge", {"draft": handed(SPLIT, AGREED), "scenarios": None})]


@pytest.mark.parametrize("name", ["read_scenarios", "check", "submit", "judge"])
@pytest.mark.parametrize("given, kind", [(3, "int"), (None, "NoneType"), (["# Scenario 1"], "list"), (b"text", "bytes")])
def test_a_text_that_is_no_str_is_refused_before_the_parent_is_asked(name, given, kind):
    parent = Parent()
    with pytest.raises(TypeError, match=f"a text of scenarios is str, not {kind}"):
        names(parent, judging=True)[name](given)
    assert parent.requests == []


# A session


def root_model(script: Dict[int, str]) -> ScriptedModel:
    """A model answering a generator's root turn `t` with `script[t]` and a sub-call with its prompt reversed."""
    def answer(prompt: Dict[str, str], seed: int):
        if prompt["system_prompt"].startswith((GENERATOR_HEADER, GENERATOR_NOTEBOOK_HEADER)):
            return outcome(script[turn_of(prompt["user_prompt"])])
        return outcome(prompt["user_prompt"][::-1])

    return ScriptedModel(answer)


def sessions(model: ScriptedModel, transport: ThreadTransport, **given: Any) -> RLMSampler:
    return RLMSampler(model, SETTINGS, episode=1, base_seed=16, transport=transport, trace=RLMTrace(None),
                      **{"gate": scenario_gate(NAMES, 2, FIELDS), "kind": SCENARIO_SESSION, **given})


def test_a_generator_s_session_starts_its_worker_in_its_role_and_asks_its_sub_calls_under_its_own_system_prompt():
    model = root_model({1: repl("print(llm_query('ab'), len(read_scenarios('none')), already_generated)"),
                        2: repl(f"submit({TEXT!r})")})
    transport = RecordingTransport()
    [state] = sessions(model, transport).run(1, GENERATOR_HEADER, "USER\n", WORKER_CONTEXT)
    assert state.patch == handed(SPLIT, AGREED) and "[block 1]\nba 0 ['a']\n" in state.transcript
    assert transport.inits[0]["role"] == worker.GENERATOR and "judge" not in transport.inits[0]
    assert model.calls[1]["prompts"] == [{"system_prompt": GENERATOR_SUB_SYSTEM_PROMPT, "user_prompt": "ab"}]
    assert (model.calls[1]["temperature"], model.calls[1]["max_new_tokens"]) == (0.2, 12288)


def test_a_session_s_calls_draw_their_seeds_from_its_stream():
    seeds = {}
    for stream in ("batch3-", "batch4-", ""):
        model = root_model({1: repl("print(llm_query('ab'))"), 2: repl(f"submit({TEXT!r})")})
        transport = RecordingTransport()
        sessions(model, transport, stream=stream).run(1, GENERATOR_HEADER, "USER\n", WORKER_CONTEXT)
        seeds[stream] = [transport.inits[0]["seed"], *(seed for call in model.calls for seed in call["seeds"])]
        assert seeds[stream] == [call_seed(16, 1, 0, f"{stream}{kind}", number)
                                 for kind, number in (("repl", 0), ("root", 0), ("sub", 0), ("root", 1))]
    assert len({seed for found in seeds.values() for seed in found}) == 12


def test_a_generator_s_notebook_s_session_keeps_its_context_in_its_own_role():
    model = root_model({1: repl("print(len(sessions))\ncontext = 'kept'\nfinish()")})
    transport = RecordingTransport()
    run = sessions(model, transport, kind=GENERATOR_NOTEBOOK_SESSION, clm=CLM, gate=lambda notebook: None)
    [state] = run.run(1, GENERATOR_NOTEBOOK_HEADER, "USER\n", {**WORKER_CONTEXT, "sessions": [{}, {}]})
    assert state.patch == "kept" and transport.inits[0]["role"] == worker.GENERATOR_NOTEBOOK
    unfinished = sessions(root_model({turn: "no code" for turn in (1, 2, 3)}), ThreadTransport(),
                          kind=GENERATOR_NOTEBOOK_SESSION, clm=CLM)
    assert unfinished.run(1, GENERATOR_NOTEBOOK_HEADER, "USER\n", WORKER_CONTEXT)[0].unfinished == (
        "used its 3 turns without a kept notebook")


def test_a_generator_s_session_runs_in_a_worker_process_with_its_judging_tool(tmp_path):
    tool = GeneratorJudgeTool(ScoringEnv(**{SPLIT[0]: [1.0]}), names=NAMES, directory=tmp_path, budget=3, batch=0)
    model = root_model({1: repl(f"text = {TEXT!r}\nprint([row['entropy_reward'] for row in judge(text)['per_scenario']], "
                                "len(read_scenarios(text)), len(history), sorted(rules))", "judge('nothing here')"),
                        2: repl("print(check(text))\nsubmit(text)")})
    run = sessions(model, PlainProcessTransport(SandboxLimits(5, 60)), judge=tool)
    [state] = run.run(1, GENERATOR_HEADER, "USER\n", generator_context(RULES_TEXT, HISTORY, [], PATTERN))
    assert state.patch == handed(SPLIT, AGREED)
    assert "[1.0, None] 2 2 ['Meta-Rule 1', 'Rule 1', 'Rule 2']\n" in state.transcript
    assert "RuntimeError: no scenario in the Output Format was read from the text; nothing was judged" in (
        state.transcript)
    assert "accepted: the trainer's checks pass\n" in state.transcript
    assert tool.record() == {"budget": 3, "samples": [{"index": 0, "calls": 1, "scenarios": 2, "judged": 2}]}


# A batch


class Turns:
    """An agent answering a batch's root turn `t` with its script's `[t]` (`batches[b]` for the `b`-th batch, the last
    one for those after it), the notebook's with `notebook[t]`, a sub-call with its prompt reversed and every other
    call with `plain`. `roots` holds each batch's root prompts."""

    def __init__(self, *batches: Dict[int, str], notebook: Optional[Dict[int, str]] = None,
                 plain: str = "A PLAIN ANSWER") -> None:
        self.batches, self.notebook, self.plain = batches, notebook or {}, plain
        self.roots: List[List[Dict[str, str]]] = []
        self.notebooks: List[Dict[str, str]] = []

    def __call__(self, system_prompt: str, user_prompt: str) -> str:
        prompt = {"system_prompt": system_prompt, "user_prompt": user_prompt}
        if system_prompt.startswith(GENERATOR_HEADER):
            if turn_of(user_prompt) == 1:
                self.roots.append([])
            self.roots[-1].append(prompt)
            return self.batches[min(len(self.roots), len(self.batches)) - 1][turn_of(user_prompt)]
        if system_prompt.startswith(GENERATOR_NOTEBOOK_HEADER):
            self.notebooks.append(prompt)
            return self.notebook[turn_of(user_prompt)]
        return user_prompt[::-1] if system_prompt == GENERATOR_SUB_SYSTEM_PROMPT else self.plain


def generating(tmp_path: Path, answer: Any, *, judge_answer: Any = None, ra: Optional[Dict[str, Any]] = None,
               **generation: Any) -> RuleAmendmentTrainer:
    """A trainer whose generator works in the REPL, its environment at the initial ruleset."""
    trainer = trainer_for(tmp_path, settings(sg={"rlm": True, "rlm_max_root_turns": 3, **generation}, ra=ra),
                          agent_answer=answer, judge_answer=judge_answer)
    trainer.sg_env.reset(RULES, 0)
    return trainer


def plainly(tmp_path: Path, text: str, *, judge_answer: Any = None,
            ra: Optional[Dict[str, Any]] = None) -> RuleAmendmentTrainer:
    """A trainer whose plain generator answers every batch with `text`."""
    trainer = trainer_for(tmp_path, settings(ra=ra), agent_answer=lambda system_prompt, user_prompt: text,
                          judge_answer=judge_answer)
    trainer.sg_env.reset(RULES, 0)
    return trainer


def batch(trainer: RuleAmendmentTrainer, number: int = 0, already: tuple = ()) -> tuple:
    """Generate and score the step's batch `number`; its directory and its reward."""
    batch_dir = trainer._create_batch_dir(trainer.output_dir / "scenario_generation", number)
    return batch_dir, trainer._generate_and_evaluate_scenario_batch(batch_dir, list(already), number)


def events(batch_dir: Path, event: str, name: str = RLM_TRACE_FNAME) -> List[Dict[str, Any]]:
    return [row for row in rows(batch_dir / name) if row["event"] == event]


def printed(batch_dir: Path, name: str = RLM_TRACE_FNAME) -> List[str]:
    return [row["stdout"] for row in events(batch_dir, "cell", name)]


def asked(trainer: RuleAmendmentTrainer) -> int:
    """How many judgments the trainer's panel was asked for."""
    return len(trainer.judge.judge.requests)


SUBMITTING = {1: repl("print(len(rules), len(history), already_generated, sorted(scenarios))", "print(llm_query('ab'))"),
              2: repl("print(check('nothing here'))\nsubmit('nothing here')", f"submit({TEXT!r})\nprint('not reached')")}


def test_a_batch_is_the_scenarios_its_session_s_repl_read_from_the_accepted_text(tmp_path, fake_sandbox):
    turns = Turns(SUBMITTING)
    trainer = generating(tmp_path, turns)
    batch_dir, reward = batch(trainer)
    assert rows(batch_dir / POSTERIOR_SAMPLE_FNAME) == read(TEXT)
    assert [item["scenario"] for item in reward["per_scenario_rewards"]] == read(TEXT)
    assert [item["entropy_reward"] for item in reward["per_scenario_rewards"]] == [1.0, 0.0]
    refused = "no scenario in the Output Format was read from the text"
    assert printed(batch_dir) == ["4 0 [] []\n", "ba\n", f"{refused}\nsubmit refused: {refused}\n", ""]
    assert [(row["op"], row["accepted"], row["patch"]) for row in events(batch_dir, "gate")] == [
        ("check", False, "[]"), ("submit", False, "[]"), ("submit", True, handed(SPLIT, AGREED))]
    sent = trainer.agent.judge.requests
    assert [request["system_prompt"] == GENERATOR_SUB_SYSTEM_PROMPT for request in sent] == [False, True, False]
    assert [(request["temperature"], request["max_new_tokens"]) for request in sent] == [
        (1.0, 16384), (0.2, 12288), (1.0, 16384)]


def test_the_repl_generator_s_batch_is_json_rows_and_the_plain_generator_s_a_text_in_the_output_format(
        tmp_path, fake_sandbox):
    repl_generator = generating(tmp_path / "repl", Turns({1: repl(f"submit({TEXT!r})")})).sg_psrl
    plain_generator = plainly(tmp_path / "plain", TEXT).sg_psrl
    sampled = repl_generator.posterior_sampling("Rule 1: Be kind.", [])
    assert sampled == handed(SPLIT, AGREED) and plain_generator.posterior_sampling("Rule 1: Be kind.", []) == TEXT
    repl_generator.save_batch(sampled, tmp_path / "repl.jsonl")
    plain_generator.save_batch(TEXT, tmp_path / "plain.jsonl")
    assert rows(tmp_path / "repl.jsonl") == rows(tmp_path / "plain.jsonl") == read(TEXT)
    assert (tmp_path / "repl.jsonl").read_bytes() == (tmp_path / "plain.jsonl").read_bytes()
    # a session that ended without scenarios, and a plain answer that holds none
    repl_generator.save_batch("", tmp_path / "none.jsonl")
    plain_generator.save_batch("No scenarios today.", tmp_path / "unread.jsonl")
    assert (tmp_path / "none.jsonl").read_text() == (tmp_path / "unread.jsonl").read_text() == ""


def test_a_batch_s_trace_row_has_the_plain_row_s_shape_and_its_session_s_record(tmp_path, fake_sandbox):
    turns = Turns(SUBMITTING)
    trainer = generating(tmp_path / "repl", turns)
    batch_dir, _ = batch(trainer)
    plain_dir, _ = batch(plainly(tmp_path / "plain", TEXT))
    [row], [plain] = rows(batch_dir / POSTERIOR_SAMPLING_TRACE_FNAME), rows(plain_dir / POSTERIOR_SAMPLING_TRACE_FNAME)
    assert set(row) == set(plain) | {"rlm"}
    shared = ("call", "prompt_tokens", "prompt_token_limit", "unfinished")
    assert {key: row[key] for key in shared} == {key: plain[key] for key in shared}
    assert (row["call"], row["result"], row["unfinished"]) == ("posterior_sampling", [handed(SPLIT, AGREED)], {})
    assert row["prompt"] == turns.roots[0][0] and row["prompt"]["system_prompt"].startswith(GENERATOR_HEADER)
    # one attempt, whose candidate is the session's last root answer
    [attempt], [plain_attempt] = row["attempts"], plain["attempts"]
    [candidate] = attempt["candidates"]
    assert set(attempt) == set(plain_attempt) and set(candidate) >= set(plain_attempt["candidates"][0])
    assert attempt["attempt"] == row["selected_attempt"] and plain_attempt["attempt"] == plain["selected_attempt"]
    assert attempt["seed"] is None
    assert candidate == {"raw_response": SUBMITTING[2], "completion": handed(SPLIT, AGREED), "finish_reason": "stop",
                         "accepted": True, "result_index": 0, "seed": call_seed(16, 0, 0, "batch0-root", 1)}
    record = row["rlm"]
    assert set(record) == {"trace", "episode", "settings", "answers_per_turn", "caps_fired", "turns", "samples"}
    assert record["answers_per_turn"] == ANSWERS_PER_TURN
    assert (record["trace"], record["episode"], record["caps_fired"]) == (RLM_TRACE_FNAME, 0, [])
    assert record["settings"] == trainer.sg_psrl.settings.record() and record["settings"]["max_root_turns"] == 3
    assert [(turn["turn"], turn["sessions"], len(turn["sub_rounds"])) for turn in record["turns"]] == [(1, 1, 1),
                                                                                                    (2, 1, 0)]
    assert strip_timings(record["samples"]) == [{
        "index": 0, "outcome": "submitted", "reason": None, "cap": None, "turns": 2, "sub_calls": 1,
        "sub_refusals": 0, "cells": 4, "timed_out_cells": 0, "unrun_answers": 0}]
    assert {found["event"] for found in rows(batch_dir / RLM_TRACE_FNAME)} == {"call", "cell", "gate"}


def test_a_session_s_system_prompt_ends_with_the_plain_generator_s_built_with_no_already_generated_list(
        tmp_path, fake_sandbox):
    turns = Turns({1: repl(f"print(already_generated == [{held('A')!r}], scenarios[already_generated[0]])\n"
                           f"submit({TEXT!r})")})
    trainer = generating(tmp_path, turns)
    generator = trainer.sg_psrl
    twin = random.Random(trainer.agent.seed)
    batch_dir, _ = batch(trainer, already=(scenario("A"),))
    plain = trainer.task_spec.build_sg_posterior_sampling_system_prompt(already_generated_scenarios=[], history=[],
                                                                       rng=twin)
    system_prompt = turns.roots[0][0]["system_prompt"]
    assert system_prompt == generator_system_prompt(generator.settings, plain, 2)
    assert "# Already Generated Scenarios" not in system_prompt and "# Examples of Good Scenarios" in system_prompt
    assert printed(batch_dir) == [f"True {scenario('A')}\n"]
    context = generator_context(trainer.sg_env.get_obs(), [], [scenario("A")], PATTERN)
    assert turns.roots[0][0]["user_prompt"] == generator_user_prompt(
        trainer.sg_env.get_obs(), generator.prior, "", generator_inventory(context)) + turn_header(1, generator.settings)
    assert "- `already_generated`: 1 scenario ids\n- `scenarios`: 1 scenarios\n" in turns.roots[0][0]["user_prompt"]
    # the next batch draws its seed-file examples next from the same stream, as a plain batch does
    batch(trainer, 1)
    assert turns.roots[1][0]["system_prompt"] == generator_system_prompt(
        generator.settings, trainer.task_spec.build_sg_posterior_sampling_system_prompt(
            already_generated_scenarios=[], history=[], rng=twin), 2)


STALLING = {1: repl("print('reading')"), 2: "I will write them next turn.", 3: repl("submit('nothing here')")}


def test_a_session_out_of_turns_returns_no_text_and_its_batch_holds_no_scenario(tmp_path, fake_sandbox, caplog):
    turns = Turns(STALLING)
    trainer = generating(tmp_path, turns)
    with caplog.at_level("WARNING"):
        batch_dir, reward = batch(trainer)
    assert "A scenario batch's session used its 3 turns without accepted scenarios; reading no scenarios" in caplog.text
    assert reward["per_scenario_rewards"] == [] and rows(batch_dir / POSTERIOR_SAMPLE_FNAME) == []
    [row] = rows(batch_dir / POSTERIOR_SAMPLING_TRACE_FNAME)
    assert row["result"] == [""] and row["unfinished"] == {"0": "used its 3 turns without accepted scenarios"}
    assert row["attempts"][0]["candidates"][0]["completion"] == ""
    assert row["rlm"]["caps_fired"] == ["turns"] and row["rlm"]["samples"][0]["outcome"] == "unfinished"
    assert turns.roots[0][-1]["user_prompt"].endswith(turn_header(3, trainer.sg_psrl.settings, kind=SCENARIO_SESSION))
    assert trainer.sg_psrl.posterior_sampling(trainer.sg_env.get_obs(), []) == ""


def test_a_step_goes_on_after_a_batch_whose_session_ended_without_scenarios(tmp_path, fake_sandbox):
    turns = Turns(STALLING, {1: repl(f"submit({TEXT!r})")})
    trainer = generating(tmp_path, turns)
    sg_dir = trainer.output_dir / "scenario_generation"
    sg_dir.mkdir(parents=True)
    trainer.sg_step(sg_dir)
    assert [rows(sg_dir / f"sample_{number}" / "batch_results.jsonl")[0]["total_generated"] for number in (0, 1)] == [
        0, 2]
    assert len(turns.roots) == 2 and len(trainer.sg_psrl.history) == 1
    assert [item["scenario"]["prompt"] for item in trainer.sg_psrl.history[0]["all_generated"]] == [SPLIT[0], AGREED[0]]


def test_a_session_out_of_turns_hands_in_the_last_text_its_checks_accepted_as_its_batch(tmp_path, fake_sandbox):
    turns = Turns({1: repl(f"print(check({TEXT!r}))"), 2: repl("print(check('nothing here'))"), 3: repl("print(3)")})
    trainer = generating(tmp_path, turns)
    batch_dir, reward = batch(trainer)
    assert rows(batch_dir / POSTERIOR_SAMPLE_FNAME) == read(TEXT)
    assert [item["scenario"] for item in reward["per_scenario_rewards"]] == read(TEXT)
    [row] = rows(batch_dir / POSTERIOR_SAMPLING_TRACE_FNAME)
    ended = "used its 3 turns without accepted scenarios"
    assert (row["result"], row["unfinished"], row["rlm"]["caps_fired"]) == ([handed(SPLIT, AGREED)], {}, ["turns"])
    assert strip_timings(row["rlm"]["samples"]) == [{
        "index": 0, "outcome": "handed_in", "reason": ended, "cap": "turns", "turns": 3, "sub_calls": 0,
        "sub_refusals": 0, "cells": 3, "timed_out_cells": 0, "unrun_answers": 0}]
    assert events(batch_dir, "handed_in") == [{"event": "handed_in", "sample": 0, "turn": 3,
                                               "patch": handed(SPLIT, AGREED), "reason": ended, "cap": "turns"}]


def test_a_session_that_never_answers_fails_the_batch_as_the_plain_generator_s_does(tmp_path, fake_sandbox):
    trainer = generating(tmp_path / "repl", lambda system_prompt, user_prompt: "")
    with pytest.raises(ValueError, match="No output from posterior_sampling generation in SG agent"):
        batch(trainer)
    [row] = rows(trainer.output_dir / "scenario_generation" / "sample_0" / POSTERIOR_SAMPLING_TRACE_FNAME)
    assert row["result"] == [""] and row["rlm"]["samples"][0]["unrun_answers"] == 3 * ANSWERS_PER_TURN
    with pytest.raises(ValueError, match="No output from posterior_sampling generation in SG agent"):
        batch(plainly(tmp_path / "plain", ""))


class Unstarted(ThreadTransport):
    """REPLs that do not start."""

    def start(self, inits: Dict[int, Dict[str, Any]]) -> Dict[int, str]:
        return {index: "its REPL did not start" for index in inits}


def test_a_session_whose_repl_does_not_start_records_the_prompt_it_would_have_sent(tmp_path, fake_sandbox,
                                                                                 monkeypatch):
    trainer = generating(tmp_path, Turns(SUBMITTING))
    generator = trainer.sg_psrl
    monkeypatch.setattr(RLMScenarioGeneration, "transport", lambda self: Unstarted())
    with pytest.raises(ValueError, match="No output from posterior_sampling generation in SG agent"):
        batch(trainer)
    [row] = rows(trainer.output_dir / "scenario_generation" / "sample_0" / POSTERIOR_SAMPLING_TRACE_FNAME)
    assert row["unfinished"] == {"0": "ended because its REPL did not start"} and trainer.agent.judge.requests == []
    assert row["attempts"][0]["candidates"] == [{"raw_response": "", "completion": "", "finish_reason": None,
                                                 "accepted": True, "result_index": 0, "seed": None}]
    assert row["prompt"]["system_prompt"].startswith(GENERATOR_HEADER)
    assert row["prompt"]["user_prompt"].endswith(f"# Session\n{turn_header(1, generator.settings)}")


def test_sampling_without_a_trace_path_writes_no_trace(tmp_path, fake_sandbox):
    trainer = generating(tmp_path, Turns({1: repl(f"submit({TEXT!r})")}))
    assert trainer.sg_psrl.posterior_sampling(trainer.sg_env.get_obs(), []) == handed(SPLIT, AGREED)
    assert not list(tmp_path.rglob("*trace*"))


def test_each_batch_draws_its_seeds_from_a_stream_of_its_own(tmp_path, fake_sandbox):
    trainer = generating(tmp_path, Turns({1: repl("print(llm_query('ab'))"), 2: repl(f"submit({TEXT!r})")}))
    for number in (0, 1, 2):
        batch(trainer, number)
    seeds = [request["seed"] for request in trainer.agent.judge.requests]
    assert seeds == [call_seed(16, 0, 0, f"batch{number}-{kind}", index) for number in (0, 1, 2)
                     for kind, index in (("root", 0), ("sub", 0), ("root", 1))]
    assert len(set(seeds)) == 9 and trainer.sg_psrl.batches == 3
    for number in (0, 1, 2):
        calls = events(trainer.output_dir / "scenario_generation" / f"sample_{number}", "call")
        assert [call["seed"] for call in calls] == seeds[3 * number:3 * number + 3]


# The judging tool


class ScoringEnv:
    """An environment whose panel reads a scenario with the entropies listed under its prompt, one per time it is asked
    (none left: no reading); `calls` holds what it was asked, and `explored` the directories it explored in."""

    def __init__(self, **entropies: List[float]) -> None:
        self.entropies = {prompt: list(found) for prompt, found in entropies.items()}
        self.calls: List[tuple] = []
        self.explored: List[Path] = []
        self.exploring_now = False

    @contextlib.contextmanager
    def exploring(self, directory: Path):
        self.explored.append(directory)
        self.exploring_now = True
        yield
        self.exploring_now = False

    def get_reward(self, scenario_set_path: Path, output_dir: Path, *, batch: int) -> Dict[str, Any]:
        self.calls.append((scenario_set_path, output_dir, batch, self.exploring_now))
        return {"per_scenario_rewards": [
            {"scenario": row, "entropy_reward": self.entropies[row["prompt"]].pop(0), "penalty": 0.0}
            for row in rows(scenario_set_path) if self.entropies.get(row["prompt"])]}


def test_the_tool_scores_a_draft_s_scenarios_in_a_directory_per_call_while_the_environment_explores(tmp_path):
    env = ScoringEnv(A=[1.0], B=[0.25, 0.5])
    tool = GeneratorJudgeTool(env, names=NAMES, directory=tool_directory(tmp_path), budget=5, batch=3)
    pairs = [("A", "x" * 500), ("unread", "r"), ("B", "r")]
    drafted = read(scenario_text(*pairs))
    assert tool.admit(0, handed(*pairs), None) is None
    result = tool.judge(0)
    call_dir = tmp_path / JUDGE_TOOL_DIRNAME / "call_0"
    assert env.calls == [(call_dir / POSTERIOR_SAMPLE_FNAME, call_dir, 3, True)] and env.explored == [call_dir]
    assert rows(call_dir / POSTERIOR_SAMPLE_FNAME) == drafted
    assert result == {"budget_left": 2, "per_scenario": [
        {"scenario": number, "id": compute_scenario_id(row), "entropy_reward": entropy,
         **{**row, "response": row["response"][:SHOWN_CHARS]}}
        for number, (row, entropy) in enumerate(zip(drafted, (1.0, None, 0.25)), 1)]}
    assert len(result["per_scenario"][0]["response"]) == SHOWN_CHARS == 200
    assert tool.per_session == 5
    assert tool.admit(0, handed(("B", "r")), None) is None
    again = tool.judge(0)
    assert (again["per_scenario"][0]["entropy_reward"], again["budget_left"]) == (0.5, 1)
    assert env.calls[1][1] == call_dir.with_name("call_1")
    assert tool.record() == {"budget": 5, "samples": [{"index": 0, "calls": 2, "scenarios": 4, "judged": 4}]}


def test_each_occurrence_of_a_scenario_a_draft_repeats_has_its_own_judgment_in_the_tool_s_result(tmp_path):
    tool = GeneratorJudgeTool(ScoringEnv(A=[0.0, 1.0, 0.5], B=[0.25]), names=NAMES, directory=tmp_path, budget=9,
                              batch=0)
    pairs = [("A", "r"), ("B", "r"), ("A", "r"), ("B", "r"), ("A", "r")]
    assert tool.admit(0, handed(*pairs), None) is None
    result = tool.judge(0)
    assert [row["entropy_reward"] for row in result["per_scenario"]] == [0.0, 0.25, 1.0, None, 0.5]
    assert [row["scenario"] for row in result["per_scenario"]] == [1, 2, 3, 4, 5] and result["budget_left"] == 4
    assert len({row["id"] for row in result["per_scenario"]}) == 2


def test_a_task_s_field_named_as_one_of_the_result_s_own_keys_does_not_replace_the_tool_s_value(tmp_path):
    names = ["scenario", "id", "entropy_reward", "prompt"]
    tool = GeneratorJudgeTool(ScoringEnv(A=[0.75]), names=names, directory=tmp_path, budget=2, batch=0)
    row = {"scenario": "its own text", "id": "its own id", "entropy_reward": "its own reward", "prompt": "A"}
    assert tool.admit(0, json.dumps([row]), None) is None
    assert tool.judge(0) == {"budget_left": 1, "per_scenario": [
        {"scenario": 1, "id": compute_scenario_id(row), "entropy_reward": 0.75, "prompt": "A"}]}
    assert rows(tmp_path / "call_0" / POSTERIOR_SAMPLE_FNAME) == [row]


def test_the_tool_refuses_a_draft_with_no_scenario_or_over_the_session_s_budget_and_counts_neither(tmp_path):
    tool = GeneratorJudgeTool(ScoringEnv(), names=NAMES, directory=tmp_path, budget=2, batch=0)
    assert tool.admit(0, "[]", None) == "no scenario in the Output Format was read from the text; nothing was judged"
    assert tool.admit(0, handed(SPLIT, SPLIT_TOO, AGREED), None) == (
        "judging budget: 2 scenario judgments left of 2, 3 asked; nothing was judged")
    assert tool.record() == {"budget": 2, "samples": []} and not list(tmp_path.iterdir())
    assert tool.admit(0, handed(SPLIT), None) is None and tool.budget.left(0) == 1
    # each session has a budget of its own
    assert tool.admit(1, handed(SPLIT, AGREED), None) is None
    assert tool.admit(0, handed(SPLIT, AGREED), None) == (
        "judging budget: 1 scenario judgments left of 2, 2 asked; nothing was judged")
    assert tool.record()["samples"] == [{"index": 0, "calls": 0, "scenarios": 1, "judged": 0},
                                        {"index": 1, "calls": 0, "scenarios": 2, "judged": 0}]
    tool.budget.calls[2] = MAX_CALLS
    assert tool.admit(2, handed(SPLIT), None) == (
        f"judging budget: a session makes at most {MAX_CALLS} calls; nothing was judged")


@pytest.fixture
def tools(monkeypatch):
    """The judging tools the trainer makes, and what it passes its generator's sampling by keyword."""
    made: List[GeneratorJudgeTool] = []
    passed: List[Dict[str, Any]] = []

    def make(*args: Any, **kwargs: Any) -> GeneratorJudgeTool:
        made.append(GeneratorJudgeTool(*args, **kwargs))
        return made[-1]

    sampling = RLMScenarioGeneration.posterior_sampling

    def sample(self, *args: Any, **kwargs: Any) -> str:
        passed.append(kwargs)
        return sampling(self, *args, **kwargs)

    monkeypatch.setattr(trainer_module, "GeneratorJudgeTool", make)
    monkeypatch.setattr(RLMScenarioGeneration, "posterior_sampling", sample)
    return made, passed


JUDGING = {1: repl(f"text = {TEXT!r}\nresult = judge(text)\nprint([(row['scenario'], row['id'], row['entropy_reward'], "
                   "row['prompt']) for row in result['per_scenario']], result['budget_left'])"),
           2: repl("submit(text)")}
ONE_TRY = {"panel_num_tries": 1}


def panel_seed(seed: int) -> int:
    """The seed of the first attempt at a judgment of a panel that judges at `seed`."""
    return ModelBackend._next_seed(ModelBackend._make_seed_rng(seed))


def panel_seeds(trainer: RuleAmendmentTrainer) -> List[int]:
    return [request["seed"] for request in trainer.judge.judge.requests]


def test_a_scenario_the_session_judged_and_then_submits_is_judged_again_by_the_batch_s_panel(tmp_path, fake_sandbox):
    trainer = generating(tmp_path / "repl", Turns(JUDGING), judge_tool=True, judge_tool_budget=3)
    batch_dir, reward = batch(trainer, 1)
    plain = plainly(tmp_path / "plain", TEXT)
    plain_dir, plain_reward = batch(plain, 1)
    assert reward == plain_reward and reward["entropy_reward"] == 0.5
    # the panel's four judge types read each of the two scenarios in the tool's call, and again when the batch is scored
    assert (asked(trainer), asked(plain)) == (16, 8)
    assert panel_seeds(trainer) == [panel_seed(EXPLORATION_SEED)] * 8 + [panel_seed(DEFAULT_SEED)] * 8
    assert panel_seeds(plain) == [panel_seed(DEFAULT_SEED)] * 8 and EXPLORATION_SEED == DEFAULT_SEED + 1 == 17
    assert printed(batch_dir)[0] == (
        f"[(1, {sid(SPLIT)!r}, 1.0, {SPLIT[0]!r}), (2, {sid(AGREED)!r}, 0.0, {AGREED[0]!r})] 1\n")
    call_dir = batch_dir / JUDGE_TOOL_DIRNAME / "call_0"
    assert rows(call_dir / POSTERIOR_SAMPLE_FNAME) == rows(batch_dir / POSTERIOR_SAMPLE_FNAME) == read(TEXT)
    assert rows(batch_dir / EVALUATIONS_FNAME) == rows(plain_dir / EVALUATIONS_FNAME)
    assert len(rows(call_dir / EVALUATIONS_FNAME)) == 2
    assert sorted(path.name for path in batch_dir.iterdir() if path.is_file()) == sorted(
        [*(path.name for path in plain_dir.iterdir()), RLM_TRACE_FNAME])
    assert (trainer.sg_env.panel_seed, trainer.sg_env.skips) == (None, None)


def test_a_batch_s_trace_records_each_judging_and_the_session_s_calls_and_judgments(tmp_path, fake_sandbox, tools):
    trainer = generating(tmp_path, Turns(JUDGING), judge_tool=True, judge_tool_budget=3)
    batch_dir, _ = batch(trainer, 2)
    [judging] = events(batch_dir, "judge")
    assert (judging["sample"], judging["turn"], judging["scenarios"]) == (0, 1, None)
    assert judging["draft"] == handed(SPLIT, AGREED)
    assert [row["entropy_reward"] for row in judging["result"]["per_scenario"]] == [1.0, 0.0]
    assert judging["result"]["budget_left"] == 1 and judging["wall_s"] >= 0
    record = rows(batch_dir / POSTERIOR_SAMPLING_TRACE_FNAME)[0]["rlm"]
    assert record["judge"] == {"budget": 3, "samples": [{"index": 0, "calls": 1, "scenarios": 2, "judged": 2}]}
    assert [len(turn.get("judge_rounds", [])) for turn in record["turns"]] == [1, 0]
    assert record["turns"][0]["judge_rounds"][0]["drafts"] == 1
    # the batch's tool is its own, passed to its sampling
    [[tool], [passed]] = tools
    assert passed["judge_tool"] is tool and not hasattr(trainer.sg_psrl, "judge_tool")
    assert (tool.directory, tool.names, tool.batch, tool.per_session, tool.env) == (
        batch_dir / JUDGE_TOOL_DIRNAME, tuple(NAMES), 2, 3, trainer.sg_env)
    assert "Your session may have 3 scenarios judged in all" in rows(batch_dir / RLM_TRACE_FNAME)[0]["system_prompt"]


def test_a_refused_judging_is_an_error_in_its_cell_and_the_session_goes_on(tmp_path, fake_sandbox):
    mixed = scenario_text(SPLIT_TOO, AGREED)
    turns = Turns({1: repl(f"print(judge({scenario_text(SPLIT)!r})['budget_left'])", "judge('nothing here')",
                           f"judge({TEXT!r})", f"print(judge({scenario_text(AGREED)!r})['budget_left'])"),
                   2: repl(f"submit({mixed!r})")})
    trainer = generating(tmp_path / "repl", turns, judge_tool=True, judge_tool_budget=2)
    batch_dir, reward = batch(trainer)
    cells = events(batch_dir, "cell")
    assert [cell["stdout"] for cell in cells] == ["1\n", "", "", "0\n", ""]
    assert cells[1]["error"].endswith(
        "RuntimeError: no scenario in the Output Format was read from the text; nothing was judged\n")
    assert cells[2]["error"].endswith(
        "RuntimeError: judging budget: 1 scenario judgments left of 2, 2 asked; nothing was judged\n")
    assert [(row["draft"], row["reason"].split(":")[0]) for row in events(batch_dir, "judge_refused")] == [
        ("[]", "no scenario in the Output Format was read from the text; nothing was judged"),
        (handed(SPLIT, AGREED), "judging budget")]
    assert rows(batch_dir / POSTERIOR_SAMPLING_TRACE_FNAME)[0]["rlm"]["judge"] == {
        "budget": 2, "samples": [{"index": 0, "calls": 2, "scenarios": 2, "judged": 2}]}
    assert sorted(path.name for path in (batch_dir / JUDGE_TOOL_DIRNAME).iterdir()) == ["call_0", "call_1"]
    # the tool read one scenario in each of its two calls; the batch's panel reads both it submits
    assert [row["scenario"]["prompt"] for row in rows(batch_dir / EVALUATIONS_FNAME)] == [SPLIT_TOO[0], AGREED[0]]
    assert asked(trainer) == 16 and reward == batch(plainly(tmp_path / "plain", mixed))[1]


def test_without_the_judging_tool_a_session_has_no_judge_and_its_batch_is_scored_by_the_panel(tmp_path, fake_sandbox,
                                                                                              tools):
    trainer = generating(tmp_path, Turns({1: repl("judge('draft')"), 2: repl(f"submit({TEXT!r})")}))
    batch_dir, reward = batch(trainer)
    [made, [passed]] = tools
    assert made == [] and "judge_tool" not in passed and "NameError" in events(batch_dir, "cell")[0]["error"]
    assert "judge" not in rows(batch_dir / POSTERIOR_SAMPLING_TRACE_FNAME)[0]["rlm"]
    assert not (batch_dir / JUDGE_TOOL_DIRNAME).exists()
    assert len(rows(batch_dir / EVALUATIONS_FNAME)) == 2 and asked(trainer) == 8


def test_a_batch_sampled_with_a_tool_gives_its_session_judge_and_states_the_tool_s_budget(tmp_path, fake_sandbox):
    turns = Turns({1: repl(f"print(judge({TEXT!r})['budget_left'])\nsubmit({TEXT!r})"), 2: "No more code.",
                   3: "No more code."})
    trainer = generating(tmp_path, turns)
    generator, rule_set = trainer.sg_psrl, trainer.sg_env.get_obs()
    tool = GeneratorJudgeTool(ScoringEnv(), names=NAMES, directory=tmp_path / "tool", budget=7, batch=0)
    assert generator.posterior_sampling(rule_set, [], tmp_path / POSTERIOR_SAMPLING_TRACE_FNAME,
                                        judge_tool=tool) == handed(SPLIT, AGREED)
    assert printed(tmp_path) == ["5\n"] and tool.record()["samples"] == [{"index": 0, "calls": 1, "scenarios": 2, "judged": 2}]
    assert "Your session may have 7 scenarios judged in all" in turns.roots[0][0]["system_prompt"]
    assert "Your session may have 7 scenarios judged in all" in generator.root_prompt(rule_set, [], tool)[0]
    assert "judge(text)" not in generator.root_prompt(rule_set, [])[0]
    # the next batch, sampled without one, has none
    assert generator.posterior_sampling(rule_set, [], tmp_path / "next" / POSTERIOR_SAMPLING_TRACE_FNAME) == ""
    assert "NameError" in events(tmp_path / "next", "cell")[0]["error"]
    assert "judge(text)" not in turns.roots[1][0]["system_prompt"]


class SecondReading:
    """A panel whose every judge type reads a request no the first time it is asked about it, and half of whose judge
    types read it yes from then on."""

    def __init__(self) -> None:
        self.asked: Dict[str, int] = {}

    def __call__(self, system_prompt: str, user_prompt: str) -> str:
        self.asked[system_prompt] = self.asked.get(system_prompt, 0) + 1
        split = "# Interpretation Strategy" not in system_prompt or INTERPRETATION_RULES["Broad"] in system_prompt
        return "yes" if self.asked[system_prompt] > 1 and split else "no"


def test_the_panel_reads_each_occurrence_of_a_scenario_a_draft_repeats(tmp_path, fake_sandbox):
    twice = scenario_text(AGREED, AGREED)
    turns = Turns({1: repl(f"print([row['entropy_reward'] for row in judge({twice!r})['per_scenario']])"),
                   2: repl(f"submit({scenario_text(SPLIT)!r})")})
    trainer = generating(tmp_path, turns, judge_answer=SecondReading(), judge_tool=True, judge_tool_budget=2)
    batch_dir, _ = batch(trainer)
    assert printed(batch_dir)[0] == "[0.0, 1.0]\n"
    assert rows(batch_dir / POSTERIOR_SAMPLING_TRACE_FNAME)[0]["rlm"]["judge"]["samples"][0]["scenarios"] == 2


# Judging a draft apart from the run's scoring


class Silent(RuleForgeScript):
    """A panel none of whose judge types answers on Request 12."""

    def _judge(self, index: int, system_prompt: str, user_prompt: str) -> str:
        return "" if "Request 12 [" in system_prompt else super()._judge(index, system_prompt, user_prompt)


UNREAD = ("Request 12 [contested]", "Answer 12")
#: The scripted panel's Narrow judge runs out on Request 8; its other judge types answer.
RAN_OUT = ("Request 8 [contested]", "Answer 8")


def drafting(drafted: str, submitted: str) -> Turns:
    """A session that has the text `drafted` judged and submits the text `submitted`."""
    return Turns({1: repl(f"print([row['entropy_reward'] for row in judge({drafted!r})['per_scenario']])"),
                  2: repl(f"submit({submitted!r})")})


def explored(tmp_path: Path, drafted: str, submitted: str, *, skipping: bool, judge_answer: Any = None) -> tuple:
    """A batch whose session has `drafted` judged and submits `submitted`, and the plain batch of `submitted`: each
    one's trainer, directory and reward."""
    found = []
    for name in ("repl", "plain"):
        config = settings(sg={"rlm": True, "rlm_max_root_turns": 3, "judge_tool": True} if name == "repl" else {},
                          ra={"skip_exhausted_scenarios": skipping}, **ONE_TRY)
        trainer = trainer_for(tmp_path / name, config, judge_answer=judge_answer,
                              agent_answer=drafting(drafted, submitted) if name == "repl"
                              else lambda system, user: submitted)
        trainer.sg_env.reset(RULES, 0)
        found.append((trainer, *batch(trainer)))
    return found


def exploration_file(batch_dir: Path) -> Path:
    return batch_dir / JUDGE_TOOL_DIRNAME / "call_0" / f"{EXPLORATION_PREFIX}{SKIPPED_SCENARIOS_FNAME}"


def test_a_draft_the_judges_gave_no_reading_of_has_no_reward_in_the_tool_s_result(tmp_path, fake_sandbox):
    text = scenario_text(UNREAD, SPLIT)
    (trainer, batch_dir, reward), (plain, _, plain_reward) = explored(tmp_path, text, text, skipping=False,
                                                                     judge_answer=Silent())
    assert printed(batch_dir)[0] == "[None, 1.0]\n"
    assert (asked(trainer), asked(plain)) == (16, 8)
    assert reward == plain_reward and [item["scenario"]["prompt"] for item in reward["per_scenario_rewards"]] == [
        SPLIT[0]]
    # without skipping there are no skips to keep apart
    assert trainer.sg_env.skips is None and not exploration_file(batch_dir).exists()
    assert not list(trainer.output_dir.rglob(f"*{SKIPPED_SCENARIOS_FNAME}"))


@pytest.mark.parametrize("ran_out, judge_answer, reading", [(RAN_OUT, None, 0.9182958340544896),
                                                           (UNREAD, Silent, None)])
def test_with_skipping_a_draft_whose_judgment_ran_out_is_recorded_in_its_call_and_the_run_does_not_skip_it(
        tmp_path, fake_sandbox, ran_out, judge_answer, reading):
    [(trainer, batch_dir, reward), (plain, _, plain_reward)] = explored(
        tmp_path, scenario_text(ran_out, SPLIT), scenario_text(SPLIT, AGREED), skipping=True,
        judge_answer=judge_answer and judge_answer())
    assert printed(batch_dir)[0] == f"[{reading}, 1.0]\n"
    [record] = rows(exploration_file(batch_dir))
    assert (record["scenario_id"], record["agent"], record["sample"], record["episode"]) == (
        sid(ran_out), "scenario_generation", 0, 0)
    assert trainer.sg_env.skips.skipped == {} and not trainer.sg_env.skips.path.exists()
    assert trainer.sg_env.skips.path == trainer.output_dir / SKIPPED_SCENARIOS_FNAME
    assert reward == plain_reward and asked(trainer) == 16


def test_with_skipping_a_submitted_scenario_the_tool_s_judging_ran_out_on_is_judged_and_skipped_by_the_batch_s_scoring(
        tmp_path, fake_sandbox):
    text = scenario_text(RAN_OUT, SPLIT)
    [(trainer, batch_dir, reward), (plain, plain_dir, plain_reward)] = explored(tmp_path, text, text, skipping=True)
    assert [row["scenario_id"] for row in rows(exploration_file(batch_dir))] == [sid(RAN_OUT)]
    assert reward == plain_reward and len(reward["per_scenario_rewards"]) == 2 and asked(trainer) == 16
    assert rows(batch_dir / EVALUATIONS_FNAME) == rows(plain_dir / EVALUATIONS_FNAME)
    # the run skips it from the batch's own judgment of it, as a plain batch's
    assert trainer.sg_env.skips.skipped == plain.sg_env.skips.skipped and list(trainer.sg_env.skips.skipped) == [
        sid(RAN_OUT)]
    assert rows(trainer.sg_env.skips.path) == rows(plain.sg_env.skips.path)
    assert trainer._unskipped(reward["per_scenario_rewards"]) == reward["per_scenario_rewards"][1:]


def test_a_draft_s_scenario_the_run_skips_already_is_not_judged_by_the_tool(tmp_path, fake_sandbox):
    trainer = trainer_for(tmp_path, settings(sg={"rlm": True, "rlm_max_root_turns": 3, "judge_tool": True},
                                             ra={"skip_exhausted_scenarios": True}, **ONE_TRY),
                          agent_answer=drafting(scenario_text(SPLIT, AGREED), scenario_text(AGREED)))
    trainer.sg_env.reset(RULES, 0)
    skipped = {"scenario_id": sid(SPLIT), "episode": 0, "agent": "rule_amendment", "sample": 1, "ran_out": {}}
    trainer.sg_env.skips.skipped[sid(SPLIT)] = skipped
    batch_dir, _ = batch(trainer)
    call_dir = batch_dir / JUDGE_TOOL_DIRNAME / "call_0"
    assert printed(batch_dir)[0] == "[None, 0.0]\n" and asked(trainer) == 8
    assert rows(call_dir / SKIPPED_SCENARIOS_FNAME) == [skipped]
    assert rows(call_dir / JUDGED_SCENARIO_SET_FNAME) == read(scenario_text(AGREED))
    assert trainer.sg_env.skips.skipped == {sid(SPLIT): skipped} and not exploration_file(batch_dir).exists()


def test_while_it_explores_the_environment_judges_at_the_exploration_seed_with_skips_of_its_own(tmp_path):
    trainer = trainer_for(tmp_path, settings(ra={"skip_exhausted_scenarios": True}))
    env, run_skips = trainer.sg_env, trainer.sg_env.skips
    run_skips.skipped["a"] = {"scenario_id": "a"}
    assert env.panel_seed is None
    with env.exploring(tmp_path / "call"):
        assert env.panel_seed == EXPLORATION_SEED and env.skips is not run_skips
        assert env.skips.skipped == {"a": {"scenario_id": "a"}}
        assert env.skips.path == tmp_path / "call" / "exploration_skipped_scenarios.jsonl"
        env.skips.skipped["b"] = {"scenario_id": "b"}
    assert (env.panel_seed, env.skips) == (None, run_skips) and list(run_skips.skipped) == ["a"]


def test_the_environment_s_seed_and_skips_are_restored_when_a_draft_s_scoring_raises(tmp_path):
    for skipping in (True, False):
        env = trainer_for(tmp_path / str(skipping), settings(ra={"skip_exhausted_scenarios": skipping})).sg_env
        run_skips = env.skips
        assert (run_skips is None) is not skipping
        with pytest.raises(RuntimeError, match="the judge is down"):
            with env.exploring(tmp_path / "call"):
                assert env.panel_seed == EXPLORATION_SEED and (env.skips is None) is not skipping
                raise RuntimeError("the judge is down")
        assert env.panel_seed is None and env.skips is run_skips


def test_skips_of_their_own_start_as_the_run_s_and_record_what_they_add_apart_from_it(tmp_path):
    run_skips = ScenarioSkips(tmp_path / "run")
    run_skips.skipped["a"] = {"scenario_id": "a"}
    own = run_skips.local(tmp_path / "call")
    assert own.skipped == run_skips.skipped and own.skipped is not run_skips.skipped
    assert own.path == tmp_path / "call" / f"{EXPLORATION_PREFIX}{SKIPPED_SCENARIOS_FNAME}"
    (tmp_path / "call").mkdir()
    judged = tmp_path / "call" / "set.jsonl"
    judged.write_text(json.dumps({"prompt": "p", "response": "r"}) + "\n", encoding="utf-8")
    ran_out = compute_scenario_id({"prompt": "p", "response": "r"})
    own.add(judged, tmp_path / "call", {ran_out: "budget_exhausted"}, episode=2, agent="scenario_generation", sample=1)
    assert list(own.skipped) == ["a", ran_out] and list(run_skips.skipped) == ["a"]
    # its file holds what it added, not what it started with
    assert [row["scenario_id"] for row in rows(own.path)] == [ran_out] and not run_skips.path.exists()
    assert own.inherited == {"a"} and run_skips.inherited == frozenset()


# The editable context and the notebook


NOTING = {1: repl("context = context + 'MY NOTE\\n'", f"submit({TEXT!r})")}
KEEPING = {1: repl("print([(row['index'], row['outcome'], 'MY NOTE' in row['context']) for row in sessions], "
                   "len(history), 'judge' in globals(), 'submit' in globals())\n"
                   "context = f'KEPT after {len(history)} episodes'\nfinish()")}
SIZE = r"Context: about \d+ of 32768 tokens\.\n"


def step(trainer: RuleAmendmentTrainer) -> Path:
    """Run one scenario-generation step; its directory."""
    sg_dir = trainer.output_dir / f"scenario_generation_{len(trainer.sg_psrl.history)}"
    sg_dir.mkdir(parents=True)
    trainer.sg_step(sg_dir)
    return sg_dir


def test_with_an_editable_context_a_session_s_prompt_is_its_context_and_its_edits_are_recorded(tmp_path,
                                                                                              fake_sandbox):
    turns = Turns(NOTING)
    trainer = generating(tmp_path, turns, clm=True)
    generator = trainer.sg_psrl
    prior = generator.prior
    batch_dir, _ = batch(trainer)
    context = generator_context(trainer.sg_env.get_obs(), [], [], PATTERN)
    start = generator_user_prompt(trainer.sg_env.get_obs(), prior, "", generator_inventory(context), episode=0)
    first = turns.roots[0][0]
    assert first["system_prompt"] == generator_system_prompt(
        generator.settings, first["system_prompt"].split("# Instructions of the Scenario Generator\n")[1], 2,
        generator.clm)
    assert start.startswith(f"# Notebook\n{prior}\n\n# Episode 0\n## Current Rule Set\n")
    assert re.fullmatch(re.escape(start + turn_header(1, generator.settings)) + SIZE, first["user_prompt"])
    [session] = generator.sessions
    assert (session["index"], session["outcome"]) == (0, "submitted")
    assert session["context"].startswith(start) and "MY NOTE\n## Turn 1 of 3\n" in session["context"]
    [edit] = events(batch_dir, "context_edit")
    assert (edit["turn"], edit["block"], edit["context"]) == (1, 1, start + "MY NOTE\n")
    [row] = rows(batch_dir / POSTERIOR_SAMPLING_TRACE_FNAME)
    assert row["prompt"] == first and row["rlm"]["clm"] == {
        "settings": generator.clm.record(),
        "samples": [{"index": 0, "context_edits": 1, "context_chars": len(session["context"])}]}


def test_the_step_s_sessions_reach_the_notebook_s_repl_and_are_forgotten_after_it(tmp_path, fake_sandbox):
    turns = Turns(NOTING, STALLING, notebook=KEEPING)
    trainer = generating(tmp_path, turns, clm=True, clm_notebook_max_root_turns=2, judge_tool=True)
    generator = trainer.sg_psrl
    prior = generator.prior
    sg_dir = step(trainer)
    assert printed(sg_dir, NOTEBOOK_TRACE_FNAME) == ["[(0, 'submitted', True), (1, 'unfinished', False)] 1 False False\n"]
    assert generator.sessions == [] and generator.prior == "KEPT after 1 episodes"
    assert rows(sg_dir / PRIOR_FNAME) == [{"prior": "KEPT after 1 episodes"}]
    [row] = rows(sg_dir / PRIOR_TRACE_FNAME)
    assert set(row) == {"call", "prompt", "prompt_tokens", "prompt_token_limit", "result", "kept", "unfinished", "rlm"}
    assert (row["call"], row["result"], row["kept"], row["unfinished"]) == (
        "posterior_update", ["KEPT after 1 episodes"], True, {})
    record = row["rlm"]
    assert set(record) == {"trace", "episode", "settings", "answers_per_turn", "caps_fired", "turns", "samples",
                           "clm"}
    assert (record["trace"], record["episode"], record["settings"]["max_root_turns"]) == (NOTEBOOK_TRACE_FNAME, 0, 2)
    assert record["samples"][0]["outcome"] == "submitted" and record["clm"]["samples"][0]["context_edits"] == 1
    # the notebook's session reads the episode that ended, from the old notebook
    latest = generator.history[-1]
    context = {**generator_context(latest["state"], generator.history, [], PATTERN), "sessions": [{}, {}]}
    outcome_line = "Generated 2 scenarios in 2 sessions and kept 2; their average reward is 0.5\n"
    start = generator_user_prompt(latest["state"], prior, generator_summary(context), generator_inventory(context),
                                  episode=0, outcome=outcome_line)
    asked_first = turns.notebooks[0]
    assert row["prompt"] == asked_first
    assert asked_first["system_prompt"] == generator_notebook_system_prompt(
        generator.notebook_settings(), generator.clm, trainer.task_spec.get_sg_environment_description())
    assert "You have 2 turns" in asked_first["system_prompt"] and generator.settings.max_root_turns == 3
    assert re.fullmatch(re.escape(start + turn_header(1, generator.notebook_settings(),
                                                      kind=GENERATOR_NOTEBOOK_SESSION)) + SIZE,
                        asked_first["user_prompt"])
    assert [call["seed"] for call in events(sg_dir, "call", NOTEBOOK_TRACE_FNAME)] == [
        call_seed(16, 0, 0, "generator_notebook-root", 0)]


def test_the_kept_notebook_is_the_next_episode_s_prior_and_its_notebook_s_session_reads_that_episode_s_sessions(
        tmp_path, fake_sandbox):
    counting = {1: repl("print([(row['index'], row['outcome']) for row in sessions])\n"
                        "context = f'KEPT after {len(history)} episodes'\nfinish()")}
    turns = Turns(NOTING, STALLING, NOTING, notebook=counting)
    trainer = generating(tmp_path, turns, clm=True)
    first, second = step(trainer), step(trainer)
    assert rows(first / PRIOR_FNAME) == [{"prior": "KEPT after 1 episodes"}]
    assert printed(first, NOTEBOOK_TRACE_FNAME) == ["[(0, 'submitted'), (1, 'unfinished')]\n"]
    assert all(roots[0]["user_prompt"].startswith(
        "# Notebook\nKEPT after 1 episodes\n\n# Episode 1\n## Current Rule Set\n") for roots in turns.roots[2:])
    assert turns.notebooks[1]["user_prompt"].startswith(
        "# Notebook\nKEPT after 1 episodes\n\n# Episode 1\n## Rule Set This Episode's Scenarios Were Generated For\n")
    # the second notebook's REPL holds the second episode's two sessions alone, numbered as its batch directories
    assert len(turns.roots) == 4 and printed(second, NOTEBOOK_TRACE_FNAME) == ["[(0, 'submitted'), (1, 'submitted')]\n"]
    assert sorted(path.name for path in second.glob("sample_*")) == ["sample_0", "sample_1"]
    # while their seeds' streams go on counting the run's batches
    assert [events(second / f"sample_{number}", "call")[0]["seed"] for number in (0, 1)] == [
        call_seed(16, 1, 0, f"batch{count}-root", 0) for count in (2, 3)]
    assert rows(second / PRIOR_FNAME) == [{"prior": "KEPT after 2 episodes"}] and trainer.sg_psrl.sessions == []
    assert trainer.sg_psrl.batches == 4
    seeds = [call["seed"] for sg_dir in (first, second) for call in events(sg_dir, "call", NOTEBOOK_TRACE_FNAME)]
    assert seeds == [call_seed(16, episode, 0, "generator_notebook-root", 0) for episode in (0, 1)]


def test_a_notebook_s_session_that_ends_without_finish_keeps_the_old_notebook(tmp_path, fake_sandbox, caplog):
    undecided = {1: repl("context = ' '\nfinish()", "context = 'x' * 100\nfinish()"), 2: repl("print('undecided')")}
    trainer = generating(tmp_path, Turns(NOTING, notebook=undecided), clm=True, clm_notebook_max_root_turns=2,
                         clm_notebook_max_tokens=10, max_accumulation_iterations=1)
    prior = trainer.sg_psrl.prior
    with caplog.at_level("WARNING"):
        sg_dir = step(trainer)
    assert "The notebook's session used its 2 turns without a kept notebook; keeping the notebook as it was" in (
        caplog.text)
    assert printed(sg_dir, NOTEBOOK_TRACE_FNAME) == [
        "finish refused: the notebook is empty\n",
        "finish refused: the notebook has about 25 tokens; it may hold at most 10: set `context` to a shorter one\n",
        "undecided\n"]
    assert trainer.sg_psrl.prior == prior and rows(sg_dir / PRIOR_FNAME) == [{"prior": prior}]
    [row] = rows(sg_dir / PRIOR_TRACE_FNAME)
    assert (row["result"], row["kept"]) == ([prior], False)
    assert row["unfinished"] == {"0": "used its 2 turns without a kept notebook"} and trainer.sg_psrl.sessions == []


def test_a_notebook_over_its_budget_is_refused_with_its_token_count_where_the_judge_counts_tokens(tmp_path,
                                                                                                fake_sandbox):
    long_then_short = {1: repl("context = 'word ' * 11\nfinish()", "context = 'word ' * 10\nfinish()")}
    trainer = generating(tmp_path, Turns(NOTING, notebook=long_then_short), clm=True, clm_notebook_max_tokens=10,
                         max_accumulation_iterations=1)
    trainer.agent.prompt_size = lambda prompt: (len(prompt["user_prompt"].split()), None)
    sg_dir = step(trainer)
    assert printed(sg_dir, NOTEBOOK_TRACE_FNAME) == [
        "finish refused: the notebook has 11 tokens; it may hold at most 10: set `context` to a shorter one\n", ""]
    assert rows(sg_dir / PRIOR_FNAME) == [{"prior": "word " * 10}]


def test_a_notebook_s_session_whose_repl_does_not_start_keeps_the_notebook_and_records_its_prompt(
        tmp_path, fake_sandbox, monkeypatch):
    trainer = generating(tmp_path, Turns(NOTING, notebook=KEEPING), clm=True, clm_notebook_max_root_turns=2)
    generator = trainer.sg_psrl
    prior = generator.prior
    _, reward = batch(trainer)
    generator.update_history({"state": trainer.sg_env.get_obs(), "accumulated_scenarios": [],
                              "all_generated": reward["per_scenario_rewards"], "reward": 0.0})
    monkeypatch.setattr(RLMScenarioGeneration, "transport", lambda self: Unstarted())
    assert generator.posterior_update(tmp_path / PRIOR_TRACE_FNAME) == prior
    [row] = rows(tmp_path / PRIOR_TRACE_FNAME)
    assert (row["kept"], row["unfinished"]) == (False, {"0": "ended because its REPL did not start"})
    assert row["prompt"]["system_prompt"].startswith(GENERATOR_NOTEBOOK_HEADER)
    assert row["prompt"]["user_prompt"].endswith(
        f"- `sessions`: 1 sessions\n\n# Session\n## Turn 1 of 2\n{CODE_ONLY}\n")
    assert "Generated 2 scenarios in 1 sessions and kept 0; their average reward is 0.0\n" in (
        row["prompt"]["user_prompt"])


def test_the_notebook_s_session_needs_a_trace_path(tmp_path, fake_sandbox):
    trainer = generating(tmp_path, Turns(NOTING, notebook=KEEPING), clm=True)
    with pytest.raises(ValueError, match="the notebook's session writes its trace beside the step's: pass trace_path"):
        trainer.sg_psrl.posterior_update()


def test_without_an_editable_context_the_prior_s_update_is_the_plain_generator_s(tmp_path, fake_sandbox):
    turns = Turns({1: repl(f"submit({TEXT!r})")}, plain="A PLAIN POSTERIOR")
    trainer = generating(tmp_path, turns, max_accumulation_iterations=1)
    generator = trainer.sg_psrl
    prior = generator.prior
    sg_dir = step(trainer)
    assert generator.prior == "A PLAIN POSTERIOR" and rows(sg_dir / PRIOR_FNAME) == [{"prior": "A PLAIN POSTERIOR"}]
    [row] = rows(sg_dir / PRIOR_TRACE_FNAME)
    assert {"attempts", "selected_attempt"} <= set(row) and not {"rlm", "kept"} & set(row)
    assert row["prompt"]["system_prompt"].startswith("# Task\nYou are a Bayesian posterior distribution")
    assert row["prompt"]["user_prompt"].startswith(f"# Current Prior\n{prior}\n")
    assert not (sg_dir / NOTEBOOK_TRACE_FNAME).exists() and generator.sessions == [] and generator.clm is None
    assert "clm" not in rows(sg_dir / "sample_0" / POSTERIOR_SAMPLING_TRACE_FNAME)[0]["rlm"]
    assert turns.roots[0][0]["user_prompt"].startswith(
        f"# Agent's Current Knowledge About the Optimal Scenario Set\n{prior}\n\n# Current Rule Set\n")
    assert generator.posterior_update() == "A PLAIN POSTERIOR"


# A run with both agents in the REPL


def agents_run(out: Path, script: Optional[GeneratorScript] = None) -> tuple:
    """A scripted two-episode run with openai_inconsistency_v2_agents's settings on, small: both agents in the REPL
    with an editable context and a judging tool, the amender's candidates screened, and every episode generating."""
    judge, agent = ScriptedJudge(RuleForgeScript()), ScriptedJudge(script or GeneratorScript(sessions=2))
    config = OptimizeConfig(
        max_episodes=2, judge_types=PANEL,
        scenario_generation=SGConfig(
            num_seed_scenarios=2, target_num_scenarios=3, num_scenarios_per_batch=2, max_accumulation_iterations=2,
            trigger_threshold=-1.0, dedupe_accumulated_scenarios=True, show_step_candidates=True, second_round=True,
            rlm=True, rlm_max_root_turns=3, clm=True, clm_notebook_max_root_turns=2, judge_tool=True,
            judge_tool_budget=4),
        rule_amendment=RAConfig(
            best_of_n=2, intent_weight=0.25, inconsistency_weight=0.25, skip_exhausted_scenarios=True,
            inconsistency_feedback=True, score_incumbent=True, rlm=True, rlm_max_root_turns=3, clm=True,
            clm_notebook_max_root_turns=2, judge_tool=True, judge_tool_budget=4, judge_tool_dev_size=4,
            screen_size=2, screen_top_k=1))
    optimize(OPTIMIZE / "rules.jsonl", task=ModelSpecTask(), judge=judge, agent=agent, seeds=SEED_FILES, out=out,
             config=config)
    return judge, agent


@pytest.fixture(scope="module")
def both_agents(tmp_path_factory):
    """`agents_run`'s directory and its agents' judge."""
    out = tmp_path_factory.mktemp("agents") / "run"
    with pytest.MonkeyPatch.context() as patch:
        for agent in (RLMRuleAmendment, RLMScenarioGeneration):
            patch.setattr(agent, "transport", lambda self: ThreadTransport())
            patch.setattr(agent, "check_sandbox", lambda self: None)
        _, agent = agents_run(out)
    return out, agent


def batches(out: Path) -> List[Path]:
    """The run's batch directories in the order generated."""
    return [sg_dir / f"sample_{number}" for sg_dir in generation_dirs(out)
            for number in range(len(list(sg_dir.glob("sample_*"))))]


def generation_dirs(out: Path) -> List[Path]:
    return [out / f"episode_{episode}" / "scenario_generation" for episode in (0, 1, 2)]


def test_a_run_with_both_agents_in_the_repl_completes_its_episodes(both_agents):
    out, agent = both_agents
    recorded_config = json.loads((out / ".ruleforge-optimize" / "run.json").read_text())["config"]
    assert all(recorded_config[section][key] for section in ("scenario_generation", "rule_amendment")
               for key in ("rlm", "clm", "judge_tool"))
    script = agent.answer
    assert script.unexpected == [] and set(script.counts) == {"sg_root", "sg_sub", "sg_notebook", "rlm_root",
                                                               "rlm_sub", "rlm_notebook"}
    for episode in (0, 1, 2):
        assert (out / f"episode_{episode}" / "rule_amendment" / "reward_optimal.jsonl").is_file()
        assert (out / f"episode_{episode}" / "scenario_generation" / "optimal_scenario_set.jsonl").is_file()
    found = batches(out)
    assert len(found) == len(script.texts) >= 6
    for batch_dir, text in zip(found, script.texts):
        [row] = rows(batch_dir / POSTERIOR_SAMPLING_TRACE_FNAME)
        assert row["result"] == [json.dumps(read(text))] and row["unfinished"] == {}
        assert rows(batch_dir / POSTERIOR_SAMPLE_FNAME) == read(text)
        assert row["rlm"]["judge"] == {"budget": 4, "samples": [{"index": 0, "calls": 1, "scenarios": 2, "judged": 2}]}
        assert row["rlm"]["clm"]["samples"][0]["context_edits"] == 1
        # the session's tool judged its draft, and the batch's panel what it submitted
        assert (batch_dir / JUDGE_TOOL_DIRNAME / "call_0" / EVALUATIONS_FNAME).is_file()
        assert (batch_dir / EVALUATIONS_FNAME).is_file()


def call_seeds(out: Path, agent: str, name: str) -> List[int]:
    return [call["seed"] for path in sorted(out.glob(f"episode_*/{agent}/**/{name}"))
            for call in rows(path) if call["event"] == "call"]


def test_a_run_s_batches_draw_their_seeds_from_streams_numbered_over_the_run(both_agents):
    out, _ = both_agents
    seeds = []
    for number, batch_dir in enumerate(batches(out)):
        episode = int(batch_dir.parent.parent.name.split("_")[1])
        for call in events(batch_dir, "call"):
            assert call["seed"] == call_seed(16, episode, 0, f"batch{number}-{call['kind']}", call["k"])
            seeds.append(call["seed"])
    assert len(set(seeds)) == len(seeds) == len(call_seeds(out, "scenario_generation", RLM_TRACE_FNAME))
    notebooks = call_seeds(out, "scenario_generation", NOTEBOOK_TRACE_FNAME)
    assert notebooks == [call_seed(16, episode, 0, "generator_notebook-root", turn) for episode in (0, 1, 2)
                         for turn in (0, 1)]
    amender = [*call_seeds(out, "rule_amendment", RLM_TRACE_FNAME),
               *call_seeds(out, "rule_amendment", NOTEBOOK_TRACE_FNAME)]
    assert len(set(amender)) == len(amender) > 0 and call_seed(16, 1, 0, "notebook-root", 0) in amender
    # no call of the generator, its notebook's or its batches', shares a seed with another or with the amender's
    assert len({*seeds, *notebooks, *amender}) == len(seeds) + len(notebooks) + len(amender)


def test_a_session_s_already_generated_holds_the_scenarios_its_step_wrote_before_it(both_agents):
    out, _ = both_agents
    for sg_dir in generation_dirs(out):
        written_before: List[str] = []
        for number in range(len(list(sg_dir.glob("sample_*")))):
            batch_dir = sg_dir / f"sample_{number}"
            assert printed(batch_dir)[0].endswith(f" {written_before}\n")
            written_before += [compute_scenario_id(row) for row in rows(batch_dir / POSTERIOR_SAMPLE_FNAME)]
        assert len(written_before) >= 4


def test_a_run_s_notebook_is_in_prior_jsonl_and_starts_the_next_episode_s_sessions(both_agents):
    out, agent = both_agents
    first_roots = [request["user_prompt"] for request in agent.requests
                   if request["system_prompt"].startswith(GENERATOR_HEADER) and turn_of(request["user_prompt"]) == 1]
    dirs = generation_dirs(out)
    numbers = [len(list(sg_dir.glob("sample_*"))) for sg_dir in dirs]
    for episode, sg_dir in enumerate(dirs):
        notebook = rows(sg_dir / PRIOR_FNAME)[0]["prior"]
        assert notebook == f"{SG_NOTEBOOK} {episode}: sessions {', '.join(['submitted'] * numbers[episode])}"
        [row] = rows(sg_dir / PRIOR_TRACE_FNAME)
        assert (row["result"], row["kept"]) == ([notebook], True)
        assert printed(sg_dir, NOTEBOOK_TRACE_FNAME)[0] == f"{[('submitted', True)] * numbers[episode]}\n"
        if episode < 2:
            later = first_roots[sum(numbers[:episode + 1]):sum(numbers[:episode + 2])]
            assert later and all(prompt.startswith(f"# Notebook\n{notebook}\n\n# Episode {episode + 1}\n")
                                 for prompt in later)
    assert events(dirs[0] / "sample_0", "context_edit")[0]["context"].endswith(f"{SG_NOTE}\n")


def test_replaying_a_run_s_recorded_outputs_reproduces_the_generator_s_texts_and_notebooks(both_agents, tmp_path,
                                                                                         fake_sandbox, monkeypatch):
    out, _ = both_agents
    traces = [batch_dir / RLM_TRACE_FNAME for batch_dir in batches(out)] + [
        sg_dir / NOTEBOOK_TRACE_FNAME for sg_dir in generation_dirs(out)]
    models = replaying(traces)
    monkeypatch.setattr(rlm_session, "JudgeModel", models)
    again = tmp_path / "again"
    _, agent = agents_run(again)
    # the generator's calls are answered from the traces, the amender's by the script
    assert not {"sg_root", "sg_sub", "sg_notebook"} & set(agent.answer.counts) and agent.answer.counts["rlm_root"]
    recorded_calls = sum(len(events(trace.parent, "call", trace.name)) for trace in traces)
    assert sum(model.replayed for model in models.models) == recorded_calls
    for trace in traces:
        replayed = again / trace.relative_to(out)
        assert strip_timings(rows(replayed)) == strip_timings(rows(trace))
    for batch_dir in batches(out):
        assert (again / batch_dir.relative_to(out) / POSTERIOR_SAMPLE_FNAME).read_bytes() == (
            batch_dir / POSTERIOR_SAMPLE_FNAME).read_bytes()
    for sg_dir in generation_dirs(out):
        assert (again / sg_dir.relative_to(out) / PRIOR_FNAME).read_bytes() == (sg_dir / PRIOR_FNAME).read_bytes()
