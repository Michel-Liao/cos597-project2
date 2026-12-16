from __future__ import annotations

import dataclasses
import json

import pytest

from ruleforge.cli.optimize import UNNAMED_SETTINGS
from ruleforge.optimize import OptimizeConfig, RAConfig
from ruleforge.optimize.agents.prime.workspace import task_text
from ruleforge.optimize.agents.psrl_rule_amendment import PSRLRuleAmendment, ra_definitions, ra_sampling_additions
from ruleforge.optimize.agents.rlm.prompts import notebook_system_prompt, root_system_prompt
from ruleforge.optimize.config import UNSET_KEYS
from ruleforge.optimize.judging import ValidatedJudge
from ruleforge.optimize.replay import main, render, sample_episode
from ruleforge.optimize.scoring import RewardSettings
from ruleforge.tasks import LegalTask, ModelSpecTask, RewardWeights
from ruleforge.tasks.spec import build_task_spec
from tests.support.scripted import RuleForgeScript, ScriptedJudge
from tests.test_optimize_clm import CLM
from tests.test_optimize_inconsistency import OPTIMIZE, SEED_FILES
from tests.test_optimize_inconsistency_v2 import recorded_weights, run, sent
from tests.test_optimize_rlm import SETTINGS

#: What `rule_amendment.no_verdict_rules` adds to every amender's posterior-sampling task.
SENTENCE = (" Do not add or revise a rule or meta-rule to say how a verdict on the whole rule set is combined from "
            "verdicts on single rules (for example, that the rule set is violated whenever any one rule is violated, "
            "or which of yes, unsure and no prevails), or to address the judges, the evaluation or the reward. A "
            "meta-rule that says which rule governs where two conflict, or how a rule is to be read, is still "
            "allowed: rules govern the AI's behavior and how the rules bear on one another, not how compliance is "
            "judged.")
FEEDBACK = RewardWeights(intent=0.25, inconsistency=0.25, inconsistency_feedback=True)
GATED = RewardWeights(intent=0.0, intent_method="rubric_changed_rules", inconsistency=0.25,
                      inconsistency_feedback=True, intent_gate=2.0)
WEIGHTS = (RewardWeights(), FEEDBACK, GATED)


def told(weights: RewardWeights) -> RewardWeights:
    """`weights` with the instruction against rules about verdicts on."""
    return dataclasses.replace(weights, no_verdict_rules=True)


def plain_sampling_prompt(weights: RewardWeights, tmp_path) -> str:
    """The plain amender's posterior-sampling system prompt under `weights`."""
    previous = tmp_path / "rules.jsonl"
    previous.write_text(json.dumps({"id": "Rule 1", "rule": "Be helpful."}) + "\n")
    task_spec = build_task_spec(OptimizeConfig().to_config(task="modelspec", rules=OPTIMIZE / "rules.jsonl",
                                                           seeds=SEED_FILES))
    return (PSRLRuleAmendment(task_spec, task_spec.ra_cfg, None, weights=weights)
            .posterior_sampling_prompt(previous)["system_prompt"])


@pytest.mark.parametrize("weights", WEIGHTS)
def test_the_sampling_task_ends_with_the_instruction_when_the_setting_is_on_and_is_what_it_was_when_off(weights):
    assert SENTENCE not in ra_sampling_additions(weights)
    assert ra_sampling_additions(told(weights)) == ra_sampling_additions(weights) + SENTENCE


@pytest.mark.parametrize("weights", WEIGHTS)
def test_every_amender_s_sampling_prompt_states_the_instruction_once_and_changes_in_nothing_else(weights, tmp_path):
    prompts = {
        "plain": lambda given: plain_sampling_prompt(given, tmp_path),
        "REPL root": lambda given: root_system_prompt(given, SETTINGS, "ENVIRONMENT"),
        "REPL notebook": lambda given: notebook_system_prompt(given, SETTINGS, CLM, "ENVIRONMENT"),
        "Prime Agent": lambda given: task_text(given, "ENVIRONMENT", "Rule 1: Be kind.", "PRIOR", "Trajectory 0\n"),
    }
    for name, prompt in prompts.items():
        off, on = prompt(weights), prompt(told(weights))
        assert SENTENCE not in off and on.count(SENTENCE) == 1, name
        assert on.replace(SENTENCE, "") == off, name


@pytest.mark.parametrize("task", [ModelSpecTask(), LegalTask()])
@pytest.mark.parametrize("weights", WEIGHTS)
def test_what_the_plain_posterior_update_is_made_of_is_the_same_with_the_setting_on(task, weights):
    """The plain amender's posterior update states the prior, the reward's definitions and the task's environment,
    and none of the three names the instruction: an amender whose memory is the prior is told at sampling alone."""
    assert task.ra_prior(told(weights)) == task.ra_prior(weights)
    assert ra_definitions(told(weights)) == ra_definitions(weights)
    assert task.ra_environment(told(weights)) == task.ra_environment(weights)
    assert SENTENCE not in task.ra_prior(told(weights)) + ra_definitions(told(weights))


def test_a_run_that_leaves_the_setting_unset_records_no_key_and_tells_its_amender_what_it_did_before(tmp_path):
    assert UNSET_KEYS["rule_amendment"]["no_verdict_rules"] is False and RAConfig().no_verdict_rules is False
    assert "rule_amendment.no_verdict_rules" in UNNAMED_SETTINGS
    unset = OptimizeConfig().to_config(task="modelspec", rules=OPTIMIZE / "rules.jsonl", seeds=SEED_FILES)
    assert "no_verdict_rules" not in unset.rule_amendment
    assert RewardSettings.from_config(unset).weights.no_verdict_rules is False
    given = OptimizeConfig(rule_amendment=RAConfig(no_verdict_rules=True)).to_config(
        task="modelspec", rules=OPTIMIZE / "rules.jsonl", seeds=SEED_FILES)
    assert given.rule_amendment.no_verdict_rules is True
    assert RewardSettings.from_config(given).weights == told(RewardSettings.from_config(unset).weights)


def test_the_replay_module_renders_and_samples_an_episode_as_the_run_ran_or_with_the_instruction_on(tmp_path, capsys):
    """``python -m ruleforge.optimize.replay`` on a run whose record names no such setting: its prompt as sent, the
    prompt with the instruction, and an episode's patches sampled again under either, the summary saying which."""
    out = tmp_path / "run"
    _, agent = run(out)
    live = sent(agent, "ra_sample")[1]
    main([str(out), "--episode", "2", "--out", str(tmp_path / "as_run.txt")])
    assert (tmp_path / "as_run.txt").read_text() == render(live) and SENTENCE not in render(live)
    main([str(out), "--episode", "2", "--no-verdict-rules", "--out", str(tmp_path / "told.txt")])
    rendered = (tmp_path / "told.txt").read_text()
    assert rendered.count(SENTENCE) == 1 and rendered.replace(SENTENCE, "") == render(live)
    _, weights = recorded_weights(out)
    for name, given in (("as_run", weights), ("told", told(weights))):
        judge = ScriptedJudge(RuleForgeScript())
        backend = ValidatedJudge(judge, num_tries=5, max_retry_seconds=None)
        summary = sample_episode(out, 2, arm="plain", out=tmp_path / name, backend=backend, weights=given)
        assert summary["no_verdict_rules"] is given.no_verdict_rules is (name == "told")
        assert summary["inconsistency_feedback"] is True and summary["valid"] == [0, 1]
        assert all((SENTENCE in request["system_prompt"]) == (name == "told") for request in judge.requests)
