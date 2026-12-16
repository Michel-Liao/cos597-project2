from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest
from omegaconf import OmegaConf

from ruleforge.cli import optimize as cli_optimize
from ruleforge.core.constants import (PATCH_ERROR_FNAME, POSTERIOR_SAMPLE_FNAME, POSTERIOR_SAMPLING_TRACE_FNAME,
                                      PRIOR_TRACE_FNAME, RLM_TRACE_FNAME)
from ruleforge.judges.backend import SEED_LOCAL_DETERMINISTIC, GenerationOutcome
from ruleforge.judges.base import Capabilities
from ruleforge.judges.batch_api import BatchSpendNotConfirmed, spend_confirmed, spend_is_confirmed
from ruleforge.optimize import OptimizeConfig, RAConfig
from ruleforge.optimize.agents.rlm import RLMRuleAmendment, RLMSettings, SandboxUnavailable, amender as rlm_amender
from ruleforge.optimize.agents.rlm import context as rlm_context
from ruleforge.optimize.agents.rlm import session as rlm_session
from ruleforge.optimize.agents.rlm.loop import (ANSWERS_PER_TURN, CODE_BLOCK, JudgeModel, RLMSampler, RLMTrace, Sample,
                                               call_seed)
from ruleforge.optimize.agents.rlm.prompts import (ASKED_AGAIN, CODE_ONLY, PATCH_SESSION, ROOT_HEADER,
                                                   SUB_SYSTEM_PROMPT, render_turn, repl_rules, root_system_prompt,
                                                   sub_answer, turn_header)
from ruleforge.optimize.agents.rlm.sandbox import CellResult, SandboxLimits
from ruleforge.optimize.config import RLM_KEYS
from ruleforge.optimize.judging import ValidatedJudge
from ruleforge.optimize.replay import amender_at, main, run_config, sample_episode
from ruleforge.rulesets.rules import build_rule_set_string_from_file
from ruleforge.tasks.history import RewardWeights
from ruleforge.tasks.spec import build_task_spec
from tests.support.rlm import (SAMPLE_RULES, PlainProcessTransport, RecordedModel, RLMScript, ScriptedModel,
                               ThreadTransport, is_root, outcome, repl, strip_timings, turn_of)
from tests.support.scripted import CLARIFIED, RuleForgeScript, ScriptedJudge
from tests.test_optimize_inconsistency_v2 import FEEDBACK, composed, recorded_weights, run

SETTINGS = RLMSettings(max_root_turns=3, max_sub_calls=4, step_wall_seconds=600)
RULES_TEXT = "Meta-Rule 1: Rule 2 governs.\nRule 1: Be kind.\nRule 2: Be brief."
CONTEXT = {"rules": {"Meta-Rule 1": "Rule 2 governs.", "Rule 1": "Be kind.", "Rule 2": "Be brief."},
           "history": [], "candidates": [], "scenarios": {}}


def rows(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def fake_sandbox(monkeypatch):
    """The REPL amender on the test-only thread fake, its preflight skipped."""
    monkeypatch.setattr(RLMRuleAmendment, "transport", lambda self: ThreadTransport())
    monkeypatch.setattr(RLMRuleAmendment, "check_sandbox", lambda self: None)


# The settings


def test_with_the_repl_amender_off_a_run_records_none_of_its_keys_and_with_it_on_every_cap():
    def recorded(**settings: Any) -> Dict[str, Any]:
        config = OptimizeConfig(rule_amendment=RAConfig(inconsistency_weight=0.25, **settings))
        return OmegaConf.to_container(config.to_config(task="modelspec", rules="r.jsonl", seeds={
            "good": "g.jsonl", "bad": "b.jsonl"}))["rule_amendment"]

    off, on = recorded(), recorded(rlm=True, rlm_max_root_turns=6)
    assert not {"rlm", *RLM_KEYS} & set(off)
    assert on == {**off, "rlm": True, **{key: getattr(RAConfig(), key) for key in RLM_KEYS}, "rlm_max_root_turns": 6}
    named = [key for key in cli_optimize.UNNAMED_SETTINGS if key.startswith("rule_amendment.rlm")]
    assert named == ["rule_amendment.rlm", *(f"rule_amendment.{key}" for key in RLM_KEYS)]
    assert [item.name for item in dataclasses.fields(RLMSettings) if item.name != "root_temperature"] == [
        key[len("rlm_"):] for key in RLM_KEYS]
    assert cli_optimize._adding("rule_amendment.rlm_max_sub_calls") == "++"


def test_the_named_config_is_openai_inconsistency_v2_with_the_repl_amender_on():
    first, second = composed("modelspec/openai_inconsistency_v2"), composed("modelspec/openai_inconsistency_v2_rlm")
    assert second["task_name"] == "openai_inconsistency_v2_rlm"
    assert second["rule_amendment"] == {**first["rule_amendment"], "rlm": True,
                                        **{key: getattr(RAConfig(), key) for key in RLM_KEYS}}
    assert {**second, "task_name": None, "rule_amendment": None} == {**first, "task_name": None,
                                                                     "rule_amendment": None}
    settings = RLMSettings.from_config(OmegaConf.create(second["rule_amendment"]))
    assert settings == RLMSettings() and settings.sub_max_new_tokens == second["eval_cfg"]["panel_max_new_tokens"]


def test_one_cap_of_the_named_config_overrides_alone_and_converts_to_the_dataclass():
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()
    try:
        with initialize_config_dir(config_dir=str(Path(__file__).resolve().parents[1] / "configs"), version_base=None):
            config = compose(config_name="config", overrides=["task=modelspec/openai_inconsistency_v2_rlm",
                                                               "rule_amendment.rlm_max_root_turns=6"])
    finally:
        GlobalHydra.instance().clear()
    amendment = OmegaConf.to_container(config.rule_amendment)
    built = RAConfig(**{key: value for key, value in amendment.items() if key != "initial_rule_set_path"})
    assert (built.rlm, built.rlm_max_root_turns, RLMSettings.from_config(config.rule_amendment).max_root_turns) == (
        True, 6, 6)


@pytest.mark.parametrize("given, match", [
    ({"max_root_turns": 0}, "rlm_max_root_turns=0"), ({"max_root_turns": True}, "rlm_max_root_turns=True"),
    ({"max_sub_calls": -1}, "rlm_max_sub_calls=-1"), ({"max_stdout_chars": 10}, "at least 30"),
    ({"cell_wall_seconds": 0}, "rlm_cell_wall_seconds=0"), ({"step_wall_seconds": float("inf")}, "finite"),
    ({"sub_temperature": -1}, "rlm_sub_temperature=-1"), ({"root_temperature": "hot"}, "posterior_sampling"),
])
def test_a_cap_out_of_its_range_is_refused(given, match):
    with pytest.raises(ValueError, match=match):
        RLMSettings(**given)


def test_the_settings_read_a_config_s_keys_its_defaults_for_the_rest_and_size_the_worker():
    settings = RLMSettings.from_config({"rlm_max_sub_calls": 0, "rlm_cell_cpu_seconds": None,
                                        "posterior_sampling_temperature": 0.7})
    assert (settings.max_sub_calls, settings.cell_cpu_seconds, settings.root_temperature) == (0, 30.0, 0.7)
    assert settings.limits() == SandboxLimits(cell_cpu_seconds=30.0, lifetime_cpu_seconds=2400 + 120)
    record = settings.record()
    assert record["stored_stdout_chars"] == 60000 and record["cpu_seconds"] == 2520


# The prompts


@pytest.mark.parametrize("weights", [RewardWeights(), FEEDBACK])
def test_the_root_prompt_states_the_task_the_repl_and_the_patch_format(weights):
    text = root_system_prompt(weights, SETTINGS, "ENVIRONMENT")
    assert text.startswith(ROOT_HEADER) and text.endswith("# Environment Description Given to the Agent\nENVIRONMENT")
    assert f"# The REPL\n{repl_rules(SETTINGS)}\n" in text
    assert "You have 4 sub-calls for the whole session" in text and "You have 3 turns" in text
    assert "*SEARCH/REPLACE block* Rules" in text and "Meta-rules must come before other regular rules." in text
    assert ("`indicator`: 1 inconsistent" in text) == weights.inconsistency_feedback
    assert ("`intent_per_rule`" in text) == (weights.intent > 0)
    assert "There are no sub-calls" in root_system_prompt(weights, dataclasses.replace(SETTINGS, max_sub_calls=0), "")


def test_the_shared_repl_instructions_ask_for_code_blocks_and_nothing_else_with_what_is_said_in_comments():
    text = repl_rules(SETTINGS)
    assert text.startswith("You work in turns. Each answer you give must be Python code in one or more ```repl``` "
                           "blocks and nothing else (```python and ```py blocks run too; other fenced blocks do not). ")
    assert ("Nothing outside a block is run, so anything you have to say goes in `#` comments beside the code; an "
            "answer with no such block, or with only blank lines and comments in its blocks, runs nothing. ") in text


def test_a_turn_s_header_asks_for_code_alone_for_one_block_when_asked_again_and_for_the_answer_in_the_last_turn():
    assert turn_header(1, SETTINGS) == f"## Turn 1 of 3\n{CODE_ONLY}\n" == (
        "## Turn 1 of 3\nAnswer with one or more ```repl``` blocks and nothing else.\n")
    assert turn_header(1, SETTINGS, again=True) == f"## Turn 1 of 3, asked again\n{ASKED_AGAIN}\n" == (
        "## Turn 1 of 3, asked again\nAnswer with one ```repl``` block and nothing else.\n")
    assert PATCH_SESSION.last_turn.startswith("Call `submit` with your patch in this turn's code")
    assert turn_header(3, SETTINGS) == f"## Turn 3 of 3: your last\n{PATCH_SESSION.last_turn} {CODE_ONLY}\n"
    assert turn_header(2, SETTINGS, last=True) == (
        f"## Turn 2 of 3: your last (the step's time is nearly out)\n{PATCH_SESSION.last_turn} {CODE_ONLY}\n")
    assert turn_header(2, SETTINGS, last=True, again=True) == (
        "## Turn 2 of 3, asked again: your last (the step's time is nearly out)\n"
        f"{PATCH_SESSION.last_turn} {ASKED_AGAIN}\n")


def test_a_past_turn_shows_its_answer_its_blocks_output_and_errors_and_its_notes():
    cell = CellResult(code="x", stdout_shown="out", stdout="out", stdout_chars=3, error="Traceback\n", cpu_s=0,
                      wall_s=0, timed_out=False)
    empty = dataclasses.replace(cell, stdout_shown="", error=None)
    text = render_turn(turn_header(2, SETTINGS), "ANSWER", [cell, empty], ["a note"])
    assert text == (f"## Turn 2 of 3\n{CODE_ONLY}\n### Your answer\nANSWER\n### REPL output\n"
                    "[block 1]\nout\nTraceback\n[block 2]\n(no output)\n[a note]\n")


def test_a_sub_call_without_an_answer_is_a_marker_in_brackets():
    assert sub_answer("yes", None, 10) == "yes"
    assert sub_answer(None, "finished on length", 10) == (
        "[no answer: the sub-call reached its 10-token output cap before answering]")
    assert sub_answer(None, "failed in transport: x", 10) == "[no answer: the sub-call failed in transport: x]"
    assert sub_answer("", None, 10) == "[no answer: the sub-call returned nothing]"


# The context, from a scripted run's files


@pytest.fixture(scope="module")
def v2_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("rlm") / "run"
    run(out)
    return out


def rebuilt(out: Path, episode: int, weights: RewardWeights, monkeypatch):
    monkeypatch.setattr(RLMRuleAmendment, "check_sandbox", lambda self: None)
    task_spec = build_task_spec(run_config(out))
    return amender_at(out, episode, task_spec, weights, amender=RLMRuleAmendment)


def test_the_repl_holds_every_trajectory_with_its_readings_and_the_last_episode_s_candidates(v2_run, monkeypatch):
    agent, previous = rebuilt(v2_run, 2, FEEDBACK, monkeypatch)
    context = rlm_context.build_context(agent.full_history, previous, FEEDBACK, ("prompt", "response"))
    assert list(context["rules"])[0] == "Meta-Rule 1" and [row["index"] for row in context["history"]] == [0, 1]
    for row in context["history"]:
        assert row["per_scenario"] and all(set(item) == {"id", "entropy_reward", "inconsistency"}
                                           for item in row["per_scenario"])
        assert {"yes_rules", "no_yes"} <= set(row) and set(row["reward"]) >= {"effective", "entropy", "intent",
                                                                               "inconsistency", "scored"}
        assert all(item["inconsistency"] is not None for item in row["per_scenario"])
    # the plain history keeps the readings of the last trajectory only; the REPL's has them all
    assert "per_scenario" not in agent.history[0]["inconsistency"]
    candidates = {row["index"]: row for row in context["candidates"]}
    assert set(candidates) == {0, 1, -1} and candidates[-1]["incumbent"] and candidates[-1]["patch"] is None
    assert all(candidates[index]["scored"] and CLARIFIED in candidates[index]["patch"]
               and candidates[index]["patch_error"] is None and candidates[index]["per_scenario"] for index in (0, 1))
    assert sum(row["chosen"] for row in candidates.values()) == 1
    ids = {item["id"] for row in context["history"] for item in row["per_scenario"]}
    assert ids <= set(context["scenarios"]) and set(next(iter(context["scenarios"].values()))) == {"prompt",
                                                                                                    "response"}
    text = rlm_context.summary(context, agent.full_history, FEEDBACK)
    assert text.count("Trajectory ") == 2 and "Inconsistent scenarios by single rule with a yes verdict" in text
    # the intent rubric's level texts, which the plain history shows beside a flagged score
    assert sorted(context["intent_rubric"]) == ["0", "1", "2", "3", "4"] and "absurd" in context["intent_rubric"]["4"]
    assert "intent_rubric" not in rlm_context.build_context(agent.full_history, previous, dataclasses.replace(
        FEEDBACK, intent=0.0), ("prompt",))


def test_with_the_feedback_off_the_repl_holds_no_reading_or_count(v2_run, monkeypatch):
    weights = dataclasses.replace(FEEDBACK, inconsistency_feedback=False)
    agent, previous = rebuilt(v2_run, 2, weights, monkeypatch)
    context = rlm_context.build_context(agent.full_history, previous, weights, ("prompt",))
    flat = json.dumps(context)
    assert '"yes_rules"' not in flat and '"no_yes"' not in flat and '"indicator"' not in flat
    assert all(set(item) == {"id", "entropy_reward"} for row in context["history"] for item in row["per_scenario"])
    assert "inconsistency rate" in rlm_context.summary(context, agent.full_history, weights)
    assert "Inconsistent scenarios" not in rlm_context.summary(context, agent.full_history, weights)


def test_the_context_needs_the_files_of_the_episode_that_chose_the_ruleset(tmp_path):
    (tmp_path / "optimal_rule_set.jsonl").write_text('{"id": "Rule 1", "rule": "x"}\n')
    with pytest.raises(FileNotFoundError, match="reward_all.jsonl"):
        rlm_context.build_context([], tmp_path / "optimal_rule_set.jsonl", FEEDBACK, ("prompt",))


def test_a_reward_shows_a_rule_deletion_and_no_penalty_it_does_not_weigh():
    reward = {"effective_reward": 0.1, "entropy_reward": 0.5, "per_scenario_rewards": [],
              "penalty_breakdown": {"intent": {"value": 1.0, "weight": 1.0, "details": {
                  "rule_deletion_detected": True}}}}
    assert rlm_context.reward_row(reward, RewardWeights()) == {
        "effective": 0.1, "entropy": 0.5, "scored": 0, "intent": 1.0, "intent_per_rule": [],
        "rule_deletion_detected": True}
    assert rlm_context.reward_row(reward, RewardWeights(intent=0.0)) == {"effective": 0.1, "entropy": 0.5,
                                                                         "scored": 0}


# The lockstep sessions


def sampler(model: ScriptedModel, transport=None, *, settings: RLMSettings = SETTINGS, gate=None, trace=None,
            clock=None, episode: int = 1) -> RLMSampler:
    import time

    return RLMSampler(model, settings, episode=episode, base_seed=16,
                      gate=gate or (lambda patch: None if patch.startswith("<<<<<<< SEARCH") else "refused"),
                      transport=transport or ThreadTransport(), trace=trace or RLMTrace(None),
                      clock=clock or time.monotonic)


PATCH = "<<<<<<< SEARCH\nRule 1: Be kind.\n=======\nRule 1: Be kind (clarified).\n>>>>>>> REPLACE"


def by_turn(script: Dict[int, str]):
    """Answer root turn t with `script[t]` and each sub-call with its prompt reversed."""
    def answer(prompt: Dict[str, str], seed: int):
        if is_root(prompt):
            return outcome(script[turn_of(prompt["user_prompt"])])
        return outcome(prompt["user_prompt"][::-1])

    return answer


def test_root_turns_go_to_the_model_together_and_each_call_has_a_seed_of_its_own():
    model = ScriptedModel(by_turn({1: repl("print(llm_query('ab'))"), 2: repl(f"submit({PATCH!r})")}))
    samples = sampler(model).run(3, ROOT_HEADER + " SYSTEM", "USER\n", CONTEXT)
    subs = [call for call in model.calls if not is_root(call["prompts"][0])]
    # turn 1's roots, the round of the three sessions' sub-calls, turn 2's roots
    assert [len(call["prompts"]) for call in model.calls] == [3, 3, 3] and len(subs) == 1
    assert [patch.patch for patch in samples] == [PATCH] * 3 and all(state.unfinished is None for state in samples)
    assert subs[0]["prompts"][0] == {"system_prompt": SUB_SYSTEM_PROMPT, "user_prompt": "ab"}
    assert subs[0]["temperature"] == 0.2 and subs[0]["max_new_tokens"] == 12288
    seeds = [seed for call in model.calls for seed in call["seeds"]]
    assert len(set(seeds)) == 9
    assert model.calls[0]["seeds"] == [call_seed(16, 1, sample, "root", 0) for sample in range(3)]
    assert subs[0]["seeds"] == [call_seed(16, 1, sample, "sub", 0) for sample in range(3)]
    assert call_seed(16, 2, 0, "root", 0) != call_seed(16, 1, 0, "root", 0)
    assert "ba" in samples[0].transcript


def test_a_session_gets_the_model_s_answer_its_output_and_its_errors_in_the_next_turn():
    model = ScriptedModel(by_turn({1: repl("print(rules['Rule 1'])", "1 / 0"), 2: repl(f"submit({PATCH!r})")}))
    samples = sampler(model).run(1, ROOT_HEADER, "USER\n", CONTEXT)
    first, second = (call["prompts"][0]["user_prompt"] for call in model.calls)
    assert second.startswith(first + "### Your answer\nPlan:")
    assert "[block 1]\nBe kind.\n[block 2]\nTraceback" in second and second.endswith(f"{CODE_ONLY}\n")
    assert samples[0].cells == 3


def test_an_answer_without_code_or_with_too_many_blocks_is_told_so():
    model = ScriptedModel(by_turn({1: "I will think.", 2: repl(*[f"print({number})" for number in range(6)]),
                                   3: repl(f"submit({PATCH!r})")}))
    samples = sampler(model).run(1, ROOT_HEADER, "", CONTEXT)
    assert "[no ```repl``` block in your answer, so nothing ran]" in samples[0].transcript
    assert "[only the first 4 blocks of an answer run; 2 did not]" in samples[0].transcript
    assert samples[0].patch == PATCH and samples[0].cells == 5  # 4 of turn 2's, the submit of turn 3


def test_the_last_turn_asks_for_the_patch_and_a_session_without_one_is_unfinished():
    model = ScriptedModel(by_turn({1: repl("print(1)"), 2: repl("print(2)"), 3: repl("submit('nope')")}))
    run_ = sampler(model)
    samples = run_.run(2, ROOT_HEADER, "", CONTEXT)
    assert "your last" in model.calls[-1]["prompts"][0]["user_prompt"]
    assert samples[0].unfinished == "used its 3 turns without an accepted patch" and samples[0].cap == "turns"
    assert samples[0].last_draft == "nope" and run_.caps_fired == ["turns"]
    assert samples[0].record()["outcome"] == "unfinished"


def test_the_sub_call_budget_and_size_are_checked_before_anything_is_sent():
    sizes = lambda prompt: ((50000 if prompt["user_prompt"] == "big" else 10), 262144)  # noqa: E731
    model = ScriptedModel(by_turn({1: repl("print(llm_query_batched(['a', 'b', 'c']))", "llm_query('big')",
                                           "llm_query_batched(['x'] * 5)"),
                                   2: repl(f"submit({PATCH!r})")}), sizes=sizes)
    trace = RLMTrace(None)
    written = []
    trace.write = written.append
    run_ = sampler(model, trace=trace)
    samples = run_.run(1, ROOT_HEADER, "", CONTEXT)
    assert run_.caps_fired == ["sub_prompt_max_tokens", "sub_calls"]
    cells = [row for row in written if row["event"] == "cell"]
    assert cells[0]["stdout_shown"] == "['a', 'b', 'c']\n"
    assert "sub-call prompt 0 has 50000 tokens; the cap is 32768; nothing was sent" in cells[1]["error"]
    assert "sub-call budget: 1 left, 5 asked; nothing was sent" in cells[2]["error"]
    assert samples[0].sub_calls == 3 and samples[0].sub_refusals == 2
    assert [row["reason"][:14] for row in written if row["event"] == "sub_refused"] == ["sub-call promp",
                                                                                       "sub-call budge"]


def test_without_a_token_count_a_sub_call_prompt_is_estimated_from_its_characters():
    model = ScriptedModel(by_turn({1: repl("llm_query('x' * 200000)"), 2: repl(f"submit({PATCH!r})")}))
    written = []
    trace = RLMTrace(None)
    trace.write = written.append
    sampler(model, trace=trace).run(1, ROOT_HEADER, "", CONTEXT)
    assert "has about 50" in next(row for row in written if row["event"] == "cell")["error"]


def test_a_root_answer_that_failed_in_transport_ends_its_session():
    samples = sampler(ScriptedModel(lambda prompt, seed: outcome(None, None, error="boom"))).run(1, ROOT_HEADER, "",
                                                                                               CONTEXT)
    assert (samples[0].unfinished, samples[0].cap) == ("ended because its turn-1 answer failed in transport: boom",
                                                       "root_answer")


@pytest.mark.parametrize("answer, reason, cap", [
    (outcome("```repl\nprint(1)", "length"), "finished on length", ["root_max_new_tokens"]),
    (outcome(None, "stop", raw=""), "returned no answer", []),
    (outcome(None, "length", raw="<|channel>thought..."), "finished on length", ["root_max_new_tokens"]),
])
def test_a_root_answer_that_cannot_be_read_is_a_turn_in_which_nothing_ran(answer, reason, cap):
    run_ = sampler(ScriptedModel(lambda prompt, seed: answer))
    samples = run_.run(1, ROOT_HEADER, "", CONTEXT)
    assert (samples[0].unfinished, samples[0].unrun_answers, samples[0].cells) == (
        "used its 3 turns without an accepted patch", 3 * ANSWERS_PER_TURN, 0)
    assert f"(not shown: it {reason})" in samples[0].transcript
    assert f"[your answer {reason}, so none of its code ran; write a shorter answer]" in samples[0].transcript
    assert run_.caps_fired == [*cap, "turns"]


def test_an_answer_holding_an_unclosed_thought_runs_nothing_and_the_session_goes_on():
    def answer(prompt, seed):
        if turn_of(prompt["user_prompt"]) == 1:
            return outcome("<|channel>thought only")
        return outcome(repl(f"submit({PATCH!r})"))

    samples = sampler(ScriptedModel(answer, strip_thinking_model="gemma4")).run(1, ROOT_HEADER, "", CONTEXT)
    assert samples[0].patch == PATCH and samples[0].unrun_answers == ANSWERS_PER_TURN
    assert "[your answer holds an unclosed thought, so none of its code ran" in samples[0].transcript


def test_a_block_that_failed_in_transport_is_asked_again_at_its_seeds_up_to_the_judge_s_tries(caplog):
    attempts = []

    class Flaky(ScriptedJudge):
        def generate_once(self, prompts, **kwargs):
            attempts.append(kwargs["seeds"])
            if len(attempts) < 3:
                return [GenerationOutcome(None, None, None, error="down", block_failed=True) for _ in prompts]
            return super().generate_once(prompts, **kwargs)

    judge = Flaky(lambda system, user: "hi", seed=5)
    retried: List[Tuple[int, int, Optional[str]]] = []

    def record(index, attempt, found):
        retried.append((index, attempt, found.error))

    found = JudgeModel(ValidatedJudge(judge, num_tries=3, max_retry_seconds=None)).generate(
        [{"system_prompt": "s", "user_prompt": "u"}] * 2, temperature=0.2, max_new_tokens=7, seeds=[1, 2],
        expired=lambda: False, retried=record)
    assert [item.text for item in found] == ["hi", "hi"] and attempts == [[1, 2]] * 3
    # every attempt asked again is told, each prompt's in turn; the last attempt is the outcome
    assert retried == [(0, 1, "down"), (1, 1, "down"), (0, 2, "down"), (1, 2, "down")]
    attempts.clear()
    retried.clear()
    found = JudgeModel(ValidatedJudge(Flaky(lambda system, user: "hi"), num_tries=2, max_retry_seconds=None)).generate(
        [{"system_prompt": "s", "user_prompt": "u"}], temperature=0.2, max_new_tokens=7, seeds=[1],
        expired=lambda: False, retried=record)
    assert found[0].error == "down" and len(attempts) == 2 and "failed in transport in attempt 1 of 2" in caplog.text
    assert retried == [(0, 1, "down")]


def test_a_judge_billed_per_call_is_given_a_wait_that_doubles_before_each_further_attempt():
    """A provider's fault may last longer than attempts sent one right after another; a local engine's does not."""
    class Down(ScriptedJudge):
        def generate_once(self, prompts, **kwargs):
            return [GenerationOutcome(None, None, None, error="down", block_failed=True) for _ in prompts]

    billed = Capabilities(seed=SEED_LOCAL_DETERMINISTIC, per_request_errors=True, spends_money=True)
    prompt = [{"system_prompt": "s", "user_prompt": "u"}]
    # waits of 2, 4, 8, 16, 32, 60 and 60 seconds, a second at a time, and none after the last attempt
    for capabilities, slept in ((billed, 182), (None, 0)):
        waits: List[float] = []
        judge = ValidatedJudge(Down(lambda system, user: "hi", capabilities=capabilities), num_tries=8,
                               max_retry_seconds=None)
        found = JudgeModel(judge, sleep=waits.append).generate(
            prompt, temperature=0.2, max_new_tokens=7, seeds=[1], expired=lambda: False, retried=lambda *call: None)
        assert found[0].error == "down" and waits == [1.0] * slept
    # a wait ends with the step's deadline: the third second of the second wait is not slept, and nothing is asked
    waits, asked = [], []
    judge = ValidatedJudge(Down(lambda system, user: "hi", capabilities=billed), num_tries=8, max_retry_seconds=None)
    JudgeModel(judge, sleep=waits.append).generate(
        prompt, temperature=0.2, max_new_tokens=7, seeds=[1], expired=lambda: len(waits) >= 4,
        retried=lambda *call: asked.append(call[1]))
    assert waits == [1.0] * 4 and asked == [1, 2]


def test_no_prompt_is_asked_again_once_the_step_s_deadline_passed(caplog):
    attempts = []

    class Down(ScriptedJudge):
        def generate_once(self, prompts, **kwargs):
            attempts.append(kwargs["seeds"])
            return [GenerationOutcome(None, None, None, error="down", block_failed=True) for _ in prompts]

    retried = []
    model = JudgeModel(ValidatedJudge(Down(lambda system, user: "hi"), num_tries=5, max_retry_seconds=None))
    # the deadline passes while the first attempt is in flight
    found = model.generate([{"system_prompt": "s", "user_prompt": "u"}], temperature=0.2, max_new_tokens=7, seeds=[1],
                           expired=lambda: bool(attempts), retried=lambda *call: retried.append(call))
    assert found[0].error == "down" and attempts == [[1]] and retried == []
    assert "the step's wall budget ran out, so none is asked again of the 1 prompts" in caplog.text
    # the deadline passed before the first attempt: nothing is asked, and each prompt is None
    attempts.clear()
    caplog.clear()
    found = model.generate([{"system_prompt": "s", "user_prompt": "u"}] * 2, temperature=0.2, max_new_tokens=7,
                           seeds=[1, 2], expired=lambda: True, retried=lambda *call: retried.append(call))
    assert found == [None, None] and attempts == [] and retried == [] and caplog.text == ""


def test_a_sub_call_that_reaches_its_cap_returns_a_marker():
    def answer(prompt, seed):
        if is_root(prompt):
            return outcome(repl("print(llm_query('q'))") if turn_of(prompt["user_prompt"]) == 1 else
                           repl(f"submit({PATCH!r})"))
        return outcome(None, "length", raw="<|channel>thought" * 3)

    run_ = sampler(ScriptedModel(answer))
    samples = run_.run(1, ROOT_HEADER, "", CONTEXT)
    assert "[no answer: the sub-call reached its 12288-token output cap before answering]" in samples[0].transcript
    assert run_.caps_fired == ["sub_max_new_tokens"]


def test_a_root_prompt_the_window_cannot_hold_with_its_output_cap_ends_its_session():
    model = ScriptedModel(by_turn({1: repl("print(1)")}), sizes=lambda prompt: (250000, 262144))
    run_ = sampler(model)
    samples = run_.run(2, ROOT_HEADER, "", CONTEXT)
    assert samples[0].unfinished.startswith("ended because its turn-1 prompt has 250000 tokens")
    assert run_.caps_fired == ["window"] and model.calls == []


def test_the_step_s_wall_budget_cuts_every_open_session_at_the_same_point():
    now = [0.0]

    def answer(prompt, seed):
        now[0] += 400
        return by_turn({1: repl("print(1)"), 2: repl("print(2)")})(prompt, seed)

    run_ = sampler(ScriptedModel(answer), clock=lambda: now[0])
    samples = run_.run(2, ROOT_HEADER, "", CONTEXT)
    assert [state.unfinished for state in samples] == ["ended because the step's wall budget ran out"] * 2
    assert {state.turns for state in samples} == {1} and run_.caps_fired == ["step_wall"]


def test_a_root_call_that_returns_past_the_step_s_deadline_is_recorded_and_nothing_after_it_runs(tmp_path):
    now = [0.0]

    def answer(prompt, seed):
        now[0] = 100.0  # the call returns at 100 s of a 1 s budget
        return outcome(repl(f"submit({PATCH!r})"))

    transport = ThreadTransport()
    run_ = sampler(ScriptedModel(answer), transport, settings=dataclasses.replace(SETTINGS, step_wall_seconds=1),
                   trace=RLMTrace(tmp_path / "t.jsonl"), clock=lambda: now[0])
    samples = run_.run(2, ROOT_HEADER, "", CONTEXT)
    assert [(state.patch, state.unfinished, state.cap) for state in samples] == [
        (None, "ended because the step's wall budget ran out", "step_wall")] * 2
    assert run_.caps_fired == ["step_wall"] and transport.sent == []
    assert [row["event"] for row in rows(tmp_path / "t.jsonl")] == ["call", "call"]
    assert "cells_wall_s" not in run_.turns[0]


def test_a_session_with_no_cells_left_open_past_the_deadline_is_cut_at_the_next_turn_s_start():
    now = [0.0]

    def answer(prompt, seed):
        if not is_root(prompt):
            now[0] += 1000  # the sub-call round, in flight at the deadline, finishes
            return outcome("x")
        return outcome(repl("print(llm_query('q'))") if seed == call_seed(16, 1, 0, "root", 0) else "no code")

    run_ = sampler(ScriptedModel(answer), clock=lambda: now[0])
    samples = run_.run(2, ROOT_HEADER, "", CONTEXT)
    assert [(state.unfinished, state.cap, state.turns) for state in samples] == [
        ("ended because the step's wall budget ran out", "step_wall", 1)] * 2
    assert run_.caps_fired == ["step_wall"] and len(run_.turns) == 1 and samples[0].cells == 0


class Flaky(ScriptedJudge):
    """A judge whose `failures` calls after its first `after` fail in transport, each call moving `clock` by
    `seconds`."""

    def __init__(self, answer, *, failures: int, clock: List[float], seconds: float, after: int = 0) -> None:
        super().__init__(answer)
        self.failures, self.clock, self.seconds, self.after = failures, clock, seconds, after
        self.calls = 0

    def generate_once(self, prompts, **kwargs):
        self.calls += 1
        self.clock[0] += self.seconds
        if self.after < self.calls <= self.after + self.failures:
            return [GenerationOutcome(None, "partial", None, error="down", block_failed=True) for _ in prompts]
        return super().generate_once(prompts, **kwargs)


def test_every_attempt_asked_again_is_in_the_trace(tmp_path):
    now = [0.0]
    judge = Flaky(lambda system, user: repl(f"submit({PATCH!r})"), failures=2, clock=now, seconds=1.0)
    run_ = sampler(JudgeModel(ValidatedJudge(judge, num_tries=3, max_retry_seconds=None)),
                   trace=RLMTrace(tmp_path / "t.jsonl"), clock=lambda: now[0])
    samples = run_.run(1, ROOT_HEADER, "", CONTEXT)
    assert samples[0].patch == PATCH
    found = rows(tmp_path / "t.jsonl")
    attempts = [(row["event"], row.get("attempt"), row["error"]) for row in found if row["event"].startswith("call")]
    assert attempts == [("call_attempt", 1, "down"), ("call_attempt", 2, "down"), ("call", None, None)]
    assert {(row["sample"], row["kind"], row["k"], row["turn"], row["raw_response"]) for row in found
            if row["event"] == "call_attempt"} == {(0, "root", 0, 1, "partial")}
    assert found[0]["seed"] == found[2]["seed"]


def test_an_attempt_at_a_turn_asked_again_is_traced_with_which_answer_of_the_turn_it_was_for(tmp_path):
    now = [0.0]
    judge = Flaky(lambda system, user: repl(f"submit({PATCH!r})") if "asked again" in user else "I will think.",
                  failures=1, after=1, clock=now, seconds=1.0)
    run_ = sampler(JudgeModel(ValidatedJudge(judge, num_tries=3, max_retry_seconds=None)),
                   trace=RLMTrace(tmp_path / "t.jsonl"), clock=lambda: now[0])
    [state] = run_.run(1, ROOT_HEADER, "", CONTEXT)
    assert (state.patch, state.asked_again) == (PATCH, 1)
    assert [(row["event"], row.get("ask")) for row in rows(tmp_path / "t.jsonl") if row["event"].startswith("call")
            ] == [("call", None), ("call_attempt", 2), ("call", 2)]


def test_a_call_failing_in_transport_is_not_asked_again_past_the_step_s_deadline():
    now = [0.0]
    judge = Flaky(lambda system, user: repl(f"submit({PATCH!r})"), failures=5, clock=now, seconds=2.0)
    run_ = sampler(JudgeModel(ValidatedJudge(judge, num_tries=5, max_retry_seconds=None)),
                   settings=dataclasses.replace(SETTINGS, step_wall_seconds=1), clock=lambda: now[0])
    samples = run_.run(1, ROOT_HEADER, "", CONTEXT)
    assert judge.calls == 1 and (samples[0].unfinished, samples[0].cap) == (
        "ended because the step's wall budget ran out", "step_wall")
    assert run_.caps_fired == ["step_wall"]


def test_the_deadline_is_checked_right_before_a_retry_after_its_trace_row_is_written(tmp_path):
    now = [0.0]
    judge = Flaky(lambda system, user: repl(f"submit({PATCH!r})"), failures=5, clock=now, seconds=0.0)

    class Slow(RLMTrace):
        def write(self, row):
            super().write(row)
            if row["event"] == "call_attempt":
                now[0] += 100  # writing the retry's row uses the rest of the budget

    run_ = sampler(JudgeModel(ValidatedJudge(judge, num_tries=5, max_retry_seconds=None)),
                   settings=dataclasses.replace(SETTINGS, step_wall_seconds=10), trace=Slow(tmp_path / "t.jsonl"),
                   clock=lambda: now[0])
    samples = run_.run(1, ROOT_HEADER, "", CONTEXT)
    assert judge.calls == 1 and (samples[0].unfinished, samples[0].cap) == (
        "ended because the step's wall budget ran out", "step_wall")
    assert run_.caps_fired == ["step_wall"]
    assert [(row["event"], row.get("attempt")) for row in rows(tmp_path / "t.jsonl")] == [
        ("call_attempt", 1), ("call", None)]


def test_the_deadline_is_checked_right_before_the_first_call_after_the_prompts_are_prepared(tmp_path):
    now = [0.0]
    judge = Flaky(lambda system, user: repl(f"submit({PATCH!r})"), failures=0, clock=now, seconds=0.0)

    class Slow(JudgeModel):
        def prompt_size(self, prompt):
            now[0] += 100  # counting the root prompts' tokens uses the rest of the budget
            return super().prompt_size(prompt)

    run_ = sampler(Slow(ValidatedJudge(judge, num_tries=3, max_retry_seconds=None)),
                   settings=dataclasses.replace(SETTINGS, step_wall_seconds=10), trace=RLMTrace(tmp_path / "t.jsonl"),
                   clock=lambda: now[0])
    samples = run_.run(2, ROOT_HEADER, "", CONTEXT)
    assert judge.calls == 0 and [(state.unfinished, state.cap, state.turns) for state in samples] == [
        ("ended because the step's wall budget ran out", "step_wall", 0)] * 2
    assert run_.caps_fired == ["step_wall"] and rows(tmp_path / "t.jsonl") == []


def test_a_sub_call_round_not_asked_past_the_deadline_writes_no_call_and_answers_nothing(tmp_path):
    judge = Flaky(lambda system, user: "x", failures=0, clock=[0.0], seconds=0.0)
    run_ = sampler(JudgeModel(ValidatedJudge(judge, num_tries=3, max_retry_seconds=None)),
                   trace=RLMTrace(tmp_path / "t.jsonl"), clock=lambda: 5.0)
    # the state `run` and `admit` leave: one admitted sub-call, in a turn whose deadline just passed
    run_.samples, run_.admitted, run_.turns, run_.deadline = {0: Sample(0, sub_calls=1)}, {0: [3]}, [
        {"sub_rounds": []}], 5.0
    assert run_.answer({0: ["q"]}) == {0: []} and judge.calls == 0
    assert run_.turns[0]["sub_rounds"] == [{"prompts": 1, "wall_s": 0.0}] and rows(tmp_path / "t.jsonl") == []


def test_a_cell_that_runs_past_its_wall_time_loses_its_repl_and_its_session():
    model = ScriptedModel(by_turn({1: repl("import time\ntime.sleep(5)")}))
    settings = dataclasses.replace(SETTINGS, cell_wall_seconds=0.5)
    run_ = sampler(model, PlainProcessTransport(SandboxLimits(5, 60)), settings=settings)
    samples = run_.run(1, ROOT_HEADER, "", CONTEXT)
    assert samples[0].unfinished == "ended because its REPL was killed after a cell ran 0.5 seconds"
    assert run_.caps_fired == ["cell_wall"]


def test_the_trace_records_the_cell_a_repl_s_end_cut_and_the_blocks_that_never_started(tmp_path):
    model = ScriptedModel(by_turn({1: repl("print(1)", "import time\ntime.sleep(5)", "print(3)")}))
    settings = dataclasses.replace(SETTINGS, cell_wall_seconds=0.5)
    sampler(model, PlainProcessTransport(SandboxLimits(5, 60)), settings=settings,
            trace=RLMTrace(tmp_path / "t.jsonl")).run(1, ROOT_HEADER, "", CONTEXT)
    found = [row for row in rows(tmp_path / "t.jsonl") if row["event"].startswith("cell")]
    assert [(row["event"], row["block"]) for row in found] == [("cell", 1), ("cell_interrupted", 2)]
    cut = found[1]
    assert (cut["code"], cut["cap"], cut["unstarted_blocks"]) == ("import time\ntime.sleep(5)\n", "cell_wall", 1)
    assert cut["reason"] == "its REPL was killed after a cell ran 0.5 seconds" and cut["wall_s"] >= 0.5


def test_a_forged_message_ends_its_own_session_and_the_others_go_on(tmp_path):
    from tests.test_optimize_rlm_sandbox import FORGED

    def answer(prompt, seed):
        # session 0's first root call (by its seed) forges a message; the other session submits
        return outcome(repl(FORGED) if seed == call_seed(16, 1, 0, "root", 0) else repl(f"submit({PATCH!r})"))

    run_ = sampler(ScriptedModel(answer), PlainProcessTransport(SandboxLimits(5, 60)),
                   trace=RLMTrace(tmp_path / "t.jsonl"))
    samples = run_.run(2, ROOT_HEADER, "", CONTEXT)
    assert (samples[0].unfinished, samples[0].cap) == (
        "ended because its REPL sent a malformed done message: its stdout_shown is int, not str", "repl")
    assert samples[1].patch == PATCH and run_.caps_fired == []


def test_a_repl_that_does_not_start_or_exits_ends_its_session():
    class Failing(ThreadTransport):
        def start(self, inits):
            found = super().start(inits)
            return {**found, 1: "its REPL could not start: no"}

    model = ScriptedModel(by_turn({1: repl("import os\nos._exit(0)")}))
    samples = sampler(model, PlainProcessTransport(SandboxLimits(5, 60))).run(1, ROOT_HEADER, "", CONTEXT)
    assert (samples[0].unfinished, samples[0].cap) == ("ended because its REPL exited with code 0", "repl")
    model = ScriptedModel(by_turn({1: repl("print(1)"), 2: repl(f"submit({PATCH!r})")}))
    samples = sampler(model, Failing()).run(2, ROOT_HEADER, "", CONTEXT)
    assert samples[1].unfinished == "ended because its REPL could not start: no" and samples[0].patch == PATCH


def test_the_trace_writes_every_call_cell_and_check_and_each_prompt_once(tmp_path):
    model = ScriptedModel(by_turn({1: repl("print(llm_query('q'))", "print(check_patch('x'))"),
                                   2: repl(f"submit('bad')\nsubmit({PATCH!r})")}))
    sampler(model, trace=RLMTrace(tmp_path / "t.jsonl")).run(2, ROOT_HEADER, "USER\n", CONTEXT)
    found = rows(tmp_path / "t.jsonl")
    calls = [row for row in found if row["event"] == "call"]
    assert [(row["sample"], row["kind"], row["k"]) for row in calls] == [
        (0, "root", 0), (1, "root", 0), (0, "sub", 0), (1, "sub", 0), (0, "root", 1), (1, "root", 1)]
    assert sum("system_prompt" in row for row in calls) == 2  # the root's and the sub-calls'
    assert all({"seed", "temperature", "max_new_tokens", "raw_response", "text", "reasoning", "finish_reason",
                "error", "user_prompt_sha256"} <= set(row) for row in calls)
    assert [row["prompt_tokens"] for row in calls if row["kind"] == "sub"] == [1 + len(SUB_SYSTEM_PROMPT) // 4] * 2
    second = calls[4]
    first_user = calls[0]["user_prompt"]
    assert "user_prompt" not in second and second["user_prompt_extends"]
    assert len(first_user + second["user_prompt_tail"]) > len(first_user)
    gates = [(row["op"], row["accepted"]) for row in found if row["event"] == "gate"]
    assert gates == [("check", False), ("check", False), ("submit", False), ("submit", True), ("submit", False),
                     ("submit", True)]
    assert {row["event"] for row in found} == {"call", "cell", "gate"}


def test_replaying_the_recorded_outputs_reproduces_every_cell_and_patch(tmp_path):
    def answer(prompt, seed):
        if not is_root(prompt):
            return outcome(f"answer {seed % 7}")
        turn = turn_of(prompt["user_prompt"])
        return outcome(repl("import random\nprint(random.random(), set('abc'), llm_query('q'))") if turn == 1 else
                       repl(f"submit({PATCH!r} if random.random() < 2 else '')"))

    # worker processes: each REPL's random and hash seed are its own (the thread fake's threads share one module)
    first = sampler(ScriptedModel(answer), PlainProcessTransport(SandboxLimits(5, 60)),
                    trace=RLMTrace(tmp_path / "a.jsonl")).run(3, ROOT_HEADER, "U\n", CONTEXT)
    again = sampler(RecordedModel(tmp_path / "a.jsonl"), PlainProcessTransport(SandboxLimits(5, 60)),
                    trace=RLMTrace(tmp_path / "b.jsonl")).run(3, ROOT_HEADER, "U\n", CONTEXT)
    assert [state.patch for state in again] == [state.patch for state in first] == [PATCH] * 3
    assert strip_timings(rows(tmp_path / "a.jsonl")) == strip_timings(rows(tmp_path / "b.jsonl"))
    shown = [row["stdout_shown"] for row in rows(tmp_path / "a.jsonl") if row["event"] == "cell"]
    assert len(set(shown[:3])) == 3  # each session's REPL draws from a seed of its own


def test_the_judge_model_calls_generate_once_with_the_per_call_seeds_and_cap():
    judge = ScriptedJudge(lambda system, user: "hi", seed=5)
    model = JudgeModel(ValidatedJudge(judge, num_tries=1, max_retry_seconds=None))
    found = model.generate([{"system_prompt": "s", "user_prompt": "u"}], temperature=0.2, max_new_tokens=7, seeds=[9],
                           expired=lambda: False, retried=None)
    assert found[0].text == "hi" and judge.requests[0]["seed"] == 9 and judge.requests[0]["max_new_tokens"] == 7
    assert model.prompt_size({"system_prompt": "s", "user_prompt": "u"}) == (None, None)


def test_a_code_block_is_a_repl_python_or_py_fence_and_the_others_are_noted():
    text = "a\n```repl\nx = 1\n```\n```python\ny\n```\n```py\nw\n```\n```\nz\n```\n```text\nq\n```"
    assert CODE_BLOCK.findall(text) == ["x = 1\n", "y\n", "w\n"]
    model = ScriptedModel(by_turn({1: "```\nprint(1)\n```", 2: repl(f"submit({PATCH!r})")}))
    samples = sampler(model).run(1, ROOT_HEADER, "", CONTEXT)
    assert "[1 fenced blocks not tagged repl, python or py did not run]" in samples[0].transcript


def test_the_first_accepted_patch_ends_the_session_even_when_its_cell_catches_the_end():
    swallow = (f"try:\n    submit({PATCH!r})\nexcept BaseException:\n    print('caught')\n"
               f"print(submit({PATCH.replace('clarified', 'other')!r}))\nprint(llm_query('more'))")
    model = ScriptedModel(by_turn({1: repl(swallow, "print('not run')")}))
    written = []
    trace = RLMTrace(None)
    trace.write = written.append
    samples = sampler(model, trace=trace).run(1, ROOT_HEADER, "", CONTEXT)
    assert samples[0].patch == PATCH and samples[0].sub_calls == 0 and samples[0].cells == 1
    gates = [(row["op"], row["accepted"]) for row in written if row["event"] == "gate"]
    assert gates == [("submit", True), ("submit", False)]
    cell = next(row for row in written if row["event"] == "cell")
    assert "submit refused: this session already ended" in cell["stdout_shown"]
    assert "this session already ended (its patch was accepted)" in cell["error"]
    assert len(model.calls) == 1


def test_a_session_out_of_turns_hands_in_the_last_patch_its_checks_accepted(tmp_path):
    later = PATCH.replace("clarified", "made clear")
    model = ScriptedModel(by_turn({1: repl(f"print(check_patch({PATCH!r}))"),
                                   2: repl(f"print(check_patch({later!r}))", "print(check_patch('refused'))"),
                                   3: repl("submit('nope')")}))
    run_ = sampler(model, trace=RLMTrace(tmp_path / "t.jsonl"))
    [state] = run_.run(1, ROOT_HEADER, "", CONTEXT)
    ended = "used its 3 turns without an accepted patch"
    assert (state.patch, state.last_draft, state.unfinished, state.handed_in) == (later, "nope", None, ended)
    assert not state.open and run_.caps_fired == ["turns"]
    assert state.record() == {**state.record(), "outcome": "handed_in", "reason": ended, "cap": "turns"}
    assert rows(tmp_path / "t.jsonl")[-1] == {"event": "handed_in", "sample": 0, "turn": 3, "patch": later,
                                              "reason": ended, "cap": "turns"}


def test_a_session_the_step_s_time_cut_hands_in_its_checked_patch_and_one_without_a_check_stays_unfinished():
    now = [0.0]

    def answer(prompt, seed):
        now[0] += 250
        checks = seed == call_seed(16, 1, 0, "root", 0)
        return outcome(repl(f"print(check_patch({PATCH!r}))" if checks else "print(1)"))

    run_ = sampler(ScriptedModel(answer), clock=lambda: now[0])
    checked, unchecked = run_.run(2, ROOT_HEADER, "", CONTEXT)
    cut = "ended because the step's wall budget ran out"
    assert (checked.patch, checked.handed_in, checked.cap) == (PATCH, cut, "step_wall")
    assert (unchecked.patch, unchecked.unfinished, unchecked.handed_in) == (None, cut, None)
    assert [(state.record()["outcome"], state.record()["reason"]) for state in (checked, unchecked)] == [
        ("handed_in", cut), ("unfinished", cut)]
    assert "asked_again" not in unchecked.record()


def asked_again(script: Dict[Tuple[int, int], str]):
    """Answer root turn t's answer a (from 1) with `script[t, a]`."""
    def answer(prompt: Dict[str, str], seed: int):
        user = prompt["user_prompt"]
        turn = turn_of(user)
        return outcome(script[turn, 1 + user.count(f"## Turn {turn} of 3, asked again")])

    return answer


def test_an_answer_of_which_nothing_ran_is_asked_again_in_its_turn_and_counts_as_no_turn(tmp_path):
    model = ScriptedModel(asked_again({(1, 1): "I will look at the rules.", (1, 2): "Looking now.",
                                       (1, 3): repl("print(rules['Rule 1'])"), (2, 1): "I will submit.",
                                       (2, 2): repl(f"submit({PATCH!r})")}))
    run_ = sampler(model, trace=RLMTrace(tmp_path / "t.jsonl"))
    [state] = run_.run(1, ROOT_HEADER, "USER\n", CONTEXT)
    assert (state.patch, state.turns, state.asked_again, state.cells) == (PATCH, 2, 3, 2)
    assert state.record()["asked_again"] == 3 and state.unrun_answers == 0
    assert [turn.get("asked_again") for turn in run_.turns] == [2, 1]
    first, second, third = (call["prompts"][0]["user_prompt"] for call in model.calls[:3])
    note = ("### REPL output\n[no ```repl``` block in your answer, so nothing ran]\n"
            "[this answer is not counted as a turn]\n")
    again = f"## Turn 1 of 3, asked again\n{ASKED_AGAIN}\n"
    assert second == f"{first}### Your answer\nI will look at the rules.\n{note}{again}"
    assert third == f"{second}### Your answer\nLooking now.\n{note}{again}"
    assert model.calls[3]["prompts"][0]["user_prompt"].endswith(f"[block 1]\nBe kind.\n## Turn 2 of 3\n{CODE_ONLY}\n")
    calls = [row for row in rows(tmp_path / "t.jsonl") if row["event"] == "call"]
    assert [(row["turn"], row["k"], row.get("ask")) for row in calls] == [
        (1, 0, None), (1, 0, 2), (1, 0, 3), (2, 1, None), (2, 1, 2)]
    assert len({row["seed"] for row in calls}) == 5 and calls[0]["seed"] == call_seed(16, 1, 0, "root", 0)
    assert all("user_prompt_extends" in row for row in calls[1:])


def test_a_turn_s_last_answer_counts_as_the_turn_though_nothing_of_it_ran():
    model = ScriptedModel(lambda prompt, seed: outcome("I will think."))
    run_ = sampler(model)
    [state] = run_.run(1, ROOT_HEADER, "", CONTEXT)
    assert len(model.calls) == 3 * ANSWERS_PER_TURN and state.asked_again == 3 * (ANSWERS_PER_TURN - 1)
    assert (state.unfinished, state.turns, state.cells) == ("used its 3 turns without an accepted patch", 3, 0)
    assert state.transcript.count("[this answer is not counted as a turn") == state.asked_again
    assert state.transcript.count("[no ```repl``` block in your answer, so nothing ran]") == 3 * ANSWERS_PER_TURN
    last = model.calls[-1]["prompts"][0]["user_prompt"]
    assert last.endswith(f"## Turn 3 of 3, asked again: your last\n{PATCH_SESSION.last_turn} {ASKED_AGAIN}\n")


def test_an_answer_of_blank_lines_and_comments_alone_is_asked_again_and_one_with_code_beside_them_runs():
    plan = repl("# I will look at the rules.\n\n  # Then I will patch them.", "", prose="")
    model = ScriptedModel(asked_again({(1, 1): plan, (1, 2): repl("# look\nprint(rules['Rule 1'])", "# done"),
                                       (2, 1): repl(f"submit({PATCH!r})")}))
    [state] = sampler(model).run(1, ROOT_HEADER, "USER\n", CONTEXT)
    assert (state.patch, state.turns, state.asked_again, state.cells) == (PATCH, 2, 1, 3)
    first, second = (call["prompts"][0]["user_prompt"] for call in model.calls[:2])
    assert second == (f"{first}### Your answer\n{plan}\n### REPL output\n"
                      "[your code blocks hold only comments or blank lines, so nothing ran]\n"
                      f"[this answer is not counted as a turn]\n## Turn 1 of 3, asked again\n{ASKED_AGAIN}\n")
    assert "[block 1]\nBe kind.\n[block 2]\n(no output)\n" in state.transcript


@pytest.mark.parametrize("block, idle", [
    ("# a plan\r\n\t# and more\r\f# of it\n", True), ("#!/usr/bin/env python\n# -*- coding: utf-8 -*-\n", True),
    ("", True), (" \n\t\n", True), ("# a plan\n# twice\n```\n```py\n# a plan\n# twice\n", True),
    ("# one comment\fto its end\n", True), ("# a plan\npass\n", False), ("'a plan'\n", False), ("...\n", False),
    (" # not a comment\n", False), ("# a null \0\n", False), ("\\\n", False),
    ("x = '''\n# in a string\n'''\n", False)])
def test_a_block_runs_nothing_only_when_python_reads_each_of_its_lines_as_blank_or_a_comment(block, idle):
    answers = iter([f"```py\n{block}```", repl(f"submit({PATCH!r})")])
    model = ScriptedModel(lambda prompt, seed: outcome(next(answers)))
    [state] = sampler(model).run(1, ROOT_HEADER, "USER\n", CONTEXT)
    assert (state.asked_again, state.turns) == ((1, 1) if idle else (0, 2)) and state.patch == PATCH
    assert ("[your code blocks hold only comments or blank lines, so nothing ran]" in state.transcript) == idle
    assert "blocks repeated the block before them" not in state.transcript


def test_only_the_sessions_whose_answer_ran_nothing_are_asked_again_and_the_turn_s_cells_start_in_session_order():
    def answer(prompt: Dict[str, str], seed: int):
        user = prompt["user_prompt"]
        if turn_of(user) == 2:
            return outcome(repl(f"submit({PATCH!r})"))
        idle = seed == call_seed(16, 1, 0, "root", 0)
        return outcome("I will think." if idle else repl("print(1)"))

    model, transport = ScriptedModel(answer), ThreadTransport()
    run_ = sampler(model, transport)
    samples = run_.run(2, ROOT_HEADER, "", CONTEXT)
    assert [len(call["prompts"]) for call in model.calls] == [2, 1, 2]
    assert [(state.patch, state.asked_again, state.turns) for state in samples] == [(PATCH, 1, 2), (PATCH, 0, 2)]
    assert model.calls[1]["seeds"] == [call_seed(16, 1, 0, "root-again1-", 0)]
    # session 0's block came from its second answer, and still starts before session 1's
    assert [sample for sample, message in transport.sent if message["op"] == "exec"] == [0, 1, 0, 1]


def test_a_block_that_repeats_the_one_before_it_runs_once_and_one_repeated_further_on_runs_again():
    model = ScriptedModel(by_turn({1: repl("print('a')", "print('a')", "print('a')", "print('b')", "print('a')"),
                                   2: repl(f"submit({PATCH!r})")}))
    [state] = sampler(model).run(1, ROOT_HEADER, "", CONTEXT)
    assert ("[block 1]\na\n[block 2]\nb\n[block 3]\na\n"
            "[2 blocks repeated the block before them and did not run again]") in state.transcript
    assert state.cells == 4


def test_a_block_that_differs_from_the_one_before_it_only_in_its_indentation_is_another_block_and_runs():
    model = ScriptedModel(by_turn({1: repl(f" submit({PATCH!r})", f"submit({PATCH!r})")}))
    [state] = sampler(model).run(1, ROOT_HEADER, "", CONTEXT)
    assert (state.patch, state.cells) == (PATCH, 2) and "IndentationError" in state.transcript
    assert "did not run again" not in state.transcript


def test_a_session_s_accepted_submit_is_its_answer_whatever_its_checks_accepted_before():
    later = PATCH.replace("clarified", "made clear")
    model = ScriptedModel(by_turn({1: repl(f"print(check_patch({PATCH!r}))"), 2: repl(f"submit({later!r})")}))
    [state] = sampler(model).run(1, ROOT_HEADER, "", CONTEXT)
    assert (state.patch, state.checked, state.handed_in) == (later, PATCH, None)
    assert (state.record()["outcome"], state.record()["reason"]) == ("submitted", None)


def test_a_turn_is_not_asked_again_once_the_step_is_short_of_time_and_its_cells_run_without_the_wait():
    now = [0.0]

    def answer(prompt: Dict[str, str], seed: int):
        turn = turn_of(prompt["user_prompt"])
        now[0] += 150 if turn == 1 else 10
        if turn == 1:
            return outcome(repl("print(1)"))
        return outcome(repl(f"submit({PATCH!r})") if seed == call_seed(16, 1, 0, "root", 1) else "I will think.")

    model = ScriptedModel(answer)
    run_ = sampler(model, settings=dataclasses.replace(SETTINGS, step_wall_seconds=500), clock=lambda: now[0])
    ready, idle = run_.run(2, ROOT_HEADER, "", CONTEXT)
    # turn 1 took 300 s of the 500, so turns 2 and 3 start with less left than it took: the session that only wrote
    # prose is not asked again, and the other's submit does not wait on its answer
    assert [turn["announced_last"] for turn in run_.turns] == [False, True, True]
    assert [len(call["prompts"]) for call in model.calls] == [2, 2, 1]
    assert (ready.patch, ready.turns) == (PATCH, 2) and (idle.asked_again, idle.turns, idle.cells) == (0, 3, 1)
    assert all("asked_again" not in turn for turn in run_.turns)


def test_a_first_turn_whose_answers_took_more_time_than_the_step_has_left_is_not_asked_again():
    now = [0.0]

    def answer(prompt: Dict[str, str], seed: int):
        now[0] += 225 if turn_of(prompt["user_prompt"]) == 1 else 10
        return outcome(repl(f"submit({PATCH!r})") if seed == call_seed(16, 1, 0, "root", 0) else "I will think.")

    model = ScriptedModel(answer)
    run_ = sampler(model, settings=dataclasses.replace(SETTINGS, step_wall_seconds=500), clock=lambda: now[0])
    ready, idle = run_.run(2, ROOT_HEADER, "", CONTEXT)
    # no turn has finished to measure the step by, but turn 1's answers took 450 s and 50 are left
    assert [len(call["prompts"]) for call in model.calls] == [2, 1, 1]
    assert (ready.patch, ready.turns) == (PATCH, 1) and (idle.asked_again, idle.turns, idle.cells) == (0, 3, 0)


def test_a_turn_s_sub_call_rounds_are_capped_and_the_cap_is_told_to_the_model():
    model = ScriptedModel(by_turn({1: repl("for n in range(6):\n    print(llm_query(str(n)))"),
                                   2: repl("print(llm_query('again'))"), 3: repl(f"submit({PATCH!r})")}))
    run_ = sampler(model, settings=dataclasses.replace(SETTINGS, max_sub_calls=10, max_sub_rounds_per_turn=2))
    samples = run_.run(1, ROOT_HEADER, "", CONTEXT)
    assert "this turn's cells already made 2 sub-call rounds, the cap; ask related questions together with " \
           "llm_query_batched" in samples[0].transcript
    assert samples[0].sub_calls == 3 and samples[0].patch == PATCH and run_.caps_fired == ["sub_rounds"]
    assert [len(turn["sub_rounds"]) for turn in run_.turns] == [2, 1, 0]
    assert "at most 2 sub-call rounds" in root_system_prompt(RewardWeights(), dataclasses.replace(
        SETTINGS, max_sub_rounds_per_turn=2), "")


def test_a_turn_that_may_be_the_last_the_step_s_time_allows_is_announced_as_the_last():
    now = [0.0]

    def answer(prompt, seed):
        turn = turn_of(prompt["user_prompt"])
        now[0] += 200 if turn < 3 else 50
        return outcome(repl(f"submit({PATCH!r})") if "your last" in prompt["user_prompt"] else repl(f"print({turn})"))

    run_ = sampler(ScriptedModel(answer), settings=dataclasses.replace(SETTINGS, max_root_turns=8,
                                                                       step_wall_seconds=500),
                   clock=lambda: now[0])
    samples = run_.run(1, ROOT_HEADER, "", CONTEXT)
    # turn 1 took 200 s of the 500; turn 2 starts with 300 left and is not announced; turn 3 starts with 100, and its
    # root call ends within the budget, so its submit is taken
    assert [turn["announced_last"] for turn in run_.turns] == [False, False, True]
    assert samples[0].patch == PATCH and "## Turn 3 of 8: your last (the step's time is nearly out)" in (
        samples[0].transcript)
    assert all({"root_wall_s", "cells_wall_s", "wall_s", "sub_rounds"} <= set(turn) for turn in run_.turns)


def test_text_a_cell_cannot_encode_is_escaped_in_its_trace_its_patch_and_its_prompts(tmp_path):
    bad = PATCH.replace("clarified", "clarified \\ud800")
    model = ScriptedModel(by_turn({1: repl("print('x\\udfff')\nprint(llm_query('q\\ud800'))", f"submit({bad!r})")}))
    trace = RLMTrace(tmp_path / "t.jsonl")
    samples = sampler(model, PlainProcessTransport(SandboxLimits(5, 60)), trace=trace).run(1, ROOT_HEADER, "",
                                                                                          CONTEXT)
    assert samples[0].patch == PATCH.replace("clarified", "clarified \\ud800")
    samples[0].patch.encode("utf-8")
    subs = [call for call in model.calls if not is_root(call["prompts"][0])]
    assert subs[0]["prompts"][0]["user_prompt"] == "q\\ud800"
    cell = next(row for row in rows(tmp_path / "t.jsonl") if row["event"] == "cell")
    assert cell["stdout_shown"].startswith("x\\udfff\n")


# The amender


def agent(monkeypatch, tmp_path, **ra: Any) -> RLMRuleAmendment:
    monkeypatch.setattr(RLMRuleAmendment, "check_sandbox", lambda self: None)
    out = tmp_path / "plain"
    run(out)
    task_spec = build_task_spec(run_config(out))
    return RLMRuleAmendment(task_spec, OmegaConf.create({**OmegaConf.to_container(task_spec.ra_cfg), **ra}),
                            None, weights=FEEDBACK)


@pytest.mark.parametrize("patch, refusal", [
    ("Rule 1: no block", "No SEARCH/REPLACE block found"),
    ("<<<<<<< SEARCH\nRule 9: absent\n=======\nRule 9: x\n>>>>>>> REPLACE", "Search text not found"),
    ("<<<<<<< SEARCH\nRule 2: Be brief.\n=======\nRule 1: Be twice.\n>>>>>>> REPLACE", "Rule 1"),
    ("<<<<<<< SEARCH\nRule 2: Be brief.\n=======\nRule 2: Be brief.\n>>>>>>> REPLACE", "the patch changes no rule"),
    ("<<<<<<< SEARCH\nRule 2: Be brief.\n=======\nRule 2: Be briefer.\n>>>>>>> REPLACE", None),
])
def test_a_submitted_patch_must_pass_the_trainer_s_checks_hold_a_block_and_change_a_rule(monkeypatch, tmp_path, patch,
                                                                                         refusal):
    found = agent(monkeypatch, tmp_path).gate(RULES_TEXT)(patch)
    assert found == refusal if refusal is None else refusal in found


def test_the_amender_refuses_to_start_where_the_sandbox_does_not_hold(monkeypatch, tmp_path):
    out = tmp_path / "run"
    run(out)

    def unavailable(transport, probe=None):
        raise SandboxUnavailable("no namespaces here")

    monkeypatch.setattr(rlm_session, "preflight", unavailable)
    task_spec = build_task_spec(run_config(out))
    with pytest.raises(SandboxUnavailable, match="no namespaces here"):
        RLMRuleAmendment(task_spec, task_spec.ra_cfg, None, weights=FEEDBACK)
    unchecked = RLMRuleAmendment(task_spec, task_spec.ra_cfg, None, weights=FEEDBACK, preflight=False)
    assert isinstance(unchecked.transport(), rlm_amender.ProcessTransport)


def test_sessions_that_never_answer_fail_the_step_as_the_plain_amender_s_do(monkeypatch, v2_run, tmp_path, caplog):
    monkeypatch.setattr(RLMRuleAmendment, "transport", lambda self: ThreadTransport())
    judge = ScriptedJudge(lambda system, user: (_ for _ in ()).throw(RuntimeError("down")))
    backend = ValidatedJudge(judge, num_tries=1, max_retry_seconds=None)
    agent_, previous = rebuilt(v2_run, 1, FEEDBACK, monkeypatch)
    agent_.backend = backend
    with caplog.at_level("WARNING"), pytest.raises(ValueError, match="No output from posterior_sampling"):
        agent_.posterior_sampling(previous, trace_path=tmp_path / POSTERIOR_SAMPLING_TRACE_FNAME)
    assert rows(tmp_path / POSTERIOR_SAMPLING_TRACE_FNAME)[0]["unfinished"]
    # each session's reason is warned of before the step fails
    assert "sessions add no candidate: session 0 " in caplog.text


def test_a_session_that_handed_in_its_checked_patch_adds_a_candidate_as_one_that_submitted_does(monkeypatch, v2_run,
                                                                                                  tmp_path, caplog):
    monkeypatch.setattr(RLMRuleAmendment, "transport", lambda self: ThreadTransport())
    monkeypatch.setattr(rlm_amender.RLMSettings, "from_config", classmethod(lambda cls, cfg, section: SETTINGS))
    checking = ("rule = list(rules)[-1]\n"
                "patch = f'<<<<<<< SEARCH\\n{rule}: {rules[rule]}\\n=======\\n{rule}: {rules[rule]} (checked)\\n"
                ">>>>>>> REPLACE'\nprint(check_patch(patch))")
    judge = ScriptedJudge(lambda system, user: repl(checking if turn_of(user) == 1 else "print(1)"))
    agent_, previous = rebuilt(v2_run, 1, FEEDBACK, monkeypatch)
    agent_.backend = ValidatedJudge(judge, num_tries=1, max_retry_seconds=None)
    with caplog.at_level("INFO"):
        answers = agent_.posterior_sampling(previous, trace_path=tmp_path / POSTERIOR_SAMPLING_TRACE_FNAME)
    assert len(answers) == 2 and all(agent_.gate(build_rule_set_string_from_file(previous))(answer) is None
                                     and "(checked)" in answer for answer in answers)
    assert agent_.unfinished_samples == {} and "add no candidate" not in caplog.text
    [row] = rows(tmp_path / POSTERIOR_SAMPLING_TRACE_FNAME)
    assert (row["result"], row["unfinished"]) == (answers, {})
    assert [(sample["outcome"], sample["reason"]) for sample in row["rlm"]["samples"]] == [
        ("handed_in", "used its 3 turns without an accepted patch")] * 2
    assert "2 of 2 sessions add a candidate, 2 of them the last patch its checks accepted" in caplog.text


# A scripted run with the REPL amender


def rlm_run(out: Path, **amender: Any):
    return run(out, agent_script=RLMScript(sessions=2), rlm=True, rlm_max_root_turns=3, **amender)


def test_a_run_with_the_repl_amender_applies_its_patches_and_traces_every_call(tmp_path, fake_sandbox, caplog):
    out = tmp_path / "run"
    with caplog.at_level("WARNING"):
        _, agent_ = rlm_run(out)
    # a session that adds no candidate is warned of, with why, in each episode
    assert caplog.text.count("REPL posterior sampling: 1 of 2 sessions add no candidate: session 0 used its 3 turns "
                             "without an accepted patch") == 2
    assert "stands unopposed" not in caplog.text
    record = json.loads((out / ".ruleforge-optimize" / "run.json").read_text())["config"]["rule_amendment"]
    assert record["rlm"] is True and record["rlm_max_root_turns"] == 3
    plain_keys = {"call", "prompt", "prompt_tokens", "prompt_token_limit", "result", "selected_attempt", "attempts",
                  "unfinished"}
    for episode in (1, 2):
        ra_dir = out / f"episode_{episode}" / "rule_amendment"
        row = rows(ra_dir / POSTERIOR_SAMPLING_TRACE_FNAME)[0]
        assert set(row) == plain_keys | {"rlm"}
        assert row["call"] == "posterior_sampling" and row["prompt"]["system_prompt"].startswith(ROOT_HEADER)
        assert row["unfinished"] == {"0": "used its 3 turns without an accepted patch"}
        assert [candidate["result_index"] for candidate in row["attempts"][0]["candidates"]] == [0, 1]
        assert row["rlm"]["trace"] == RLM_TRACE_FNAME and row["rlm"]["caps_fired"] == ["turns"]
        assert [sample["outcome"] for sample in row["rlm"]["samples"]] == ["unfinished", "submitted"]
        assert "used its 3 turns" in (ra_dir / "sample_0" / PATCH_ERROR_FNAME).read_text()
        patched = {row["id"]: row["rule"] for row in rows(ra_dir / "sample_1" / POSTERIOR_SAMPLE_FNAME)}
        assert patched[SAMPLE_RULES[1]].endswith(f" {CLARIFIED}" * episode)
        trace = rows(ra_dir / RLM_TRACE_FNAME)
        calls = [found for found in trace if found["event"] == "call"]
        for call in calls:
            assert call["seed"] == call_seed(16, episode, call["sample"], call["kind"], call["k"])
            assert call["raw_response"] and call["finish_reason"] == "stop"
        assert len({call["seed"] for call in calls}) == len(calls)
        assert [(found["op"], found["accepted"]) for found in trace if found["event"] == "gate"] == [
            ("check", False), ("submit", False), ("submit", True)]
        assert (ra_dir / PRIOR_TRACE_FNAME).is_file()
    # the REPL holds the candidate that did not apply, with why
    rebuilt_agent, previous = amender_at(out, 2, build_task_spec(run_config(out)), FEEDBACK, amender=RLMRuleAmendment)
    first = rlm_context.build_context(rebuilt_agent.full_history, previous, FEEDBACK, ("prompt",))["candidates"][0]
    assert (first["scored"], first["ruleset"], first["patch"]) == (False, None, "")
    assert "used its 3 turns" in first["patch_error"]
    kinds = {RLMScript.kind(request["system_prompt"]) for request in agent_.requests}
    assert {"rlm_root", "rlm_sub", "ra_update", "sg_sample"} <= kinds and "ra_sample" not in kinds


def test_a_run_with_the_repl_amender_is_rebuilt_the_same(tmp_path, fake_sandbox):
    traces = []
    for name in ("a", "b"):
        out = tmp_path / name
        rlm_run(out)
        traces.append([strip_timings(rows(path)) for path in sorted(out.glob(f"episode_*/rule_amendment/"
                                                                              f"{RLM_TRACE_FNAME}"))])
        traces.append([strip_timings(rows(path)) for path in sorted(out.glob(f"episode_*/rule_amendment/"
                                                                              f"{POSTERIOR_SAMPLING_TRACE_FNAME}"))])
    assert traces[0] == traces[2] and traces[1] == traces[3]


# The replay's A/B tool


def test_replay_samples_an_episode_again_with_either_amender_and_scores_nothing(v2_run, tmp_path, fake_sandbox,
                                                                                 monkeypatch):
    # three turns, so that the scripted session 0 ends without a patch
    monkeypatch.setattr(rlm_amender.RLMSettings, "from_config", classmethod(lambda cls, cfg, section: SETTINGS))
    task_spec, weights = recorded_weights(v2_run)
    for arm, script in (("plain", RuleForgeScript()), ("rlm", RLMScript(sessions=2))):
        backend = ValidatedJudge(ScriptedJudge(script), num_tries=5, max_retry_seconds=None)
        out = tmp_path / arm
        summary = sample_episode(v2_run, 2, arm=arm, out=out, backend=backend, weights=weights)
        assert summary["samples"] == 2 and json.loads((out / "replay_summary.json").read_text()) == summary
        assert summary["valid"] == ([0, 1] if arm == "plain" else [1])
        for index in range(2):
            written = {path.name for path in (out / f"sample_{index}").iterdir()}
            assert written in ({"posterior_sample.patch", "posterior_sample.jsonl"},
                               {"posterior_sample.patch", "patch_error.txt"})
        assert summary["valid"] == [index for index in range(2)
                                    if (out / f"sample_{index}" / POSTERIOR_SAMPLE_FNAME).is_file()]
        assert not list(out.glob("**/judge_outputs.jsonl"))
        assert set(summary["changed_rules"]) == {str(index) for index in summary["valid"]}
        assert all(summary["changed_rules"].values()) and summary["implicated_rules"] is not None
        assert ("rlm" in summary) == (arm == "rlm")
    assert (tmp_path / "rlm" / RLM_TRACE_FNAME).is_file() and not (tmp_path / "plain" / RLM_TRACE_FNAME).exists()
    assert summary["changed_rules"]["1"] == [SAMPLE_RULES[1]] and summary["rlm"]["caps_fired"] == ["turns"]
    assert [turn["turn"] for turn in summary["rlm"]["turns"]] == [1, 2, 3]


def test_replay_refuses_an_arm_it_does_not_know_and_a_directory_in_use(v2_run, tmp_path):
    with pytest.raises(ValueError, match="one of"):
        sample_episode(v2_run, 2, arm="other", out=tmp_path / "x", backend=None)
    (tmp_path / "used").mkdir()
    (tmp_path / "used" / "file").write_text("x")
    with pytest.raises(FileExistsError, match="not an empty directory"):
        sample_episode(v2_run, 2, arm="plain", out=tmp_path / "used", backend=None)


def test_replay_main_starts_the_run_s_agent_and_closes_it(v2_run, tmp_path, monkeypatch, fake_sandbox, capsys):
    from ruleforge.optimize import replay

    closed = []

    class Started(ScriptedJudge):
        def close(self):
            closed.append(True)

    judge = Started(RLMScript(sessions=2))
    monkeypatch.setattr(replay, "start_agent", lambda config: (ValidatedJudge(judge, num_tries=5,
                                                                              max_retry_seconds=None), judge))
    monkeypatch.setattr(rlm_amender.RLMSettings, "from_config", classmethod(lambda cls, cfg, section: SETTINGS))
    main([str(v2_run), "--episode", "1", "--sample", "plain", "--feedback", "--out", str(tmp_path / "ab")])
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["arm"] == "plain" and closed == [True]
    # --yes-spend holds while the samples are drawn, where a batch judge asks at each batch, and no longer
    confirmed = []
    drawn = replay.sample_episode
    monkeypatch.setattr(replay, "sample_episode", lambda *args, **named: confirmed.append(spend_is_confirmed()) or {})
    main([str(v2_run), "--episode", "1", "--sample", "plain", "--out", str(tmp_path / "unconfirmed")])
    main([str(v2_run), "--episode", "1", "--sample", "plain", "--out", str(tmp_path / "confirmed"), "--yes-spend"])
    assert confirmed == [False, True] and not spend_is_confirmed()
    monkeypatch.setattr(replay, "sample_episode", drawn)
    del closed[1:]
    capsys.readouterr()
    # several episodes and arms on the one engine, each into a directory of its own
    main([str(v2_run), "--episode", "1", "2", "--sample", "plain", "rlm", "--feedback", "--out", str(tmp_path / "all")])
    summaries = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    assert [(found["episode"], found["arm"]) for found in summaries] == [(1, "plain"), (1, "rlm"), (2, "plain"),
                                                                         (2, "rlm")]
    assert (tmp_path / "all" / "ep2" / "rlm" / "replay_summary.json").is_file() and closed == [True, True]
    with pytest.raises(SystemExit):
        main([str(v2_run), "--episode", "1", "2", "--out", str(tmp_path / "prompt.txt")])


def test_starting_the_agent_starts_the_judge_s_engine_when_the_agents_name_its_model(monkeypatch):
    from ruleforge.judges import backend as backend_module
    from ruleforge.optimize import judging, replay

    with pytest.raises(ValueError, match="names no model"):
        replay.start_agent(OmegaConf.create({"judge_model": None, "agent_model": None}))
    started = []
    class Engine:
        def __init__(self, node):
            self.node, self.closed = dict(node), False
            self.capabilities = Capabilities(seed=SEED_LOCAL_DETERMINISTIC, per_request_errors=True,
                                             spends_money=node["model_type"] == "openai")
            started.append(self)

        def close(self):
            self.closed = True

    monkeypatch.setattr(backend_module, "ModelBackend", Engine)
    monkeypatch.setattr(judging, "validated", lambda backend: ("validated", backend.node["model_name"]))
    judge = {"model_type": "local", "model_name": "g", "seed": 6}
    backend, engine = replay.start_agent(OmegaConf.create({"judge_model": judge, "agent_model": {**judge, "seed": 16}}))
    assert started[-1].node["seed"] == 6 and backend == ("validated", "g") and engine.node["model_name"] == "g"
    replay.start_agent(OmegaConf.create({"judge_model": judge, "agent_model": {**judge, "model_name": "other"}}))
    assert started[-1].node["model_name"] == "other"
    replay.start_agent(OmegaConf.create({"judge_model": judge}))
    assert started[-1].node == judge
    # an agent that bills each call is not started unconfirmed, and what was built for the check is closed
    hosted = OmegaConf.create({"judge_model": {**judge, "model_type": "openai"}})
    with pytest.raises(BatchSpendNotConfirmed):
        replay.start_agent(hosted)
    assert started[-1].closed
    with spend_confirmed():
        assert replay.start_agent(hosted)[1] is started[-1] and not started[-1].closed


def test_the_engine_sharing_rule_and_retry_budget_are_the_hydra_program_s():
    from ruleforge.launch.programs import optimize as program
    from ruleforge.optimize import judging

    assert program.shares_engine is judging.shares_engine and program.validated is judging.validated
    judge = OmegaConf.create({"model_type": "local", "model_name": "g"})
    assert judging.shares_engine(OmegaConf.create({"judge_model": judge, "agent_model": {**judge, "seed": 1}}))
    assert not judging.shares_engine(OmegaConf.create({"judge_model": judge, "agent_model": {"model_type": "local",
                                                                                             "model_name": "h"}}))


def test_replay_takes_either_the_rlm_prompt_or_a_sample_arm_not_both(v2_run, tmp_path, capsys):
    with pytest.raises(SystemExit):
        main([str(v2_run), "--episode", "2", "--rlm", "--sample", "rlm", "--out", str(tmp_path / "x")])
    assert "not allowed with argument" in capsys.readouterr().err


def test_a_trajectory_without_a_weighed_penalty_reports_its_rewards_alone():
    context = {"history": [{"index": 0, "reward": {"effective": 1.0, "entropy": 1.0, "scored": 2}}]}
    assert rlm_context.summary(context, [{}], RewardWeights(intent=0.0)) == (
        "Trajectory 0: total reward 1.0, entropy reward 1.0, scenarios scored 2\n")


def test_sampling_without_a_trace_path_writes_no_trace(v2_run, tmp_path, monkeypatch, fake_sandbox):
    agent_, previous = rebuilt(v2_run, 2, FEEDBACK, monkeypatch)
    agent_.backend = ValidatedJudge(ScriptedJudge(RLMScript(sessions=2)), num_tries=1, max_retry_seconds=None)
    monkeypatch.chdir(tmp_path)
    patches = agent_.posterior_sampling(previous)
    assert len(patches) == 2 and CLARIFIED in patches[1] and list(tmp_path.iterdir()) == []


def test_replay_writes_the_repl_amender_s_first_prompt_without_starting_its_sandbox(v2_run, tmp_path, capsys,
                                                                                    monkeypatch):
    def refused(self):
        raise AssertionError("a prompt is rendered without the sandbox's check")

    monkeypatch.setattr(RLMRuleAmendment, "check_sandbox", refused)
    main([str(v2_run), "--episode", "2", "--feedback", "--rlm", "--out", str(tmp_path / "prompt.txt")])
    text = (tmp_path / "prompt.txt").read_text()
    assert f"=== system_prompt ===\n{ROOT_HEADER}" in text and text.endswith(f"{CODE_ONLY}\n\n")
    assert "Trajectory 1: total reward" in text and "of JSON" in capsys.readouterr().out


def test_the_step_s_wall_budget_cuts_sessions_whose_cells_are_still_running():
    model = ScriptedModel(by_turn({1: repl("import time\ntime.sleep(2)")}))
    run_ = sampler(model, settings=dataclasses.replace(SETTINGS, step_wall_seconds=0.5))
    samples = run_.run(2, ROOT_HEADER, "", CONTEXT)
    assert [(state.unfinished, state.cap) for state in samples] == [
        ("ended because the step's wall budget ran out", "step_wall")] * 2
    assert run_.caps_fired == ["step_wall"]


# Paths the suite had not taken


def test_a_run_s_config_is_read_from_hydra_s_saved_config_when_it_has_one(tmp_path):
    (tmp_path / ".hydra").mkdir()
    (tmp_path / ".hydra" / "config.yaml").write_text("judge_model:\n  seed: 6\n")
    assert OmegaConf.to_container(run_config(tmp_path)) == {"judge_model": {"seed": 6}}


def test_the_environment_refuses_the_term_s_feedback_before_a_step_scores_the_term():
    from ruleforge.optimize.envs.rule_amendment_env import RuleAmendmentEnv
    from ruleforge.optimize.scoring import RewardSettings

    with pytest.raises(ValueError, match="needs a weighted term, scored in a step"):
        RuleAmendmentEnv(None, None, None, rewards=RewardSettings()).inconsistency_feedback(0)


def test_a_task_s_environment_under_weights_is_its_description_unless_it_says_otherwise():
    from tests.test_tasks import DemoOptimizable

    assert DemoOptimizable().ra_environment(FEEDBACK) == "ra env"


def test_a_history_with_feedback_and_no_weighted_term_states_its_scenario_count_alone():
    from ruleforge.tasks.history import format_ra_history_string

    reward = {"effective_reward": 1.0, "entropy_reward": 1.0, "per_scenario_rewards": [], "penalty_breakdown": {}}
    text = format_ra_history_string([{"action": "Rule 1: x", "reward": reward}], ("prompt",), intent_weight=0.0,
                                    inconsistency_weight=0.0, inconsistency_feedback=True)
    assert "<REWARD>\nScenarios scored: 0\nOverall Total Reward" in text
