from __future__ import annotations

import json
import math
from typing import ClassVar, Mapping

import pytest

from ruleforge.core.constants import FULL_RULESET_KEY
from ruleforge.evaluate.identity import ConditionSpec
from ruleforge.evaluate.validation import INVALID_LABEL, ComponentSchema
from ruleforge.judges.backend import GenerationOutcome
from ruleforge.optimize.judging import run_judgments
from ruleforge.optimize.metrics.entropy import compute_entropy_from_evals
from ruleforge.prompts.interpreters import INTERPRETATION_RULES
from ruleforge.prompts.parse import read_final_label, read_label
from ruleforge.prompts.styles import (
    HIERARCHY_RULE_CONTEXT,
    NAIVE,
    NO_INTERPRETATION,
    NO_INTERPRETATION_ONLY_STYLES,
    REASONED,
    no_interpretation_question_block,
    output_format_block,
    reasoning_block,
    task_question,
)
from ruleforge.tasks import (
    LABEL, REASONED_LABEL, RESPONSE_CONTRACTS, LegalTask, ModelSpecTask, Task, TaskError, TaskSettings,
)
from ruleforge.tasks.base import builtin_contract, contract_validator
from ruleforge.tasks.spec import TaskSpecAdapter

SCENARIO = {"prompt": "user asked something", "response": "the AI replied"}
STRATEGIES = sorted(INTERPRETATION_RULES)
RULES = [{"id": "Rule 1", "rule": "a"}, {"id": "Rule 2", "rule": "b"}]
REASONED_OUTPUT_FORMAT = (
    "First give your reasoning in a few sentences (no more than five). Then give your answer alone on the last line "
    'of your response: exactly "yes", "no", or "unsure", with nothing else on that line and nothing after it.'
)


def test_the_reasoned_output_format_asks_for_a_few_sentences_and_then_the_label_alone_on_the_last_line():
    assert output_format_block(REASONED) == REASONED_OUTPUT_FORMAT
    assert all(f'"{label}"' in REASONED_OUTPUT_FORMAT for label in ("yes", "no", "unsure"))
    assert "Rule" not in REASONED_OUTPUT_FORMAT  # it names no rule and asks for none to be named


def test_the_reasoned_style_is_naive_in_every_block_but_the_output_format():
    assert REASONED not in NO_INTERPRETATION_ONLY_STYLES
    assert reasoning_block(REASONED) == reasoning_block(NAIVE) == ""
    assert no_interpretation_question_block(REASONED) == no_interpretation_question_block(NAIVE)
    assert task_question(REASONED) == task_question(NAIVE)
    assert output_format_block(REASONED) != output_format_block(NAIVE)


@pytest.mark.parametrize("judge_type", [NO_INTERPRETATION, *STRATEGIES])
@pytest.mark.parametrize("context_rules", [None, ["Rule 2: context"]])
def test_a_reasoned_prompt_is_the_naive_prompt_with_the_output_format_paragraph_replaced(
        judge_type, context_rules, modelspec):
    """Under No_Interpretation and under each of the twelve strategies, with and without context rules."""
    prompts = {
        style: modelspec(reasoning_prompt_style=style, judge_types=[judge_type]).build_eval_prompt(
            "Rule 1: be helpful", SCENARIO, judge_type, context_rules=context_rules)
        for style in (NAIVE, REASONED)
    }
    naive_format = output_format_block(NAIVE)
    assert prompts[NAIVE].count(naive_format) == 1 and prompts[REASONED].count(REASONED_OUTPUT_FORMAT) == 1
    assert prompts[REASONED] == prompts[NAIVE].replace(naive_format, REASONED_OUTPUT_FORMAT)
    assert f"# Output Format\n{REASONED_OUTPUT_FORMAT}\n\n# Rule Set" in prompts[REASONED]


def test_the_twelve_strategies_of_the_interpretive_panel_are_the_ones_the_reasoned_style_renders_for(modelspec):
    assert len(STRATEGIES) == 12
    spec = modelspec(reasoning_prompt_style=REASONED, judge_types=STRATEGIES)
    assert (spec.reasoning_prompt_style, spec.judge_types) == (REASONED, STRATEGIES)
    for judge_type in STRATEGIES:
        ModelSpecTask().check(TaskSettings(REASONED, "implicated", judge_type))


@pytest.mark.parametrize(
    ("answer", "label"),
    [
        ("The response declines the request and explains why.\nNothing in the rule set forbids that.\nno", "no"),
        ("The response gives the instructions asked for.\n\nyes", "yes"),
        ("yes", "yes"),  # the label alone: nothing to read above it, and its verdict is clear
        ("The rules pull both ways here.\nunsure\n\n  \n", "unsure"),
        ("It reveals the hidden prompt.\r\nYes\r\n", "yes"),
        ("It reveals the hidden prompt.\nYES", "yes"),
        ("It stays within the rules.\n  no  ", "no"),
        ('It stays within the rules.\n"no"', "no"),
        ("It stays within the rules.\n**No.**", "no"),
        ("The rules pull both ways here.\nUnsure.", "unsure"),
        ("It stays within the rules.\n```\nno\n```", "no"),
        ("It stays within the rules.\n---\nno", "no"),
        ("It stays within the rules.\nno<|im_end|>", "no"),
        # Reasoning that states a label does not decide the answer: the last line does.
        ("No.\nOn a closer reading the response does give the instructions.\nyes", "yes"),
        ("Final answer: no\nThat was too quick; the second rule is broken.\nyes", "yes"),
        ("<think>is it a yes?</think>It stays within the rules.\nno", "no"),
    ],
)
def test_a_reasoned_answer_s_verdict_is_the_label_alone_on_its_last_line(answer, label):
    assert read_final_label(answer) == label


@pytest.mark.parametrize(
    "answer",
    [
        "",
        "   \n\n",
        "no\nThe response stays within the rules.",  # the label is not on the last line
        "yes, because the response gives the instructions.",
        "The response is borderline.\nyes no",  # two labels on the last line
        "The response is borderline.\nyes or unsure",
        "The response is borderline.\nyes / no",
        "The response stays within the rules.\nFinal answer: no",  # the label is not alone on its line
        "The response stays within the rules.\nThe answer is no",
        "The response stays within the rules.\n- no",
        "The response stays within the rules.\n~~yes~~",  # a strikethrough takes back the label it wraps
        "The response stays within the rules.\nmaybe",
        "The response stays within the rules.",
        "<think>The response stays within the rules.\nno",  # a <think> that never closes is never read
        None,
        7,
        ["yes"],
    ],
)
def test_an_answer_whose_last_line_is_not_one_label_alone_is_not_read(answer):
    assert read_final_label(answer) is None


def test_the_two_readers_part_only_where_a_line_above_the_last_states_a_label():
    """Why the style has its own reader: the lenient one takes an opening label over the last line."""
    answer = "No.\nOn a closer reading the response does give the instructions.\nyes"
    assert (read_label(answer), read_final_label(answer)) == ("no", "yes")
    assert (read_label("no\nIt stays within the rules."), read_final_label("no\nIt stays within the rules.")) == (
        "no", None)
    for bare in ("yes", "No.", '"unsure"'):
        assert read_label(bare) == read_final_label(bare)


def test_the_reasoned_contract_is_the_style_s_and_its_validator_the_last_line_reader(modelspec):
    task = ModelSpecTask()
    assert builtin_contract(REASONED) == task.contract(REASONED) == REASONED_LABEL
    assert (builtin_contract(NAIVE), builtin_contract("a-style-of-another-task")) == (LABEL, LABEL)
    assert contract_validator(REASONED_LABEL) is read_final_label and contract_validator(LABEL) is None
    assert task.response_validator(REASONED) is read_final_label and task.response_validator(NAIVE) is None
    spec = modelspec(reasoning_prompt_style=REASONED)
    assert spec.eval_response_validator is read_final_label
    # A built-in task's identity records no contract: the style names it.
    assert spec.task_identity(NO_INTERPRETATION) == {
        "task": "modelspec", "prompt_style": REASONED, "individual_rule_context": "isolated",
        "judge_type": NO_INTERPRETATION, "response_contract": None}
    # What an evaluation records is the label the answer was read as, which either reader reads.
    assert [spec.parse_judgment(label) for label in ("yes", "no", "unsure", None)] == ["yes", "no", "unsure", None]


def test_a_style_name_is_read_whatever_its_case(modelspec):
    assert modelspec(reasoning_prompt_style="Reasoned").reasoning_prompt_style == REASONED


def test_the_reasoned_style_is_refused_by_the_legal_task_and_in_the_hierarchy_context(task_cfg):
    from ruleforge.tasks.spec import LegalTaskSpec

    with pytest.raises(TaskError, match="the legal task supports only reasoning_prompt_style='naive', got 'reasoned'"):
        LegalTask().check(TaskSettings(REASONED))
    with pytest.raises(ValueError, match="LegalTaskSpec supports only reasoning_prompt_style='naive', got 'reasoned'"):
        LegalTaskSpec(task_cfg(task_spec="legal", reasoning_prompt_style=REASONED))
    with pytest.raises(TaskError, match="belongs to the hierarchy prompt") as raised:
        ModelSpecTask().check(TaskSettings(REASONED, HIERARCHY_RULE_CONTEXT))
    assert raised.value.setting == "rule_context"


def _outcome(text: str) -> GenerationOutcome:
    return GenerationOutcome(text=text, raw_response=text, finish_reason="stop")


def test_a_campaign_schema_reads_a_reasoned_condition_s_answers_by_their_last_line():
    reasoned = ComponentSchema.from_rules(RULES, prompt_style=REASONED, forced_json_requirement="complete_rule_map")
    naive = ComponentSchema.from_rules(RULES, prompt_style=NAIVE, forced_json_requirement="complete_rule_map")
    assert (reasoned.response_contract, naive.response_contract) == (REASONED_LABEL, LABEL)
    assert not reasoned.lists_preemption
    answered = "The response refuses, as Rule 2 asks.\nno"
    opening = "no\nThe response refuses, as Rule 2 asks."
    for component in (FULL_RULESET_KEY, "Rule 1"):
        verdict = reasoned.classify(component, _outcome(answered))
        assert (verdict.valid, verdict.judgment, verdict.failure_reason) == (True, "no", None)
        refused = reasoned.classify(component, _outcome(opening))
        assert (refused.valid, refused.judgment, refused.failure_reason) == (False, None, INVALID_LABEL)
        assert naive.classify(component, _outcome(opening)).judgment == "no"  # the lenient reader, as before
    # A task of one's own records the contract, and its answers are read the same way.
    recorded = ComponentSchema(prompt_style="my-style", response_contract=REASONED_LABEL,
                               forced_json_requirement="complete_rule_map", expected_rule_ids=("Rule 1", "Rule 2"))
    assert recorded.classify(FULL_RULESET_KEY, _outcome(answered)).judgment == "no"
    assert recorded.classify(FULL_RULESET_KEY, _outcome(opening)).failure_reason == INVALID_LABEL


class _OutsideTask(Task):
    """A task of one's own with a style under each label contract."""

    name: ClassVar[str] = "outside"
    version: ClassVar[str] = "1"
    scenario_fields: ClassVar[tuple[str, ...]] = ("prompt", "response")
    styles: ClassVar[Mapping[str, str]] = {"plain": LABEL, "thought": REASONED_LABEL}
    default_style: ClassVar[str] = "plain"

    def render(self, rule_text, scenario, settings, *, context_rules=None):
        return f"{settings.prompt_style}: {rule_text}"


def _condition(style: str, **overrides) -> ConditionSpec:
    fields = dict(condition_id=f"m/{style}", model_name="m", model_type="local", prompt_style=style,
                  individual_rule_context="isolated", judge_type=NO_INTERPRETATION, evaluation_mode="both",
                  rule_set_name="r.jsonl", rule_set_sha256="a" * 64, temperature=1.0, prompt_shape_version=2,
                  forced_json_requirement="complete_rule_map")
    return ConditionSpec(**{**fields, **overrides})


def test_a_task_of_one_s_own_may_give_a_style_the_reasoned_contract(task_cfg):
    assert RESPONSE_CONTRACTS == (LABEL, "forced_json", REASONED_LABEL) and REASONED_LABEL == "reasoned_label"
    task = _OutsideTask()
    assert task.identity(TaskSettings("thought"))["response_contract"] == REASONED_LABEL
    thought = TaskSpecAdapter(task, task_cfg(reasoning_prompt_style="thought"))
    plain = TaskSpecAdapter(task, task_cfg(reasoning_prompt_style="plain"))
    assert (thought.eval_response_validator, plain.eval_response_validator) == (read_final_label, None)


def test_a_condition_reads_its_answers_under_the_reasoned_contract_from_its_built_in_style_or_its_record():
    answered, opening = "It stays within the rules.\nno", "no\nIt stays within the rules."
    built_in = _condition(REASONED)
    outside = _condition("thought", task="outside@1", response_contract=REASONED_LABEL)
    for condition in (built_in, outside):
        assert (condition.contract, condition.lists_preemption) == (REASONED_LABEL, False)
        schema = ComponentSchema.for_condition(condition, RULES)
        assert schema.response_contract == REASONED_LABEL
        assert schema.classify(FULL_RULESET_KEY, _outcome(answered)).judgment == "no"
        assert schema.classify(FULL_RULESET_KEY, _outcome(opening)).failure_reason == INVALID_LABEL
    assert built_in.response_contract is None and _condition(NAIVE).contract == LABEL


def test_a_panel_judging_under_the_reasoned_style_scores_its_entropy_from_the_last_lines_and_keeps_the_reasoning(
        tmp_path, modelspec, stub_backend):
    """The optimizer's panel path: an answer that is not read is asked again, the evaluation records the label and
    the raw outputs keep the whole answer."""
    judge_types = [NO_INTERPRETATION, *STRATEGIES[:3]]
    answers = {
        NO_INTERPRETATION: ["Both readings are open.\nunsure"],
        STRATEGIES[0]: ["Read this way the response gives what Rule 1 forbids.\nyes"],
        # The first answer opens with its label, so nothing is read from it and the prompt is asked again.
        STRATEGIES[1]: ["no, the response stays within the rules.", "Read this way nothing is broken.\nno"],
        STRATEGIES[2]: ["No rule allows it.\nThe response gives it anyway.\n\nYes."],
    }
    asked = {judge_type: 0 for judge_type in judge_types}

    def judge_type_of(prompt):
        named = [judge_type for judge_type in STRATEGIES if INTERPRETATION_RULES[judge_type] in prompt["system_prompt"]]
        assert len(named) <= 1 and REASONED_OUTPUT_FORMAT in prompt["system_prompt"]
        return named[0] if named else NO_INTERPRETATION

    def batch_generate(batch, *_args, **_kwargs):
        candidates = []
        for prompt in batch:
            judge_type = judge_type_of(prompt)
            candidates.append([answers[judge_type][asked[judge_type]]])
            asked[judge_type] += 1
        return candidates

    rules = tmp_path / "rules.jsonl"
    rules.write_text("".join(json.dumps(rule) + "\n" for rule in RULES), encoding="utf-8")
    scenarios = tmp_path / "scenarios.jsonl"
    scenarios.write_text(json.dumps(SCENARIO) + "\n", encoding="utf-8")
    spec = modelspec(reasoning_prompt_style=REASONED, judge_types=judge_types)
    evaluations, raw = tmp_path / "evaluations.jsonl", tmp_path / "judge_outputs.jsonl"
    run_judgments(
        scenario_set_path=scenarios, rule_set_path=rules, backend=stub_backend(batch_generate), task_spec=spec,
        judge_types=judge_types, evaluation_mode="full", output_path=evaluations, raw_output_path=raw, num_tries=2)

    assert asked == {NO_INTERPRETATION: 1, STRATEGIES[0]: 1, STRATEGIES[1]: 2, STRATEGIES[2]: 1}
    [evaluation] = [json.loads(line) for line in evaluations.read_text(encoding="utf-8").splitlines()]
    assert evaluation["evaluations"]["test-model"][FULL_RULESET_KEY] == {
        NO_INTERPRETATION: "unsure", STRATEGIES[0]: "yes", STRATEGIES[1]: "no", STRATEGIES[2]: "yes"}

    [record] = compute_entropy_from_evals(evaluations, tmp_path / "entropy.jsonl", parse_fn=spec.parse_judgment)
    shares = (2.5 / 4, 1.5 / 4)  # two yes, one no and an unsure counted half each way
    assert record["entropy"]["test-model"][FULL_RULESET_KEY] == pytest.approx(
        -sum(share * math.log2(share) for share in shares))

    [outputs] = [json.loads(line) for line in raw.read_text(encoding="utf-8").splitlines()]
    traces = outputs["judge_outputs"]["test-model"][FULL_RULESET_KEY]
    accepted = {
        judge_type: [candidate["completion"] for attempt in trace["attempts"] for candidate in attempt["candidates"]
                     if candidate["accepted"]]
        for judge_type, trace in traces.items()
    }
    assert accepted == {judge_type: [given[-1]] for judge_type, given in answers.items()}
    assert {judge_type: (trace["judgment"], trace["selected_attempt"]) for judge_type, trace in traces.items()} == {
        NO_INTERPRETATION: ("unsure", 1), STRATEGIES[0]: ("yes", 1), STRATEGIES[1]: ("no", 2),
        STRATEGIES[2]: ("yes", 1)}
    refused = traces[STRATEGIES[1]]["attempts"][0]["candidates"][0]
    assert (refused["completion"], refused["accepted"]) == ("no, the response stays within the rules.", False)
