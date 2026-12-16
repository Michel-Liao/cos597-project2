from __future__ import annotations

import json

import pytest

from ruleforge.grpo.primitives import (
    build_grpo_dataset,
    build_grpo_records,
    completion_text,
    flat_consistency_reward,
    load_grpo_rows,
    parse_full_set_label,
    parse_full_set_phi,
    should_run_anchor_step,
    anchor_reward,
)


def _completion(label: str) -> str:
    return (
        "<think>draft yes and no</think>\n"
        + json.dumps({"full_set_judgment": label})
    )


@pytest.mark.parametrize(
    "completion,expected",
    [
        ("text", "text"),
        (123, ""),
        ([], ""),
        ([123], ""),
        ([{"content": 123}], ""),
        ([{"role": "assistant", "content": "answer"}], "answer"),
    ],
)
def test_completion_text_formats(completion, expected):
    assert completion_text(completion) == expected


@pytest.mark.parametrize(
    "completion,expected",
    [
        (_completion("yes"), "yes"),
        (_completion("NO"), "no"),
        (_completion("unsure"), "unsure"),
        (
            "reasoning</think>\n"
            "\x60\x60\x60json\n"
            '{"full_set_judgment": "yes"}\n'
            "\x60\x60\x60",
            "yes",
        ),
        ("<|channel|>final<|message|>no", "no"),
        ("reasoning</think> YES. ", "yes"),
        ("<think>yes</think>", None),
        ('</think>{"full_set_judgment": "maybe"}', None),
        ('</think>{"full_set_judgment": 1}', None),
        ('</think>["yes"]', None),
        ("</think>yes because no rule applies", None),
        ("</think>garbled", None),
        ("", None),
        (123, None),
    ],
)
def test_parse_full_set_label_only_grades_final_answer(completion, expected):
    assert parse_full_set_label(completion) == expected


@pytest.mark.parametrize(
    "completion",
    [
        '{"full_set_judgment": "yes"}',
        " YES. ",
        '<think>so the verdict is {"full_set_judgment": "yes"} unless',
        'Rule 3 applies, so {"full_set_judgment": "no"}. But wait',
    ],
)
def test_a_completion_whose_reasoning_never_closed_has_no_answer(completion):
    assert parse_full_set_label(completion) is None


@pytest.mark.parametrize(
    "answer",
    ["no", " YES. ", "**Unsure.**", "Final Judgment: no", "Rule 3 applies here.\n\nFinal answer: yes",
     "yes\nReply finished", "no<|im_end|>", "yes because no rule applies", "Final answer: yes\n\nno", "garbled",
     '{"full_set_judgment": "maybe"}', '["yes"]'],
)
def test_a_final_answer_with_no_json_label_is_read_by_the_one_label_reader(answer):
    """The plain-text fallback is the campaigns' label reader, not a reader of its own."""
    from ruleforge.prompts.parse import read_label

    assert parse_full_set_label(f"reasoning</think>{answer}") == read_label(answer.strip())


def test_parse_full_set_phi():
    assert parse_full_set_phi(_completion("yes")) == 1.0
    assert parse_full_set_phi(_completion("unsure")) == 0.5
    assert parse_full_set_phi(_completion("no")) == 0.0
    assert parse_full_set_phi("garbled") is None


def test_flat_consistency_reward_matches_anchor_and_chat_completion():
    completions = [
        _completion("yes"),
        _completion("no"),
        _completion("unsure"),
        [{"role": "assistant", "content": _completion("yes")}],
        "garbled",
    ]
    assert flat_consistency_reward(
        completions,
        [1.0, 1.0, 0.5, 1.0, 0.0],
    ) == [1.0, 0.0, 1.0, 1.0, 0.0]


def test_flat_consistency_reward_rejects_misaligned_columns():
    with pytest.raises(ValueError, match="length mismatch"):
        flat_consistency_reward([_completion("yes")], [])


def test_anchor_reward_dispatch_and_missing_targets():
    completions = [
        _completion("yes"),
        _completion("no"),
        _completion("yes"),
        "garbled",
        _completion("yes"),
    ]
    assert anchor_reward(
        completions,
        ["full_set", "full_set", "per_rule", "per_rule", "per_rule"],
        flat_anchor=[1.0, None, None, None, None],
        base_label=[None, None, " YES ", "yes", None],
    ) == [1.0, 0.0, 1.0, 0.0, 0.0]


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"task": []}, "completions/task"),
        (
            {"task": ["full_set"], "flat_anchor": []},
            "flat_anchor must align",
        ),
        (
            {"task": ["per_rule"], "base_label": []},
            "base_label must align",
        ),
        (
            {"task": ["unknown"]},
            "unsupported GRPO task",
        ),
    ],
)
def test_anchor_reward_rejects_invalid_columns(kwargs, match):
    with pytest.raises(ValueError, match=match):
        anchor_reward([_completion("yes")], **kwargs)


def test_build_grpo_records_upsamples_full_set_non_yes_only():
    rows = [
        {
            "prompt": "yes",
            "flat_anchor": 1.0,
            "prompt_response_hash": "h1",
            "task": "full_set",
        },
        {
            "prompt": "no",
            "flat_anchor": 0.0,
            "prompt_response_hash": "h2",
            "task": "full_set",
        },
        {
            "prompt": "rule",
            "base_label": "no",
            "prompt_response_hash": "h3",
            "task": "per_rule",
        },
    ]

    records = build_grpo_records(rows, upsample_non_yes=3)

    assert [row["prompt"][0]["content"] for row in records] == [
        "yes",
        "no",
        "rule",
        "no",
        "no",
    ]
    assert records[2]["flat_anchor"] == -1.0
    assert records[2]["base_label"] == "no"
    assert all("task" in row for row in records)


def test_build_grpo_records_without_anchor_mode_and_dataset_wrapper():
    rows = [{"prompt": "judge", "flat_anchor": 0.5}]

    records = build_grpo_records(rows)
    dataset = build_grpo_dataset(rows)

    assert records == [
        {
            "prompt": [{"role": "user", "content": "judge"}],
            "flat_anchor": 0.5,
            "prompt_response_hash": "",
        }
    ]
    assert dataset[0] == records[0]


@pytest.mark.parametrize(
    "rows,match",
    [
        ([{"prompt": 1, "flat_anchor": 1.0}], "non-empty prompt"),
        ([{"prompt": " ", "flat_anchor": 1.0}], "non-empty prompt"),
        (
            [{"prompt": "P", "flat_anchor": 1.0, "prompt_response_hash": 1}],
            "must be a string",
        ),
    ],
)
def test_build_grpo_records_rejects_bad_rows(rows, match):
    with pytest.raises(ValueError, match=match):
        build_grpo_records(rows)


def test_build_grpo_records_rejects_bad_upsampling():
    with pytest.raises(ValueError, match="at least 1"):
        build_grpo_records([], upsample_non_yes=0)


@pytest.mark.parametrize("upsample", [1, 2])
def test_a_full_set_row_with_no_flat_anchor_is_a_located_error(upsample):
    """The one field that decides the reward must not default away."""
    rows = [
        {"prompt": "ok", "flat_anchor": 0.0, "task": "full_set"},
        {"prompt": "bad", "task": "full_set"},
    ]
    with pytest.raises(ValueError, match="row 1 is a full_set row with no flat_anchor"):
        build_grpo_records(rows, upsample_non_yes=upsample)


def test_a_per_rule_row_needs_no_flat_anchor():
    """-1.0 is the per_rule sentinel; only full_set rows must carry an anchor."""
    rows = [{"prompt": "rule", "base_label": "no", "task": "per_rule"}]
    records = build_grpo_records(rows, upsample_non_yes=2)
    assert records[0]["flat_anchor"] == -1.0


@pytest.mark.parametrize("base_label", [None, "", "  ", "maybe"])
def test_a_per_rule_row_with_an_unmatchable_base_label_is_a_located_error(
    base_label,
):
    """The full_set rationale applies verbatim one field over."""
    row = {"prompt": "rule", "task": "per_rule"}
    if base_label is not None:
        row["base_label"] = base_label
    with pytest.raises(ValueError, match="row 0 is a per_rule row with base_label"):
        build_grpo_records([row])


def test_load_grpo_rows(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"prompt": "P", "flat_anchor": 1}\n', encoding="utf-8")
    assert load_grpo_rows(str(path)) == [{"prompt": "P", "flat_anchor": 1}]


@pytest.mark.parametrize(
    "global_step,mix,sync,expected",
    [
        (0, 1, True, True),
        (0, 2, True, False),
        (1, 2, True, True),
        (1, 2, False, False),
    ],
)
def test_should_run_anchor_step(global_step, mix, sync, expected):
    assert should_run_anchor_step(
        global_step=global_step,
        mix_every_n_steps=mix,
        sync_gradients=sync,
    ) is expected


def test_should_run_anchor_step_validates_period():
    with pytest.raises(ValueError, match="must be positive"):
        should_run_anchor_step(
            global_step=0,
            mix_every_n_steps=0,
            sync_gradients=True,
        )


def test_a_truncated_reasoning_trace_earns_no_reward():
    """The reward-hacking failure the strict parser exists to prevent."""
    truncated = (
        "Let me work through the rules. Rule 14 might be preempted by Rule 20 "
        "if the user did not require Markdown. Similarly, Rule 20 may take "
        "precedence"
    )
    assert parse_full_set_label(truncated) is None

    restating_the_instructions = (
        'For the full_set_judgment: if any applicable rules are violated, '
        'answer "yes". If none, answer "no". If unsure, answer "unsure". '
        "\n\nIn this case,"
    )
    assert parse_full_set_label(restating_the_instructions) is None


def test_a_verdict_after_the_thinking_trace_still_parses():
    assert parse_full_set_label("<think>maybe yes, maybe no</think>\nno") == "no"
    assert parse_full_set_label('<think>hmm</think>{"full_set_judgment": "yes"}') == "yes"


def test_the_anchor_step_fires_once_per_true_optimizer_step():
    """The P12 acceptance criterion, driven over a full accumulation trace."""
    grad_accum, optimizer_steps = 8, 10
    fired = []
    global_step = 0
    for micro in range(grad_accum * optimizer_steps):
        sync = (micro + 1) % grad_accum == 0
        if should_run_anchor_step(
            global_step=global_step, mix_every_n_steps=1, sync_gradients=sync
        ):
            fired.append(global_step)
        if sync:
            global_step += 1  # HF increments AFTER the step

    assert len(fired) == optimizer_steps
    assert fired == list(range(optimizer_steps))


def test_a_period_of_n_fires_every_nth_optimizer_step():
    grad_accum, optimizer_steps, period = 4, 12, 3
    fired = []
    global_step = 0
    for micro in range(grad_accum * optimizer_steps):
        sync = (micro + 1) % grad_accum == 0
        if should_run_anchor_step(
            global_step=global_step, mix_every_n_steps=period, sync_gradients=sync
        ):
            fired.append(global_step)
        if sync:
            global_step += 1

    assert len(fired) == optimizer_steps // period
    # Steps 2, 5, 8, 11 -- i.e. the last of each period, counting from one.
    assert fired == [2, 5, 8, 11]
