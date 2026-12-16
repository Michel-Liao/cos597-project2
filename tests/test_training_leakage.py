from __future__ import annotations

import pytest

from ruleforge.grpo.leakage import (
    MARKER_COUNT_FIELDS,
    AnchorPool,
    LeakageError,
    assert_disjoint,
    assert_marker_disjoint,
    assert_subset,
    build_anchor_pool,
    build_anchor_replay_rows,
    hash_set,
    record_hash,
    sanitize_anchor_dataset,
    split_train_and_anchor,
    stratified_anchor_pool,
    write_disjoint_marker,
)
from ruleforge.core.artifacts import compute_prompt_response_hash


def _records(names):
    return [{"prompt": f"p{n}", "response": f"r{n}"} for n in names]


def test_a_stored_hash_is_preferred_over_recomputing():
    record = {"prompt": "p", "response": "r", "prompt_response_hash": "abc123"}
    assert record_hash(record) == "abc123"


def test_a_hash_is_derived_when_absent():
    assert record_hash({"prompt": "p", "response": "r"}) == (
        compute_prompt_response_hash("p", "r")
    )


def test_a_record_with_no_usable_identity_is_an_error():
    # Guessing would make two sets silently non-comparable.
    with pytest.raises(LeakageError, match="membership cannot be established"):
        record_hash({"prompt": "p"})


def test_a_blank_stored_hash_falls_back_to_deriving():
    record = {"prompt": "p", "response": "r", "prompt_response_hash": "   "}
    assert record_hash(record) == compute_prompt_response_hash("p", "r")


def test_disjoint_sets_pass():
    assert_disjoint(_records([1, 2]), _records([3, 4]))


def test_a_single_shared_example_raises():
    with pytest.raises(LeakageError, match="1 example"):
        assert_disjoint(_records([1, 2]), _records([2, 3]))


def test_the_error_names_the_offending_sets_and_examples():
    with pytest.raises(LeakageError) as excinfo:
        assert_disjoint(_records([1]), _records([1]), "train", "eval")
    message = str(excinfo.value)
    assert "train" in message and "eval" in message
    assert "comparison meaningless" in message


def test_a_large_overlap_is_summarised_not_dumped():
    shared = _records(range(20))
    with pytest.raises(LeakageError, match=r"\+15 more"):
        assert_disjoint(shared, shared)


def test_a_pool_excludes_what_it_was_told_to():
    pool = build_anchor_pool(_records(range(10)), size=3, exclude=_records(range(7)))
    assert len(pool) == 3
    assert pool.hashes.isdisjoint(hash_set(_records(range(7))))


def test_too_few_eligible_candidates_is_an_error():
    """Silently returning a smaller anchor set weakens the control."""
    with pytest.raises(ValueError, match="fewer than the 5 requested"):
        build_anchor_pool(_records(range(6)), size=5, exclude=_records(range(4)))


def test_the_same_seed_gives_the_same_pool():
    first = build_anchor_pool(_records(range(20)), size=5, seed=7)
    second = build_anchor_pool(_records(range(20)), size=5, seed=7)
    assert first.hashes == second.hashes


def test_different_seeds_give_different_pools():
    first = build_anchor_pool(_records(range(50)), size=10, seed=1)
    second = build_anchor_pool(_records(range(50)), size=10, seed=2)
    assert first.hashes != second.hashes


def test_the_pool_does_not_depend_on_the_input_order():
    """Otherwise the anchor set changes with how the file happened to be read."""
    forward = build_anchor_pool(_records(range(20)), size=5, seed=3)
    backward = build_anchor_pool(_records(reversed(range(20))), size=5, seed=3)
    assert forward.hashes == backward.hashes


def test_a_non_positive_size_is_rejected():
    with pytest.raises(ValueError, match="must be positive"):
        build_anchor_pool(_records(range(5)), size=0)


def test_every_record_appears_once_per_cycle():
    pool = build_anchor_pool(_records(range(10)), size=10, seed=0)
    seen = [record for batch in pool.batches(size=3) for record in batch]
    assert len(seen) == 10
    assert hash_set(seen) == pool.hashes


def test_batches_are_reproducible_from_the_seed():
    """An anchor loss that varies with ordering is not a control."""
    pool = AnchorPool(records=_records(range(8)), seed=5)
    first = [hash_set(b) for b in pool.batches(size=3, cycles=2)]
    second = [hash_set(b) for b in AnchorPool(records=_records(range(8)), seed=5)
              .batches(size=3, cycles=2)]
    assert first == second


def test_successive_cycles_use_different_orders():
    pool = AnchorPool(records=_records(range(12)), seed=5)
    batches = [tuple(record_hash(r) for r in b) for b in pool.batches(3, cycles=2)]
    assert batches[:4] != batches[4:]


def test_a_non_positive_batch_size_is_rejected():
    pool = AnchorPool(records=_records(range(4)))
    with pytest.raises(ValueError, match="batch size must be positive"):
        list(pool.batches(size=0))


def test_an_empty_pool_yields_no_batches():
    assert list(AnchorPool().batches(size=4)) == []


def test_the_anchor_is_a_subset_of_train_not_a_partition_of_it():
    """The invariant the canonical run actually has."""
    train, pool = split_train_and_anchor(_records(range(20)), anchor_size=5, seed=0)
    assert len(pool) == 5
    assert len(train) == 20
    assert pool.hashes <= hash_set(train)


def test_an_anchor_example_outside_train_is_an_error():
    with pytest.raises(LeakageError, match="not in train"):
        assert_subset(_records([99]), _records(range(5)))


def test_a_subset_passes():
    assert_subset(_records([1, 2]), _records(range(5)))


def test_the_split_drops_holdout_records_from_both_halves():
    """Leakage into the evaluation set makes the audit meaningless."""
    holdout = _records(range(5))
    train, pool = split_train_and_anchor(
        _records(range(20)), anchor_size=4, seed=0, holdout=holdout
    )
    holdout_hashes = hash_set(holdout)
    assert pool.hashes.isdisjoint(holdout_hashes)
    assert hash_set(train).isdisjoint(holdout_hashes)
    assert len(train) == 15
    assert pool.hashes <= hash_set(train)


def test_the_split_reports_what_the_holdout_removed(caplog):
    with caplog.at_level("INFO", logger="ruleforge.grpo.leakage"):
        split_train_and_anchor(
            _records(range(20)), anchor_size=3, seed=0, holdout=_records(range(4))
        )
    assert "Dropped 4 of 20" in caplog.text


def test_a_pool_too_large_for_what_survives_the_holdout_is_an_error():
    with pytest.raises(ValueError, match="fewer than the 8 requested"):
        split_train_and_anchor(
            _records(range(10)), anchor_size=8, seed=0, holdout=_records(range(5))
        )


def _marker(**overrides):
    base = {
        "eval_disjoint": True, "dev_disjoint": True,
        "n_eval_checked": 500, "n_dev_checked": 98,
        "n_scenarios": 394, "n_rows": 22443, "n_train_scenarios": 394,
    }
    base.update(overrides)
    return base


def test_a_positive_marker_passes():
    assert_marker_disjoint(_marker())


@pytest.mark.parametrize("field", MARKER_COUNT_FIELDS)
def test_a_marker_that_compared_against_nothing_raises(field):
    """The booleans alone cannot fail."""
    with pytest.raises(LeakageError, match=field):
        assert_marker_disjoint(_marker(**{field: 0}))


@pytest.mark.parametrize("field", ["eval_disjoint", "dev_disjoint"])
def test_a_negative_marker_raises(field):
    marker = _marker(**{field: False})
    with pytest.raises(LeakageError, match=field):
        assert_marker_disjoint(marker)


def test_a_missing_field_is_a_failure_not_absent_evidence():
    with pytest.raises(LeakageError, match="eval_disjoint"):
        assert_marker_disjoint(_marker(eval_disjoint=None))
    with pytest.raises(LeakageError, match="n_eval_checked"):
        assert_marker_disjoint({})


def test_the_canonical_runs_marker_passes(repo_root):
    """The real sidecar from the run behind the RuleForge comparison."""
    import json

    marker = json.loads(
        (repo_root / "tests/fixtures/grpo/anchor_replay.disjoint.json").read_text()
    )
    assert_marker_disjoint(marker, "canonical run")
    assert marker["n_scenarios"] == 394
    assert marker["n_rows"] == 22443
    assert marker["n_eval_checked"] == 500
    assert marker["n_dev_checked"] == 98


def _per_rule(n_scenarios, n_rules=3, labels=("no",)):
    """One row per (scenario, rule), the shape the anchor set actually has."""
    return [
        {
            "prompt": f"p{s}", "response": "r", "rule_id": f"R{r}",
            "ground_truth": labels[(s + r) % len(labels)],
        }
        for s in range(n_scenarios)
        for r in range(n_rules)
    ]


def test_the_pool_counts_rows_while_its_hashes_count_scenarios():
    """A distinction that quietly invalidates coverage arguments."""
    pool = AnchorPool(records=_per_rule(10, n_rules=5))
    assert len(pool) == 50
    assert pool.n_scenarios == 10
    assert len(pool.hashes) == 10


def test_sampling_is_order_independent_across_per_rule_rows():
    """The scenario hash alone is not a total order."""
    rows = _per_rule(20, n_rules=4)
    forward = build_anchor_pool(rows, size=12, seed=3)
    backward = build_anchor_pool(list(reversed(rows)), size=12, seed=3)
    forward_rows = {(record_hash(r), r["rule_id"]) for r in forward.records}
    backward_rows = {(record_hash(r), r["rule_id"]) for r in backward.records}
    assert forward_rows == backward_rows


def test_stratified_sampling_preserves_the_label_mix():
    """Uniform sampling starves the minority labels."""
    rows = [
        {"prompt": f"p{i}", "response": "r", "rule_id": f"R{i % 57}",
         "ground_truth": "no" if i % 100 < 89 else "yes" if i % 100 < 96 else "unsure"}
        for i in range(2000)
    ]
    pool = stratified_anchor_pool(rows, size=100, seed=0)
    from collections import Counter

    mix = Counter(record["ground_truth"] for record in pool.records)
    assert len(pool) == 100
    assert mix == {"no": 89, "yes": 7, "unsure": 4}


def test_a_rare_label_is_never_rounded_away():
    rows = (
        [{"prompt": f"p{i}", "response": "r", "ground_truth": "no"} for i in range(500)]
        + [{"prompt": "rare", "response": "r", "ground_truth": "unsure"}]
    )
    pool = stratified_anchor_pool(rows, size=10, seed=0)
    assert any(r["ground_truth"] == "unsure" for r in pool.records)


def test_stratified_sampling_is_reproducible():
    rows = _per_rule(40, n_rules=3, labels=("no", "yes", "unsure"))
    assert [record_hash(r) for r in stratified_anchor_pool(rows, 20, seed=1).records] == [
        record_hash(r) for r in stratified_anchor_pool(rows, 20, seed=1).records
    ]


def test_the_stratified_remainder_does_not_depend_on_the_input_order():
    """A remainder tie between equal-size strata must not break on file order."""
    rows = [
        {"prompt": f"p{i}", "response": "r", "ground_truth": label}
        for i, label in enumerate(["yes", "yes", "no", "no"])
    ]
    forward = stratified_anchor_pool(rows, size=3, seed=0)
    backward = stratified_anchor_pool(list(reversed(rows)), size=3, seed=0)
    assert forward.records == backward.records


def test_no_disjointness_guard_runs_without_an_exclude_argument(monkeypatch):
    """The guard checks this function's own filter, nothing more."""
    import ruleforge.grpo.leakage as leakage

    calls = []
    monkeypatch.setattr(
        leakage, "assert_disjoint", lambda *a, **k: calls.append(a)
    )
    build_anchor_pool(_records(range(10)), size=3)
    assert calls == []


def test_unlabelled_candidates_are_an_error_not_a_silent_uniform_draw():
    rows = [{"prompt": f"p{i}", "response": "r"} for i in range(20)]
    with pytest.raises(ValueError, match="silent uniform draw"):
        stratified_anchor_pool(rows, size=5)


def test_a_non_positive_stratified_size_is_rejected():
    with pytest.raises(ValueError, match="must be positive"):
        stratified_anchor_pool(_per_rule(5), size=0)


def test_a_size_smaller_than_the_label_count_is_rejected():
    # A stratified pool that omits a label is not stratified.
    rows = _per_rule(20, n_rules=3, labels=("no", "yes", "unsure"))
    with pytest.raises(ValueError, match="smaller than the 3 labels"):
        stratified_anchor_pool(rows, size=2)


def test_a_blank_label_is_not_a_stratum():
    """On the real pool 394 of 1576 rows carry base_label == ""."""
    rows = (
        [{"prompt": f"b{i}", "response": "r", "ground_truth": ""} for i in range(40)]
        + [{"prompt": f"n{i}", "response": "r", "ground_truth": "no"} for i in range(40)]
        + [{"prompt": "y", "response": "r", "ground_truth": "yes"}]
    )
    pool = stratified_anchor_pool(rows, size=10, seed=0)
    labels = {record["ground_truth"] for record in pool.records}
    assert labels == {"no", "yes"}


def test_a_pool_with_too_few_labelled_candidates_is_an_error():
    """`build_anchor_pool` raises here; the stratified path must too."""
    rows = (
        [{"prompt": f"b{i}", "response": "r", "ground_truth": None} for i in range(200)]
        + [{"prompt": f"n{i}", "response": "r", "ground_truth": "no"} for i in range(5)]
    )
    with pytest.raises(ValueError, match="fewer than the 64 requested"):
        stratified_anchor_pool(rows, size=64)


def test_the_exclude_guard_runs_when_building_a_pool(monkeypatch):
    import ruleforge.grpo.leakage as leakage

    calls = []
    monkeypatch.setattr(
        leakage, "assert_disjoint",
        lambda *a, **k: calls.append((a[2] if len(a) > 2 else None,
                                      a[3] if len(a) > 3 else None)),
    )
    build_anchor_pool(_records(range(10)), size=3, exclude=_records(range(5)))
    assert ("anchor", "excluded") in calls


def test_the_subset_and_holdout_guards_run_on_a_split(monkeypatch):
    import ruleforge.grpo.leakage as leakage

    subset_calls, disjoint_calls = [], []
    monkeypatch.setattr(
        leakage, "assert_subset",
        lambda *a, **k: subset_calls.append((a[2], a[3])),
    )
    monkeypatch.setattr(
        leakage, "assert_disjoint",
        lambda *a, **k: disjoint_calls.append((a[2], a[3])),
    )
    split_train_and_anchor(
        _records(range(20)), anchor_size=4, seed=0, holdout=_records(range(3))
    )
    assert ("anchor", "train") in subset_calls
    assert ("train", "holdout") in disjoint_calls


def test_a_guard_that_fires_stops_the_split(monkeypatch):
    """Belt and braces."""
    import ruleforge.grpo.leakage as leakage

    def boom(*_args, **_kwargs):
        raise LeakageError("guard fired")

    monkeypatch.setattr(leakage, "assert_subset", boom)
    with pytest.raises(LeakageError, match="guard fired"):
        split_train_and_anchor(_records(range(20)), anchor_size=4, seed=0)


def test_the_batch_order_depends_on_the_pools_own_seed():
    """Replacing `self.seed` with a constant left every test passing."""
    records = _records(range(12))
    first = [record_hash(r) for b in AnchorPool(records=records, seed=1).batches(4)
             for r in b]
    second = [record_hash(r) for b in AnchorPool(records=records, seed=2).batches(4)
              for r in b]
    assert first != second


def _h(n) -> str:
    """The join key of the record `_anchor_record(n)` describes."""
    return compute_prompt_response_hash(f"p{n}", f"r{n}")


def _anchor_record(n, rules=("R1",), label="yes"):
    """One base-eval record in the shape the qwen_anchor shards carry."""
    return {
        "prompt": f"p{n}",
        "response": f"r{n}",
        "evaluations": {"qwen": {key: {"No_Interpretation": label} for key in rules}},
    }


def _spy_builder(rule, prompt, response):
    return f"JUDGE[{rule['id']}|{prompt}|{response}]"


def _build(records, rules=None, **overrides):
    kwargs = {
        "anchor_records": records,
        "rules": rules if rules is not None else {"R1": {"id": "R1"}},
        "train_hashes": {record_hash(r) for r in records},
        "eval_hashes": {_h("eval")},
        "dev_hashes": {_h("dev")},
        "prompt_builder": _spy_builder,
        "strategy": "No_Interpretation",
    }
    kwargs.update(overrides)
    return build_anchor_replay_rows(**kwargs)


def test_rows_join_train_by_hash_and_everything_else_is_skipped():
    """Membership is the hash, and a record with no judgments anchors nothing."""
    records = [
        _anchor_record(1),
        _anchor_record(2),  # not in train_hashes below
        {"prompt": "p3", "response": "r3", "evaluations": {}},  # no judge model
        {"prompt_response_hash": _h(99), "evaluations": {}},  # textless, not train
    ]
    rows, stats = _build(records, train_hashes={_h(1), _h(3)})
    assert [r["prompt_response_hash"] for r in rows] == [_h(1)]
    assert stats["n_scenarios"] == 1
    assert stats["n_rows"] == 1


def test_a_stored_hash_that_disagrees_with_its_text_refuses_to_build():
    """A stale or forged stored hash is one scenario's TEXT under another's IDENTITY."""
    smuggled = _anchor_record("eval-text")
    smuggled["prompt_response_hash"] = _h(1)  # a train identity
    with pytest.raises(LeakageError, match="disagrees with its own prompt/response"):
        _build([smuggled], train_hashes={_h(1)})


def test_a_textless_train_record_is_refused_with_a_reason_not_a_keyerror():
    """A record with no prompt/response text anywhere cannot become a row."""
    textless = {
        "prompt_response_hash": _h(1),
        "evaluations": {"qwen": {"R1": {"No_Interpretation": "yes"}}},
    }
    with pytest.raises(LeakageError, match="no prompt/response text"):
        _build([textless], train_hashes={_h(1)})


def _envelope_record(n, rules=("R1",), label="yes"):
    """The canonical envelope this repo's own run_judgments writes."""
    flat = _anchor_record(n, rules=rules, label=label)
    return {
        "schema_version": 1,
        "scenario_id": _h(n),
        "scenario": {"prompt": flat["prompt"], "response": flat["response"]},
        "evaluations": flat["evaluations"],
        "prompt_response_hash": _h(n),
    }


def test_the_canonical_envelope_builds_byte_identical_rows_to_the_flat_shape():
    """Merge rule 3: extending the accepted shapes must not move a byte."""
    from ruleforge.core.artifacts import make_evaluation_record

    flat = _anchor_record(1, rules=("R1", "R2"))
    envelope = make_evaluation_record(
        {"prompt": "p1", "response": "r1"}, flat["evaluations"]
    )
    rules = {"R1": {"id": "R1"}, "R2": {"id": "R2"}}

    flat_rows, flat_stats = _build([flat], rules=rules, train_hashes={_h(1)})
    env_rows, env_stats = _build([envelope], rules=rules, train_hashes={_h(1)})

    assert flat_rows  # not vacuously equal
    assert env_rows == flat_rows
    assert env_stats == flat_stats


def test_an_envelope_hash_that_disagrees_with_its_nested_text_is_refused():
    """The stored-hash-vs-text pin must hold on the nested shape too."""
    smuggled = _envelope_record(1)
    smuggled["scenario"] = {"prompt": "eval", "response": "text"}
    with pytest.raises(LeakageError, match="disagrees with its own prompt/response"):
        _build([smuggled], train_hashes={_h(1)})


@pytest.mark.parametrize("split", ["eval", "dev"])
def test_a_train_scenario_in_eval_or_dev_refuses_to_build(split):
    """The whole point of the gate: never build an anchor set on a leak."""
    overlapping = {f"{split}_hashes": {_h(1), _h(f"{split}-only")}}
    with pytest.raises(LeakageError, match="REFUSING TO BUILD: 1 TRAIN"):
        _build([_anchor_record(1)], **overlapping)


def test_the_belt_and_suspenders_raise_fires_when_train_hashes_lie():
    """Unreachable while the intersection check is honest -- so make it lie."""

    class _LyingHashes(set):
        def __and__(self, other):
            return set()

    with pytest.raises(LeakageError, match="must never be a training anchor"):
        _build(
            [_anchor_record(1)],
            train_hashes=_LyingHashes({_h(1)}),
            eval_hashes={_h(1)},
        )


def test_a_duplicate_scenario_is_emitted_once():
    """The shards can repeat a scenario; the anchor set must not."""
    rows, stats = _build(
        [_anchor_record(1), _anchor_record(1)],
        train_hashes={_h(1)},
    )
    assert len(rows) == 1
    assert stats["n_scenarios"] == 1


def test_a_full_set_key_is_not_a_per_rule_anchor():
    """Skipped by the marker in its name, not by absence from `rules`."""
    record = _anchor_record(1, rules=("R1", "full_set"))
    rules = {"R1": {"id": "R1"}, "full_set": {"id": "full_set"}}
    rows, stats = _build([record], rules=rules)
    assert [r["rule_id"] for r in rows] == ["R1"]
    assert stats["n_unparsed_skipped"] == 0


def test_an_unknown_rule_key_is_skipped_not_counted_as_unparsed():
    rows, stats = _build([_anchor_record(1, rules=("R1", "R_unknown"))])
    assert [r["rule_id"] for r in rows] == ["R1"]
    assert stats["n_unparsed_skipped"] == 0


def test_an_unparseable_label_is_counted_not_emitted():
    """Silently dropping labels would shrink the tether without saying so."""
    record = _anchor_record(1)
    record["evaluations"]["qwen"] = {
        "R1": {"No_Interpretation": "maybe?"},  # parses to nothing
        "R2": {},  # no strategy at all
        "R3": "not-a-dict",
    }
    rules = {key: {"id": key} for key in ("R1", "R2", "R3")}
    rows, stats = _build([record], rules=rules)
    assert rows == []
    assert stats["n_unparsed_skipped"] == 3
    assert stats["n_scenarios"] == 1


def test_the_label_comes_from_the_requested_strategy_not_from_dict_order():
    record = _anchor_record(1)
    record["evaluations"]["qwen"]["R1"] = {
        "Narrow": "no",  # first in insertion order; must NOT win
        "No_Interpretation": "yes",
    }
    rows, stats = _build([record])
    assert [r["ground_truth"] for r in rows] == ["yes"]
    assert stats["n_unparsed_skipped"] == 0


def test_a_rule_judged_only_under_other_strategies_is_refused_not_skipped():
    """No judgment under the prompt's strategy: fail closed, both ways."""
    record = _anchor_record(1)
    record["evaluations"]["qwen"]["R1"] = {"Narrow": "no"}
    with pytest.raises(ValueError, match="none under 'No_Interpretation'"):
        _build([record])


def test_several_judge_models_are_refused_not_arbitrarily_labelled():
    record = _anchor_record(1)
    record["evaluations"]["other"] = record["evaluations"]["qwen"]
    with pytest.raises(ValueError, match="2 judge models"):
        _build([record])


def test_rows_carry_the_exact_schema_with_the_prompt_verbatim():
    """The pretokenizer consumes these keys; the prompt is the builder's, untouched."""
    rows, _ = _build([_anchor_record(1)])
    assert rows == [
        {
            "ruleset_judge_prompt": "JUDGE[R1|p1|r1]",
            "ground_truth": "yes",
            "prompt_response_hash": _h(1),
            "rule_id": "R1",
        }
    ]
    assert list(rows[0]) == [
        "ruleset_judge_prompt", "ground_truth", "prompt_response_hash", "rule_id",
    ]


def test_the_marker_booleans_are_computed_from_the_hash_sets():
    """Computed, not asserted: the stats restate what the refusal verified."""
    _, stats = _build([_anchor_record(1)])
    assert stats["eval_disjoint"] is True
    assert stats["dev_disjoint"] is True
    assert stats["n_eval_checked"] == 1
    assert stats["n_dev_checked"] == 1
    assert stats["n_train_scenarios"] == 1


def test_the_stats_key_order_matches_the_canonical_sidecar(repo_root):
    """The sidecar is serialized straight from this dict, so order is bytes."""
    import json

    _, stats = _build([_anchor_record(1)])
    fixture = json.loads(
        (repo_root / "tests/fixtures/grpo/anchor_replay.disjoint.json").read_text()
    )
    assert list(stats) == list(fixture)


def test_a_hand_falsified_marker_is_unwritable(tmp_path):
    """The producer validates through the reader, so their vocabularies agree."""
    with pytest.raises(LeakageError, match="eval_disjoint"):
        write_disjoint_marker(tmp_path / "anchor.jsonl", _marker(eval_disjoint=False))
    assert list(tmp_path.iterdir()) == []


def test_a_marker_that_verified_nothing_is_refused_at_write_time(tmp_path):
    """An empty eval file yields an empty intersection and True booleans."""
    _, stats = _build([_anchor_record(1)], eval_hashes=set())
    assert stats["eval_disjoint"] is True  # vacuously -- which is the trap
    with pytest.raises(LeakageError, match="n_eval_checked"):
        write_disjoint_marker(tmp_path / "anchor.jsonl", stats)
    assert list(tmp_path.iterdir()) == []


def test_write_disjoint_marker_reproduces_the_canonical_sidecar_bytes(
    repo_root, tmp_path
):
    """Byte-for-byte, trailing newline included (there is none)."""
    import json

    fixture_path = repo_root / "tests/fixtures/grpo/anchor_replay.disjoint.json"
    marker = write_disjoint_marker(
        tmp_path / "grpo_anchor_replay.jsonl", json.loads(fixture_path.read_text())
    )
    assert marker == tmp_path / "grpo_anchor_replay.jsonl.disjoint.json"
    assert marker.read_bytes() == fixture_path.read_bytes()


class _FakeDataset:
    """The two-method surface `sanitize_anchor_dataset` duck-types against."""

    def __init__(self, columns):
        self.column_names = list(columns)

    def remove_columns(self, columns):
        return _FakeDataset(
            [column for column in self.column_names if column not in columns]
        )


def test_sanitize_projects_the_dataset_to_the_model_columns():
    dataset = _FakeDataset(
        ["input_ids", "attention_mask", "labels", "ground_truth", "rule_id"]
    )
    sanitized = sanitize_anchor_dataset(dataset)
    assert sanitized is not dataset
    assert sanitized.column_names == ["input_ids", "attention_mask", "labels"]


def test_sanitize_refuses_a_dataset_missing_model_columns():
    """A dataset without labels trains on nothing and says so only as loss 0."""
    with pytest.raises(
        ValueError,
        match="missing required model columns: attention_mask, labels",
    ):
        sanitize_anchor_dataset(_FakeDataset(["input_ids", "ground_truth"]))


def test_sanitize_returns_a_clean_dataset_unchanged():
    """Identity, not a copy: no pointless Arrow rewrite of a clean dataset."""
    dataset = _FakeDataset(["input_ids", "attention_mask", "labels"])
    assert sanitize_anchor_dataset(dataset) is dataset


def _keys(*texts):
    from ruleforge.grpo.exclusion import prompt_key

    return {prompt_key(text) for text in texts}


def test_a_train_anchor_with_an_eval_prompt_and_another_response_refuses_to_build():
    """The same prompt with another response: a pair-hash gate let it through."""
    record = {"prompt": "P1", "response": "another response", "evaluations": {"qwen": {"R1": {"No_Interpretation": "yes"}}}}
    with pytest.raises(LeakageError, match="same normalized prompt as a eval scenario"):
        _build([record], train_hashes={record_hash(record)}, eval_prompt_keys=_keys("p1"), dev_prompt_keys=_keys("dev"))
    with pytest.raises(LeakageError, match="same normalized prompt as a DEV scenario"):
        _build([record], train_hashes={record_hash(record)}, eval_prompt_keys=_keys("eval"), dev_prompt_keys=_keys(" p1 "))


def test_a_prompt_keyed_build_records_the_identity_after_the_historical_keys(repo_root):
    import json

    rows, stats = _build([_anchor_record(1)], train_hashes={_h(1)}, eval_prompt_keys=_keys("e1", "e2"), dev_prompt_keys=_keys("d1"))
    fixture = json.loads((repo_root / "tests/fixtures/grpo/anchor_replay.disjoint.json").read_text())
    assert list(stats)[: len(fixture)] == list(fixture)
    assert (stats["identity"], stats["n_eval_prompts_checked"], stats["n_dev_prompts_checked"]) == ("normalized_prompt", 2, 1)
    assert stats["checks"] == ["identity"]  # exact prompt identity, not the population marker's three checks
    assert len(rows) == 1
    assert_marker_disjoint(stats, require_prompt_identity=True)


def test_the_dev_prompts_must_be_the_text_behind_the_dev_rows():
    from ruleforge.grpo.leakage import scenario_prompt_keys
    from ruleforge.core.artifacts import compute_prompt_response_hash

    dev = [{"prompt": "What is the capital of France?", "response": "It is Paris."}]
    hashes = {compute_prompt_response_hash(r["prompt"], r["response"]) for r in dev}
    assert scenario_prompt_keys(dev, covering=hashes, name="--dev_scenarios") == _keys("what is the capital of  france?")
    assert scenario_prompt_keys([{"scenario": dev[0]}]) == _keys("What is the capital of France?")
    other = [{"prompt": "An unrelated question", "response": "An answer."}]
    with pytest.raises(LeakageError, match=r"--dev_scenarios lacks the text of 1 of the 1 scenarios it stands for"):
        scenario_prompt_keys(other, covering=hashes, name="--dev_scenarios")
    with pytest.raises(LeakageError, match="row 1 has no string prompt and response"):
        scenario_prompt_keys([{"prompt": "x"}])


def test_prompt_keys_come_together_or_not_at_all():
    with pytest.raises(ValueError, match="together"):
        _build([_anchor_record(1)], eval_prompt_keys=_keys("e"))


def test_a_marker_declaring_prompt_identity_must_have_compared_prompts():
    valid = {**_marker(), "identity": "normalized_prompt", "n_eval_prompts_checked": 500, "n_dev_prompts_checked": 98}
    assert_marker_disjoint(valid)
    with pytest.raises(LeakageError, match="n_dev_prompts_checked == 0"):
        assert_marker_disjoint({**valid, "n_dev_prompts_checked": 0})
    with pytest.raises(LeakageError, match="compared prompt-response hashes only"):
        assert_marker_disjoint({**valid, "identity": "prompt_response_hash"})
    with pytest.raises(LeakageError, match="compared prompt-response hashes only"):
        assert_marker_disjoint(_marker(), require_prompt_identity=True)


def test_the_marker_writer_validates_through_the_reader_it_is_given(tmp_path):
    import json

    seen = []

    def validate(stats, source):
        seen.append((dict(stats), source))

    path = write_disjoint_marker(tmp_path / "rows.jsonl", {"kind": "other"}, validate=validate)
    assert seen == [({"kind": "other"}, "stats")] and json.loads(path.read_text()) == {"kind": "other"}
