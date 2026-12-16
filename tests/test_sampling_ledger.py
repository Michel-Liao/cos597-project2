from __future__ import annotations

import json

import pytest

from ruleforge.evaluate.ledger import (
    LEDGER_FNAME,
    RAW_OUTPUTS_FNAME,
    STATUS_ACCEPTED,
    STATUS_REJECTED,
    STATUS_TRANSPORT_FAILED,
    AttemptRecord,
    ComponentRecord,
    DrawLedger,
    LedgerError,
    raw_output_sha256,
    raw_row_key,
)

IDENTITY = dict(campaign_id="c", condition_id="k", decoder_draw_id=0)


def component(component_id="full_ruleset", valid=True, **overrides):
    fields = dict(
        component_id=component_id,
        valid=valid,
        failure_reason=None if valid else "invalid_label",
        judgment="yes" if valid else None,
        finish_reason="stop",
        generation_seed=5,
        seed_sent=True,
        raw_output_sha256=raw_output_sha256("yes"),
    )
    fields.update(overrides)
    return ComponentRecord(**fields)


def record(scenario_id="s1", attempt=0, status=STATUS_ACCEPTED, block="c/k/draw-000/attempt-0/block-0000", **overrides):
    components = overrides.pop("components", None)
    if components is None:
        components = (component(),) if status == STATUS_ACCEPTED else (component(valid=False),)
    fields = dict(
        scenario_id=scenario_id,
        semantic_attempt_id=attempt,
        request_block_id=block,
        status=status,
        seed_capability="local_deterministic",
        components=components,
        started_at="t0",
        completed_at="t1",
        **IDENTITY,
    )
    fields.update(overrides)
    return AttemptRecord(**fields)


def raw_row(scenario_id="s1", attempt=0, block="c/k/draw-000/attempt-0/block-0000", component_id="full_ruleset", text="yes"):
    return {
        "scenario_id": scenario_id, "decoder_draw_id": 0, "semantic_attempt_id": attempt,
        "request_block_id": block, "component_id": component_id,
        "raw_response": text, "completion": text, "finish_reason": "stop", "error": None,
        "raw_output_sha256": raw_output_sha256(text),
    }


@pytest.fixture
def ledger(tmp_path):
    return DrawLedger(tmp_path / "draw-000", **IDENTITY)


def test_raw_output_digest_is_none_only_for_nothing():
    assert raw_output_sha256(None) is None
    assert raw_output_sha256("") == raw_output_sha256("")
    assert raw_output_sha256("a") != raw_output_sha256("b")


def test_records_round_trip_through_json():
    rec = record(components=(component(rule_judgments={"Rule 1": "no"}, preempted_rules=("Rule 2",)),))
    payload = json.loads(json.dumps(rec.to_dict()))
    assert AttemptRecord.from_dict(payload) == rec
    assert payload["components"][0]["preempted_rules"] == ["Rule 2"]
    assert rec.key == ("s1", 0) and rec.consumes_attempt


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"status": "pending"}, "unknown attempt status"),
        ({"schema_version": 3}, "schema_version"),
        ({"components": (component(valid=False),)}, "accepted attempt cannot carry an invalid"),
    ],
)
def test_records_refuse_impossible_states(overrides, message):
    with pytest.raises(LedgerError, match=message):
        record(**overrides)


def test_from_dict_refuses_unknown_fields():
    payload = record().to_dict()
    payload["seed"] = 1
    with pytest.raises(LedgerError, match="malformed attempt record"):
        AttemptRecord.from_dict(payload)


def test_an_empty_directory_loads_as_nothing(ledger):
    state = ledger.load()
    assert state.records == [] and state.accepted == {}
    assert state.next_attempt("s1") == 0 and not state.is_accepted("s1")
    assert list(ledger.iter_raw()) == []


def test_append_then_load_indexes_accepted_rejected_and_transport_rows(ledger):
    ledger.append(
        [
            record("s1", 0, STATUS_ACCEPTED),
            record("s2", 0, STATUS_REJECTED),
            record("s3", 0, STATUS_TRANSPORT_FAILED, components=(component(valid=False, failure_reason="transport_error"),)),
        ],
        [raw_row("s1"), raw_row("s2", text="maybe")],
    )
    state = ledger.load()
    assert set(state.accepted) == {"s1"}
    assert state.vouched == {(sid, "c/k/draw-000/attempt-0/block-0000") for sid in ("s1", "s2", "s3")}
    assert state.next_attempt("s1") == 1
    assert state.next_attempt("s2") == 1
    assert state.next_attempt("s3") == 0
    assert state.transport_failures == {"s1": 0, "s2": 0, "s3": 1}
    assert [row["scenario_id"] for row in ledger.iter_raw()] == ["s1", "s2"]
    assert raw_row_key(raw_row("s2")) == ("s2", 0, "c/k/draw-000/attempt-0/block-0000")


def test_a_transport_failure_does_not_consume_the_attempt(ledger):
    ledger.append([record("s1", 0, STATUS_TRANSPORT_FAILED, block="b0")], [])
    ledger.append([record("s1", 0, STATUS_REJECTED, block="b1")], [])
    ledger.append([record("s1", 1, STATUS_ACCEPTED, block="b2")], [])
    state = ledger.load()
    assert state.next_attempt("s1") == 2
    assert state.is_accepted("s1")
    assert state.transport_failures["s1"] == 0


def test_the_ledger_refuses_a_second_accepted_row_for_one_key(ledger):
    ledger.append([record("s1", 0, STATUS_ACCEPTED, block="b0")], [])
    ledger.append([record("s1", 1, STATUS_ACCEPTED, block="b1")], [])
    with pytest.raises(LedgerError, match="already accepted"):
        ledger.load()


def test_the_ledger_refuses_a_gap_in_attempt_ids(ledger):
    ledger.append([record("s1", 1, STATUS_REJECTED)], [])
    with pytest.raises(LedgerError, match="semantic_attempt_id 1"):
        ledger.load()


def test_the_ledger_refuses_the_same_block_recorded_twice(ledger):
    ledger.append([record("s1", 0, STATUS_TRANSPORT_FAILED, block="b0")], [])
    ledger.append([record("s1", 0, STATUS_TRANSPORT_FAILED, block="b0")], [])
    with pytest.raises(LedgerError, match="records block b0 twice"):
        ledger.load()


def test_one_block_may_carry_many_scenarios(ledger):
    ledger.append([record("s1", 0, block="b0"), record("s2", 0, block="b0")], [])
    assert set(ledger.load().accepted) == {"s1", "s2"}


def test_a_row_from_another_draw_is_refused_on_write_and_read(ledger, tmp_path):
    with pytest.raises(LedgerError, match="belongs to"):
        ledger.append([record(decoder_draw_id=1)], [])
    other = DrawLedger(tmp_path / "draw-000", campaign_id="c", condition_id="k", decoder_draw_id=1)
    ledger.append([record()], [])
    with pytest.raises(LedgerError, match="belongs to"):
        other.load()


def test_a_torn_trailing_ledger_row_is_repaired_only_when_asked(ledger):
    ledger.append([record("s1", 0, block="b0")], [])
    with ledger.ledger_path.open("a") as handle:
        handle.write('{"scenario_id": "s2", "semantic_att')
    with pytest.raises(LedgerError, match="torn trailing record"):
        ledger.load()
    state = ledger.load(repair=True)
    assert set(state.accepted) == {"s1"}
    assert ledger.ledger_path.read_text().count("\n") == 1


def test_a_torn_first_ledger_row_is_refused_without_repair_too(ledger):
    """No complete record before the torn bytes (a run killed in its first append) is still a torn tail."""
    ledger.directory.mkdir(parents=True, exist_ok=True)
    ledger.ledger_path.write_text('{"scenario_id": "s1", "semantic_att')
    with pytest.raises(LedgerError, match="torn trailing record"):
        ledger.load()
    assert ledger.ledger_path.stat().st_size == 35  # read only
    assert ledger.load(repair=True).records == []
    assert ledger.ledger_path.read_bytes() == b""
    assert ledger.load().records == []  # an empty ledger reads as one


@pytest.mark.parametrize("leading", [0, 1])
def test_a_complete_record_without_its_newline_is_a_torn_tail(ledger, leading):
    ledger.append([record(f"s{i}", 0, block=f"b{i}") for i in range(leading)], [])
    unterminated = json.dumps(record("s9", 0, block="b9").to_dict(), ensure_ascii=False)
    assert json.loads(unterminated)["scenario_id"] == "s9"  # complete JSON: only the newline is missing
    with ledger.ledger_path.open("a", encoding="utf-8") as handle:
        handle.write(unterminated)
    size = ledger.ledger_path.stat().st_size
    with pytest.raises(LedgerError, match="torn trailing record"):
        ledger.load()
    assert ledger.ledger_path.stat().st_size == size  # read only
    assert [row.scenario_id for row in ledger.load(repair=True).records] == [f"s{i}" for i in range(leading)]
    assert ledger.ledger_path.read_bytes().count(b"\n") == leading and b'"s9"' not in ledger.ledger_path.read_bytes()
    assert len(ledger.load().records) == leading  # the repaired ledger reads clean


def test_a_torn_tail_cut_inside_a_character_is_refused_as_a_torn_record(ledger):
    """The ledger's rows hold raw UTF-8 (ensure_ascii=False)."""
    ledger.append([record("s1", 0, block="b0")], [])
    with ledger.ledger_path.open("ab") as handle:
        handle.write('{"scenario_id": "s2 —'.encode("utf-8")[:-1])
    with pytest.raises(LedgerError, match="torn trailing record"):
        ledger.load()


def test_orphan_raw_rows_are_dropped_on_repair_and_kept_otherwise(ledger, caplog):
    ledger.append([record("s1", 0, block="b0")], [raw_row("s1", block="b0")])
    # A crash after the raw rows but before the ledger rows of block b1.
    ledger.append([], [raw_row("s2", block="b1"), raw_row("s2", block="b1", component_id="Rule 1")])
    assert len(list(ledger.iter_raw())) == 3
    ledger.load()
    assert len(list(ledger.iter_raw())) == 3
    with caplog.at_level("WARNING", logger="ruleforge.evaluate.ledger"):
        state = ledger.load(repair=True)
    assert "dropping 2 raw output row(s)" in caplog.text
    assert [row["scenario_id"] for row in ledger.iter_raw()] == ["s1"]
    assert state.next_attempt("s2") == 0


def test_a_torn_raw_tail_is_truncated_on_repair(ledger):
    ledger.append([record("s1", 0, block="b0")], [raw_row("s1", block="b0")])
    with ledger.raw_path.open("a") as handle:
        handle.write('{"scenario_id": "s1", "semantic_attempt_id": 0, "request_block_id": "b0", "comp')
    ledger.load(repair=True)
    assert len(list(ledger.iter_raw())) == 1


def test_blank_lines_in_the_raw_file_are_skipped(ledger):
    ledger.append([record("s1", 0, block="b0")], [raw_row("s1", block="b0")])
    with ledger.raw_path.open("a") as handle:
        handle.write("\n")
    assert [row["scenario_id"] for row in ledger.iter_raw()] == ["s1"]


def test_repair_with_no_raw_file_is_a_no_op(ledger):
    ledger.append([record("s1", 0)], [])
    assert not ledger.raw_path.exists()
    assert set(ledger.load(repair=True).accepted) == {"s1"}


def test_the_files_are_named_as_the_contract_says(ledger):
    assert ledger.ledger_path.name == LEDGER_FNAME == "attempts.jsonl"
    assert ledger.raw_path.name == RAW_OUTPUTS_FNAME == "raw_outputs.jsonl"


BUNDLE = ("full_ruleset", "Rule 1", "Rule 2")


def crecord(attempt, valid, status=None, *, scenario_id="s1", block=None, reason="invalid_label"):
    """A component-scope row: ``valid`` maps each component it carries to its validity."""
    components = tuple(
        component(cid, ok, failure_reason=None if ok else reason) for cid, ok in valid.items()
    )
    if status is None:
        status = STATUS_ACCEPTED if all(valid.values()) else STATUS_REJECTED
    return record(scenario_id, attempt, status, block=block or f"b{attempt}", components=components,
                  retry_scope="component")


def test_a_component_scope_row_names_its_scope_and_a_bundle_row_reads_as_before():
    rec = crecord(0, {"full_ruleset": True})
    assert rec.to_dict()["retry_scope"] == "component"
    assert AttemptRecord.from_dict(json.loads(json.dumps(rec.to_dict()))) == rec
    assert "retry_scope" not in record().to_dict()
    with pytest.raises(LedgerError, match="unknown retry scope"):
        record(retry_scope="rule")


def test_a_row_names_the_stack_it_was_judged_on_and_one_recorded_before_reads_as_before():
    """A local judge's row names its stack (``judged_on``); one naming none reads as it did."""
    rec = record(judged_on="ab" * 32)
    assert list(rec.to_dict())[-1] == "judged_on" and rec.to_dict()["judged_on"] == "ab" * 32
    assert AttemptRecord.from_dict(json.loads(json.dumps(rec.to_dict()))) == rec
    assert "judged_on" not in record().to_dict()
    assert AttemptRecord.from_dict(record().to_dict()).judged_on is None


def test_component_scope_settles_valid_components_and_regenerates_the_rest(ledger):
    ledger.append([crecord(0, {"full_ruleset": True, "Rule 1": False, "Rule 2": True})], [])
    state = ledger.load()
    assert state.retry_scope == "component" and state.bundles["s1"] == BUNDLE
    assert state.components_at("s1", 1, BUNDLE) == ("Rule 1",)
    # asked for the attempt already consumed, the set is the one that attempt submitted
    assert state.components_at("s1", 0, BUNDLE) == BUNDLE
    assert state.components_at("s2", 0, BUNDLE) == BUNDLE  # no row yet: the whole bundle
    ledger.append([crecord(1, {"Rule 1": False}, reason="invalid_json")], [])
    ledger.append([crecord(2, {"Rule 1": True})], [])
    state = ledger.load()
    assert state.is_accepted("s1") and state.next_attempt("s1") == 3
    assert state.components_at("s1", 2, BUNDLE) == ("Rule 1",)
    chosen = state.accepted_components("s1")
    assert list(chosen) == list(BUNDLE)
    assert {cid: rec.semantic_attempt_id for cid, (rec, _) in chosen.items()} == {
        "full_ruleset": 0, "Rule 1": 2, "Rule 2": 0,
    }
    bundle = state.accepted_bundle("s1")
    assert bundle.semantic_attempt_id == 2 and bundle.status == STATUS_ACCEPTED
    assert [c.component_id for c in bundle.components] == list(BUNDLE) and all(c.valid for c in bundle.components)
    assert state.accepted["s1"].components == (bundle.components[1],)  # the row itself carries only Rule 1


def test_a_transport_failure_settles_nothing_under_component_scope(ledger):
    transport = component("Rule 2", False, failure_reason="transport_error")
    rows = [
        record("s1", 0, STATUS_TRANSPORT_FAILED, block="b0", retry_scope="component",
               components=(component("full_ruleset"), component("Rule 1"), transport)),
        crecord(0, {"full_ruleset": True, "Rule 1": True, "Rule 2": True}, block="b0-again"),
    ]
    ledger.append(rows, [])
    state = ledger.load()
    assert state.is_accepted("s1") and state.accepted_bundle("s1").semantic_attempt_id == 0
    assert {rec.request_block_id for rec, _ in state.accepted_components("s1").values()} == {"b0-again"}


def test_the_bundle_scope_reads_its_accepted_row_whole(ledger):
    ledger.append([record("s1", 0, STATUS_REJECTED, block="b0"), record("s1", 1, block="b1")], [])
    state = ledger.load()
    assert state.retry_scope == "scenario_bundle" and state.bundles == {} and state.settled == {}
    assert state.accepted_bundle("s1") is state.accepted["s1"]
    assert list(state.accepted_components("s1")) == ["full_ruleset"]


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        # a later row must carry exactly the unsettled components, in bundle order
        ([crecord(0, {"full_ruleset": True, "Rule 1": False}), crecord(1, {"full_ruleset": True, "Rule 1": True})],
         r"carries components \['full_ruleset', 'Rule 1'\] for scenario s1; its unsettled components are \['Rule 1'\]"),
        ([crecord(0, {"full_ruleset": False, "Rule 1": False}), crecord(1, {"Rule 1": False, "full_ruleset": True})],
         "its unsettled components are"),
        ([record("s1", 0, STATUS_REJECTED, components=(), retry_scope="component")], r"carries components \[\]"),
        # accepted exactly when the row settles the last component
        ([crecord(0, {"full_ruleset": True, "Rule 1": True}, STATUS_REJECTED)], "accepted exactly when it settles the last"),
        # one draw is retried one way
        ([record("s1", 0, STATUS_REJECTED, block="b0"), crecord(1, {"full_ruleset": True})],
         "recorded under retry scope 'component'; the ledger's rows are 'scenario_bundle'"),
    ],
)
def test_the_component_scope_invariants(ledger, rows, message):
    ledger.append(rows, [])
    with pytest.raises(LedgerError, match=message):
        ledger.load()
