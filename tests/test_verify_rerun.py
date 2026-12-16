from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

from ruleforge.experiments import table
from ruleforge.experiments.reproduce.rerun import (
    Finding,
    Interval,
    RerunError,
    claim_findings,
    differences,
    intervals,
    read_golden,
    select,
    verify_golden,
    verify_rerun,
)
from ruleforge.experiments.table import Experiment, Golden, Step

REPO_ROOT = Path(__file__).resolve().parents[1]


#: The verifier (``ruleforge reproduce EXPERIMENT verify`` runs it).
verify_script = importlib.import_module("ruleforge.experiments.reproduce.verify_rerun")
def _entry(name="g", path="results/g.json", rerun_tolerance=0.005):
    return Golden(name, path, rerun_tolerance)


def _point(mean, low, high):
    return {"mean": mean, "ci_low": low, "ci_high": high}


def _fatal(findings):
    return [f for f in findings if f.fatal]


def _checks(findings):
    """Every check name reported in a list of Finding dicts."""
    return sorted({f["check"] for f in findings})


def test_a_mean_with_ci_low_and_ci_high_is_one_interval():
    """`results/ruleset_size/curves.json` spells it this way, 348 times."""
    found = intervals(_point(0.87, 0.83, 0.91))
    assert len(found) == 1
    assert (found[0].estimate_key, found[0].estimate) == ("mean", 0.87)
    assert (found[0].low, found[0].high) == (0.83, 0.91)


def test_a_suffixed_ci_list_binds_to_its_own_stem():
    """`inconsistency_graded_ci` brackets `inconsistency_graded`, not the neighbouring `kappa_lin`."""
    node = {"inconsistency_graded": 0.86, "kappa_lin": 0.58, "inconsistency_graded_ci": [0.82, 0.90]}
    found = intervals(node)
    assert [(i.estimate_key, i.low, i.high) for i in found] == [
        ("inconsistency_graded", 0.82, 0.90)]


def test_a_ci_list_falls_back_to_the_mean_spelling_of_its_stem():
    """A `_ci` list binds to the `_mean` spelling of its stem: `base_ci` brackets `base_mean`."""
    node = {"base_mean": 0.79, "base_ci": [0.75, 0.83]}
    assert intervals(node)[0].estimate_key == "base_mean"


def test_a_bare_ci_binds_to_the_change_it_brackets():
    """A `confounds.json` change_in_estimate block: `change` and `ci`."""
    node = {"change": 0.00037, "pct_change": -13.5, "ci": [0.00016, 0.00059]}
    found = intervals(node)
    assert (found[0].estimate_key, found[0].estimate) == ("change", 0.00037)


def test_an_analytic_bound_pair_drops_qualifiers_to_find_its_estimate():
    """`kappa_lin_analytic_lo/_hi` bracket `kappa_lin`; there is no `kappa_lin_analytic` for them to bind to."""
    node = {"kappa_lin": 0.58,
            "kappa_lin_analytic_lo": 0.56, "kappa_lin_analytic_hi": 0.60}
    found = intervals(node)
    assert [(i.estimate_key, i.low, i.high) for i in found] == [
        ("kappa_lin", 0.56, 0.60)]


def test_a_lone_bound_is_not_an_interval():
    """`agreement_ci_low` has no `_high` sibling and must not invent one."""
    assert intervals({"agreement_ci_low": 0.887, "macro_agreement": 0.893}) == []


def test_a_non_numeric_bound_pair_is_not_an_interval():
    assert intervals({"x_lo": "n/a", "x_hi": 1.0, "x": 0.5}) == []


def test_a_ci_key_that_is_not_a_pair_of_numbers_is_ignored():
    assert intervals({"x_ci": [0.1, 0.2, 0.3], "x": 0.15}) == []
    assert intervals({"x_ci": "unavailable", "x": 0.15}) == []
    assert intervals({"x_ci": [0.1, "high"], "x": 0.15}) == []


def test_a_bool_is_not_an_estimate():
    """`shares_one_ruleset` sits beside `mean` in every ruleset-size point."""
    node = {"ci": [0.0, 1.0], "mean": True, "value": 0.5}
    assert intervals(node)[0].estimate_key == "value"


def test_an_interval_with_no_estimate_anywhere_still_reports_its_bounds():
    found = intervals({"x_ci": [0.1, 0.2]})
    assert found[0].estimate is None and found[0].name == "x_ci"


def test_a_bound_pair_with_no_estimate_anywhere_still_reports_its_bounds():
    found = intervals({"x_lo": 0.1, "x_hi": 0.2})
    assert (found[0].estimate, found[0].name, found[0].keys) == (
        None, "x_lo", ("x_lo", "x_hi"))


def test_interval_predicates():
    interval = Interval("ci", "mean", 0.5, 0.4, 0.6, ("ci", "mean"))
    assert interval.contains(0.4) and interval.contains(0.6)
    assert not interval.contains(0.61)
    assert interval.excludes_zero()
    assert Interval("ci", None, None, -0.6, -0.4, ()).excludes_zero()
    assert not Interval("ci", None, None, -0.1, 0.6, ()).excludes_zero()
    assert interval.overlaps(Interval("ci", None, None, 0.6, 0.9, ()))
    assert not interval.overlaps(Interval("ci", None, None, 0.61, 0.9, ()))


def test_an_estimate_outside_the_committed_interval_is_fatal_by_default():
    findings, counts = claim_findings("g", _point(0.87, 0.83, 0.91),
                                      _point(0.79, 0.75, 0.83), 0.005)
    assert counts["containment"] == 1
    assert [f.check for f in _fatal(findings)] == ["containment"]
    assert "outside the committed interval" in findings[0].detail


def test_an_estimate_inside_the_committed_interval_passes():
    findings, counts = claim_findings("g", _point(0.87, 0.83, 0.91),
                                      _point(0.85, 0.81, 0.89), 0.005)
    assert findings == [] and counts["containment"] == counts["overlap"] == 1


def test_disjoint_intervals_are_fatal_even_when_no_estimate_is_recorded():
    findings, _ = claim_findings("g", {"x_ci": [0.1, 0.2]},
                                 {"x_ci": [0.3, 0.4]}, 0.005)
    assert [f.check for f in findings] == ["overlap"]
    assert findings[0].fatal


def test_a_missing_rerun_estimate_is_reported_beside_the_overlap_check():
    findings, counts = claim_findings("g", {"x": 0.15, "x_ci": [0.1, 0.2]},
                                      {"x_ci": [0.9, 1.0]}, 0.005)
    assert counts["containment"] == 0 and counts["overlap"] == 1
    assert sorted(f.check for f in findings) == ["missing", "overlap"]
    assert all(f.fatal for f in findings)


def test_a_sign_flip_is_fatal_when_the_committed_interval_excludes_zero():
    findings, counts = claim_findings(
        "g", {"beta": -0.05, "beta_ci": [-0.09, -0.01]},
        {"beta": 0.05, "beta_ci": [0.01, 0.09]}, 0.005)
    assert counts["sign"] == 1
    assert _checks([f.as_dict() for f in findings]) == [
        "containment", "overlap", "sign"]
    assert sorted(f.check for f in _fatal(findings)) == [
        "containment", "overlap", "sign"]


def test_a_boolean_claim_flip_is_fatal():
    findings, counts = claim_findings(
        "g", {"p": 0.003, "significant_holm": True},
        {"p": 0.62, "significant_holm": False}, 0.005)
    assert counts["flag"] == 1
    flips = [f for f in findings if f.check == "flag"]
    assert len(flips) == 1 and flips[0].fatal
    assert "boolean claim flipped" in flips[0].detail


def test_an_unchanged_boolean_is_counted_but_not_reported():
    findings, counts = claim_findings(
        "g", {"shares_one_ruleset": True}, {"shares_one_ruleset": True}, 0.005)
    assert counts["flag"] == 1 and findings == []


def test_a_bool_only_mapping_is_claim_bearing():
    """A rerun that drops a flags-only block must be fatal-missing, not silently unchecked."""
    findings, _ = claim_findings(
        "g", {"flags": {"significant": True}}, {}, 0.005)
    assert any(f.check == "missing" and f.fatal for f in findings)


def test_a_sign_flip_is_not_claimed_when_the_interval_straddles_zero():
    """A golden commits to a direction only where the CI excludes zero; doing otherwise promotes noise to a claim."""
    findings, counts = claim_findings(
        "g", {"beta": -0.01, "beta_ci": [-0.09, 0.07]},
        {"beta": 0.01, "beta_ci": [-0.07, 0.09]}, 0.005)
    assert counts["sign"] == 0 and findings == []


def test_a_rerun_estimate_of_exactly_zero_loses_a_claimed_direction():
    findings, _ = claim_findings("g", {"b": -0.05, "b_ci": [-0.09, -0.01]},
                                 {"b": 0.0, "b_ci": [-0.09, -0.01]}, 0.005)
    assert "sign" in [f.check for f in findings]


def test_containment_asks_whether_the_committed_interval_holds_the_rerun():
    """The contract's direction, pinned with fixtures that break its mirror."""
    findings, counts = claim_findings("g", _point(0.85, 0.80, 0.90),
                                      _point(0.84, 0.838, 0.842), 0.005)
    assert findings == [] and counts["containment"] == 1

    findings, _ = claim_findings("g", _point(0.85, 0.849, 0.851),
                                 _point(0.86, 0.80, 0.90), 0.005)
    assert [f.check for f in _fatal(findings)] == ["containment"]


def test_the_sign_gate_reads_the_committed_interval_not_the_reruns():
    """A claimed direction is one the COMMITTED interval supports."""
    findings, counts = claim_findings(
        "g", {"beta": -0.05, "beta_ci": [-0.09, -0.01]},
        {"beta": 0.01, "beta_ci": [-0.07, 0.09]}, 0.005)
    assert counts["sign"] == 1
    assert "sign" in [f.check for f in findings]

    findings, counts = claim_findings(
        "g", {"beta": -0.01, "beta_ci": [-0.09, 0.07]},
        {"beta": 0.05, "beta_ci": [0.01, 0.09]}, 0.005)
    assert counts["sign"] == 0
    assert "sign" not in [f.check for f in findings]


def test_an_interval_the_rerun_dropped_cannot_be_checked_and_is_fatal():
    findings, _ = claim_findings("g", {"x": 0.15, "x_ci": [0.1, 0.2]},
                                 {"x": 0.15, "x_ci": None}, 0.005)
    assert [(f.check, f.fatal) for f in findings] == [("missing", True)]


def test_a_bare_number_flips_sign_fatally_when_both_sides_clear_the_tolerance():
    """The archived `confounds.json` recorded beta_K with no interval, and it was claimed to stay negative."""
    findings, counts = claim_findings("g", {"beta_K": -0.0028},
                                      {"beta_K": 0.0028}, 0.0005)
    assert counts["bare_sign"] == 1
    assert [(f.check, f.fatal) for f in findings] == [("sign", True)]


def test_a_bare_number_wobbling_across_zero_below_the_tolerance_is_not_a_flip():
    """The prompt table's null rows sit at |improvement| ~0.006 with p ~0.88."""
    findings, _ = claim_findings("g", {"improvement": -0.0062},
                                 {"improvement": 0.0031}, 0.005)
    assert findings == []


def test_a_bare_number_that_keeps_its_sign_is_not_a_finding():
    findings, _ = claim_findings("g", {"beta_K": -0.0028},
                                 {"beta_K": -0.0031}, 0.0005)
    assert findings == []


def test_bounds_are_not_re_checked_as_bare_numbers():
    findings, counts = claim_findings(
        "g", {"mean": 0.5, "ci_low": -0.02, "ci_high": 0.9},
        {"mean": 0.5, "ci_low": 0.02, "ci_high": 0.9}, 0.001)
    assert counts["bare_sign"] == 0 and findings == []


def test_non_numeric_leaves_are_left_alone():
    findings, counts = claim_findings("g", {"label": "GPT-OSS", "n": 25},
                                      {"label": "Gemma", "n": 25}, 0.0)
    assert findings == [] and counts["bare_sign"] == 1


def test_the_walk_reaches_into_lists_and_reports_the_index():
    committed = {"points": [_point(0.9, 0.85, 0.95), _point(0.8, 0.75, 0.85)]}
    rerun = {"points": [_point(0.9, 0.85, 0.95), _point(0.1, 0.05, 0.15)]}
    findings, _ = claim_findings("g", committed, rerun, 0.005)
    assert [(f.check, f.path) for f in findings] == [
        ("containment", "points[1].mean"), ("overlap", "points[1].mean")]


def test_a_length_change_on_a_claim_bearing_list_is_fatal():
    """A rerun that drops a curve point must not pass with zero checks run."""
    findings, counts = claim_findings("g", {"p": [_point(0.9, 0.8, 1.0)]},
                                      {"p": []}, 0.005)
    assert [f.check for f in _fatal(findings)] == ["missing"]
    assert "never ran" in findings[0].detail
    assert counts["overlap"] == 0


def test_a_length_change_on_an_interval_free_list_is_left_to_compare():
    """Where no claim lives, a length change is compare's to report."""
    findings, counts = claim_findings("g", {"p": [1, 2, 3]}, {"p": [1, 2]}, 0.005)
    assert findings == [] and counts["overlap"] == 0
    findings, _ = claim_findings(
        "g", {"p": [{"meta": {"note": "x"}}, {"meta": {"note": "y"}}]},
        {"p": [{"meta": {"note": "x"}}]}, 0.005)
    assert findings == []


def test_a_length_change_on_a_table_of_numeric_rows_is_fatal():
    """Interval-free rows are still claims."""
    row = {"model": "gpt-oss", "b": 25, "c": 7, "p_value": 0.001}
    findings, _ = claim_findings(
        "g", {"table": [row, row, row]}, {"table": [row]}, 0.005)
    assert [f.check for f in _fatal(findings)] == ["missing"]
    assert findings[0].path == "table[]"


def test_a_claim_nested_below_the_list_entries_still_makes_the_length_fatal():
    """The detector must see through wrapper mappings, not just direct points."""
    wrapped = {"point": _point(0.9, 0.8, 1.0)}
    findings, _ = claim_findings("g", {"p": [wrapped, wrapped]}, {"p": [wrapped]},
                                 0.005)
    assert [f.check for f in _fatal(findings)] == ["missing"]


def test_a_partial_length_change_is_caught_where_it_happened():
    """One model's curve short, the others intact: nonzero global counts must not launder the skipped model."""
    good = [_point(0.9, 0.8, 1.0)]
    findings, counts = claim_findings(
        "g",
        {"a": {"points": good}, "b": {"points": [_point(0.5, 0.4, 0.6)] * 2}},
        {"a": {"points": good}, "b": {"points": [_point(0.5, 0.4, 0.6)]}},
        0.005,
    )
    assert [f.check for f in _fatal(findings)] == ["missing"]
    assert findings[0].path == "b.points[]"
    assert counts["overlap"] == 1


def test_a_rerun_that_drops_its_point_estimates_cannot_pass_silently():
    """Committed side records an estimate, rerun carries only bounds."""
    findings, counts = claim_findings(
        "g", _point(0.87, 0.83, 0.91), {"ci_low": 0.83, "ci_high": 0.91}, 0.005)
    assert [f.check for f in _fatal(findings)] == ["missing"]
    assert counts["containment"] == 0

    findings, _ = claim_findings(
        "g", {"ci_low": 0.83, "ci_high": 0.91}, _point(0.87, 0.83, 0.91), 0.005)
    assert findings == []


def test_an_interval_bounded_by_exactly_zero_claims_no_direction():
    """`excludes_zero` is strict."""
    assert not Interval("ci", None, None, 0.0, 0.5, ()).excludes_zero()
    assert not Interval("ci", None, None, -0.5, 0.0, ()).excludes_zero()
    findings, counts = claim_findings(
        "g", {"b": 0.2, "b_ci": [0.0, 0.5]}, {"b": -0.01, "b_ci": [-0.1, 0.4]},
        0.005)
    assert counts["sign"] == 0
    assert "sign" not in [f.check for f in findings]


def test_a_dropped_mapping_key_with_claims_under_it_is_fatal():
    """The mapping mirror of the list rule, and the larger hole."""
    committed = {"flat_full": {"model": {"beta": -0.5, "beta_ci": [-0.9, -0.1]}}}
    findings, counts = claim_findings("g", committed, {"other": 1}, 0.005)
    assert [f.check for f in _fatal(findings)] == ["missing"]
    assert findings[0].path == "flat_full"
    assert counts["containment"] == 0

    # A dropped bare numeric leaf is a lost bare-sign candidate: fatal too.
    findings, _ = claim_findings("g", {"a": {"mean": 1.0}}, {"b": 2}, 0.005)
    assert [f.check for f in _fatal(findings)] == ["missing"]

    # Rerun-side additions and dropped non-numeric keys stay silent.
    findings, _ = claim_findings("g", {"a": 1.0}, {"a": 1.0, "extra": 9}, 0.005)
    assert findings == []
    findings, _ = claim_findings("g", {"note": "x", "a": 1.0},
                                 {"a": 1.0}, 0.005)
    assert findings == []


@pytest.mark.parametrize("before, after", [(1.0, [1.0]), (1.0, None), (1.0, "1.0"), (1.0, True),
                                           (True, None), (True, "true"), (True, 1), (False, [False])])
def test_a_claim_leaf_that_stops_being_its_type_is_fatal(before, after):
    findings, _ = claim_findings("g", {"a": before}, {"a": after}, 0.005)
    assert [(f.check, f.path, f.fatal) for f in findings] == [("missing", "a", True)]


def test_a_non_claim_leaf_changing_type_is_left_to_compare():
    findings, _ = claim_findings("g", {"a": "x", "b": None}, {"a": None, "b": 1.0}, 0.005)
    assert findings == []


@pytest.mark.parametrize("value", [1.0, True, False])
def test_a_deleted_claim_leaf_is_fatal(value):
    findings, _ = claim_findings("g", {"a": value, "b": "x"}, {"b": "x"}, 0.005)
    assert [(f.check, f.path, f.fatal) for f in findings] == [("missing", "a", True)]


def test_a_claim_bearing_subtree_turned_null_or_another_container_is_fatal():
    row = _point(0.5, 0.4, 0.6)
    for committed, rerun, path in [({"table": [row]}, {"table": None}, "table"),
                                   ({"table": [row]}, {"table": {"row": row}}, "table"),
                                   ({"model": row}, {"model": None}, "model"),
                                   ({"model": row}, {"model": [row]}, "model"),
                                   ({"model": {"rate": 0.5}}, {"model": 0.5}, "model")]:
        findings, _ = claim_findings("g", committed, rerun, 0.005)
        assert [(f.check, f.path) for f in _fatal(findings)] == [("missing", path)], (committed, rerun)


def test_a_subtree_with_no_claims_turned_null_is_left_to_compare():
    findings, _ = claim_findings("g", {"notes": {"who": "x"}, "labels": ["a"]}, {"notes": None, "labels": None}, 0.005)
    assert findings == []


def _published(name: str) -> tuple[dict, Golden]:
    """A committed golden and its table entry."""
    [entry] = [golden for golden in table.goldens() if golden.name == name]
    return json.loads((REPO_ROOT / entry.path).read_text(encoding="utf-8")), entry


def _findings_of(committed, rerun, entry):
    return claim_findings(entry.name, committed, rerun, entry.rerun_tolerance)[0]


def test_the_prompt_table_turned_null_fails_the_tolerance_check():
    committed, entry = _published("prompt_ablation")
    findings = _findings_of(committed, {**committed, "table": None}, entry)
    assert [(f.check, f.path) for f in _fatal(findings)] == [("missing", "table")]


@pytest.mark.parametrize("key", ["baseline_rate", "significant_holm"])
def test_a_prompt_table_leaf_turned_null_fails_the_tolerance_check(key):
    committed, entry = _published("prompt_ablation")
    rerun = json.loads(json.dumps(committed))
    assert isinstance(rerun["table"][0][key], (bool, float))
    rerun["table"][0][key] = None
    assert [(f.check, f.path) for f in _fatal(_findings_of(committed, rerun, entry))] == [
        ("missing", f"table[0].{key}")]


def test_a_prompt_table_boolean_deleted_fails_the_tolerance_check():
    committed, entry = _published("prompt_ablation")
    rerun = json.loads(json.dumps(committed))
    del rerun["table"][0]["significant_holm"]
    assert [(f.check, f.path) for f in _fatal(_findings_of(committed, rerun, entry))] == [
        ("missing", "table[0].significant_holm")]


def _nulled(node, kind):
    """``node`` with every ``kind`` leaf outside a scalar list turned null."""
    if isinstance(node, dict):
        return {key: None if type(value) in kind else _nulled(value, kind) for key, value in node.items()}
    return [_nulled(value, kind) for value in node] if isinstance(node, list) else node


@pytest.mark.parametrize("kind", [(int, float), (bool,)], ids=["numbers", "booleans"])
def test_the_prompt_table_with_every_claim_leaf_null_fails_verify(kind):
    committed, entry = _published("prompt_ablation")
    report = verify_golden(entry, committed, _nulled(committed, kind))
    fatal = {(f["check"], f["path"]) for f in report["findings"] if f["fatal"]}
    assert ("missing", "table[0].significant_holm" if bool in kind else "table[0].baseline_rate") in fatal


def test_a_failure_reason_a_new_sample_does_not_hold_is_not_fatal():
    committed, entry = _published("prompt_ablation")
    rerun = json.loads(json.dumps(committed))
    reasons = rerun["diagnostics"]["conditions"]["gpt-5.6-luna/forced"]["attempt_statistics"]["invalid_components"]
    reasons["missing_full_set_judgment"] = reasons.pop("invalid_json")
    report = verify_golden(entry, committed, rerun)
    assert [f["check"] for f in report["findings"]] == ["drift"] and not report["findings"][0]["fatal"]
    assert report["differences"] == 2


def test_an_attempt_count_a_new_sample_does_not_reach_is_not_fatal():
    committed, entry = _published("prompt_ablation")
    rerun = json.loads(json.dumps(committed))
    del rerun["diagnostics"]["conditions"]["gpt-5.6-luna/forced"]["attempt_statistics"]["attempts_histogram"]["7"]
    assert _fatal(_findings_of(committed, rerun, entry)) == []


def test_a_count_lost_beside_those_diagnostics_stays_fatal():
    committed, entry = _published("prompt_ablation")
    rerun = json.loads(json.dumps(committed))
    del rerun["diagnostics"]["conditions"]["gpt-5.6-luna/forced"]["attempt_statistics"]["rejected_attempts"]
    assert [f.path for f in _fatal(_findings_of(committed, rerun, entry))] == [
        "diagnostics.conditions.gpt-5.6-luna/forced.attempt_statistics.rejected_attempts"]


@pytest.mark.parametrize("change", ["flip", "drop"])
def test_the_monte_carlo_margin_flag_is_advisory_but_a_significance_flag_stays_fatal(change):
    committed, entry = _published("prompt_ablation")
    rerun = json.loads(json.dumps(committed))
    assert rerun["table"][0]["holm_mc_margin"] is True
    if change == "flip":
        rerun["table"][0]["holm_mc_margin"] = False
    else:
        del rerun["table"][0]["holm_mc_margin"]
    report = verify_golden(entry, committed, rerun)
    assert [(f["check"], f["fatal"]) for f in report["findings"]] == [("drift", False)]
    rerun["table"][0]["significant_holm"] = not rerun["table"][0]["significant_holm"]
    assert [(f.check, f.path) for f in _fatal(_findings_of(committed, rerun, entry))] == [
        ("flag", "table[0].significant_holm")]
    rerun = json.loads(json.dumps(committed))
    rerun["table"][0]["significant_bh"] = not rerun["table"][0]["significant_bh"]
    assert [(f.check, f.path) for f in _fatal(_findings_of(committed, rerun, entry))] == [
        ("flag", "table[0].significant_bh")]


def test_each_published_golden_compared_with_itself_has_no_findings():
    for entry in table.goldens():
        committed = read_golden(REPO_ROOT / entry.path)
        assert _findings_of(committed, committed, entry) == [], entry.name


def _shifted(row: dict, estimate: str) -> dict:
    """``row`` with its estimate and interval moved up by 1.5 half-widths."""
    shift = 1.5 * (row["ci_high"] - row["ci_low"]) / 2
    return {**row, estimate: row[estimate] + shift, "ci_low": row["ci_low"] + shift, "ci_high": row["ci_high"] + shift}


def test_a_prompt_table_row_shifted_past_its_interval_fails_the_tolerance_check():
    committed, entry = _published("prompt_ablation")
    table = list(committed["table"])
    table[0] = _shifted(table[0], "difference")
    assert [(f.check, f.path) for f in _fatal(_findings_of(committed, {**committed, "table": table}, entry))] == [
        ("containment", "table[0].difference")]
    assert _findings_of(committed, committed, entry) == []


def test_a_leniency_effect_shifted_past_its_interval_fails_the_tolerance_check():
    committed, entry = _published("leniency")
    rerun = json.loads(json.dumps(committed))
    effects = rerun["models"]["Olmo3-32B"]["effects"]
    effects[0] = _shifted(effects[0], "delta")
    assert [(f.check, f.path) for f in _fatal(_findings_of(committed, rerun, entry))] == [
        ("containment", "models.Olmo3-32B.effects[0].delta")]


def test_a_json_golden_reads_as_its_own_shape(tmp_path):
    path = tmp_path / "curves.json"
    path.write_text(json.dumps([{"mean": 1.0}]))
    assert read_golden(path) == [{"mean": 1.0}]


def test_unreadable_json_names_the_file_rather_than_raising_a_decode_error(tmp_path):
    path = tmp_path / "curves.json"
    path.write_text("{not json")
    with pytest.raises(RerunError, match="cannot be read as JSON"):
        read_golden(path)


def test_drift_within_tolerance_is_not_reported_at_all():
    report = verify_golden(_entry(), [_point(0.87, 0.83, 0.91)],
                           [_point(0.871, 0.83, 0.91)])
    assert report["differences"] == 0 and report["findings"] == []


def test_drift_beyond_tolerance_is_advisory_when_a_tolerance_is_given():
    """A rerun is expected to move; the claim checks decide whether it mattered."""
    report = verify_golden(_entry(), [_point(0.87, 0.83, 0.91)],
                           [_point(0.86, 0.83, 0.91)])
    assert [(f["check"], f["fatal"]) for f in report["findings"]] == [
        ("drift", False)]
    assert report["difference_paths"] == ["[0].mean"]


def test_drift_is_fatal_when_the_tolerance_is_zero():
    report = verify_golden(_entry(rerun_tolerance=0.0),
                           {"a": "x"}, {"a": "y"})
    assert [(f["check"], f["fatal"]) for f in report["findings"]] == [
        ("drift", True)]


def test_a_report_carries_no_prose_to_echo():
    """A golden's report holds its checks and nothing else."""
    report = verify_golden(_entry(), [1], [1])
    assert set(report) == {"name", "path", "status", "tolerance", "differences", "difference_paths", "checks_run",
                           "findings"}


def test_selection_defaults_to_every_golden():
    assert [g.name for g in select([_entry(name="a"), _entry(name="b")])] == ["a", "b"]


def test_selection_keeps_the_table_s_order_not_the_order_asked_for():
    assert [g.name for g in select([_entry(name="a"), _entry(name="b")], ["b", "a"])] == ["a", "b"]


def test_an_unknown_selection_raises_rather_than_verifying_nothing():
    """A typo that silently checks an empty set is worse than a failure."""
    with pytest.raises(RerunError, match="no golden named typo"):
        select([_entry(name="a")], ["typo"])


@pytest.fixture
def tree(tmp_path):
    """A repo root, a rerun root, and one golden."""

    def _build(committed, rerun, entry=None):
        entry = entry or _entry()
        repo = tmp_path / "repo"
        run = tmp_path / "rerun"
        (repo / "results").mkdir(parents=True)
        (repo / entry.path).write_text(json.dumps(committed))
        if rerun is not None:
            (run / "results").mkdir(parents=True)
            (run / entry.path).write_text(json.dumps(rerun))
        return repo, run, [entry]

    return _build


def test_a_clean_rerun_is_ok(tree):
    repo, run, goldens = tree([_point(0.9, 0.85, 0.95)],
                               [_point(0.9, 0.85, 0.95)])
    report = verify_rerun(goldens, repo, run)
    assert report["ok"] and report["fatal"] == []


def test_a_broken_claim_makes_the_whole_report_not_ok(tree):
    repo, run, goldens = tree([_point(0.9, 0.85, 0.95)],
                               [_point(0.1, 0.05, 0.15)])
    report = verify_rerun(goldens, repo, run)
    assert not report["ok"]
    assert _checks(report["fatal"]) == ["containment", "overlap"]


def test_a_missing_rerun_of_a_reproducible_golden_is_fatal(tree):
    """Not checked is not the same as passed."""
    repo, run, goldens = tree([1], None)
    run.mkdir()
    report = verify_rerun(goldens, repo, run)
    assert not report["ok"]
    assert report["fatal"][0]["check"] == "missing"
    assert report["goldens"][0]["status"] == "skipped"


def test_a_table_golden_missing_from_the_repo_is_a_structural_error(tree):
    repo, run, goldens = tree([1], [1])
    (repo / "results" / "g.json").unlink()
    with pytest.raises(RerunError, match="in the experiment table but not committed"):
        verify_rerun(goldens, repo, run)


def test_advisory_findings_do_not_sink_the_run(tree):
    repo, run, goldens = tree([_point(0.9, 0.85, 0.95)],
                               [_point(0.89, 0.85, 0.95)])
    report = verify_rerun(goldens, repo, run)
    assert report["ok"] and [f["check"] for f in report["advisory"]] == ["drift"]


def test_the_run_s_report_holds_its_goldens_and_findings_alone(tree):
    repo, run, goldens = tree([1], [1])
    assert set(verify_rerun(goldens, repo, run)) == {"tool", "goldens", "fatal", "advisory", "ok"}


def _copied_goldens(repo_root, rerun):
    """The committed goldens copied into ``rerun``: a rerun that changed nothing."""
    for golden in table.goldens():
        target = rerun / golden.path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((repo_root / golden.path).read_bytes())
    return rerun


def test_the_committed_goldens_verify_against_themselves_and_none_is_skipped(repo_root, tmp_path):
    """The committed tree is a rerun that changed nothing, so every claim must survive it."""
    report = verify_rerun(table.goldens(), repo_root, _copied_goldens(repo_root, tmp_path / "rerun"))
    assert report["ok"], report["fatal"][:3]
    assert [g["name"] for g in report["goldens"]] == [g.name for g in table.goldens()]
    assert {g["status"] for g in report["goldens"]} == {"checked"}


def test_the_real_goldens_are_checked_and_not_merely_walked(repo_root, tmp_path):
    """Guards the shape detection."""
    rerun = _copied_goldens(repo_root, tmp_path / "rerun")
    counts = {g["name"]: g.get("checks_run", {}) for g in verify_rerun(table.goldens(), repo_root, rerun)["goldens"]}
    assert counts["ruleset_size_curves"]["containment"] >= 100
    name = "prompt_ablation"
    golden, _ = _published(name)
    judges = golden["bars"]
    assert set(golden["diagnostics"]["separate_vs_same_call"]) == set(judges) and len(judges) >= 4
    expected = sum(len(judge["per_bar"]) + 1 for judge in judges.values()) + len(golden["table"])
    assert counts[name]["containment"] == expected >= 20
    assert counts[name]["bare_sign"] > 400


@pytest.fixture
def cli(tree, monkeypatch):
    """A table of one golden plus the argv that points the script at it."""

    def _build(committed, rerun, entry=None):
        repo, run, goldens = tree(committed, rerun, entry)
        monkeypatch.setattr(table, "TABLE", (Experiment("x", builds=(Step("b", "python -c pass", golden=goldens[0]),)),))
        return run, ["--rerun-root", str(run), "--repo-root", str(repo)]

    return _build


def test_the_script_exits_zero_when_every_check_passes(cli, capsys):
    _, argv = cli([_point(0.9, 0.85, 0.95)], [_point(0.9, 0.85, 0.95)])
    assert verify_script.main(argv) == 0
    out = capsys.readouterr().out
    assert "every check passed" in out
    assert "1 containment" in out


def test_the_script_exits_one_and_names_the_first_failure(cli, capsys):
    _, argv = cli([_point(0.9, 0.85, 0.95)], [_point(0.1, 0.05, 0.15)])
    assert verify_script.main(argv) == 1
    captured = capsys.readouterr()
    assert "FAILED" in captured.err and "containment" in captured.err
    assert "FAIL g:" in captured.out


def test_the_script_prints_no_prose(cli, capsys):
    """The script prints its checks and findings alone."""
    _, argv = cli([1], [1])
    assert verify_script.main(argv) == 0
    out = capsys.readouterr().out
    assert "machine-checked" not in out and "prose" not in out


def test_the_script_prints_advisory_lines(cli, capsys):
    _, argv = cli([_point(0.9, 0.85, 0.95)], [_point(0.89, 0.85, 0.95)])
    assert verify_script.main(argv) == 0
    assert "note g: drift" in capsys.readouterr().out


def test_the_script_fails_a_golden_the_rerun_lacks(cli, capsys):
    run, argv = cli([1], None)
    run.mkdir()
    assert verify_script.main(argv) == 1
    out = capsys.readouterr().out
    assert "skip g:" in out and "FAIL g: missing" in out


def test_the_script_exits_two_on_a_structural_problem(cli, capsys):
    _, argv = cli([1], [1])
    assert verify_script.main(argv + ["--only", "typo"]) == 2
    assert "cannot verify this rerun" in capsys.readouterr().err


def test_the_terminal_output_is_truncated_but_the_report_is_not(
    cli, tmp_path, capsys
):
    """One shifted curve fails overlap at every point on it."""
    committed = [_point(0.9, 0.85, 0.95) for _ in range(verify_script.MAX_LINES + 5)]
    rerun = [_point(0.1, 0.05, 0.15) for _ in committed]
    _, argv = cli(committed, rerun)
    out = tmp_path / "report.json"
    assert verify_script.main(argv + ["--json", str(out)]) == 1
    printed = capsys.readouterr().out
    assert printed.count("  FAIL ") == verify_script.MAX_LINES
    assert "--json has all of them" in printed
    report = json.loads(out.read_text())
    # One fatal containment and one fatal overlap per point.
    assert len(report["fatal"]) == 2 * len(committed)


def test_the_script_writes_a_json_report(cli, tmp_path):
    _, argv = cli([1], [1])
    out = tmp_path / "report.json"
    verify_script.main(argv + ["--json", str(out)])
    report = json.loads(out.read_text())
    assert report["tool"] == "verify_rerun"


def test_the_report_records_the_rerun_root_as_an_artifact_uri(
    cli, tmp_path, monkeypatch
):
    """So a report written on the cluster means something in a clean clone."""
    _, argv = cli([1], [1])
    monkeypatch.setenv("RULEFORGE_ARTIFACT_ROOT", str(tmp_path))
    out = tmp_path / "report.json"
    verify_script.main(argv + ["--json", str(out)])
    assert json.loads(out.read_text())["rerun_root"] == "artifact://rerun"


def test_the_rerun_root_falls_back_to_a_plain_path_outside_the_artifact_root(
    cli, tmp_path, monkeypatch
):
    monkeypatch.delenv("RULEFORGE_ARTIFACT_ROOT", raising=False)
    _, argv = cli([1], [1])
    out = tmp_path / "report.json"
    verify_script.main(argv + ["--json", str(out)])
    assert json.loads(out.read_text())["rerun_root"].endswith("rerun")


def test_the_script_accepts_an_artifact_uri_for_the_rerun_root(
    cli, tmp_path, monkeypatch, capsys
):
    _, argv = cli([1], [1])
    monkeypatch.setenv("RULEFORGE_ARTIFACT_ROOT", str(tmp_path))
    argv[argv.index("--rerun-root") + 1] = "artifact://rerun"
    assert verify_script.main(argv) == 0
    assert "artifact://rerun" in capsys.readouterr().out


def test_a_finding_renders_for_a_human():
    finding = Finding("g", "sign", "", "beta flipped", fatal=True)
    assert finding.render() == "g: sign at .: beta flipped"
    assert finding.as_dict()["fatal"] is True


def _tree_and_report(argv):
    """``argv``'s rerun root and checkout, as the ``cli`` fixture wrote them."""
    return (Path(argv[argv.index(flag) + 1]) for flag in ("--rerun-root", "--repo-root"))


def test_the_script_refuses_the_checkout_as_its_own_rerun_whatever_its_spelling(cli, monkeypatch, capsys):
    _, argv = cli([1], [1])
    _, repo = _tree_and_report(argv)
    monkeypatch.chdir(repo)
    for given in (".", str(repo), "results/.."):
        argv[argv.index("--rerun-root") + 1] = given
        assert verify_script.main(argv) == 2
        assert "is this checkout" in capsys.readouterr().err


def test_the_script_refuses_a_tree_holding_the_checkout_s_goldens_or_naming_nothing_or_two_places(
        cli, tmp_path, monkeypatch, capsys):
    _, argv = cli([1], [1])
    run, repo = _tree_and_report(argv)
    (run / "results" / "g.json").unlink()
    (run / "results" / "g.json").symlink_to(repo / "results" / "g.json")
    assert verify_script.main(argv) == 2
    assert "or holds its results/g.json" in capsys.readouterr().err
    (tmp_path / "elsewhere" / "child").mkdir(parents=True)
    (tmp_path / "link").symlink_to(tmp_path / "elsewhere" / "child")
    monkeypatch.chdir(tmp_path)
    for given, message in [("missing/../rerun", "is no directory"), ("link/..", "names two places"),
                           (str(repo / "results" / "g.json"), "is no directory")]:
        argv[argv.index("--rerun-root") + 1] = given
        assert verify_script.main(argv) == 2
        assert message in capsys.readouterr().err, given


def test_the_script_s_report_never_replaces_what_the_check_reads_or_the_paper_commits(cli, tmp_path, capsys):
    """The report is checked before anything is read."""
    _, argv = cli([1], [1])
    run, repo = _tree_and_report(argv)
    rebuilt = tmp_path / "rebuilt.json"
    rebuilt.write_text("[1]")
    (run / "results" / "g.json").unlink()
    (run / "results" / "g.json").symlink_to(rebuilt)
    (tmp_path / "elsewhere" / "child").mkdir(parents=True)
    (tmp_path / "link").symlink_to(tmp_path / "elsewhere" / "child")
    (tmp_path / "linked.json").symlink_to(tmp_path / "elsewhere" / "linked.json")
    before = {path: path.read_bytes() for path in (rebuilt, repo / "results" / "g.json")}
    for report, message in [(repo / "results" / "report.json", "the checkout's results/"),
                            (repo / "figures" / "report.json", "the checkout's figures/"),
                            (run / "results" / "report.json", "the tree's results/"),
                            (rebuilt, "which the check reads"),
                            (tmp_path / "link" / ".." / "r.json", "names two places"),
                            (tmp_path / "linked.json", "is a symlink")]:
        assert verify_script.main(argv + ["--json", str(report)]) == 2, report
        captured = capsys.readouterr()
        assert message in captured.err and "verifying" not in captured.out, (report, captured.err)
    assert {path: path.read_bytes() for path in before} == before
    assert not (repo / "figures").exists() and not (run / "results" / "report.json").exists()
    assert not (tmp_path / "elsewhere" / "r.json").exists() and not (tmp_path / "elsewhere" / "linked.json").exists()
    assert verify_script.main(argv + ["--json", str(tmp_path / "report.json")]) == 0


def test_a_report_is_never_written_into_this_checkout_s_committed_files_whatever_repo_root_names(tmp_path):
    """--repo-root names the reference the rerun is checked against."""
    from ruleforge.core.paths import repository_root
    from ruleforge.experiments.reproduce.verify_rerun import report_place

    golden = repository_root() / "results" / "ruleforge" / "ruleforge.json"
    for given in (golden, repository_root() / "figures" / "report.json"):
        with pytest.raises(RerunError, match=r"lies in the checkout's (results|figures)/"):
            report_place(given, repo_root=tmp_path / "reference", tree=tmp_path / "tree", goldens=[])


def test_an_installed_program_with_no_checkout_of_its_own_holds_the_reference_s_committed_files(tmp_path,
                                                                                                monkeypatch):
    """Installed (no checkout around the module), the program still keeps the --repo-root reference's results/."""
    from ruleforge.core.errors import ArtifactRootError
    from ruleforge.experiments.reproduce import verify_rerun

    def no_checkout():
        raise ArtifactRootError("no checkout")

    monkeypatch.setattr(verify_rerun, "repository_root", no_checkout)
    reference = tmp_path / "reference"
    with pytest.raises(RerunError, match=r"lies in the checkout's results/"):
        verify_rerun.report_place(reference / "results" / "report.json", repo_root=reference, tree=tmp_path / "tree",
                                  goldens=[])
    assert verify_rerun.report_place(tmp_path / "out" / "report.json", repo_root=reference, tree=tmp_path / "tree",
                                     goldens=[]) == tmp_path / "out" / "report.json"


def test_a_moved_value_is_reported_with_both_sides():
    assert differences({"a": 1.0}, {"a": 1.0}) == {}
    assert differences({"a": 1.0}, {"a": 2.0})["a"] == {"was": 1.0, "now": 2.0, "kind": "changed"}


def test_a_difference_inside_the_tolerance_is_not_a_difference():
    assert not differences({"a": 1.0}, {"a": 1.0001}, 1e-3)
    assert differences({"a": 1.0}, {"a": 1.1}, 1e-3)
    assert not differences({"a": 1}, {"a": 1.0005}, 1e-2)


def test_added_and_removed_keys_are_differences_at_any_depth():
    assert differences({}, {"a": 1})["a"]["kind"] == "added"
    assert differences({"a": 1}, {})["a"]["kind"] == "removed"
    assert differences({"a": {"b": 1}}, {"a": {"b": 1, "c": 2}})["a.c"]["kind"] == "added"
    assert differences({"a": {"b": 1, "c": 2}}, {"a": {"b": 1}})["a.c"]["kind"] == "removed"


@pytest.mark.parametrize("before, after", [(True, 1.0), (1.0, True), ("x", "y"), (1.0, "1.0"), ({"b": 1}, 1),
                                           (float("nan"), 1.0), (1.0, float("nan")), (2 ** 53, 2 ** 53 + 1)])
def test_a_leaf_of_another_kind_or_value_is_a_difference_at_any_tolerance(before, after):
    assert differences({"a": before}, {"a": after}, 1e9 if isinstance(before, float) else 0.0)


@pytest.mark.parametrize("value", [True, "x", float("nan"), float("inf"), 2 ** 53])
def test_a_leaf_compares_equal_to_itself(value):
    assert not differences({"a": value}, {"a": value})


def test_differences_are_keyed_by_path_in_sorted_order():
    assert list(differences({"b": 1, "a": 1}, {"b": 2, "a": 2})) == ["a", "b"]
    assert "rows[0].p" in differences({"rows": [{"p": 0.1}]}, {"rows": [{"p": 0.9}]})
    assert not differences({"rows": [{"p": 0.10}]}, {"rows": [{"p": 0.1001}]}, 1e-3)
    assert differences([1.0, 2.0], [1.0, 3.0]) and not differences([1.0, 2.0], [1.0, 2.0])


def test_a_length_change_is_reported_as_a_length_difference():
    assert differences({"rows": [1, 2]}, {"rows": [1, 2, 3]})["rows"] == {"was": 2, "now": 3, "kind": "length"}
