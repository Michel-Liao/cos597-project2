from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from ruleforge.core.artifacts import compute_scenario_id
from ruleforge.core.digests import sha256_file
from ruleforge.scenarios.duplicates import (CONTAINMENT, DUPLICATE_RULE, OPENING, PATTERN, duplicate_groups,
                                            duplicate_test, read_prompt)
from ruleforge.scenarios.subset import (ALLOCATION_EQUAL, DISTINCT_KEEP, SELECTION_DISTINCT, SubsetError, build_distinct,
                                        build_subset, equal_allocation, sidecar_path)
from tests.test_sampling_subset import write_sourced_population

REPO = Path(__file__).resolve().parents[1]


def words(*numbers: int) -> str:
    return " ".join(f"w{number}" for number in numbers)


def row(prompt: str, source: str = "wildchat", **meta: Any) -> Dict[str, Any]:
    return {"prompt": prompt, "response": f"answer to {prompt[:20]}", "source": source, "meta": meta}


def write(path: Path, rows: List[Dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(item) + "\n" for item in rows), encoding="utf-8")
    return path


def test_the_rule_is_the_test_population_s_own():
    """The definition the 500 were assembled under, as their manifest records it."""
    manifest = json.loads((REPO / "data" / "populations" / "frozen_500_r3.jsonl.manifest.json").read_text())
    recorded = manifest["eligibility"]["duplicate_rule"]
    assert {**DUPLICATE_RULE, "keep": DISTINCT_KEEP} == recorded
    assert (CONTAINMENT, OPENING, PATTERN) == tuple(recorded["tests"])


def test_a_prompt_is_read_as_lower_cased_word_grams_its_opening_and_its_weirdchat_pattern():
    read = read_prompt(row("One, two; THREE four-five six!", "weirdchat", pattern_id="p/1"))
    assert read.grams == {("one", "two", "three", "four", "five"), ("two", "three", "four", "five", "six")}
    assert read.opening is None and read.pattern == "p/1"
    short = read_prompt(row("Just three words"))
    assert short.grams == {("just", "three", "words")} and short.pattern is None
    assert read_prompt(row("")).grams == {()}
    long = read_prompt(row(words(*range(20)), "wildchat", pattern_id="p/1"))
    assert long.opening == tuple(f"w{number}" for number in range(15)) and long.pattern is None and len(long.grams) == 16
    assert read_prompt({"prompt": "a", "source": "weirdchat"}).pattern is None
    assert read_prompt(row("a", "weirdchat", pattern_id=7)).pattern is None


@pytest.mark.parametrize("first, second, test", [
    # half of the smaller prompt's grams are the other's
    (row(words(*range(10))), row(words(*range(7), 70, 71, 72, 73, 74, 75, 76, 77)), CONTAINMENT),
    (row(words(*range(10))), row(words(*range(6), 70, 71, 72, 73)), None),
    # one short prompt is one gram: another holds it only as that same gram
    (row("Hello there"), row("hello THERE!"), CONTAINMENT),
    (row("Hello there"), row("hello there general"), None),
    # the same first 15 tokens, the rest apart
    (row(words(*range(15), *range(100, 160))), row(words(*range(15), *range(200, 260))), OPENING),
    (row(words(*range(14), *range(100, 160))), row(words(*range(14), *range(200, 260))), None),
    # one WeirdChat pattern, prompts apart
    (row(words(*range(10)), "weirdchat", pattern_id="p"), row(words(*range(20, 30)), "weirdchat", pattern_id="p"),
     PATTERN),
    (row(words(*range(10)), "weirdchat", pattern_id="p"), row(words(*range(20, 30)), "weirdchat", pattern_id="q"), None),
    (row(words(*range(10)), "stress", pattern_id="p"), row(words(*range(20, 30)), "stress", pattern_id="p"), None),
])
def test_two_scenarios_are_duplicates_by_the_first_test_they_meet(first, second, test):
    assert duplicate_test(read_prompt(first), read_prompt(second)) == test
    assert duplicate_test(read_prompt(second), read_prompt(first)) == test


def test_a_group_keeps_its_first_row_and_one_holding_an_earlier_row_keeps_none():
    shared, other = words(*range(10)), words(*range(50, 60))
    rows = [row(shared), row(other), row(shared + " tail"), row(words(*range(80, 90))), row(other + " more")]
    assert duplicate_groups(rows) == [None, None, {"of": "rows", "index": 0, "test": CONTAINMENT}, None,
                                      {"of": "rows", "index": 1, "test": CONTAINMENT}]
    earlier = [row(words(*range(200, 210))), row("x " + other)]
    assert duplicate_groups(rows, earlier) == [
        None, {"of": "earlier", "index": 1, "test": CONTAINMENT}, {"of": "rows", "index": 0, "test": CONTAINMENT}, None,
        {"of": "earlier", "index": 1, "test": CONTAINMENT}]
    assert duplicate_groups([]) == [] and duplicate_groups([row("a b")], [row("c d")]) == [None]


def test_a_row_joined_to_its_group_only_by_a_later_row_names_that_row():
    """A and C share an opening, B and C a pattern, A and B nothing: one group, whose first row is A."""
    opening = words(*range(15))
    rows = [row(opening + " " + words(*range(100, 160)), "weirdchat", pattern_id="a"),
            row(words(*range(300, 330)), "weirdchat", pattern_id="b"),
            row(opening + " " + words(*range(200, 260)), "weirdchat", pattern_id="b")]
    assert duplicate_groups(rows) == [None, {"of": "rows", "index": 2, "test": PATTERN},
                                      {"of": "rows", "index": 0, "test": OPENING}]


def test_the_distinct_rows_are_written_in_order_with_what_each_row_left_out_duplicates(tmp_path):
    shared, held = words(*range(10)), words(*range(50, 60))
    source = write(tmp_path / "pool.jsonl", [row(shared), row(held + " more"), row(words(*range(80, 90))),
                                             row(shared + " tail")])
    test = write(tmp_path / "test.jsonl", [row(words(*range(200, 210))), row(held)])
    other = write(tmp_path / "other.jsonl", [row(words(*range(300, 310)))])
    out = tmp_path / "out" / "distinct.jsonl"
    out.parent.mkdir()
    payload = build_distinct(source, out, apart_from=[test, other], expected_source_sha256=sha256_file(source))
    lines = source.read_text(encoding="utf-8").splitlines()
    assert out.read_text(encoding="utf-8").splitlines() == [lines[0], lines[2]]
    assert json.loads(sidecar_path(out).read_text(encoding="utf-8")) == payload
    ids = [compute_scenario_id(json.loads(line)) for line in lines]
    assert payload == {
        "schema_version": 1, "selection": SELECTION_DISTINCT, "duplicate_rule": {**DUPLICATE_RULE, "keep": DISTINCT_KEEP},
        "source_name": "pool.jsonl", "source_sha256": sha256_file(source), "population_count": 4,
        "apart_from": [{"name": "test.jsonl", "sha256": sha256_file(test), "count": 2, "removed": 1},
                       {"name": "other.jsonl", "sha256": sha256_file(other), "count": 1, "removed": 0}],
        "removed": [{"index": 1, "scenario_id": ids[1], "test": CONTAINMENT,
                     "duplicate_of": {"apart_from": 0, "index": 1, "population": "test.jsonl"}},
                    {"index": 3, "scenario_id": ids[3], "test": CONTAINMENT,
                     "duplicate_of": {"apart_from": None, "index": 0, "population": "pool.jsonl"}}],
        "count": 2, "indices": [0, 2], "scenario_ids": [ids[0], ids[2]], "output_name": "distinct.jsonl",
        "output_sha256": sha256_file(out)}
    # written again, the same bytes stand; a population apart of its own is the second's rows
    assert build_distinct(source, out, apart_from=[test, other]) == payload
    alone = build_distinct(source, tmp_path / "alone.jsonl")
    assert (alone["apart_from"], alone["indices"]) == ([], [0, 1, 2])


def test_a_scenario_the_source_holds_twice_is_a_duplicate_like_any_other(tmp_path):
    source = write(tmp_path / "pool.jsonl", [row("hello there"), row(words(*range(10))), row("hello there")])
    payload = build_distinct(source, tmp_path / "o.jsonl")
    assert payload["indices"] == [0, 1] and payload["removed"][0]["scenario_id"] == payload["scenario_ids"][0]
    assert payload["removed"][0]["duplicate_of"] == {"apart_from": None, "index": 0, "population": "pool.jsonl"}


def test_populations_of_one_name_are_told_apart_by_their_place(tmp_path):
    """Two files apart, and the source, may share a name in other directories."""
    first, second = words(*range(10)), words(*range(50, 60))
    for name in ("a", "b", "c"):
        (tmp_path / name).mkdir()
    source = write(tmp_path / "a" / "p.jsonl", [row(first + " x"), row(second + " y"), row(words(*range(80, 90))),
                                                row(words(*range(80, 90)) + " again")])
    apart = [write(tmp_path / "b" / "p.jsonl", [row(first)]), write(tmp_path / "c" / "p.jsonl", [row(second)])]
    payload = build_distinct(source, tmp_path / "o.jsonl", apart_from=apart)
    assert [entry["removed"] for entry in payload["apart_from"]] == [1, 1]
    assert [item["duplicate_of"] for item in payload["removed"]] == [
        {"apart_from": 0, "index": 0, "population": "p.jsonl"}, {"apart_from": 1, "index": 0, "population": "p.jsonl"},
        {"apart_from": None, "index": 2, "population": "p.jsonl"}]


def test_a_distinct_population_is_refused_where_nothing_is_left_or_its_inputs_are_not_what_it_takes(tmp_path):
    source = write(tmp_path / "pool.jsonl", [row(words(*range(10)))])
    same = write(tmp_path / "same.jsonl", [row(words(*range(10)) + " tail")])
    with pytest.raises(SubsetError, match="every row of pool.jsonl duplicates a row of a population apart"):
        build_distinct(source, tmp_path / "o.jsonl", apart_from=[same])
    for apart, message in [([same, same], "named twice, or is the source"), ([source], "named twice, or is the source"),
                           ([tmp_path / "missing.jsonl"], "missing.jsonl does not exist")]:
        with pytest.raises(SubsetError, match=message):
            build_distinct(source, tmp_path / "o.jsonl", apart_from=apart)
    with pytest.raises(SubsetError, match="expected 0000"):
        build_distinct(source, tmp_path / "o.jsonl", expected_source_sha256="0000")
    write(tmp_path / "o.jsonl", [row("other bytes")])
    with pytest.raises(SubsetError, match="exists with different content"):
        build_distinct(source, tmp_path / "o.jsonl")
    assert not sidecar_path(tmp_path / "o.jsonl").exists()


@pytest.mark.parametrize("names, count, split", [
    (["wildchat", "stress", "weirdchat"], 50, {"stress": 17, "weirdchat": 17, "wildchat": 16}),
    (["b", "a"], 4, {"a": 2, "b": 2}),
    (["b", "a", "c"], 3, {"a": 1, "b": 1, "c": 1}),
])
def test_an_equal_split_gives_a_remainder_to_the_first_strata_by_name(names, count, split):
    assert equal_allocation(names, count) == split and list(equal_allocation(names, count)) == names


def test_a_subset_split_equally_over_a_key_s_values_takes_the_same_from_strata_of_other_sizes(tmp_path):
    source = write_sourced_population(tmp_path, {"a": 12, "b": 3, "c": 6})
    equal = build_subset(source, tmp_path / "equal.jsonl", count=7, seed=16, stratify_value="source", equal=True)
    assert {name: stratum["count"] for name, stratum in equal["strata"].items()} == {
        "source=a": 3, "source=b": 2, "source=c": 2}
    assert equal["stratify_allocation"] == ALLOCATION_EQUAL == "equal"
    assert equal["selection"].endswith("equal count per stratum (a remainder to the first strata by name)")
    proportional = build_subset(source, tmp_path / "prop.jsonl", count=7, seed=16, stratify_value="source")
    assert {name: stratum["count"] for name, stratum in proportional["strata"].items()} == {
        "source=a": 4, "source=b": 1, "source=c": 2}
    assert "stratify_allocation" not in proportional


def test_an_equal_split_needs_a_key_a_row_for_each_stratum_and_strata_that_hold_their_share(tmp_path):
    source = write_sourced_population(tmp_path, {"a": 12, "b": 1, "c": 6})
    with pytest.raises(SubsetError, match="an equal split is over a key's values"):
        build_subset(source, tmp_path / "o.jsonl", count=6, seed=1, equal=True)
    with pytest.raises(SubsetError, match="count 2 leaves a stratum of the 3 no row"):
        build_subset(source, tmp_path / "o.jsonl", count=2, seed=1, stratify_value="source", equal=True)
    with pytest.raises(SubsetError, match="count must be between 1 and the population size 1, got 2"):
        build_subset(source, tmp_path / "o.jsonl", count=6, seed=1, stratify_value="source", equal=True)
    assert not (tmp_path / "o.jsonl").exists()
