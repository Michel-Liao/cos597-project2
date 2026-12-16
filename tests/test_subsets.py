from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from ruleforge.rulesets.subsets import (
    WITH_REPLACEMENT,
    WITHOUT_REPLACEMENT,
    build_manifest,
    create_subsets,
    diff_manifest,
    file_digest,
    generate_subset_files,
    parse_manifest,
    render_manifest,
    load_manifest,
    sample_independent,
    sample_nested,
    seed_dir,
    strategy_root,
)

MANIFEST_DIR = "data/rules/subset_manifest"


@pytest.fixture
def ruleset(tmp_path):
    """An eight-rule set, written the way the real ones are."""
    path = tmp_path / "rules.jsonl"
    path.write_text(
        "".join(
            json.dumps({"id": f"openai_rules{n}", "rule": f"body {n}"}) + "\n"
            for n in range(1, 9)
        ),
        encoding="utf-8",
    )
    return path


def _rules(count=8):
    return [{"id": f"openai_rules{n}", "rule": f"body {n}"} for n in range(1, count + 1)]


def test_with_replacement_covers_every_size_but_the_full_set():
    subsets = sample_independent(_rules(), seed=0)
    assert [s["size"] for s in subsets] == [2, 3, 4, 5, 6, 7]
    assert all(len(s["rules"]) == s["size"] for s in subsets)


def test_with_replacement_subsets_need_not_be_nested():
    subsets = sample_independent(_rules(20), seed=3)
    nested = all(
        {r["id"] for r in small["rules"]} <= {r["id"] for r in large["rules"]}
        for small, large in zip(subsets, subsets[1:])
    )
    assert not nested


def test_without_replacement_subsets_are_nested():
    subsets = sample_nested(_rules(), seed=0)
    for small, large in zip(subsets, subsets[1:]):
        assert {r["id"] for r in small["rules"]} < {r["id"] for r in large["rules"]}


def test_sampling_draws_without_repeats_inside_a_subset():
    for subset in sample_independent(_rules(), seed=1):
        ids = [rule["id"] for rule in subset["rules"]]
        assert len(ids) == len(set(ids))


@pytest.mark.parametrize("strategy", [WITH_REPLACEMENT, WITHOUT_REPLACEMENT])
def test_the_same_seed_gives_the_same_subsets(strategy):
    assert create_subsets(strategy, _rules(), 7) == create_subsets(strategy, _rules(), 7)


def test_different_seeds_give_different_subsets():
    assert create_subsets(WITH_REPLACEMENT, _rules(20), 0) != create_subsets(
        WITH_REPLACEMENT, _rules(20), 1
    )


@pytest.mark.parametrize("strategy", ["", "nested", "WITH_REPLACEMENT"])
def test_an_unknown_strategy_is_rejected(strategy):
    with pytest.raises(ValueError, match="Invalid sampling_strategy"):
        create_subsets(strategy, _rules(), 0)


@pytest.mark.frozen
def test_the_sampler_uses_the_global_rng_it_was_frozen_with():
    """The published subsets depend on module-global seeding."""
    rules = _rules(20)
    random.seed(0)
    expected_first = random.sample(list(rules), 2)
    assert sample_independent(rules, seed=0)[0]["rules"] == expected_first


def test_an_n_rule_set_yields_n_minus_one_files(ruleset, tmp_path):
    # Sizes 2..n-1 from the sampler, plus the full set at n.
    written = generate_subset_files(ruleset, tmp_path / "out", WITH_REPLACEMENT, 0)
    assert len(written) == 7
    assert [path.name for path in written][-1] == "subset_size_08.jsonl"


def test_the_baseline_file_is_the_whole_rule_set(ruleset, tmp_path):
    written = generate_subset_files(ruleset, tmp_path / "out", WITH_REPLACEMENT, 0)
    baseline = [p for p in written if p.name == "subset_size_08.jsonl"][0]
    assert baseline.read_text() == ruleset.read_text()


def test_sizes_are_zero_padded_so_they_sort_lexically(ruleset, tmp_path):
    written = generate_subset_files(ruleset, tmp_path / "out", WITH_REPLACEMENT, 0)
    names = [path.name for path in written]
    assert names == sorted(names)
    assert "subset_size_02.jsonl" in names


def test_generation_is_reproducible_byte_for_byte(ruleset, tmp_path):
    first = generate_subset_files(ruleset, tmp_path / "a", WITH_REPLACEMENT, 5)
    second = generate_subset_files(ruleset, tmp_path / "b", WITH_REPLACEMENT, 5)
    assert [file_digest(p) for p in first] == [file_digest(p) for p in second]


def test_a_rule_set_too_small_to_subset_is_an_error(tmp_path):
    path = tmp_path / "tiny.jsonl"
    path.write_text(json.dumps({"id": "Rule 1", "rule": "only"}) + "\n")
    with pytest.raises(ValueError, match="at least 2 rules"):
        generate_subset_files(path, tmp_path / "out", WITH_REPLACEMENT, 0)


@pytest.mark.frozen
def test_the_serialization_is_part_of_the_checksum_contract(ruleset, tmp_path):
    path = tmp_path / "unicode.jsonl"
    path.write_text(
        "".join(
            json.dumps({"id": f"Rule {n}", "rule": "café ünïcode"}) + "\n"
            for n in range(1, 4)
        ),
        encoding="utf-8",
    )
    written = generate_subset_files(path, tmp_path / "out", WITH_REPLACEMENT, 0)
    text = written[-1].read_text(encoding="utf-8")
    assert "café ünïcode" in text
    assert text.endswith("\n")
    assert len(text.splitlines()) == 3


def test_a_manifest_round_trips(ruleset, tmp_path):
    generate_subset_files(ruleset, tmp_path / "out" / "seed_0", WITH_REPLACEMENT, 0)
    entries = build_manifest(tmp_path / "out")
    assert parse_manifest(render_manifest(entries)) == entries


def test_a_manifest_is_sorted_by_path(ruleset, tmp_path):
    generate_subset_files(ruleset, tmp_path / "out" / "seed_0", WITH_REPLACEMENT, 0)
    lines = render_manifest(build_manifest(tmp_path / "out")).splitlines()
    paths = [line.split("  ", 1)[1] for line in lines]
    assert paths == sorted(paths)


def test_a_malformed_manifest_line_is_rejected():
    with pytest.raises(ValueError, match="Malformed manifest line"):
        parse_manifest("deadbeef seed_0/subset_size_02.jsonl\n")


def test_manifest_parsing_skips_blank_lines():
    assert parse_manifest("\nabc  a.jsonl\n\n") == {"a.jsonl": "abc"}


def test_a_clean_regeneration_reports_no_differences():
    entries = {"a.jsonl": "aaa", "b.jsonl": "bbb"}
    assert diff_manifest(entries, dict(entries)) == {
        "missing": [],
        "unexpected": [],
        "changed": [],
    }


def test_the_three_kinds_of_difference_are_reported_separately():
    expected = {"a.jsonl": "aaa", "b.jsonl": "bbb"}
    actual = {"a.jsonl": "aaa", "b.jsonl": "CHANGED", "c.jsonl": "ccc"}
    assert diff_manifest(expected, actual) == {
        "missing": [],
        "unexpected": ["c.jsonl"],
        "changed": ["b.jsonl"],
    }


def test_a_missing_file_is_reported():
    assert diff_manifest({"a.jsonl": "aaa"}, {})["missing"] == ["a.jsonl"]


@pytest.fixture(scope="module")
def committed_manifest(repo_root):
    meta = json.loads((repo_root / MANIFEST_DIR / "manifest.json").read_text())
    entries = parse_manifest(
        (repo_root / MANIFEST_DIR / meta["files_manifest"]).read_text()
    )
    return meta, entries


def test_the_committed_manifest_covers_every_seed_and_size(committed_manifest):
    meta, entries = committed_manifest
    assert len(entries) == meta["files"]["count"] == 1400
    assert len(meta["seeds"]) == 25
    assert {path.split("/")[0] for path in entries} == {
        f"seed_{seed}" for seed in range(25)
    }


def test_the_source_ruleset_is_committed_and_unchanged(repo_root, committed_manifest):
    meta, _ = committed_manifest
    ruleset = repo_root / meta["source_ruleset"]["path"]
    assert ruleset.exists()
    assert file_digest(ruleset) == meta["source_ruleset"]["sha256"]
    assert meta["source_ruleset"]["n_rules"] == 57


@pytest.mark.frozen
def test_regenerating_one_seed_reproduces_its_committed_digests(
    repo_root, committed_manifest, tmp_path
):
    """The claim the whole data policy rests on."""
    meta, entries = committed_manifest
    generate_subset_files(
        repo_root / meta["source_ruleset"]["path"],
        tmp_path / "seed_0",
        meta["sampling_strategy"],
        0,
    )
    regenerated = build_manifest(tmp_path)
    expected = {
        path: digest for path, digest in entries.items() if path.startswith("seed_0/")
    }
    assert len(expected) == 56
    assert diff_manifest(expected, regenerated) == {
        "missing": [],
        "unexpected": [],
        "changed": [],
    }


def test_the_seed_layout_matches_the_committed_manifest_keys(repo_root):
    root = Path("/data")
    assert seed_dir(root, WITH_REPLACEMENT, 7) == root / WITH_REPLACEMENT / "seed_7"
    assert seed_dir(root, WITH_REPLACEMENT, 7).parent == strategy_root(
        root, WITH_REPLACEMENT
    )


def test_load_manifest_follows_the_files_manifest_pointer(repo_root):
    meta, entries = load_manifest(repo_root / MANIFEST_DIR)
    assert meta["files_manifest"] == "manifest.sha256"
    assert len(entries) == meta["files"]["count"]


def test_sampling_leaves_the_callers_rng_untouched():
    """The global seeding is deliberate; leaking its state is not."""
    random.seed(1234)
    expected = [random.random() for _ in range(3)]

    random.seed(1234)
    create_subsets(WITH_REPLACEMENT, _rules(20), 0)
    assert [random.random() for _ in range(3)] == expected

    random.seed(1234)
    create_subsets(WITHOUT_REPLACEMENT, _rules(20), 0)
    assert [random.random() for _ in range(3)] == expected
