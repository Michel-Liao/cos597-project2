from __future__ import annotations

import json

import pytest

from ruleforge.cli import records
from ruleforge.core.digests import sha256_file
from ruleforge.scenarios.subset import (block_name, build_blocks, build_concatenation, build_difference,
                                        build_distinct, build_subset)
from tests.support.trees import tree_files
from tests.test_sampling_subset import _carved, _sources, write_population, write_sourced_population


def files(directory):
    """A directory's files, but the command's run records beside its outputs."""
    return {str(path.relative_to(directory)): path.read_bytes() for path in tree_files(directory)
            if records.RUNS_SUFFIX + "/" not in str(path.relative_to(directory))}


def test_concat_writes_the_library_s_concatenation_and_prints_where_each_source_landed(cli, tmp_path):
    first, second = _sources(tmp_path)
    digests = [sha256_file(first), sha256_file(second)]
    (tmp_path / "s").mkdir()
    (tmp_path / "c").mkdir()
    build_concatenation([first, second], tmp_path / "s" / "pool.jsonl", expected_source_sha256s=digests)
    out = tmp_path / "c" / "pool.jsonl"
    status, printed, _ = cli("scenarios", "concat", "--source", first, "--expect-source-sha256", digests[0],
                             "--source", second, "--expect-source-sha256", digests[1], "--out", out)
    assert status == 0 and printed.splitlines() == [f"population.jsonl (sha256 {digests[0]}): rows [0, 4)",
                                                    f"second.jsonl (sha256 {digests[1]}): rows [4, 7)",
                                                    f"{out}: 7 rows, sha256 {sha256_file(out)}"]
    assert files(tmp_path / "s") == files(tmp_path / "c")
    assert next(records.runs_dir(out).iterdir()).name.endswith("-scenarios-concat")


def test_subtract_writes_the_library_s_difference_and_prints_what_each_population_removed(cli, tmp_path):
    source = write_population(tmp_path, 5)
    carved = _carved(tmp_path, source, [1, 2], "carved.jsonl")
    (tmp_path / "s").mkdir()
    (tmp_path / "c").mkdir()
    build_difference(source, tmp_path / "s" / "rest.jsonl", exclude=[carved], expected_source_sha256=sha256_file(source))
    out = tmp_path / "c" / "rest.jsonl"
    status, printed, _ = cli("scenarios", "subtract", "--source", source, "--expect-source-sha256", sha256_file(source),
                             "--exclude", carved, "--out", out)
    assert status == 0 and printed.splitlines() == [f"source: {source} (5 rows, sha256 {sha256_file(source)})",
                                                    f"less carved.jsonl (sha256 {sha256_file(carved)}): 2 of its 2 rows",
                                                    f"{out}: 3 rows, sha256 {sha256_file(out)}"]
    assert files(tmp_path / "s") == files(tmp_path / "c")


def test_partition_writes_the_library_s_blocks_and_prints_each(cli, tmp_path):
    source = write_population(tmp_path, 7)
    build_blocks(source, tmp_path / "s", block_size=3, expected_source_sha256=sha256_file(source))
    out = tmp_path / "c"
    status, printed, _ = cli("scenarios", "partition", "--source", source, "--block-size", "3",
                             "--expect-source-sha256", sha256_file(source), "--out-dir", out)
    blocks = [out / block_name(source, index) for index in range(3)]
    assert status == 0 and printed.splitlines() == [
        f"source: {source} (7 rows, sha256 {sha256_file(source)})",
        *(f"{block}: rows [{start}, {stop}) sha256 {sha256_file(block)}"
          for block, (start, stop) in zip(blocks, [(0, 3), (3, 6), (6, 7)]))]
    assert files(tmp_path / "s") == files(tmp_path / "c")


def test_sample_writes_the_library_s_subset_and_prints_each_stratum_s_draw(cli, tmp_path):
    source = write_sourced_population(tmp_path, {"a": 6, "b": 6, "c": 6})
    (tmp_path / "s").mkdir()
    (tmp_path / "c").mkdir()
    build_subset(source, tmp_path / "s" / "dev.jsonl", count=5, seed=16, stratify_value="source",
                 expected_source_sha256=sha256_file(source))
    out = tmp_path / "c" / "dev.jsonl"
    status, printed, _ = cli("scenarios", "sample", "--source", source, "--count", "5", "--seed", "16",
                             "--stratify-value", "source", "--expect-source-sha256", sha256_file(source), "--out", out)
    assert status == 0 and printed.splitlines() == [
        f"source: {source} (18 rows, sha256 {sha256_file(source)})", "source=a: 2 of 6 rows",
        "source=b: 2 of 6 rows", "source=c: 1 of 6 rows", f"{out}: 5 rows, seed 16, sha256 {sha256_file(out)}"]
    assert files(tmp_path / "s") == files(tmp_path / "c")
    assert next(records.runs_dir(out).iterdir()).name.endswith("-scenarios-sample")


def test_sample_without_a_key_draws_from_the_whole_population(cli, tmp_path):
    source = write_population(tmp_path, 9)
    out = tmp_path / "o.jsonl"
    status, printed, _ = cli("scenarios", "sample", "--source", source, "--count", "4", "--seed", "3", "--out", out)
    assert status == 0 and printed.splitlines()[1:] == ["all: 4 of 9 rows",
                                                        f"{out}: 4 rows, seed 3, sha256 {sha256_file(out)}"]
    assert len(out.read_text(encoding="utf-8").splitlines()) == 4


def test_sample_splits_the_count_equally_over_a_key_s_values_when_told(cli, tmp_path):
    source = write_sourced_population(tmp_path, {"a": 9, "b": 3, "c": 6})
    (tmp_path / "s").mkdir()
    (tmp_path / "c").mkdir()
    build_subset(source, tmp_path / "s" / "dev.jsonl", count=5, seed=16, stratify_value="source", equal=True)
    out = tmp_path / "c" / "dev.jsonl"
    status, printed, _ = cli("scenarios", "sample", "--source", source, "--count", "5", "--seed", "16",
                             "--stratify-value", "source", "--equal", "--out", out)
    assert status == 0 and printed.splitlines()[1:4] == ["source=a: 2 of 9 rows", "source=b: 2 of 3 rows",
                                                         "source=c: 1 of 6 rows"]
    assert files(tmp_path / "s") == files(tmp_path / "c")


def test_distinct_writes_the_library_s_population_and_prints_what_each_population_left_out(cli, tmp_path):
    def population(name, prompts):
        path = tmp_path / name
        path.write_text("".join(json.dumps({"prompt": prompt, "response": "r"}) + "\n" for prompt in prompts),
                        encoding="utf-8")
        return path

    shared, held = "one two three four five six seven", "red green blue cyan teal pink gold"
    source = population("pool.jsonl", [shared, held + " more", "a b c d e f g h", shared + " tail"])
    test = population("test.jsonl", [held])
    (tmp_path / "s").mkdir()
    (tmp_path / "c").mkdir()
    build_distinct(source, tmp_path / "s" / "pool.jsonl", apart_from=[test], expected_source_sha256=sha256_file(source))
    out = tmp_path / "c" / "pool.jsonl"
    status, printed, _ = cli("scenarios", "distinct", "--source", source, "--expect-source-sha256", sha256_file(source),
                             "--apart-from", test, "--out", out)
    assert status == 0 and printed.splitlines() == [
        f"source: {source} (4 rows, sha256 {sha256_file(source)})",
        f"apart from test.jsonl (sha256 {sha256_file(test)}): 1 rows duplicate one of its 1",
        "1 rows duplicate an earlier row of the source", f"{out}: 2 rows, sha256 {sha256_file(out)}"]
    assert files(tmp_path / "s") == files(tmp_path / "c")
    assert next(records.runs_dir(out).iterdir()).name.endswith("-scenarios-distinct")


@pytest.mark.parametrize("command, arguments, message", [
    ("concat", lambda tmp_path, source: ["--source", str(source), "--out", str(tmp_path / "o.jsonl")],
     "at least two sources, got 1"),
    ("subtract", lambda tmp_path, source: ["--source", str(source), "--exclude", str(source), "--out",
                                           str(tmp_path / "o.jsonl")], "named twice, or is the source"),
    ("partition", lambda tmp_path, source: ["--source", str(source), "--block-size", "3", "--out-dir",
                                            str(tmp_path / "blocks"), "--expect-source-sha256", "0000"],
     "expected 0000"),
    ("sample", lambda tmp_path, source: ["--source", str(source), "--count", "9", "--seed", "1", "--out",
                                         str(tmp_path / "o.jsonl")], "count must be between 1 and the population size"),
    ("distinct", lambda tmp_path, source: ["--source", str(source), "--apart-from", str(source), "--out",
                                           str(tmp_path / "o.jsonl")], "named twice, or is the source"),
])
def test_a_refusal_exits_2_with_its_reason_and_writes_no_output(cli, tmp_path, command, arguments, message):
    source = write_population(tmp_path, 4)
    status, _, error = cli("scenarios", command, *arguments(tmp_path, source))
    assert status == 2 and message in error
    assert not (tmp_path / "o.jsonl").exists() and not (tmp_path / "blocks").exists()


@pytest.mark.parametrize("command", ["concat", "subtract", "sample", "distinct"])
def test_a_link_where_the_sidecar_goes_is_refused_before_anything_is_written(cli, tmp_path, command):
    """The ``.manifest.json`` beside the output is a place the command writes too."""
    first, second = _sources(tmp_path)
    arguments = {"concat": ["--source", str(first), "--source", str(second)],
                 "subtract": ["--source", str(first), "--exclude", str(_carved(tmp_path, first, [1], "carved.jsonl"))],
                 "sample": ["--source", str(first), "--count", "2", "--seed", "1"],
                 "distinct": ["--source", str(first)]}
    protected = tmp_path / "protected.json"
    protected.write_text("{}", encoding="utf-8")
    (tmp_path / "o.jsonl.manifest.json").symlink_to(protected)
    status, _, error = cli("scenarios", command, *arguments[command], "--out", tmp_path / "o.jsonl")
    assert status == 2 and "o.jsonl.manifest.json is a symlink" in error
    assert not (tmp_path / "o.jsonl").exists() and not records.runs_dir(tmp_path / "o.jsonl").exists()
    assert protected.read_text(encoding="utf-8") == "{}"
