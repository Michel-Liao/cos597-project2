from __future__ import annotations

import json
import os
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest
from hydra.core.global_hydra import GlobalHydra

from ruleforge.cli import app
from ruleforge.core.digests import sha256_file
from ruleforge.evaluate.runner import CampaignRunError
from ruleforge.scenarios.subset import (
    SELECTION_CONCATENATION,
    SELECTION_DIFFERENCE,
    SELECTION_SLICE,
    STRATIFY_MODE_VALUE,
    SUBSET_SCHEMA_VERSION,
    UNSTRATIFIED,
    SubsetError,
    block_name,
    build_blocks,
    build_concatenation,
    build_difference,
    build_subset,
    check_slices,
    proportional_allocation,
    read_blocks,
    read_slice_sidecar,
    select_indices,
    sidecar_path,
)
from ruleforge.core.artifacts import ArtifactSchemaError, compute_scenario_id, load_jsonl_records
from tests.test_sampling_runner import N_SCENARIOS, RULES, write_inputs

REPO_ROOT = Path(__file__).resolve().parents[1]
SIDECAR_KEYS = {
    "schema_version", "selection", "source_name", "source_sha256", "population_count", "count",
    "seed", "stratify_key", "strata", "indices", "scenario_ids", "output_name", "output_sha256",
}


def write_population(tmp_path: Path, n: int = 20, *, labelled_every: int = 0) -> Path:
    """``n`` rows; with ``labelled_every`` every k-th row carries a source key."""
    path = tmp_path / "population.jsonl"
    rows = []
    for i in range(n):
        row = {"prompt": f"p{i}", "response": f"r{i}"}
        if labelled_every and i % labelled_every == 0:
            row = {"model_key_used": "m", **row, "source_line_idx": i}
        rows.append(json.dumps(row))
    path.write_text("".join(row + "\n" for row in rows), encoding="utf-8")
    return path


def write_sourced_population(tmp_path: Path, sizes: dict) -> Path:
    """Rows carrying a ``source`` value, interleaved so no stratum is contiguous."""
    path = tmp_path / "sourced.jsonl"
    labels = [label for label, size in sizes.items() for _ in range(size)]
    labels = labels[::2] + labels[1::2]
    rows = [json.dumps({"prompt": f"p{i}", "response": f"r{i}", "source": label}) for i, label in enumerate(labels)]
    path.write_text("".join(row + "\n" for row in rows), encoding="utf-8")
    return path


def nonblank_lines(path: Path) -> list[str]:
    return [line for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


class TestSelectIndices:
    def test_is_seeded_sorted_and_distinct(self):
        first = select_indices(500, 50, 16)
        assert first == select_indices(500, 50, 16)
        assert list(first) == sorted(set(first))
        assert len(first) == 50
        assert all(0 <= index < 500 for index in first)
        assert select_indices(500, 50, 17) != first

    def test_a_shared_generator_continues_one_stream(self):
        rng = np.random.default_rng(16)
        first = select_indices(10, 3, 0, rng=rng)
        second = select_indices(10, 3, 0, rng=rng)
        replay = np.random.default_rng(16)
        assert first == select_indices(10, 3, 0, rng=replay)
        assert second == select_indices(10, 3, 0, rng=replay)

    def test_the_whole_population_is_a_valid_subset(self):
        assert select_indices(4, 4, 16) == (0, 1, 2, 3)

    @pytest.mark.parametrize("population,count", [(0, 1), (10, 0), (10, 11)])
    def test_refuses_impossible_requests(self, population, count):
        with pytest.raises(SubsetError):
            select_indices(population, count, 16)


class TestBuildSubset:
    def test_copies_lines_verbatim_and_records_provenance(self, tmp_path):
        source = write_population(tmp_path)
        output = tmp_path / "sub" / "pilot.jsonl"
        payload = build_subset(source, output, count=5, seed=16)

        expected = [nonblank_lines(source)[index] for index in payload["indices"]]
        assert nonblank_lines(output) == expected
        assert output.read_text(encoding="utf-8").endswith("\n")
        assert payload["indices"] == list(select_indices(20, 5, 16))
        records = load_jsonl_records(output)
        assert [compute_scenario_id(record) for record in records] == payload["scenario_ids"]
        assert payload["source_sha256"] == sha256_file(source)
        assert payload["output_sha256"] == sha256_file(output)
        assert payload["schema_version"] == SUBSET_SCHEMA_VERSION
        assert (payload["population_count"], payload["count"], payload["seed"]) == (20, 5, 16)
        assert (payload["source_name"], payload["output_name"]) == ("population.jsonl", "pilot.jsonl")
        assert payload["stratify_key"] is None
        assert payload["strata"] == {
            UNSTRATIFIED: {"population_count": 20, "count": 5, "indices": payload["indices"]}
        }
        assert json.loads(sidecar_path(output).read_text(encoding="utf-8")) == payload

    def test_stratifies_equally_on_the_presence_of_a_key(self, tmp_path):
        source = write_population(tmp_path, 20, labelled_every=2)  # 10 with, 10 without
        payload = build_subset(source, tmp_path / "pilot.jsonl", count=6, seed=16,
                               stratify_key="source_line_idx")
        records = load_jsonl_records(tmp_path / "pilot.jsonl")
        assert sum("source_line_idx" in record for record in records) == 3
        assert len(records) == 6
        strata = payload["strata"]
        assert set(strata) == {"with:source_line_idx", "without:source_line_idx"}
        assert all(stratum["population_count"] == 10 and stratum["count"] == 3 for stratum in strata.values())
        assert sorted(i for s in strata.values() for i in s["indices"]) == payload["indices"]
        assert all(index % 2 == 0 for index in strata["with:source_line_idx"]["indices"])
        assert payload["stratify_key"] == "source_line_idx"
        # Stratified and unstratified draws of the same seed are different designs.
        plain = build_subset(source, tmp_path / "plain.jsonl", count=6, seed=16)
        assert plain["output_sha256"] != payload["output_sha256"]

    def test_stratification_refuses_an_odd_count_or_an_empty_stratum(self, tmp_path):
        source = write_population(tmp_path, 20, labelled_every=2)
        with pytest.raises(SubsetError, match="divide equally"):
            build_subset(source, tmp_path / "odd.jsonl", count=5, seed=1, stratify_key="source_line_idx")
        with pytest.raises(SubsetError, match="empty stratum"):
            build_subset(source, tmp_path / "none.jsonl", count=2, seed=1, stratify_key="no_such_key")
        assert not (tmp_path / "odd.jsonl").exists()

    @pytest.mark.parametrize(
        "mode",
        [{}, {"stratify_key": "source_line_idx"}, {"stratify_value": "model_key_used"}],
        ids=["unstratified", "presence", "value"],
    )
    def test_refuses_an_empty_subset_in_every_mode(self, tmp_path, mode):
        source = write_population(tmp_path, 20, labelled_every=1 if "stratify_value" in mode else 2)
        with pytest.raises(SubsetError, match="count must be between 1 and the population size"):
            build_subset(source, tmp_path / "empty.jsonl", count=0, seed=1, **mode)
        assert not (tmp_path / "empty.jsonl").exists()

    def test_the_same_request_reproduces_the_same_bytes(self, tmp_path):
        source = write_population(tmp_path)
        first = build_subset(source, tmp_path / "a.jsonl", count=7, seed=3)
        second = build_subset(source, tmp_path / "b.jsonl", count=7, seed=3)
        assert first["output_sha256"] == second["output_sha256"]
        third = build_subset(source, tmp_path / "c.jsonl", count=7, seed=4)
        assert third["output_sha256"] != first["output_sha256"]

    def test_is_idempotent_but_refuses_a_different_existing_output(self, tmp_path):
        source = write_population(tmp_path)
        output = tmp_path / "pilot.jsonl"
        payload = build_subset(source, output, count=5, seed=16)
        assert build_subset(source, output, count=5, seed=16) == payload
        with pytest.raises(SubsetError, match="different content"):
            build_subset(source, output, count=5, seed=17)
        # The refused build left the frozen file untouched.
        assert sha256_file(output) == payload["output_sha256"]

    def test_checks_the_approved_source_digest(self, tmp_path):
        source = write_population(tmp_path)
        right = sha256_file(source)
        build_subset(source, tmp_path / "ok.jsonl", count=2, seed=1, expected_source_sha256=right)
        with pytest.raises(SubsetError, match="expected"):
            build_subset(
                source, tmp_path / "bad.jsonl", count=2, seed=1, expected_source_sha256="0" * 64
            )
        assert not (tmp_path / "bad.jsonl").exists()

    def test_refuses_a_missing_source(self, tmp_path):
        with pytest.raises(SubsetError, match="does not exist"):
            build_subset(tmp_path / "nope.jsonl", tmp_path / "out.jsonl", count=1, seed=1)

    @pytest.mark.parametrize(
        "text,error,message",
        [
            ('{"prompt": "p", "response": "r"}\nnot json\n', ArtifactSchemaError, "invalid JSON"),
            ('{"prompt": "p", "response": "r"}\n[1, 2]\n', ArtifactSchemaError, "expected a JSON object"),
            ("\n\n", SubsetError, "holds no scenarios"),
        ],
    )
    def test_refuses_a_malformed_population(self, tmp_path, text, error, message):
        source = tmp_path / "population.jsonl"
        source.write_text(text, encoding="utf-8")
        with pytest.raises(error, match=message):
            build_subset(source, tmp_path / "out.jsonl", count=1, seed=1)

    def test_blank_lines_in_the_population_do_not_shift_indices(self, tmp_path):
        source = tmp_path / "population.jsonl"
        rows = [json.dumps({"prompt": f"p{i}", "response": f"r{i}"}) for i in range(6)]
        source.write_text("\n".join([rows[0], "", rows[1], rows[2], "   ", *rows[3:]]) + "\n")
        payload = build_subset(source, tmp_path / "out.jsonl", count=6, seed=1)
        assert payload["population_count"] == 6
        assert nonblank_lines(tmp_path / "out.jsonl") == rows


class TestProportionalAllocation:
    def test_the_training_population_splits_17_17_16(self):
        sizes = {"source=stress": 167, "source=weirdchat": 166, "source=wildchat": 167}
        assert proportional_allocation(sizes, 50) == {
            "source=stress": 17, "source=weirdchat": 16, "source=wildchat": 17,
        }

    def test_exact_quotas_take_no_remainder(self):
        assert proportional_allocation({"a": 10, "b": 30}, 8) == {"a": 2, "b": 6}

    def test_equal_remainders_go_by_stratum_name(self):
        # Quotas 1.5 / 1.5 / 0: one seat left, and "a" sorts first -- whatever the dict order.
        assert proportional_allocation({"b": 3, "a": 3, "c": 0}, 3) == {"b": 1, "a": 2, "c": 0}

    def test_a_tiny_stratum_may_receive_nothing(self):
        assert proportional_allocation({"big": 99, "tiny": 1}, 10) == {"big": 10, "tiny": 0}

    def test_every_split_sums_to_the_count_and_fits_its_strata(self):
        rng = np.random.default_rng(3)
        for _ in range(300):
            sizes = {f"s{i}": int(size) for i, size in enumerate(rng.integers(0, 40, size=rng.integers(1, 6)))}
            total = sum(sizes.values())
            if total == 0:
                continue
            count = int(rng.integers(1, total + 1))
            allocation = proportional_allocation(sizes, count)
            assert sum(allocation.values()) == count
            assert all(0 <= allocation[name] <= sizes[name] for name in sizes)
            # Hamilton: every stratum within one seat of its exact quota.
            assert all(abs(allocation[name] - count * sizes[name] / total) < 1 for name in sizes)

    @pytest.mark.parametrize("count", [0, 11])
    def test_refuses_an_impossible_count(self, count):
        with pytest.raises(SubsetError, match="between 1 and the population size 10"):
            proportional_allocation({"a": 4, "b": 6}, count)


class TestValueStratification:
    def test_draws_each_value_in_proportion_from_one_seeded_stream(self, tmp_path):
        source = write_sourced_population(tmp_path, {"stress": 17, "wildchat": 17, "weirdchat": 16})
        output = tmp_path / "pilot.jsonl"
        payload = build_subset(source, output, count=10, seed=16, stratify_value="source")

        assert payload["stratify_key"] is None
        assert payload["stratify_mode"] == STRATIFY_MODE_VALUE and payload["stratify_value"] == "source"
        assert set(payload) == SIDECAR_KEYS | {"stratify_mode", "stratify_value"}
        assert "proportional" in payload["selection"] and "largest remainder" in payload["selection"]
        strata = payload["strata"]
        assert list(strata) == ["source=stress", "source=weirdchat", "source=wildchat"]
        assert {name: s["count"] for name, s in strata.items()} == {
            "source=stress": 4, "source=weirdchat": 3, "source=wildchat": 3,
        }
        records = load_jsonl_records(source)
        for name, stratum in strata.items():
            assert all(f"source={records[i]['source']}" == name for i in stratum["indices"])
        # The strata are drawn in name order from ONE generator seeded once.
        rng = np.random.default_rng(16)
        replay = []
        for name, stratum in strata.items():
            members = [i for i, r in enumerate(records) if f"source={r['source']}" == name]
            assert stratum["population_count"] == len(members)
            replay += [members[p] for p in select_indices(len(members), stratum["count"], 16, rng=rng)]
        assert sorted(replay) == payload["indices"]
        assert nonblank_lines(output) == [nonblank_lines(source)[i] for i in payload["indices"]]
        assert json.loads(sidecar_path(output).read_text(encoding="utf-8")) == payload
        # Same request, same bytes; another seed, another subset.
        again = build_subset(source, tmp_path / "again.jsonl", count=10, seed=16, stratify_value="source")
        assert again["output_sha256"] == payload["output_sha256"]
        other = build_subset(source, tmp_path / "other.jsonl", count=10, seed=17, stratify_value="source")
        assert other["output_sha256"] != payload["output_sha256"]

    def test_a_stratum_too_small_for_a_share_draws_nothing(self, tmp_path):
        source = write_sourced_population(tmp_path, {"common": 19, "rare": 1})
        payload = build_subset(source, tmp_path / "out.jsonl", count=5, seed=1, stratify_value="source")
        assert payload["strata"]["source=rare"] == {"population_count": 1, "count": 0, "indices": []}
        assert payload["strata"]["source=common"]["count"] == 5

    def test_non_string_values_are_named_by_their_json(self, tmp_path):
        source = tmp_path / "numbers.jsonl"
        rows = [{"prompt": f"p{i}", "response": f"r{i}", "bucket": i % 2} for i in range(6)]
        rows.append({"prompt": "p6", "response": "r6", "bucket": None})
        source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        payload = build_subset(source, tmp_path / "out.jsonl", count=7, seed=1, stratify_value="bucket")
        assert list(payload["strata"]) == ["bucket=0", "bucket=1", "bucket=null"]

    def test_refuses_a_record_without_the_key(self, tmp_path):
        source = write_population(tmp_path, 10, labelled_every=2)
        with pytest.raises(SubsetError, match="5 record.* lack 'source_line_idx' .*position 1"):
            build_subset(source, tmp_path / "out.jsonl", count=2, seed=1, stratify_value="source_line_idx")
        assert not (tmp_path / "out.jsonl").exists()

    def test_refuses_two_values_sharing_a_stratum_name(self, tmp_path):
        source = tmp_path / "clash.jsonl"
        rows = [{"prompt": "p0", "response": "r0", "k": "1"}, {"prompt": "p1", "response": "r1", "k": 1}]
        source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        with pytest.raises(SubsetError, match="would share stratum 'k=1'"):
            build_subset(source, tmp_path / "out.jsonl", count=2, seed=1, stratify_value="k")

    def test_refuses_both_modes_at_once(self, tmp_path):
        source = write_sourced_population(tmp_path, {"a": 2, "b": 2})
        with pytest.raises(SubsetError, match="not both"):
            build_subset(source, tmp_path / "out.jsonl", count=2, seed=1, stratify_key="source",
                         stratify_value="source")

    def test_presence_and_unstratified_sidecars_keep_their_shape(self, tmp_path):
        source = write_population(tmp_path, 20, labelled_every=2)
        plain = build_subset(source, tmp_path / "plain.jsonl", count=4, seed=1)
        presence = build_subset(source, tmp_path / "presence.jsonl", count=4, seed=1, stratify_key="source_line_idx")
        for payload in (plain, presence):
            assert set(payload) == SIDECAR_KEYS
            assert payload["selection"] == (
                "seeded uniform sample without replacement (numpy default_rng), equal count per stratum"
            )


def reproduce_published_subsets(subsets: Path, populations: Path, out: Path) -> int:
    """Rebuild every presence-mode or unstratified subset in ``subsets`` into ``out`` and check it byte for byte."""
    checked = 0
    for sidecar in sorted(subsets.glob("*" + ".manifest.json")):
        recorded = json.loads(sidecar.read_text(encoding="utf-8"))
        if not isinstance(recorded, dict) or set(recorded) != SIDECAR_KEYS:
            continue
        source = populations / recorded["source_name"]
        if not source.is_file():
            continue
        output = out / recorded["output_name"]
        build_subset(source, output, count=recorded["count"], seed=recorded["seed"],
                     stratify_key=recorded["stratify_key"], expected_source_sha256=recorded["source_sha256"])
        published = subsets / recorded["output_name"]
        assert output.read_bytes() == published.read_bytes(), published
        assert sidecar_path(output).read_bytes() == sidecar.read_bytes(), sidecar
        checked += 1
    return checked


def test_only_build_subset_s_own_sidecars_are_reproduced_and_each_is_checked(tmp_path):
    """Beside a published subset, sidecars of other shapes."""
    populations, subsets, out = tmp_path / "populations", tmp_path / "subsets", tmp_path / "out"
    for directory in (populations, subsets, out):
        directory.mkdir()
    source = write_population(populations, 20, labelled_every=2)
    build_subset(source, subsets / "pilot.jsonl", count=4, seed=16, stratify_key="source_line_idx")
    build_subset(write_sourced_population(populations, {"a": 10, "b": 10}), subsets / "value.jsonl", count=4,
                 seed=16, stratify_value="source")
    foreign = {"dedup_p3_probe_seed16.jsonl": {"kind": "dedup_p3_candidate_cut", "rows": 3, "seed": 16},
               "p2_candidates_12_seed16.jsonl": {"kind": "candidate_cut", "schema_version": 1},
               "listed.jsonl": ["not", "an", "object"]}
    for name, payload in foreign.items():
        (subsets / name).write_text("{}\n", encoding="utf-8")
        sidecar_path(subsets / name).write_text(json.dumps(payload), encoding="utf-8")
    assert reproduce_published_subsets(subsets, populations, out) == 1
    assert reproduce_published_subsets(subsets, tmp_path / "elsewhere", out) == 0  # its source left the tree
    (subsets / "pilot.jsonl").write_text((subsets / "pilot.jsonl").read_text(encoding="utf-8") + "{}\n",
                                         encoding="utf-8")
    with pytest.raises(AssertionError, match="pilot.jsonl"):
        reproduce_published_subsets(subsets, populations, tmp_path / "again")


def test_the_preflight_script_reports_the_condition(tmp_path, capsys, monkeypatch):
    scenarios = write_inputs(tmp_path)
    rules = tmp_path / "rules.jsonl"
    rules.write_text("".join(json.dumps(r) + "\n" for r in RULES), encoding="utf-8")
    monkeypatch.setenv("RULEFORGE_ARTIFACT_ROOT", str(tmp_path / "artifacts"))
    monkeypatch.setenv("RULEFORGE_MODEL_ROOT", str(tmp_path / "models"))
    script = "ruleforge.launch.programs.preflight_campaign"
    overrides = [
        "campaign_id=camp", f"campaign_root={tmp_path / 'root'}",
        f"scenario_set_path={scenarios}", f"rule_set_path={rules}",
        "sampling.campaign_mode=pilot", "sampling.num_decoder_draws=2",
        "eval_cfg.reasoning_prompt_style=forced-grpo",
        f"hydra.run.dir={tmp_path / 'hydra'}",
    ]
    approved = [*overrides, f"approved_scenario_sha256={sha256_file(scenarios)}"]
    bad = [*overrides, "approved_scenario_sha256=" + "0" * 64]

    monkeypatch.setattr(sys, "argv", [str(script), *approved])
    GlobalHydra.instance().clear()
    runpy.run_module(script, run_name="__main__")
    report = json.loads(capsys.readouterr().out)
    non_meta = sum(1 for rule in RULES if not str(rule["id"]).startswith("Meta"))
    assert report["scenarios"] == N_SCENARIOS
    assert report["requests_per_draw"] == N_SCENARIOS * (1 + non_meta)
    assert report["non_meta_rules"] == non_meta
    assert report["rules"] == len(RULES)
    assert report["prompt_style"] == "forced-grpo"
    assert report["condition_id"].endswith("/forced-grpo")
    assert report["num_decoder_draws"] == 2
    assert report["campaign_mode"] == "pilot"
    assert report["scenario_source_sha256"] == sha256_file(scenarios)
    assert report["forced_json_requirement"] == "complete_rule_map"
    # Preflight writes nothing under the campaign root.
    assert not (tmp_path / "root").exists()

    # A wrong approved digest is refused before anything else happens.
    monkeypatch.setattr(sys, "argv", [str(script), *bad])
    GlobalHydra.instance().clear()
    with pytest.raises((SystemExit, CampaignRunError)) as exit_info:
        runpy.run_module(script, run_name="__main__")
    if isinstance(exit_info.value, SystemExit):
        assert exit_info.value.code == 1


@pytest.mark.cluster
def test_the_training_pilot_recipe_cuts_the_documented_subset(tmp_path):
    """configs/sampling_training.yaml's pilot recipe, rebuilt from the frozen 500."""
    root = os.environ.get("RULEFORGE_ARTIFACT_ROOT")
    population = Path(root) / "populations" / "frozen_500.jsonl" if root else None
    if population is None or not population.is_file():
        pytest.skip("the frozen 500 is not under RULEFORGE_ARTIFACT_ROOT")
    payload = build_subset(
        population, tmp_path / "frozen_500_50_seed16_by_source.jsonl", count=50, seed=16,
        stratify_value="source",
        expected_source_sha256="fa9bdc5eb6b9bac8e7b42a27f4ab9f6b60bd5a0e4ac4ae3a63190eb00e487411",
    )
    assert {name: stratum["count"] for name, stratum in payload["strata"].items()} == {
        "source=stress": 17, "source=weirdchat": 16, "source=wildchat": 17,
    }
    assert payload["output_sha256"] == "5f61d08e60ac82c8d4cc3f6fae3b695a8131bd9e1a78f387148fbd840660b870"


def test_blocks_tile_the_population_byte_for_byte_with_their_sidecars(tmp_path):
    source = write_sourced_population(tmp_path, {"stress": 5, "wildchat": 5})
    lines = source.read_text(encoding="utf-8").splitlines(keepends=True)
    ids = [compute_scenario_id(record) for record in load_jsonl_records(source)]
    payloads = build_blocks(source, tmp_path / "blocks", block_size=4, expected_source_sha256=sha256_file(source))
    assert [payload["row_range"] for payload in payloads] == [[0, 4], [4, 8], [8, 10]]
    names = [block_name(source, index) for index in range(3)]
    assert names == ["sourced.block-000.jsonl", "sourced.block-001.jsonl", "sourced.block-002.jsonl"]
    # The round trip: the blocks, in order, are the source's bytes.
    assert "".join((tmp_path / "blocks" / name).read_text(encoding="utf-8") for name in names) == "".join(lines)
    last = json.loads(sidecar_path(tmp_path / "blocks" / names[2]).read_text(encoding="utf-8"))
    assert last == payloads[2] == {
        "schema_version": SUBSET_SCHEMA_VERSION, "selection": SELECTION_SLICE, "source_name": "sourced.jsonl",
        "source_sha256": sha256_file(source), "population_count": 10, "count": 2, "row_range": [8, 10],
        "block": {"index": 2, "of": 3, "size": 4}, "scenario_ids": ids[8:], "output_name": names[2],
        "output_sha256": sha256_file(tmp_path / "blocks" / names[2]),
    }
    assert read_slice_sidecar(sidecar_path(tmp_path / "blocks" / names[0])) == payloads[0]
    assert check_slices(source, list(reversed(payloads))) == ids
    assert read_blocks(tmp_path / "blocks", source) == payloads
    # Idempotent over the same bytes; another block size over the same directory is refused.
    assert build_blocks(source, tmp_path / "blocks", block_size=4) == payloads
    with pytest.raises(SubsetError, match="exists with different content"):
        build_blocks(source, tmp_path / "blocks", block_size=5)
    assert (tmp_path / "blocks" / names[0]).read_text(encoding="utf-8") == "".join(lines[:4])


def test_blocks_refuse_a_bad_request(tmp_path):
    source = write_population(tmp_path, 3)
    with pytest.raises(SubsetError, match="does not exist"):
        build_blocks(tmp_path / "missing.jsonl", tmp_path / "blocks", block_size=2)
    for size in (0, True, 2.0):
        with pytest.raises(SubsetError, match="block_size must be a positive integer"):
            build_blocks(source, tmp_path / "blocks", block_size=size)
    with pytest.raises(SubsetError, match="expected 0000"):
        build_blocks(source, tmp_path / "blocks", block_size=2, expected_source_sha256="0000")
    assert not (tmp_path / "blocks").exists()


def test_a_population_that_repeats_a_scenario_is_refused_before_it_is_cut(tmp_path):
    source = write_population(tmp_path, 4)
    payloads = build_blocks(source, tmp_path / "blocks", block_size=2)
    lines = source.read_text(encoding="utf-8").splitlines(keepends=True)
    # Row 0 again at row 2: each block alone is duplicate-free, the population is not.
    source.write_text("".join(lines[:2] + lines[:1] + lines[3:]), encoding="utf-8")
    with pytest.raises(SubsetError, match="holds 1 duplicate scenario id"):
        build_blocks(source, tmp_path / "other", block_size=2)
    assert not (tmp_path / "other").exists()
    rebuilt = [{**payload, "source_sha256": sha256_file(source)} for payload in payloads]
    with pytest.raises(SubsetError, match="holds 1 duplicate scenario id"):
        check_slices(source, rebuilt)


def test_an_existing_output_is_compared_byte_for_byte(tmp_path):
    source = write_population(tmp_path, 4)
    build_blocks(source, tmp_path / "blocks", block_size=2)
    block = tmp_path / "blocks" / block_name(source, 0)
    # The same rows with CRLF endings read back as the same text, but they are other bytes a campaign may have frozen.
    block.write_bytes(block.read_bytes().replace(b"\n", b"\r\n"))
    with pytest.raises(SubsetError, match="refusing to overwrite a block"):
        build_blocks(source, tmp_path / "blocks", block_size=2)
    build_subset(source, tmp_path / "subset.jsonl", count=2, seed=1)
    subset = tmp_path / "subset.jsonl"
    subset.write_bytes(subset.read_bytes().replace(b"\n", b"\r\n"))
    with pytest.raises(SubsetError, match="refusing to overwrite a subset"):
        build_subset(source, subset, count=2, seed=1)


def test_slices_that_do_not_tile_the_population_are_refused(tmp_path):
    source = write_population(tmp_path, 6)
    payloads = build_blocks(source, tmp_path / "blocks", block_size=2)
    first, second, third = payloads
    with pytest.raises(SubsetError, match=r"rows \[2, 4\) are in no block"):
        check_slices(source, [first, third])
    with pytest.raises(SubsetError, match=r"rows \[4, 6\) are in no block"):
        check_slices(source, [first, second])
    with pytest.raises(SubsetError, match="overlaps rows"):
        check_slices(source, [first, second, {**second, "output_name": "copy"}, third])
    with pytest.raises(SubsetError, match="names another source digest"):
        check_slices(source, [{**first, "source_sha256": "0" * 64}, second, third])
    with pytest.raises(SubsetError, match="are not rows of"):
        check_slices(source, [first, second, {**third, "row_range": [4, 7]}])
    with pytest.raises(SubsetError, match="scenario ids are not rows"):
        check_slices(source, [first, second, {**third, "scenario_ids": second["scenario_ids"]}])
    with pytest.raises(SubsetError, match="digest is not that of rows"):
        check_slices(source, [first, second, {**third, "output_sha256": second["output_sha256"]}])


def test_a_sidecar_that_does_not_describe_a_block_is_refused(tmp_path):
    source = write_population(tmp_path, 6)
    subset = build_subset(source, tmp_path / "subset.jsonl", count=2, seed=1)
    with pytest.raises(SubsetError, match="is not the sidecar of a block"):
        read_slice_sidecar(sidecar_path(tmp_path / "subset.jsonl"))
    assert subset["selection"] != SELECTION_SLICE
    with pytest.raises(SubsetError, match="cannot read the block sidecar"):
        read_slice_sidecar(tmp_path / "missing.manifest.json")
    (tmp_path / "list.json").write_text("[]", encoding="utf-8")
    with pytest.raises(SubsetError, match="is not the sidecar of a block"):
        read_slice_sidecar(tmp_path / "list.json")


def test_a_partition_directory_must_hold_its_blocks_whole(tmp_path):
    source = write_population(tmp_path, 4)
    (tmp_path / "empty").mkdir()
    with pytest.raises(SubsetError, match="holds no block sidecar"):
        read_blocks(tmp_path / "empty", source)
    build_blocks(source, tmp_path / "blocks", block_size=2)
    block = tmp_path / "blocks" / block_name(source, 1)
    block.write_text(block.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(SubsetError, match="is not the block its sidecar describes"):
        read_blocks(tmp_path / "blocks", source)
    block.unlink()
    with pytest.raises(SubsetError, match="is missing"):
        read_blocks(tmp_path / "blocks", source)


def test_the_partition_command_prints_each_block(tmp_path, capsys):
    source = write_population(tmp_path, 5)
    assert app.main(["scenarios", "partition", "--source", str(source), "--block-size", "2", "--out-dir",
                     str(tmp_path / "blocks"), "--expect-source-sha256", sha256_file(source)]) == 0
    out = capsys.readouterr().out
    assert f"source: {source} (5 rows, sha256 {sha256_file(source)})" in out
    last = tmp_path / "blocks" / block_name(source, 2)
    assert f"{last}: rows [4, 5) sha256 {sha256_file(last)}" in out


def _sources(tmp_path: Path) -> tuple[Path, Path]:
    (tmp_path / "a").mkdir()
    first = write_population(tmp_path / "a", 4)
    second = tmp_path / "b" / "second.jsonl"
    second.parent.mkdir()
    second.write_text("".join(json.dumps({"prompt": f"q{i}", "response": f"s{i}"}) + "\n" for i in range(3))
                      + "\n", encoding="utf-8")
    return first, second


def test_a_concatenation_keeps_each_sources_rows_and_blocks_byte_for_byte(tmp_path):
    first, second = _sources(tmp_path)
    out = tmp_path / "pool.jsonl"
    payload = build_concatenation([first, second], out,
                                  expected_source_sha256s=[sha256_file(first), sha256_file(second)])
    assert out.read_text(encoding="utf-8") == first.read_text(encoding="utf-8") + second.read_text(
        encoding="utf-8").rstrip("\n") + "\n"
    assert payload == json.loads(sidecar_path(out).read_text(encoding="utf-8")) == {
        "schema_version": SUBSET_SCHEMA_VERSION, "selection": SELECTION_CONCATENATION,
        "sources": [{"name": "population.jsonl", "sha256": sha256_file(first), "count": 4, "row_range": [0, 4]},
                    {"name": "second.jsonl", "sha256": sha256_file(second), "count": 3, "row_range": [4, 7]}],
        "population_count": 7, "output_name": "pool.jsonl", "output_sha256": sha256_file(out),
    }
    # The first source's blocks, cut from the concatenation at a size dividing its rows, are its own bytes.
    build_blocks(first, tmp_path / "first-blocks", block_size=2)
    build_blocks(out, tmp_path / "pool-blocks", block_size=2)
    for index in range(2):
        assert sha256_file(tmp_path / "pool-blocks" / block_name(out, index)) == sha256_file(
            tmp_path / "first-blocks" / block_name(first, index))
    assert build_concatenation([first, second], out) == payload  # idempotent
    with pytest.raises(SubsetError, match="refusing to overwrite a concatenated population"):
        build_concatenation([second, first], out)


def test_a_concatenation_refuses_what_it_cannot_write_exactly(tmp_path):
    first, second = _sources(tmp_path)
    out = tmp_path / "pool.jsonl"
    with pytest.raises(SubsetError, match="at least two sources, got 1"):
        build_concatenation([first], out)
    with pytest.raises(SubsetError, match="a source is named twice"):
        build_concatenation([first, tmp_path / "a" / ".." / "a" / "population.jsonl"], out)
    with pytest.raises(SubsetError, match="1 expected digest"):
        build_concatenation([first, second], out, expected_source_sha256s=[sha256_file(first)])
    with pytest.raises(SubsetError, match="expected 0000"):
        build_concatenation([first, second], out, expected_source_sha256s=[None, "0000"])
    overlap = tmp_path / "overlap.jsonl"
    overlap.write_text(first.read_text(encoding="utf-8").splitlines(keepends=True)[1], encoding="utf-8")
    with pytest.raises(SubsetError, match="holds 1 duplicate scenario id"):
        build_concatenation([first, second, overlap], out)
    assert not out.exists()


def test_the_concatenation_command_prints_each_sources_rows(tmp_path, capsys):
    first, second = _sources(tmp_path)
    out = tmp_path / "pool.jsonl"
    assert app.main(["scenarios", "concat", "--source", str(first), "--expect-source-sha256", sha256_file(first),
                     "--source", str(second), "--expect-source-sha256", sha256_file(second), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert f"second.jsonl (sha256 {sha256_file(second)}): rows [4, 7)" in printed
    assert f"{out}: 7 rows, sha256 {sha256_file(out)}" in printed


def _carved(tmp_path: Path, source: Path, positions, name: str) -> Path:
    lines = source.read_text(encoding="utf-8").splitlines(keepends=True)
    path = tmp_path / name
    path.write_text("".join(lines[position] for position in positions), encoding="utf-8")
    return path


def test_a_difference_keeps_the_rows_no_carved_population_holds_verbatim_in_order(tmp_path):
    source = write_population(tmp_path, 8)
    first = _carved(tmp_path, source, [6, 1, 3], "anchored.jsonl")
    second = _carved(tmp_path, source, [3, 7], "screened.jsonl")
    out = tmp_path / "unanchored.jsonl"
    payload = build_difference(source, out, exclude=[first, second], expected_source_sha256=sha256_file(source))
    lines = source.read_text(encoding="utf-8").splitlines(keepends=True)
    assert out.read_text(encoding="utf-8") == "".join(lines[i] for i in (0, 2, 4, 5))
    ids = [compute_scenario_id(json.loads(line)) for line in lines]
    assert payload == json.loads(sidecar_path(out).read_text(encoding="utf-8")) == {
        "schema_version": SUBSET_SCHEMA_VERSION, "selection": SELECTION_DIFFERENCE, "source_name": "population.jsonl",
        "source_sha256": sha256_file(source), "population_count": 8,
        # a row two carved populations hold (row 3) counts for the first
        "excluded": [{"name": "anchored.jsonl", "sha256": sha256_file(first), "count": 3, "removed": 3},
                     {"name": "screened.jsonl", "sha256": sha256_file(second), "count": 2, "removed": 1}],
        "count": 4, "indices": [0, 2, 4, 5], "scenario_ids": [ids[i] for i in (0, 2, 4, 5)],
        "output_name": "unanchored.jsonl", "output_sha256": sha256_file(out)}
    assert build_difference(source, out, exclude=[first, second]) == payload  # idempotent
    with pytest.raises(SubsetError, match="refusing to overwrite a population difference"):
        build_difference(source, out, exclude=[first])
    with pytest.raises(SubsetError, match="is not the sidecar of a block"):
        read_slice_sidecar(sidecar_path(out))


def test_a_difference_refuses_what_is_not_carved_from_its_source(tmp_path):
    source = write_population(tmp_path, 4)
    out = tmp_path / "out.jsonl"
    carved = _carved(tmp_path, source, [0], "carved.jsonl")
    with pytest.raises(SubsetError, match="at least one population to exclude"):
        build_difference(source, out, exclude=[])
    (tmp_path / "sub").mkdir()
    with pytest.raises(SubsetError, match="named twice, or is the source"):  # another spelling of the same file
        build_difference(source, out, exclude=[carved, tmp_path / "sub" / ".." / "carved.jsonl"])
    with pytest.raises(SubsetError, match="named twice, or is the source"):
        build_difference(source, out, exclude=[source])
    with pytest.raises(SubsetError, match="does not exist"):
        build_difference(source, out, exclude=[tmp_path / "missing.jsonl"])
    # an empty excluded population is carved from nothing: subtracting it would silently keep every row
    for name, text in (("empty.jsonl", ""), ("blank.jsonl", "\n   \n\n")):
        (tmp_path / name).write_text(text, encoding="utf-8")
        with pytest.raises(SubsetError, match=f"{name} holds no rows: nothing carved from population.jsonl"):
            build_difference(source, out, exclude=[tmp_path / name])
    with pytest.raises(SubsetError, match="repeated.jsonl holds 1 duplicate scenario id"):
        build_difference(source, out, exclude=[_carved(tmp_path, source, [1, 1, 2], "repeated.jsonl")])
    stranger = tmp_path / "stranger.jsonl"
    stranger.write_text(json.dumps({"prompt": "elsewhere", "response": "r"}) + "\n", encoding="utf-8")
    with pytest.raises(SubsetError, match="holds 1 row\\(s\\) population.jsonl does not"):
        build_difference(source, out, exclude=[stranger])
    with pytest.raises(SubsetError, match="hold every row of population.jsonl: nothing is left"):
        build_difference(source, out, exclude=[_carved(tmp_path, source, [0, 1, 2, 3], "all.jsonl")])
    with pytest.raises(SubsetError, match="expected 0000"):
        build_difference(source, out, exclude=[carved], expected_source_sha256="0000")
    assert not out.exists()


def test_the_subtraction_command_prints_what_each_population_removed(tmp_path, capsys):
    source = write_population(tmp_path, 5)
    carved = _carved(tmp_path, source, [1, 2], "carved.jsonl")
    out = tmp_path / "rest.jsonl"
    assert app.main(["scenarios", "subtract", "--source", str(source), "--expect-source-sha256", sha256_file(source),
                     "--exclude", str(carved), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert f"source: {source} (5 rows, sha256 {sha256_file(source)})" in printed
    assert f"less carved.jsonl (sha256 {sha256_file(carved)}): 2 of its 2 rows" in printed
    assert f"{out}: 3 rows, sha256 {sha256_file(out)}" in printed
