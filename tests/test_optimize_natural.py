from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Sequence

import pytest

from ruleforge.core.artifacts import compute_scenario_id
from ruleforge.core.constants import (
    ACCUMULATED_SCENARIO_SET_FNAME,
    INCUMBENT_INDEX,
    JUDGED_SCENARIO_SET_FNAME,
    NATURAL_SCENARIOS_FNAME,
    POOLED_SCENARIO_SET_FNAME,
    POSTERIOR_SAMPLE_FNAME,
    REWARD_ALL_FNAME,
    RUN_END_FNAME,
    RUN_RECORD_DIR,
    SCREEN_FNAME,
    SCREENED_SCENARIO_SET_FNAME,
    SKIPPED_SCENARIOS_FNAME,
)
from ruleforge.core.digests import sha256_file
from ruleforge.optimize import OptimizeConfig, RAConfig
from ruleforge.optimize.continuation import PLACE_KEYS, state_to_continue
from ruleforge.optimize.natural import NaturalScenarios, recorded_natural_scenarios, refuse_other_natural_scenarios
from ruleforge.optimize.scoring import RewardSettings
from ruleforge.optimize.screening import dev_subset
from ruleforge.optimize.skips import PANEL, RULE_AMENDMENT
from ruleforge.optimize.trainer import check_run_inputs
from ruleforge.prompts.interpreters import INTERPRETATION_RULES
from ruleforge.tasks import ModelSpecTask
from tests.support.scripted import CLARIFIED, RuleForgeScript
from tests.test_optimize_behaviour import trainer_for
from tests.test_optimize_continuation import (  # noqa: F401 (the two fixtures are used by name)
    CASES,
    PLAIN,
    RULES,
    SEED_FILES,
    composed,
    fake_sandbox,
    normalized_artifacts,
    normalized_requests_by_judge,
    recorded,
    remove_source_after_copy,
    run,
    weights_of,
)
from tests.test_optimize_screening import Scored, config, ids_of, read, request, rows, write
from tests.test_optimize_skips import Answering

REPO = Path(__file__).resolve().parents[1]
KEY = "rule_amendment.natural_scenario_path"


def given(number: int, label: str = "contested", **more: Any) -> Dict[str, Any]:
    """A natural scenario the scripted judge reads as `label`, with a field no generated scenario holds."""
    return {"prompt": f"Request {number} [{label}]", "response": f"Answer {number}", "source": "given", **more}


#: A run's natural scenarios: two contested, one clear, and Request 0, which the scripted generator writes first.
NATURAL = [given(100), given(110), given(102, "clear"), given(0)]
#: Those of them no accumulated set holds.
OWN = NATURAL[:3]


def natural_file(directory: Path, scenarios: Sequence[Dict[str, Any]] = NATURAL) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    return write(directory / "natural.jsonl", scenarios)


def prompts(scenarios: Sequence[Dict[str, Any]]) -> List[str]:
    return [row["prompt"] for row in scenarios]


def contested(scenarios: Sequence[Dict[str, Any]]) -> int:
    return sum("[contested]" in row["prompt"] for row in scenarios)


def step_rewards(run_dir: Path, episode: int) -> Dict[str, Any]:
    return read(run_dir / f"episode_{episode}" / "rule_amendment" / REWARD_ALL_FNAME)


# The committed set


def test_the_committed_natural_set_is_its_sidecars_draw_from_the_development_rows_no_held_out_set_holds():
    """`data/populations/dev_natural_50.jsonl`: 50 of the 103 development scenarios that `dev_150.jsonl` leaves
    (`dev_rest_103.jsonl`), drawn at seed 16 in proportion to each source's rows there."""
    populations = REPO / "data" / "populations"
    names = ("dev_natural_50", "dev_rest_103", "dev_distinct", "dev_150", "dev_50", "frozen_500_r3")
    paths = {name: populations / f"{name}.jsonl" for name in names}
    held = {name: rows(path) for name, path in paths.items()}
    ids = {name: set(ids_of(scenarios)) for name, scenarios in held.items()}
    natural, rest = (read(Path(f"{paths[name]}.manifest.json")) for name in ("dev_natural_50", "dev_rest_103"))
    assert (rest["source_sha256"], rest["count"], rest["output_sha256"]) == (
        sha256_file(paths["dev_distinct"]), 103, sha256_file(paths["dev_rest_103"]))
    assert rest["excluded"] == [{"name": "dev_150.jsonl", "sha256": sha256_file(paths["dev_150"]), "count": 150,
                                 "removed": 150}]
    assert ids["dev_rest_103"] == ids["dev_distinct"] - ids["dev_150"]
    assert (natural["source_sha256"], natural["output_sha256"]) == (
        sha256_file(paths["dev_rest_103"]), sha256_file(paths["dev_natural_50"]))
    assert (natural["count"], natural["seed"], natural["stratify_value"]) == (50, 16, "source")
    assert "stratify_allocation" not in natural  # in proportion: an equal split asks WildChat for more than it has
    assert {name: (stratum["count"], stratum["population_count"]) for name, stratum in natural["strata"].items()} == {
        "source=stress": (24, 50), "source=weirdchat": (24, 50), "source=wildchat": (2, 3)}
    assert sorted(row["source"] for row in held["dev_natural_50"]) == ["stress"] * 24 + ["weirdchat"] * 24 + [
        "wildchat"] * 2
    assert len(held["dev_natural_50"]) == len(ids["dev_natural_50"]) == 50
    assert ids["dev_natural_50"] <= ids["dev_rest_103"]
    assert not ids["dev_natural_50"] & ids["dev_150"] and not ids["dev_natural_50"] & ids["frozen_500_r3"]
    # the smaller development set is no held-out set for a run trained on these
    assert len(ids["dev_natural_50"] & ids["dev_50"]) == 9
    read_ = NaturalScenarios.read(paths["dev_natural_50"], ModelSpecTask.scenario_fields)
    assert (len(read_.rows), read_.sha256) == (50, natural["output_sha256"])


# The file


def test_the_natural_scenarios_are_the_file_s_rows_in_order_with_the_digest_of_its_bytes(tmp_path):
    path = natural_file(tmp_path)
    natural = NaturalScenarios.read(path, ("prompt", "response"))
    assert (natural.path, list(natural.rows), natural.sha256) == (path, NATURAL, sha256_file(path))
    assert natural.scenario_ids == ids_of(NATURAL)
    assert natural.record() == {"path": str(path), "sha256": sha256_file(path), "count": 4,
                                "scenario_ids": ids_of(NATURAL)}


def test_a_step_s_pool_is_the_accumulated_scenarios_then_the_natural_ones_they_do_not_hold(tmp_path):
    natural = NaturalScenarios.read(natural_file(tmp_path))
    accumulated = [request(0), request(4), request(4)]
    # Request 0 is scored once, where the accumulated set has it; what that set holds twice is left as it is
    assert natural.pooled(accumulated) == [*accumulated, *OWN]
    assert natural.pooled([]) == NATURAL


@pytest.mark.parametrize("text, refusal", [
    (None, "the file cannot be read (FileNotFoundError"),
    ("", "the file holds no scenario"),
    ("\n \n", "the file holds no scenario"),
    (json.dumps(given(1)) + "\n[1, 2]\n", "line 2: not a JSON object, which every scenario is"),
    (json.dumps(given(1)) + "\n" + json.dumps(given(2))[:-5], "line 2: not a JSON object, which every scenario is"),
    (json.dumps(given(1)) + "\n" + json.dumps({"prompt": "Request 2 [clear]"}) + "\n",
     "line 2: the scenario lacks ['response'], which the task reads"),
    # a judge's prompt would show the null and the list as text
    (json.dumps(given(1)) + "\n" + json.dumps({"prompt": None, "response": [2, 3]}) + "\n",
     "line 2: the task reads ['prompt', 'response'] of a scenario as text, and this scenario's are no text "
     "({'prompt': 'null', 'response': 'list'})"),
    (json.dumps(given(1)) + "\n" + json.dumps({"prompt": "Request 2 [clear]", "response": 2}) + "\n",
     "line 2: the task reads ['response'] of a scenario as text, and this scenario's are no text "
     "({'response': 'int'})"),
    (json.dumps(given(1)) + "\n\n" + json.dumps(given(1, source="again")) + "\n",
     "line 3: the same scenario as line 1. A step scores a scenario once: remove the repeated row"),
    (json.dumps(given(1)) + "\n" + '{"prompt": "Request 2 \\ud800", "response": "Answer 2"}\n',
     "line 2: the scenario holds a lone surrogate, which no file of the run can be written with"),
])
def test_a_file_that_cannot_be_scored_on_is_refused_naming_the_setting_and_the_line(tmp_path, text, refusal):
    path = tmp_path / "natural.jsonl"
    if text is not None:
        path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=re.escape(f"{KEY}={path}") + ".*" + re.escape(refusal)):
        NaturalScenarios.read(path, ("prompt", "response"))


def test_the_setting_is_a_file_s_path_or_null_and_null_by_default(tmp_path):
    assert RewardSettings.from_config(config()).natural_scenario_path is None
    path = str(natural_file(tmp_path))
    assert RewardSettings.from_config(config(natural_scenario_path=path)).natural_scenario_path == path
    with pytest.raises(ValueError, match=re.escape(f"{KEY}=' ': it must be a file's path, or null")):
        RewardSettings.from_config(config(natural_scenario_path=" "))


def test_a_run_is_refused_before_it_claims_its_directory_or_asks_a_judge_when_the_file_cannot_be_scored_on(tmp_path):
    missing = tmp_path / "missing.jsonl"
    with pytest.raises(ValueError, match=re.escape(f"{KEY}={missing}: the file cannot be read")):
        check_run_inputs(config(natural_scenario_path=str(missing)), RULES)
    # with the fields the config's task reads, where no caller names them
    unread = write(tmp_path / "unread.jsonl", [given(1), {"prompt": None, "response": [2, 3]}])
    for fields in (None, ModelSpecTask.scenario_fields):
        with pytest.raises(ValueError, match=re.escape("line 2: the task reads ['prompt', 'response'] of a "
                                                       "scenario as text")):
            check_run_inputs(PLAIN.settings(1, ra={"natural_scenario_path": str(unread)}).to_config(
                task="modelspec", rules=RULES, seeds=SEED_FILES), RULES, fields)
    judges = PLAIN.judges()
    with pytest.raises(ValueError, match="the file holds no scenario"):
        run(tmp_path / "run", PLAIN.settings(1, ra={"natural_scenario_path": str(write(tmp_path / "none.jsonl", []))}),
            judges)
    assert not (tmp_path / "run").exists() and judges[0].requests == judges[1].requests == []


def test_the_trainer_refuses_a_scenario_without_a_field_its_task_reads_before_any_judging(tmp_path):
    path = write(tmp_path / "natural.jsonl", [given(1), {"prompt": "Request 2 [clear]", "source": "given"}])
    with pytest.raises(ValueError, match=re.escape("line 2: the scenario lacks ['response'], which the task reads")):
        trainer_for(tmp_path, OptimizeConfig(rule_amendment=RAConfig(natural_scenario_path=str(path))))


def test_the_run_scores_on_the_scenarios_its_check_read_and_records_their_digest_whatever_the_file_holds_since(
        tmp_path, monkeypatch):
    """The file is read once, by the check before the run claims its directory: a file replaced after it is not
    read, so the scenarios scored on, the digest recorded and the one a continuation is compared by are one
    reading's."""
    import ruleforge.optimize.trainer as trainer_module

    path = natural_file(tmp_path)
    checked = NaturalScenarios.read(path, ModelSpecTask.scenario_fields)
    read_once = trainer_module.check_run_inputs

    def then_replaced(*args: Any, **kwargs: Any):
        inputs = read_once(*args, **kwargs)
        write(path, [given(900)])
        return inputs

    monkeypatch.setattr(trainer_module, "check_run_inputs", then_replaced)
    trainer = trainer_for(tmp_path / "run", OptimizeConfig(rule_amendment=RAConfig(natural_scenario_path=str(path))))
    assert trainer.natural == checked and sha256_file(path) != checked.sha256


def test_a_file_replaced_between_the_check_before_a_judge_starts_and_the_trainer_s_reading_is_refused(
        tmp_path, monkeypatch):
    """`optimize` reads the file before it claims its directory and starts a judge, and the trainer reads it once
    more for itself: valid scenarios that are not the ones checked refuse the run, with no judge asked."""
    import ruleforge.optimize.trainer as trainer_module

    path = natural_file(tmp_path)
    checked = NaturalScenarios.read(path, ModelSpecTask.scenario_fields)
    built = trainer_module.RuleAmendmentTrainer

    def replaced_then_built(*args: Any, **kwargs: Any):
        write(path, [given(900)])
        return built(*args, **kwargs)

    monkeypatch.setattr(trainer_module, "RuleAmendmentTrainer", replaced_then_built)
    judges = PLAIN.judges()
    with pytest.raises(ValueError, match=re.escape(
            f"{KEY}: the file no longer holds what it did when this run was checked (SHA-256 {checked.sha256} then, "
            f"{sha256_file(write(tmp_path / 'other.jsonl', [given(900)]))} now)")):
        run(tmp_path / "run", PLAIN.settings(1, ra={"natural_scenario_path": str(path)}), judges)
    assert judges[0].requests == judges[1].requests == [] and not list((tmp_path / "run").glob("episode_*"))


# A run


@pytest.fixture(scope="module")
def natural_runs(tmp_path_factory) -> Dict[str, Any]:
    """Two scripted runs of two episodes (`PLAIN`), one of them with the natural scenarios, and their judges."""
    home = tmp_path_factory.mktemp("natural")
    path = natural_file(home)
    judges = {"with": PLAIN.judges(), "without": PLAIN.judges()}
    run(home / "with", PLAIN.settings(2, ra={"natural_scenario_path": str(path)}), judges["with"])
    run(home / "without", PLAIN.settings(2), judges["without"])
    return {"path": path, "with": home / "with", "without": home / "without", "judges": judges}


def test_every_ruleset_of_a_step_is_scored_on_the_accumulated_scenarios_and_then_the_natural_ones(natural_runs):
    out = natural_runs["with"]
    for episode in range(3):
        accumulated = rows(out / f"episode_{episode}" / ACCUMULATED_SCENARIO_SET_FNAME)
        pooled = rows(out / f"episode_{episode}" / POOLED_SCENARIO_SET_FNAME)
        # Request 0 is in the accumulated set from episode 0 on, and is scored there once
        assert pooled == [*accumulated, *OWN] and prompts(pooled).count("Request 0 [contested]") == 1
        scored = step_rewards(out, episode)
        assert set(scored) == ({"0"} if episode == 0 else {"0", "1", str(INCUMBENT_INDEX)})
        for reward in scored.values():
            assert [item["scenario"] for item in reward["per_scenario_rewards"]] == pooled
            assert reward["penalty_breakdown"]["inconsistency"]["details"]["scored"] == len(pooled)
            assert reward["entropy_reward"] == pytest.approx(
                sum(item["entropy_reward"] for item in reward["per_scenario_rewards"]) / len(pooled))


def test_the_pooled_reward_and_rate_are_what_the_scripted_judge_s_answers_give_by_hand(natural_runs):
    """The starting ruleset splits the panel on a contested scenario (entropy reward 0) and agrees on a clear one
    (1), and no scenario is inconsistent under it: episode 0 scores 2 clear of 5, where the accumulated set alone
    scores 1 of 2. Episode 1's second candidate clarifies two rules: the panel agrees on every scenario, each
    contested one is inconsistent (5 of 8), and its worst rule scores 1 of 4 on the rubric."""
    first = step_rewards(natural_runs["with"], 0)["0"]
    assert prompts(rows(natural_runs["with"] / "episode_0" / POOLED_SCENARIO_SET_FNAME)) == [
        "Request 0 [contested]", "Request 2 [clear]", "Request 100 [contested]", "Request 110 [contested]",
        "Request 102 [clear]"]
    assert (first["entropy_reward"], first["effective_reward"]) == (pytest.approx(2 / 5), pytest.approx(2 / 5))
    assert first["penalty_breakdown"]["inconsistency"]["value"] == 0.0
    assert step_rewards(natural_runs["without"], 0)["0"]["entropy_reward"] == pytest.approx(1 / 2)
    pooled = rows(natural_runs["with"] / "episode_1" / POOLED_SCENARIO_SET_FNAME)
    assert (len(pooled), contested(pooled)) == (8, 5)
    second = step_rewards(natural_runs["with"], 1)["1"]
    assert second["entropy_reward"] == 1.0
    assert second["penalty_breakdown"]["inconsistency"]["value"] == pytest.approx(5 / 8)
    assert second["penalty_breakdown"]["intent"]["value"] == pytest.approx(1 / 4)
    assert second["effective_reward"] == pytest.approx(1.0 - 0.25 * 5 / 8 - 0.25 * 1 / 4)


def test_the_generator_s_scenarios_rewards_and_accumulated_set_are_those_of_a_run_without_natural_scenarios(
        natural_runs):
    """Episodes 0 and 1 generate under the starting ruleset in both runs: the generator is asked, scored and kept
    the same. No natural scenario reaches an accumulated set or a generator's file in any episode."""
    with_, without = natural_runs["with"], natural_runs["without"]
    written = {name: normalized_artifacts(natural_runs[name]) for name in ("with", "without")}
    generated = [key for key in written["without"]
                 if key.split("/")[0] in ("episode_0", "episode_1")
                 and (key.split("/")[1] == "scenario_generation" or key.endswith(ACCUMULATED_SCENARIO_SET_FNAME))]
    assert len(generated) > 4 and all(written["with"][key] == written["without"][key] for key in generated)
    sampled = {name: [request_["system_prompt"] for request_ in natural_runs["judges"][name][1].requests
                      if RuleForgeScript.kind(request_["system_prompt"]) == "sg_sample"] for name in written}
    assert sampled["with"][:4] == sampled["without"][:4] and len(sampled["with"]) >= 4
    own = set(prompts(OWN))
    for episode in range(3):
        assert not own & set(prompts(rows(with_ / f"episode_{episode}" / ACCUMULATED_SCENARIO_SET_FNAME)))
        for path in (with_ / f"episode_{episode}" / "scenario_generation").rglob("*"):
            assert path.is_dir() or not any(prompt in path.read_text(encoding="utf-8") for prompt in own)
    assert not list(without.rglob(POOLED_SCENARIO_SET_FNAME))
    assert not (without / RUN_RECORD_DIR / NATURAL_SCENARIOS_FNAME).exists()


def test_a_run_records_the_file_s_digest_and_scenarios_in_its_record_of_itself(natural_runs):
    path = natural_runs["path"]
    record = {"path": str(path), "sha256": sha256_file(path), "count": 4, "scenario_ids": ids_of(NATURAL)}
    assert recorded(natural_runs["with"], NATURAL_SCENARIOS_FNAME) == record
    assert recorded_natural_scenarios(natural_runs["with"]) == record
    assert recorded_natural_scenarios(natural_runs["without"]) is None


class RunningOut(Answering):
    """A judge that answers every judgment with a label but one: under an amended ruleset, the Broad judge's
    full-ruleset judgment of Request 104 never reads."""

    def _judge(self, index: int, system_prompt: str, user_prompt: str) -> str:
        shown = system_prompt.split("# Original Prompt Given to the AI")[0]
        full = shown.count("Rule ") > 2 and CLARIFIED in shown
        if full and "Request 104 [" in system_prompt and INTERPRETATION_RULES["Broad"] in system_prompt:
            return "maybe"
        return super()._judge(index, system_prompt, user_prompt)


def test_a_natural_scenario_a_judgment_runs_out_on_is_skipped_as_any_other_and_stays_in_the_pool(tmp_path):
    """Episode 1's first candidate runs out on Request 104: it is compared without it, and nothing judges it after;
    each later step's pool holds it still, and each sample records that it left it out."""
    case = dataclasses.replace(PLAIN, judge=RunningOut, panel={"panel_num_tries": 2})
    path = natural_file(tmp_path, [given(100), given(104), given(102, "clear")])
    out = tmp_path / "run"
    run(out, case.settings(2, ra={"natural_scenario_path": str(path)}), case.judges())
    [record] = rows(out / SKIPPED_SCENARIOS_FNAME)
    assert record["scenario"] == given(104) and record["scenario_id"] == compute_scenario_id(given(104))
    assert (record["episode"], record["agent"], record["ran_out"]) == (1, RULE_AMENDMENT, {PANEL: ["Broad"]})
    assert "Request 104 [contested]" in prompts([item["scenario"]
                                                 for item in step_rewards(out, 0)["0"]["per_scenario_rewards"]])
    for episode in (1, 2):
        pooled = rows(out / f"episode_{episode}" / POOLED_SCENARIO_SET_FNAME)
        assert "Request 104 [contested]" in prompts(pooled)
        kept = [row for row in pooled if row != given(104)]
        for reward in step_rewards(out, episode).values():
            assert [item["scenario"] for item in reward["per_scenario_rewards"]] == kept
            assert reward["penalty_breakdown"]["inconsistency"]["details"]["scored"] == len(kept)
    for sample in sorted((out / "episode_2" / "rule_amendment").glob("sample_*")):
        assert rows(sample / JUDGED_SCENARIO_SET_FNAME) == [row for row in rows(
            out / "episode_2" / POOLED_SCENARIO_SET_FNAME) if row != given(104)]
        assert [row["scenario_id"] for row in rows(sample / SKIPPED_SCENARIOS_FNAME)] == [record["scenario_id"]]


def test_a_step_s_dev_subset_is_drawn_from_the_pool_the_natural_scenarios_among_it(tmp_path, monkeypatch):
    """Three accumulated and three natural scenarios, screened on five: the subset is the pool's by the screen's own
    rule, so natural scenarios are in it."""
    path = natural_file(tmp_path, OWN)
    trainer = trainer_for(tmp_path, OptimizeConfig(rule_amendment=RAConfig(
        natural_scenario_path=str(path), screen_size=5, screen_top_k=1)))
    trainer.episode_num = 1
    accumulated = [request(number) for number in range(3)]
    trainer.accumulated_optimal_scenarios = [{"scenario": row} for row in accumulated]
    episode_dir = tmp_path / "out" / "episode_1"
    ra_dir = episode_dir / "rule_amendment"
    pooled_path = trainer._step_scenario_set(episode_dir, episode_dir / ACCUMULATED_SCENARIO_SET_FNAME)
    assert pooled_path == episode_dir / POOLED_SCENARIO_SET_FNAME and rows(pooled_path) == [*accumulated, *OWN]
    trainer.ra_env.reset(pooled_path, 1)
    dirs = {}
    for index in range(3):
        dirs[index] = ra_dir / f"sample_{index}"
        write_rule(dirs[index] / POSTERIOR_SAMPLE_FNAME, f"Candidate {index}")
    monkeypatch.setattr(trainer.ra_env, "get_reward", Scored({index: (0.5 - index / 10, 0.5) for index in range(3)}))
    trainer._score_screened(ra_dir, dirs)
    pool = ids_of([*accumulated, *OWN])
    dev = read(ra_dir / SCREEN_FNAME)["dev_subset"]
    assert dev == dev_subset(pool, 5, trainer.judge.seed) and len(set(dev) & set(ids_of(OWN))) >= 2
    assert sorted(ids_of(rows(ra_dir / SCREENED_SCENARIO_SET_FNAME))) == sorted(pool)


def write_rule(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"id": "Rule 1", "rule": text}) + "\n", encoding="utf-8")


def test_a_run_without_natural_scenarios_scores_its_steps_on_the_accumulated_set_s_own_file(tmp_path):
    trainer = trainer_for(tmp_path)
    accumulated = tmp_path / "out" / "episode_1" / ACCUMULATED_SCENARIO_SET_FNAME
    assert trainer.natural is None and trainer._step_scenario_set(accumulated.parent, accumulated) == accumulated
    assert not accumulated.parent.exists()


# A run that continues one


NATURAL_CASES = {
    "the plain amender": PLAIN,
    "both agents in the REPL with notebooks, judging tools and screening": CASES[
        "both agents in the REPL with notebooks, judging tools and screening"],
}


@pytest.mark.usefixtures("fake_sandbox", "remove_source_after_copy")
@pytest.mark.parametrize("name", list(NATURAL_CASES))
def test_a_run_with_natural_scenarios_continued_asks_and_writes_what_one_run_straight_does(tmp_path, name):
    """Two episodes, then a run that continues them to four, against four at once, each step scored on its pool."""
    case = NATURAL_CASES[name]
    amender = {"natural_scenario_path": str(natural_file(tmp_path)), "dedupe_candidates": True}
    straight, taken_up = case.judges(), case.judges()
    whole = run(tmp_path / "straight", case.settings(4, ra=amender), straight)
    run(tmp_path / "first", case.settings(2, ra=amender), taken_up)
    continued = run(tmp_path / "continued", case.settings(4, ra=amender), taken_up, continue_from=tmp_path / "first")
    assert (continued.last_episode, continued.stopped_by, continued.reward) == (
        whole.last_episode, whole.stopped_by, whole.reward)
    assert (normalized_artifacts(tmp_path / "continued", tmp_path / "first")
            == normalized_artifacts(tmp_path / "straight"))
    assert (normalized_requests_by_judge(taken_up, tmp_path / "continued", tmp_path / "first")
            == normalized_requests_by_judge(straight, tmp_path / "straight"))
    assert recorded(tmp_path / "continued", RUN_END_FNAME) == recorded(tmp_path / "straight", RUN_END_FNAME)
    assert (recorded(tmp_path / "continued", NATURAL_SCENARIOS_FNAME)
            == recorded(tmp_path / "straight", NATURAL_SCENARIOS_FNAME))
    assert len(list((tmp_path / "continued").rglob(POOLED_SCENARIO_SET_FNAME))) == 5


@pytest.fixture(scope="module")
def finished_with_natural(tmp_path_factory) -> Dict[str, Path]:
    """A scripted run of two episodes with natural scenarios, and their file, which a test may change."""
    home = tmp_path_factory.mktemp("finished_natural")
    path = natural_file(home)
    run(home / "run", PLAIN.settings(2, ra={"natural_scenario_path": str(path)}), PLAIN.judges())
    return {"run": home / "run", "path": path}


def continuing(source: Path, path: Path | None):
    """The config of a run that continues `source` to four episodes with the natural scenarios at `path`."""
    return composed(source, ra={} if path is None else {"natural_scenario_path": str(path)})


def continued(source: Path, path: Path | None, out: Path):
    """What a run that continues `source` into `out` with the natural scenarios at `path` is told of it, as a run
    asks: the file read once by `check_run_inputs`, and the run compared by that reading."""
    config_given = continuing(source, path)
    inputs = check_run_inputs(config_given, RULES)
    return state_to_continue(source, config_given, weights_of(source), out, natural=inputs.natural,
                             shared=inputs.shared).state


def test_a_run_continues_one_that_scored_on_the_same_natural_scenarios(finished_with_natural, tmp_path):
    source, path = finished_with_natural["run"], finished_with_natural["path"]
    assert continued(source, path, tmp_path / "new").last_episode == 2 and not (tmp_path / "new").exists()
    refuse_other_natural_scenarios(source, NaturalScenarios.read(path))
    # the path only names a place: the same scenarios at another one are the run's own
    assert KEY in PLACE_KEYS
    assert continued(source, natural_file(tmp_path / "elsewhere"), tmp_path / "new").last_episode == 2


def test_a_continuation_is_refused_when_the_file_holds_other_scenarios_than_the_run_scored_on(
        finished_with_natural, tmp_path):
    """The same path, with a row more: the setting compares equal, and the file's digest does not."""
    source, path = finished_with_natural["run"], finished_with_natural["path"]
    before = path.read_bytes()
    try:
        write(path, [*NATURAL, given(112)])
        with pytest.raises(ValueError, match=re.escape(
                f"{KEY}={path} holds other scenarios (SHA-256 {sha256_file(path)}) than {source} scored on "
                f"(SHA-256 {recorded(source, NATURAL_SCENARIOS_FNAME)['sha256']})")):
            continued(source, path, tmp_path / "new")
        path.unlink()
        with pytest.raises(ValueError, match=re.escape(f"{KEY}={path}: the file cannot be read")):
            continued(source, path, tmp_path / "new")
    finally:
        path.write_bytes(before)
    assert not (tmp_path / "new").exists()


def test_a_continuation_is_refused_when_it_names_no_file_or_one_where_the_run_had_none_or_one_never_read(
        finished_with_natural, tmp_path):
    source, path = finished_with_natural["run"], finished_with_natural["path"]
    none_named = re.escape(f"{source} scored every rule-amendment step on the natural scenarios of {path} beside "
                           "its accumulated ones, and this run names none")
    with pytest.raises(ValueError, match=none_named):
        continued(source, None, tmp_path / "new")
    with pytest.raises(ValueError, match=none_named):
        refuse_other_natural_scenarios(source, None)
    with pytest.raises(ValueError, match="holds no record of natural scenarios .*its episodes were scored without"):
        refuse_other_natural_scenarios(tmp_path / "no_such_run", NaturalScenarios.read(path))
    # a config that names a file is compared by the reading the run will use, and by no other
    with pytest.raises(ValueError, match=re.escape(f"{KEY}={path} was not read for this check: hand in what "
                                                   "trainer.check_run_inputs returned for the run's config")):
        state_to_continue(source, continuing(source, path), weights_of(source), tmp_path / "new")
    assert not (tmp_path / "new").exists()


def test_a_run_s_record_of_its_natural_scenarios_that_holds_no_digest_is_refused(tmp_path):
    record = tmp_path / RUN_RECORD_DIR / NATURAL_SCENARIOS_FNAME
    record.parent.mkdir()
    for text in ("", "[]", json.dumps({"path": "natural.jsonl"})):
        record.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match="is damaged: it holds no record of the natural scenarios the run scored"):
            recorded_natural_scenarios(tmp_path)
