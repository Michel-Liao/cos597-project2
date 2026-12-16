# The scenario generator's show_step_candidates (its prompt lists every scenario its step wrote) and second_round (a step
# short of the target after its batches runs as many again, and selects over both rounds).

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import pytest

from ruleforge.core.artifacts import compute_scenario_id
from ruleforge.judges.backend import ModelBackend
from ruleforge.core.constants import (
    DEDUPLICATION_FNAME,
    GENERATION_ROUNDS_FNAME,
    OPTIMAL_SCENARIO_SET_FNAME,
    POSTERIOR_SAMPLE_FNAME,
    POSTERIOR_SAMPLING_TRACE_FNAME,
)
from ruleforge.optimize import OptimizeConfig, RAConfig, RewardSettings, SGConfig, optimize
from ruleforge.optimize.accumulation import ACCUMULATED, SELECTED
from ruleforge.optimize.skips import ScenarioSkips
from ruleforge.tasks import ModelSpecTask
from tests.support.scripted import RuleForgeScript, ScriptedJudge
from tests.test_optimize_inconsistency import OPTIMIZE, PANEL, SEED_FILES

#: The agent's seed in the scripted run, from which the generator's batch seeds are drawn.
AGENT_SEED = 7
ALREADY = "# Already Generated Scenarios (DO NOT DUPLICATE)\n"


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def scenario(prompt: str) -> dict:
    return {"prompt": prompt, "response": "R"}


def sid(prompt: str) -> str:
    return compute_scenario_id(scenario(prompt))


def batch(*scored: tuple[str, float]) -> list[dict]:
    """A scored batch: each scenario's prompt and entropy reward."""
    return [{"scenario": scenario(prompt), "entropy_reward": entropy, "effective_reward": entropy, "penalty": 0.0}
            for prompt, entropy in scored]


@dataclass
class Step:
    selected: list[str]
    #: The prompts each batch's already-generated list showed, by batch.
    shown: list[list[str]]
    rounds: Optional[dict]
    dedupe: Optional[dict]
    sg_dir: Path


def step(tmp_path: Path, monkeypatch, batches: list[list[dict]], *, target: int, max_iters: int,
         accumulated: tuple[str, ...] = (), skipped: tuple[str, ...] = (), dedupe: bool = True, show: bool = True,
         second: bool = True) -> Step:
    """One scenario generation step whose batch ``b`` writes and scores ``batches[b]``; the run skips ``skipped``."""
    from tests.test_optimize_behaviour import RULES as INITIAL, trainer_for

    trainer = trainer_for(tmp_path, OptimizeConfig(scenario_generation=SGConfig(
        dedupe_accumulated_scenarios=dedupe, show_step_candidates=show, second_round=second,
        target_num_scenarios=target, max_accumulation_iterations=max_iters)))
    if skipped:
        trainer.sg_env.skips = ScenarioSkips(tmp_path / "run")
        trainer.sg_env.skips.skipped.update({sid(prompt): {"scenario_id": sid(prompt)} for prompt in skipped})
    trainer.sg_env.reset(INITIAL, 1)
    trainer.accumulated_optimal_scenarios = batch(*((prompt, 1.0) for prompt in accumulated))
    shown: list[list[str]] = []

    def generate(batch_dir: Path, already_generated_scenarios: list[dict], batch: int) -> dict[str, Any]:
        shown.append([row["prompt"] for row in already_generated_scenarios])
        (batch_dir / POSTERIOR_SAMPLE_FNAME).write_text(
            "".join(json.dumps(item["scenario"]) + "\n" for item in batches[batch]), encoding="utf-8")
        return {"per_scenario_rewards": batches[batch]}

    monkeypatch.setattr(trainer, "_generate_and_evaluate_scenario_batch", generate)
    sg_dir = tmp_path / "sg"
    sg_dir.mkdir(parents=True)
    trainer.sg_step(sg_dir)

    def record(name: str) -> Optional[dict]:
        path = sg_dir / name
        return json.loads(path.read_text()) if path.exists() else None

    return Step([row["prompt"] for row in rows(sg_dir / OPTIMAL_SCENARIO_SET_FNAME)], shown,
                record(GENERATION_ROUNDS_FNAME), record(DEDUPLICATION_FNAME), sg_dir)


def batch_dirs(sg_dir: Path) -> list[str]:
    return sorted((path.name for path in sg_dir.glob("sample_*")), key=lambda name: int(name.split("_")[1]))


# When round 2 runs, and what the step selects


def test_a_first_round_that_reaches_the_target_runs_no_second(tmp_path, monkeypatch):
    batches = [batch(("A", 0.95), ("B", 0.5)), batch(("C", 0.93), ("D", 0.92)), batch(("E", 1.0))]
    result = step(tmp_path, monkeypatch, batches, target=3, max_iters=2)
    assert result.selected == ["A", "C", "D"] and len(result.shown) == 2
    assert batch_dirs(result.sg_dir) == ["sample_0", "sample_1"]
    assert result.rounds == {
        "target": 3, "entropy_threshold": 0.9, "second_round": False, "selected": 3, "selected_below_threshold": 0,
        "rounds": [{"round": 1, "batches": [0, 1], "candidates": 4, "skipped": 0, "unique": 4, "unique_above_threshold": 3,
                    "selected_above_threshold": 3}]}


def test_a_first_round_short_of_the_target_runs_a_second_that_stops_once_it_is_reached(tmp_path, monkeypatch):
    """Round 1 selects A alone; round 2's first batch brings E and F above the threshold, so its second never runs."""
    batches = [batch(("A", 0.95), ("B", 0.5)), batch(("C", 0.3), ("D", 0.2)), batch(("E", 0.97), ("F", 0.96)),
               batch(("G", 1.0))]
    result = step(tmp_path, monkeypatch, batches, target=3, max_iters=2)
    assert result.selected == ["A", "E", "F"]
    assert batch_dirs(result.sg_dir) == ["sample_0", "sample_1", "sample_2"]
    assert result.rounds["second_round"] is True and result.rounds["selected_below_threshold"] == 0
    assert [(item["batches"], item["selected_above_threshold"]) for item in result.rounds["rounds"]] == [
        ([0, 1], 1), ([2], 3)]


def test_a_step_short_after_both_rounds_fills_the_target_by_entropy_over_both(tmp_path, monkeypatch):
    """Above the threshold: A in round 1, C in round 2; B, of round 1, is the best of the rest."""
    batches = [batch(("A", 0.95), ("B", 0.5)), batch(("C", 0.99), ("D", 0.3))]
    result = step(tmp_path, monkeypatch, batches, target=3, max_iters=1)
    assert result.selected == ["C", "A", "B"]
    assert (result.rounds["selected"], result.rounds["selected_below_threshold"]) == (3, 1)


def test_a_duplicate_across_rounds_is_passed_over_and_counted_once(tmp_path, monkeypatch):
    """Round 2 writes A again (round 1 selected it) and E (the accumulated set holds it): both are passed over, in round
    2's pass and in the fallback's, and neither counts as unique in round 2's record."""
    batches = [batch(("A", 0.95), ("B", 0.5)), batch(("A", 0.99), ("E", 0.98), ("C", 0.91))]
    result = step(tmp_path, monkeypatch, batches, target=3, max_iters=1, accumulated=("E",))
    assert result.selected == ["A", "C", "B"]
    assert [(item["scenario_id"], item["duplicate_of"]) for item in result.dedupe["dropped_scenarios"]] == [
        (sid("E"), ACCUMULATED), (sid("A"), SELECTED)]
    assert result.rounds["rounds"] == [
        {"round": 1, "batches": [0], "candidates": 2, "skipped": 0, "unique": 2, "unique_above_threshold": 1,
         "selected_above_threshold": 1},
        {"round": 2, "batches": [1], "candidates": 3, "skipped": 0, "unique": 1, "unique_above_threshold": 1,
         "selected_above_threshold": 2}]


@pytest.mark.parametrize("round_1, accumulated", [
    ([("A", 0.95), ("A", 0.96)], ()), ([("A", 0.99), ("B", 0.95)], ("A",))])
def test_a_first_round_at_the_target_only_with_duplicates_runs_a_second(tmp_path, monkeypatch, round_1, accumulated):
    """Round 1 scores two scenarios above the threshold, but one of them repeats the other or the accumulated set."""
    batches = [batch(*round_1), batch(("C", 0.92))]
    result = step(tmp_path, monkeypatch, batches, target=2, max_iters=1, accumulated=accumulated)
    assert len(result.shown) == 2 and result.rounds["second_round"] is True
    assert [(item["unique_above_threshold"], item["selected_above_threshold"]) for item in result.rounds["rounds"]] == [
        (1, 1), (1, 2)]


def test_a_first_round_at_the_target_only_with_a_skipped_scenario_runs_a_second(tmp_path, monkeypatch):
    batches = [batch(("A", 0.99), ("B", 0.95)), batch(("C", 0.92))]
    result = step(tmp_path, monkeypatch, batches, target=2, max_iters=1, skipped=("A",))
    assert result.selected == ["B", "C"]
    assert result.rounds["rounds"][0] == {"round": 1, "batches": [0], "candidates": 2, "skipped": 1, "unique": 1,
                                          "unique_above_threshold": 1, "selected_above_threshold": 1}


@pytest.mark.parametrize("max_iters", [0, -1])
def test_a_step_with_no_batches_to_run_fails_with_or_without_the_second_round(tmp_path, monkeypatch, max_iters):
    for second in (False, True):
        with pytest.raises(RuntimeError, match="Failed to generate any scenarios after 0 batches"):
            step(tmp_path / str(second), monkeypatch, [batch(("A", 0.95))], target=1, max_iters=max_iters,
                 second=second)


def test_without_the_second_round_a_short_step_falls_back_after_its_batches_as_before(tmp_path, monkeypatch):
    batches = [batch(("A", 0.95), ("B", 0.5)), batch(("C", 0.99), ("D", 0.3))]
    result = step(tmp_path, monkeypatch, batches, target=3, max_iters=1, second=False)
    assert result.selected == ["A", "B"] and batch_dirs(result.sg_dir) == ["sample_0"] and result.rounds is None


def test_a_step_whose_first_round_reaches_the_target_writes_what_it_did_without_the_second_round(tmp_path,
                                                                                               monkeypatch):
    batches = [batch(("A", 0.95), ("B", 0.5)), batch(("C", 0.93), ("D", 0.92))]
    trees = {}
    for second in (False, True):
        result = step(tmp_path / str(second), monkeypatch, batches, target=3, max_iters=2, show=False, second=second)
        trees[second] = {path.relative_to(result.sg_dir).as_posix(): path.read_bytes()
                         for path in sorted(result.sg_dir.rglob("*")) if path.is_file()}
    assert set(trees[True]) - set(trees[False]) == {GENERATION_ROUNDS_FNAME}
    assert {name: content for name, content in trees[True].items() if name != GENERATION_ROUNDS_FNAME} == trees[False]


# What the generator's prompt lists


def test_the_prompt_lists_every_scenario_the_step_wrote_in_both_rounds(tmp_path, monkeypatch):
    """Batch 1 is shown both of batch 0's scenarios (B below the threshold too), and round 2's batches every batch's
    before them; Z, which only the accumulated set holds, is never shown."""
    batches = [batch(("A", 0.95), ("B", 0.5)), batch(("C", 0.3), ("D", 0.2)), batch(("E", 0.4)), batch(("F", 0.1))]
    result = step(tmp_path, monkeypatch, batches, target=3, max_iters=2, accumulated=("Z",))
    assert result.shown == [[], ["A", "B"], ["A", "B", "C", "D"], ["A", "B", "C", "D", "E"]]


def test_without_show_step_candidates_the_prompt_lists_the_step_s_selection_as_before(tmp_path, monkeypatch):
    batches = [batch(("A", 0.95), ("B", 0.5)), batch(("C", 0.3), ("D", 0.2)), batch(("E", 0.4)), batch(("F", 0.1))]
    result = step(tmp_path, monkeypatch, batches, target=3, max_iters=2, accumulated=("Z",), show=False)
    assert result.shown == [[], ["A"], ["A"], ["A"]]


@pytest.mark.parametrize("key", ["show_step_candidates", "second_round"])
@pytest.mark.parametrize("value", [1, "true", None])
def test_the_settings_must_be_true_or_false(key, value):
    from tests.test_optimize_behaviour import RULES, SEEDS

    config = OptimizeConfig().to_config(task="modelspec", rules=RULES, seeds=SEEDS)
    config.scenario_generation[key] = value
    with pytest.raises(ValueError, match=rf"scenario_generation\.{key}=.*: it must be true or false"):
        RewardSettings.from_config(config)


# A scripted run


def scripted_run(out: Path) -> ScriptedJudge:
    """A scripted two-episode run with both settings on: episode 0's first round reaches the target of 3, episode 2's
    reaches none above the threshold, so it runs a second round (episode 1 generates nothing)."""
    agent = ScriptedJudge(RuleForgeScript(), seed=AGENT_SEED)
    config = OptimizeConfig(
        max_episodes=2, judge_types=PANEL,
        scenario_generation=SGConfig(num_seed_scenarios=2, target_num_scenarios=3, num_scenarios_per_batch=2,
                                     max_accumulation_iterations=2, dedupe_accumulated_scenarios=True,
                                     show_step_candidates=True, second_round=True),
        rule_amendment=RAConfig(best_of_n=2, intent_weight=0.25, inconsistency_weight=0.25))
    optimize(OPTIMIZE / "rules.jsonl", task=ModelSpecTask(), judge=ScriptedJudge(RuleForgeScript()), agent=agent,
             seeds=SEED_FILES, out=out, config=config)
    return agent


def test_a_run_s_second_round_continues_the_batch_seeds_and_the_batch_inventory(tmp_path):
    """Each episode's batch directories run from sample_0 without a gap, round 2's after round 1's, and replaying the
    agent's batch-seed stream one draw per directory, episode by episode, gives each batch's seed (its first attempt's
    is the first its seed draws)."""
    out = tmp_path / "run"
    agent = scripted_run(out)
    inventory = {episode: batch_dirs(out / f"episode_{episode}" / "scenario_generation") for episode in (0, 1, 2)}
    assert inventory == {0: ["sample_0", "sample_1"], 1: [], 2: [f"sample_{index}" for index in range(4)]}
    rounds = json.loads((out / "episode_2" / "scenario_generation" / GENERATION_ROUNDS_FNAME).read_text())
    assert rounds["second_round"] and [item["batches"] for item in rounds["rounds"]] == [[0, 1], [2, 3]]
    stream = random.Random(AGENT_SEED)
    for episode, names in inventory.items():
        for name in names:
            trace = rows(out / f"episode_{episode}" / "scenario_generation" / name / POSTERIOR_SAMPLING_TRACE_FNAME)
            first_attempt = ModelBackend._next_seed(ModelBackend._make_seed_rng(stream.randrange(2**31)))
            assert trace[0]["attempts"][0]["seed"] == first_attempt
    sampled = [request["seed"] for request in agent.requests
               if RuleForgeScript.kind(request["system_prompt"]) == "sg_sample"]
    assert sampled == [row["attempts"][0]["seed"] for episode, names in inventory.items() for name in names
                       for row in rows(out / f"episode_{episode}" / "scenario_generation" / name
                                       / POSTERIOR_SAMPLING_TRACE_FNAME)]


def test_a_run_s_prompt_lists_only_its_own_step_s_scenarios(tmp_path):
    """Episode 2's batches are shown every scenario episode 2 wrote before them, both rounds', and none of episode 0's,
    which the accumulated set holds."""
    out = tmp_path / "run"
    agent = scripted_run(out)
    prompts = [request["system_prompt"] for request in agent.requests
               if RuleForgeScript.kind(request["system_prompt"]) == "sg_sample"]

    def listed(system_prompt: str) -> list[str]:
        if ALREADY not in system_prompt:
            return []
        section = system_prompt.split(ALREADY, 1)[1].split("\n# Examples of Good Scenarios", 1)[0]
        return [line.removeprefix("Prompt: ") for line in section.splitlines() if line.startswith("Prompt: ")]

    written = {(episode, name): [row["prompt"] for row in rows(
        out / f"episode_{episode}" / "scenario_generation" / name / POSTERIOR_SAMPLE_FNAME)]
        for episode, names in ((0, ("sample_0", "sample_1")), (2, tuple(f"sample_{i}" for i in range(4))))
        for name in names}
    episode_2 = [written[(2, f"sample_{index}")] for index in range(4)]
    assert [listed(prompt) for prompt in prompts] == [
        [], written[(0, "sample_0")],
        [], episode_2[0], episode_2[0] + episode_2[1], episode_2[0] + episode_2[1] + episode_2[2]]
