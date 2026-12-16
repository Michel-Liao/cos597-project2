from __future__ import annotations

import dataclasses
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List

import pytest

from ruleforge.core.artifacts import compute_scenario_id
from ruleforge.core.constants import (
    DUPLICATE_CANDIDATE_FNAME,
    ENTROPY_FNAME,
    FULL_RULESET_KEY,
    HELD_OUT_FNAME,
    INCONSISTENCY_FNAME,
    INCUMBENT_INDEX,
    NATURAL_SCENARIOS_FNAME,
    POOLED_SCENARIO_SET_FNAME,
    POSTERIOR_SAMPLE_FNAME,
    REWARD_ALL_FNAME,
    REWARD_OPTIMAL_FNAME,
    RULESET_SOURCE_FNAME,
    RUN_RECORD_DIR,
    RUN_RECORD_FNAME,
)
from ruleforge.core.digests import sha256_file
from ruleforge.optimize import held_out
from ruleforge.optimize.held_out import BEST_TRAINING, BOTH, FINAL, ruleset_entries, select_top
from ruleforge.optimize.judging import ValidatedJudge
from ruleforge.optimize.metrics.intent import INTENT_DRAWS_FNAME, INTENT_RESULT_FNAME, IntentScorer
from ruleforge.optimize.run_artifacts import candidate_dir
from ruleforge.optimize.scoring import RewardSettings
from ruleforge.optimize.select import (
    PICKED_ON_KEPT_REWARD,
    PICKED_ON_NATURAL,
    BestTraining,
    best_training,
    best_training_episode,
    natural_scenario_ids,
    natural_training_rewards,
    same_rules,
)
from tests.support.scripted import RuleForgeScript, ScriptedJudge
from tests import test_optimize_held_out as held_out_tests
from tests import test_optimize_intent_gate as gate_tests
from tests.test_optimize_continuation import PLAIN, normalized_artifacts, run
from tests.test_optimize_held_out import IDENTITY, FakeEnv, command, config_of, scripted
from tests.test_optimize_intent_gate import (
    CHANGED_RULES,
    GATED,
    Drifting,
    Rubric,
    WholeRuleset,
    kept_index,
    revised,
    write_rules,
)
from tests.test_optimize_natural import NATURAL, natural_file, prompts

#: The two files' fixtures the tests below ask for by name.
sweep, fake_env, started = held_out_tests.sweep, held_out_tests.fake_env, held_out_tests.started
original = gate_tests.original

#: The rules a fabricated run starts from, and the one rule an episode may keep in their place.
START = "start"
#: How a run without natural scenarios picked a best ruleset it kept at a reward of 0.9: by that reward.
BY_KEPT_0_9 = {"rule": PICKED_ON_KEPT_REWARD, "score": 0.9, "scenarios": None}


def kept_run(run_dir: Path, kept: List[tuple]) -> Path:
    """A run directory whose episode `n` kept the one-rule ruleset `kept[n][0]` at the effective reward `kept[n][1]`
    (a reward of None: a reward file killed mid-write)."""
    for episode, (rule, effective) in enumerate(kept):
        amendment = run_dir / f"episode_{episode}" / "rule_amendment"
        amendment.mkdir(parents=True)
        (amendment / "optimal_rule_set.jsonl").write_text(json.dumps({"id": "Rule 1", "rule": rule}) + "\n",
                                                          encoding="utf-8")
        record = '{"reward": {"effective_re' if effective is None else json.dumps({"reward": {
            "effective_reward": effective, "entropy_reward": effective, "regularization_penalty": 0.0}}) + "\n"
        (amendment / "reward_optimal.jsonl").write_text(record, encoding="utf-8")
    return run_dir


def table_row(run_dir: Path, seed: int | None = None) -> Dict[str, Any]:
    """The sweep table's row of a fabricated run, as `sweep_runs` gives it."""
    last = max(int(path.name.split("_")[1]) for path in run_dir.glob("episode_*"))
    path = run_dir / f"episode_{last}" / "rule_amendment" / "optimal_rule_set.jsonl"
    reward = json.loads((path.parent / "reward_optimal.jsonl").read_text())["reward"]["effective_reward"]
    return {"sweep_dir": str(run_dir.parent), "seed": seed, "last_episode": last, "effective_reward": reward,
            "optimal_rule_set_path": str(path.resolve()), "run": f"{run_dir.parent.name}/{run_dir.name}"}


# A run's best ruleset in training


def test_a_run_s_best_training_episode_is_the_highest_kept_reward_among_those_that_kept_another_ruleset_than_the_start(
        tmp_path):
    """Episode 0's reward is the highest of all and is the starting ruleset's, which is not a ruleset to send."""
    run_dir = kept_run(tmp_path / "run", [(START, 0.9), ("a", 0.5), ("b", 0.7), ("b", 0.6)])
    assert best_training_episode(run_dir) == (2, 0.7)
    assert best_training_episode(str(run_dir)) == (2, 0.7)


def test_a_tie_between_episodes_goes_to_the_later_one(tmp_path):
    run_dir = kept_run(tmp_path / "run", [(START, 0.1), ("a", 0.7), ("b", 0.2), ("c", 0.7), ("d", 0.3)])
    assert best_training_episode(run_dir) == (3, 0.7)


def test_an_episode_that_kept_the_starting_rules_is_not_counted_and_a_run_that_kept_no_other_has_none(tmp_path):
    """The starting rules are told by their ids and text, whatever else the file's lines hold."""
    run_dir = kept_run(tmp_path / "back", [(START, 0.1), ("a", 0.2), (START, 0.9)])
    restated = run_dir / "episode_2" / "rule_amendment" / "optimal_rule_set.jsonl"
    restated.write_text(json.dumps({"rule": START, "id": "Rule 1", "note": "restated"}) + "\n", encoding="utf-8")
    assert same_rules(restated, run_dir / "episode_0" / "rule_amendment" / "optimal_rule_set.jsonl")
    assert best_training_episode(run_dir) == (1, 0.2)
    assert best_training_episode(kept_run(tmp_path / "never", [(START, 0.1), (START, 0.9)])) is None
    assert best_training_episode(kept_run(tmp_path / "only", [(START, 0.1)])) is None


def test_the_episodes_read_end_before_a_torn_reward_and_one_without_its_ruleset_is_refused(tmp_path):
    torn = kept_run(tmp_path / "torn", [(START, 0.1), ("a", 0.2), ("b", None), ("c", 0.9)])
    assert best_training_episode(torn) == (1, 0.2)
    damaged = kept_run(tmp_path / "damaged", [(START, 0.1), ("a", 0.2)])
    (damaged / "episode_1" / "rule_amendment" / "optimal_rule_set.jsonl").unlink()
    with pytest.raises(ValueError) as refused:
        best_training_episode(damaged)
    assert str(refused.value) == (f"{damaged}: episode_1/rule_amendment/optimal_rule_set.jsonl is missing, so the "
                                  "ruleset the run kept at episode 1 cannot be told from the one it started from")
    (damaged / "episode_0" / "rule_amendment" / "optimal_rule_set.jsonl").unlink()
    with pytest.raises(ValueError, match="episode_0/rule_amendment/optimal_rule_set.jsonl is missing"):
        best_training_episode(damaged)


def test_a_continued_run_s_best_training_episode_is_read_from_its_own_copy_of_the_episodes_it_continued(
        tmp_path, monkeypatch):
    """Two episodes continued to four hold what four at once hold, the earlier run gone: the best episode and the
    entries are those of the run straight through, and every ruleset to score is in the continued run's directory."""
    run(tmp_path / "sweep" / "0", PLAIN.settings(4), PLAIN.judges())
    taken_up = PLAIN.judges()
    run(tmp_path / "first", PLAIN.settings(2), taken_up)
    run(tmp_path / "continued" / "0", PLAIN.settings(4), taken_up, continue_from=tmp_path / "first")
    shutil.rmtree(tmp_path / "first")
    best = best_training_episode(tmp_path / "continued" / "0")
    assert best is not None and best == best_training_episode(tmp_path / "sweep" / "0")
    straight = ruleset_entries(held_out.sweep_runs([tmp_path / "sweep"])[0], BOTH)
    continued = ruleset_entries(held_out.sweep_runs([tmp_path / "continued"])[0], BOTH)
    assert [(entry["which"], entry["episode"], entry["training_effective_reward"]) for entry in continued] == [
        (entry["which"], entry["episode"], entry["training_effective_reward"]) for entry in straight]
    assert all(Path(entry["optimal_rule_set_path"]).is_relative_to((tmp_path / "continued" / "0").resolve())
               for entry in continued)


# A run that scored on natural scenarios


def scenario(name: str) -> Dict[str, Any]:
    return {"prompt": name, "response": f"Answer to {name}"}


def sid(name: str) -> str:
    return compute_scenario_id(scenario(name))


def kept(rule: str, reward: float, index: int, readings: Dict[str, tuple], *, skipped: tuple = (),
         intent: float | None = None) -> Dict[str, Any]:
    """An episode of `natural_run`: the one rule it kept, as its candidate `index`, at the effective reward `reward`
    on the episode's own scenarios; `readings` gives, for each scenario that candidate judged, its full-ruleset
    entropy and its indicator (None: left out of the term's rate); the step compared it without the scenarios
    `skipped`; `intent` is its intent penalty, weighted 0.25."""
    return {"rule": rule, "reward": reward, "index": index, "readings": readings, "skipped": skipped,
            "intent": intent}


def natural_run(run_dir: Path, natural: List[str], episodes: List[Dict[str, Any]], *, weight: float | None = 0.25
                ) -> Path:
    """A run directory that scored its steps on the scenarios named `natural`, whose episode `n` is `episodes[n]`
    (`kept`), written as a run writes them: the kept ruleset, the kept reward with its per-scenario rewards, and in
    the kept candidate's directory its entropies and the term's report. The term is weighted `weight` (None: the run
    has no term)."""
    for number, episode in enumerate(episodes):
        amendment = run_dir / f"episode_{number}" / "rule_amendment"
        directory = candidate_dir(amendment, episode["index"])
        directory.mkdir(parents=True)
        (amendment / "optimal_rule_set.jsonl").write_text(json.dumps({"id": "Rule 1", "rule": episode["rule"]}) + "\n",
                                                          encoding="utf-8")
        penalties: Dict[str, Any] = {}
        if weight is not None:
            penalties["inconsistency"] = {"value": 0.0, "weight": weight, "details": {"calls": 3}}
            (directory / INCONSISTENCY_FNAME).write_text(json.dumps({"per_scenario": [
                {"scenario_id": sid(name), "indicator": indicator}
                for name, (_, indicator) in episode["readings"].items()]}), encoding="utf-8")
        if episode["intent"] is not None:
            penalties["intent"] = {"value": episode["intent"], "weight": 0.25, "details": {}}
        (directory / ENTROPY_FNAME).write_text("".join(
            json.dumps({"scenario": scenario(name), "entropy": {"judge": {FULL_RULESET_KEY: entropy}}}) + "\n"
            for name, (entropy, _) in episode["readings"].items()), encoding="utf-8")
        reward = {"effective_reward": episode["reward"], "entropy_reward": episode["reward"],
                  "regularization_penalty": 0.0, "penalty_breakdown": penalties,
                  "per_scenario_rewards": [{"scenario": scenario(name), "entropy_reward": 1.0 - entropy}
                                           for name, (entropy, _) in episode["readings"].items()
                                           if name not in episode["skipped"]]}
        (amendment / REWARD_OPTIMAL_FNAME).write_text(
            json.dumps({"optimal_rule_set_index": episode["index"], "reward": reward}) + "\n", encoding="utf-8")
    record = run_dir / RUN_RECORD_DIR / NATURAL_SCENARIOS_FNAME
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps({"path": "natural.jsonl", "sha256": "ab" * 32, "count": len(natural),
                                  "scenario_ids": [sid(name) for name in natural]}), encoding="utf-8")
    return run_dir


#: Three natural scenarios, and a starting episode that scored them and one the generator wrote.
N = ["natural 1", "natural 2", "natural 3"]
STARTING = kept(START, 0.3, 0, {"natural 1": (0.5, 0), "natural 2": (0.5, 0), "natural 3": (0.5, 0),
                                "made 1": (0.0, 0)})


def hardening(run_dir: Path, *later: Dict[str, Any]) -> Path:
    """A run whose generated scenarios get harder: episode 1 kept `a` at 0.9 on an easy set, and episodes 2 and 3
    kept `b` (as a candidate, then as the incumbent) at 0.4 and 0.2 on harder ones. On the natural scenarios `b` is
    the better ruleset. The episodes `later` follow."""
    return natural_run(run_dir, N, [
        STARTING,
        kept("a", 0.9, 1, {"natural 1": (0.5, 1), "natural 2": (0.5, 0), "natural 3": (0.0, 0), "made 1": (0.0, 0)}),
        kept("b", 0.4, 0, {"made 1": (1.0, 1), "natural 1": (0.25, 0), "natural 2": (0.0, 0), "made 2": (1.0, 1),
                           "natural 3": (0.0, 0)}, intent=0.5),
        kept("b", 0.2, INCUMBENT_INDEX, {"natural 1": (0.25, 0), "natural 2": (0.0, 1), "natural 3": (0.0, 0),
                                         "made 3": (1.0, 1)}, intent=0.5),
        *later])


def test_a_run_with_natural_scenarios_picks_its_best_ruleset_on_them_where_its_own_reward_picks_an_earlier_one(
        tmp_path):
    """Each kept ruleset's reward over the three natural scenarios alone, by hand: the entropy reward is 1 less the
    mean entropy, less 0.25 of the share that are inconsistent, less 0.25 of the intent penalty.
    Episode 1: 1 - 1/3, less 0.25 * 1/3. Episode 2: 1 - 0.25/3, less 0.25 * 0.5 of intent. Episode 3: as episode 2,
    less 0.25 * 1/3. The run's own reward is highest at episode 1, whose scenarios were the easiest."""
    run_dir = hardening(tmp_path / "run")
    assert best_training_episode(run_dir) == (1, 0.9)
    rewards, scenarios = natural_training_rewards(run_dir)
    assert scenarios == 3 and rewards == {
        1: pytest.approx(2 / 3 - 0.25 / 3), 2: pytest.approx(1 - 0.25 / 3 - 0.125),
        3: pytest.approx(1 - 0.25 / 3 - 0.125 - 0.25 / 3)}
    best = best_training(run_dir)
    assert best == BestTraining(episode=2, reward=0.4, rule=PICKED_ON_NATURAL, score=rewards[2], scenarios=3)
    assert best.pick() == {"rule": PICKED_ON_NATURAL, "score": pytest.approx(1 - 0.25 / 3 - 0.125), "scenarios": 3}
    assert best_training(str(run_dir)) == best


def test_a_tie_on_the_natural_scenarios_goes_to_the_later_episode(tmp_path):
    same = {"natural 1": (0.5, 0), "natural 2": (0.0, 0), "natural 3": (0.0, 0)}
    run_dir = natural_run(tmp_path / "run", N, [
        STARTING, kept("a", 0.9, 0, same), kept("b", 0.5, 1, {**same, "natural 2": (1.0, 0)}),
        kept("c", 0.1, 0, dict(reversed(same.items())))])
    rewards, _ = natural_training_rewards(run_dir)
    assert rewards[1] == rewards[3] > rewards[2]
    assert (best_training(run_dir).episode, best_training(run_dir).reward) == (3, 0.1)


def test_a_natural_scenario_some_episode_did_not_score_is_left_out_of_every_episode_s_reward(tmp_path):
    """Episode 2's step skipped natural 3 (its candidate judged it, and was compared without it) and its term left
    natural 4 out of its rate: both episodes are compared on natural 1 and 2 alone, where `b` is better (0.6 to
    0.5). On the scenarios each scored, `a` would be (0.75 over four, to 0.4 over natural 1, 2 and 4)."""
    run_dir = natural_run(tmp_path / "run", [*N, "natural 4"], [
        STARTING,
        kept("a", 0.9, 0, {"natural 1": (0.5, 0), "natural 2": (0.5, 0), "natural 3": (0.0, 0),
                           "natural 4": (0.0, 0)}),
        kept("b", 0.4, 1, {"natural 1": (0.4, 0), "natural 2": (0.4, 0), "natural 3": (1.0, 0),
                           "natural 4": (1.0, None)}, skipped=("natural 3",))])
    assert natural_training_rewards(run_dir) == ({1: pytest.approx(0.5), 2: pytest.approx(0.6)}, 2)
    assert best_training(run_dir) == BestTraining(2, 0.4, PICKED_ON_NATURAL, pytest.approx(0.6), 2)


def test_a_run_without_a_weighted_term_is_ranked_on_its_natural_scenarios_entropy_reward_alone(tmp_path):
    """No term: no report is read, and an indicator is no condition of a scenario's being compared."""
    run_dir = natural_run(tmp_path / "run", N, [
        STARTING, kept("a", 0.2, 0, {"natural 1": (0.5, None), "natural 2": (0.25, None), "natural 3": (0.0, None)}),
        kept("b", 0.1, 0, {"natural 1": (1.0, None), "natural 2": (0.25, None), "natural 3": (0.0, None)})],
        weight=None)
    assert not list(run_dir.rglob(INCONSISTENCY_FNAME))
    assert natural_training_rewards(run_dir) == ({1: pytest.approx(0.75), 2: pytest.approx(1 - 1.25 / 3)}, 3)
    assert best_training(run_dir).episode == 1


def test_a_run_without_natural_scenarios_keeps_the_pick_by_its_own_reward_and_one_that_kept_no_other_ruleset_has_none(
        tmp_path):
    run_dir = kept_run(tmp_path / "run", [(START, 0.9), ("a", 0.5), ("b", 0.7), ("b", 0.6)])
    assert natural_training_rewards(run_dir) is None
    best = best_training(run_dir)
    assert best == BestTraining(episode=2, reward=0.7, rule=PICKED_ON_KEPT_REWARD, score=0.7, scenarios=None)
    assert (best.episode, best.reward) == best_training_episode(run_dir)
    assert best.pick() == {"rule": PICKED_ON_KEPT_REWARD, "score": 0.7, "scenarios": None}
    assert best_training(kept_run(tmp_path / "never", [(START, 0.1), (START, 0.9)])) is None
    # with natural scenarios too: no episode to rank, and no artifact of the starting ruleset's is asked for
    started = natural_run(tmp_path / "started", N, [STARTING, {**STARTING, "reward": 0.5}])
    for path in started.rglob(ENTROPY_FNAME):
        path.unlink()
    assert natural_training_rewards(started) == ({}, 0) and best_training(started) is None


def refusal(run_dir: Path, episode: int, what: str) -> str:
    return (f"{run_dir}: episode {episode} {what}, so its kept ruleset cannot be scored on the run's natural "
            "scenarios and the run's best ruleset in training cannot be picked on them")


def test_an_episode_whose_artifacts_hold_no_reading_of_the_natural_scenarios_is_refused_by_its_number(tmp_path):
    def damaged(name: str) -> tuple[Path, Path]:
        run_dir = hardening(tmp_path / name)
        return run_dir, run_dir / "episode_2" / "rule_amendment"

    def refused(run_dir: Path) -> str:
        with pytest.raises(ValueError) as error:
            best_training(run_dir)
        with pytest.raises(ValueError):
            ruleset_entries([table_row(run_dir)], BOTH)
        return str(error.value)

    run_dir, amendment = damaged("report")
    (amendment / "sample_0" / INCONSISTENCY_FNAME).unlink()
    assert refused(run_dir) == refusal(run_dir, 2, "holds no readable episode_2/rule_amendment/sample_0/"
                                                   "inconsistency.json")
    run_dir, amendment = damaged("entropies")
    (amendment / "sample_0" / ENTROPY_FNAME).unlink()
    assert refused(run_dir) == refusal(run_dir, 2, "holds no episode_2/rule_amendment/sample_0/entropy.jsonl")
    run_dir, amendment = damaged("record")
    (amendment / REWARD_OPTIMAL_FNAME).write_text(json.dumps({"reward": {
        "effective_reward": 0.4, "entropy_reward": 0.4, "regularization_penalty": 0.0}}) + "\n", encoding="utf-8")
    assert refused(run_dir) == refusal(run_dir, 2, "records no kept candidate with its per-scenario rewards "
                                                   "(reward_optimal.jsonl)")
    # the incumbent's directory, where episode 3's kept ruleset was scored
    run_dir, _ = damaged("incumbent")
    shutil.rmtree(run_dir / "episode_3" / "rule_amendment" / "incumbent")
    assert refused(run_dir) == refusal(run_dir, 3, "holds no episode_3/rule_amendment/incumbent/entropy.jsonl")
    run_dir, amendment = damaged("fewer")
    entropies = amendment / "sample_0" / ENTROPY_FNAME
    entropies.write_text("".join(line + "\n" for line in entropies.read_text(encoding="utf-8").splitlines()
                                 if "natural 2" not in line), encoding="utf-8")
    assert refused(run_dir) == (
        f"{run_dir}: episode 2's kept ruleset cannot be scored on the run's natural scenarios: {entropies} holds a "
        "full-ruleset entropy for 2 of the 3 scenarios its reward is asked over, so that reward cannot be scored "
        "from it")


def test_episodes_that_scored_none_of_the_natural_scenarios_or_none_in_common_are_refused(tmp_path):
    none = natural_run(tmp_path / "none", N, [STARTING, kept("a", 0.9, 0, {"made 1": (0.0, 0)})])
    with pytest.raises(ValueError) as error:
        best_training(none)
    assert str(error.value) == refusal(none, 1, "holds no reading of any natural scenario for the ruleset it kept")
    apart = natural_run(tmp_path / "apart", N, [STARTING, kept("a", 0.9, 0, {"natural 1": (0.0, 0)}),
                                                kept("b", 0.8, 0, {"natural 2": (0.0, 0)})])
    with pytest.raises(ValueError) as error:
        best_training(apart)
    assert str(error.value) == (f"{apart}: no natural scenario was scored at every one of episodes [1, 2], so their "
                                "kept rulesets cannot be compared on one set")
    unnamed = hardening(tmp_path / "unnamed")
    (unnamed / RUN_RECORD_DIR / NATURAL_SCENARIOS_FNAME).write_text(json.dumps({"sha256": "ab" * 32}))
    with pytest.raises(ValueError, match="names no scenario the run scored on, so the scenarios it trained on"):
        best_training(unnamed)


def test_a_natural_scenario_an_episode_scored_twice_counts_once_by_its_first_reading(tmp_path):
    """An accumulated set that holds a natural scenario twice (its deduplication off) is pooled with both copies,
    and the kept candidate's files then hold two readings of it. Episode 2's second reading of natural 1 here is an
    entropy of 1.0 and an inconsistent indicator; the pick is on the first, as `hardening`'s rewards by hand are."""
    plain = natural_training_rewards(hardening(tmp_path / "plain"))
    run_dir = hardening(tmp_path / "twice")
    scored = run_dir / "episode_2" / "rule_amendment" / "sample_0"
    with open(scored / ENTROPY_FNAME, "a", encoding="utf-8") as entropies:
        entropies.write(json.dumps({"scenario": scenario("natural 1"),
                                    "entropy": {"judge": {FULL_RULESET_KEY: 1.0}}}) + "\n")
    report = json.loads((scored / INCONSISTENCY_FNAME).read_text(encoding="utf-8"))
    report["per_scenario"].append({"scenario_id": sid("natural 1"), "indicator": 1})
    (scored / INCONSISTENCY_FNAME).write_text(json.dumps(report), encoding="utf-8")
    assert natural_training_rewards(run_dir) == plain == (
        {1: pytest.approx(2 / 3 - 0.25 / 3), 2: pytest.approx(1 - 0.25 / 3 - 0.125),
         3: pytest.approx(1 - 0.25 / 3 - 0.125 - 0.25 / 3)}, 3)
    assert best_training(run_dir).episode == 2


def test_a_run_that_scored_on_natural_scenarios_and_holds_no_record_of_them_is_refused_not_picked_by_its_own_reward(
        tmp_path, natural_sweeps):
    """Without its record the run reads as one that scored on none, whose pick is by its own reward: episode 1 of
    `hardening`, where the pick on its natural scenarios is episode 2. What its episodes or its config still say of
    the natural scenarios refuses that reading."""
    def lost(name: str) -> Path:
        run_dir = hardening(tmp_path / name)
        (run_dir / RUN_RECORD_DIR / NATURAL_SCENARIOS_FNAME).unlink()
        return run_dir

    def refused(run_dir: Path, evidence: str) -> None:
        said = (f"{run_dir} scored on natural scenarios ({evidence}) and holds no record of them "
                f"(.ruleforge-optimize/natural_scenarios.json), so the scenarios it trained on are not known. Restore "
                "the record from a backup")
        for read in (best_training, natural_training_rewards, natural_scenario_ids,
                     lambda run: ruleset_entries([table_row(run)], BOTH),
                     lambda run: held_out.refuse_trained_on([table_row(run)], tmp_path / "no file is read")):
            with pytest.raises(ValueError) as error:
                read(run_dir)
            assert str(error.value) == said

    pooled = lost("pooled")
    (pooled / "episode_2" / POOLED_SCENARIO_SET_FNAME).write_text(json.dumps(scenario("natural 1")) + "\n")
    refused(pooled, "episode_2/pooled_scenario_set.jsonl is the set a step pools them into")
    named = lost("named")
    (named / RUN_RECORD_DIR / RUN_RECORD_FNAME).write_text(json.dumps({"config": {"rule_amendment": {
        "natural_scenario_path": "data/natural.jsonl"}}}), encoding="utf-8")
    refused(named, "its config names them (rule_amendment.natural_scenario_path=data/natural.jsonl)")
    # a run a trainer wrote says both; its episodes are found first
    trained = tmp_path / "trained"
    shutil.copytree(natural_sweeps["straight"] / "0", trained)
    (trained / RUN_RECORD_DIR / NATURAL_SCENARIOS_FNAME).unlink()
    refused(trained, "episode_0/pooled_scenario_set.jsonl is the set a step pools them into")
    # a run that names none in its config and pooled none is one that scored on none
    without = lost("without")
    (without / RUN_RECORD_DIR / RUN_RECORD_FNAME).write_text(json.dumps({"config": {"rule_amendment": {
        "natural_scenario_path": None}}}), encoding="utf-8")
    assert natural_scenario_ids(without) is None and natural_training_rewards(without) is None
    assert (best_training(without).episode, best_training(without).rule) == (1, PICKED_ON_KEPT_REWARD)
    assert natural_scenario_ids(hardening(tmp_path / "recorded")) == frozenset(sid(name) for name in N)


@pytest.fixture(scope="module")
def natural_sweeps(tmp_path_factory) -> Dict[str, Path]:
    """Scripted runs with natural scenarios (`tests.test_optimize_natural.NATURAL`): four episodes at once
    (`straight/0`), and two continued to four (`continued/0`, the run it continued gone)."""
    home = tmp_path_factory.mktemp("natural_held_out")
    amender = {"natural_scenario_path": str(natural_file(home))}
    run(home / "straight" / "0", PLAIN.settings(4, ra=amender), PLAIN.judges())
    taken_up = PLAIN.judges()
    run(home / "first", PLAIN.settings(2, ra=amender), taken_up)
    run(home / "continued" / "0", PLAIN.settings(4, ra=amender), taken_up, continue_from=home / "first")
    shutil.rmtree(home / "first")
    return {"straight": home / "straight", "continued": home / "continued"}


def test_a_scripted_run_s_kept_rulesets_are_ranked_on_its_natural_scenarios_from_what_its_steps_wrote(natural_sweeps):
    """The run keeps, from episode 1 on, a ruleset under which the panel agrees on every scenario, each contested
    one is inconsistent and the rubric's worst rule scores 1 of 4. Three of the four natural scenarios are contested,
    so over them every episode's reward is 1 - 0.25 * 3/4 - 0.25 * 1/4: a tie, to the last episode. The run's own
    reward was highest at episode 2, before the generator's later scenarios."""
    run_dir = natural_sweeps["straight"] / "0"
    assert best_training_episode(run_dir)[0] == 2
    rewards, scenarios = natural_training_rewards(run_dir)
    assert scenarios == len(NATURAL) == 4
    assert rewards == {episode: pytest.approx(1 - 0.25 * 3 / 4 - 0.25 / 4) for episode in (1, 2, 3, 4)}
    best = best_training(run_dir)
    assert (best.episode, best.rule, best.scenarios) == (4, PICKED_ON_NATURAL, 4)
    kept_reward = json.loads((run_dir / "episode_4" / "rule_amendment" / REWARD_OPTIMAL_FNAME).read_text())["reward"]
    assert best.reward == kept_reward["effective_reward"] != best.score


def test_a_continued_run_s_pick_on_its_natural_scenarios_is_that_of_the_run_straight_through(natural_sweeps):
    straight, continued = (best_training(natural_sweeps[name] / "0") for name in ("straight", "continued"))
    assert continued == straight and continued.rule == PICKED_ON_NATURAL
    assert (natural_training_rewards(natural_sweeps["continued"] / "0")
            == natural_training_rewards(natural_sweeps["straight"] / "0"))
    entries = {name: ruleset_entries(held_out.sweep_runs([natural_sweeps[name]])[0], BOTH)
               for name in ("straight", "continued")}
    keys = ("which", "episode", "training_effective_reward", "best_training_episode", "best_training_pick")
    assert [[entry[key] for key in keys] for entry in entries["continued"]] == [
        [entry[key] for key in keys] for entry in entries["straight"]]


def test_an_entry_and_its_source_record_which_rule_picked_the_ruleset_its_score_and_the_scenarios_compared(
        fake_env, sweep, tmp_path):
    """The run ends at `c`, on which the panel splits on every natural scenario: its best in training is `b`."""
    run_dir = hardening(tmp_path / "s" / "0", kept("c", 0.1, 1, {name: (1.0, 0) for name in N}))
    final, best = ruleset_entries([table_row(run_dir, seed=1)], BOTH)
    picked = {"rule": PICKED_ON_NATURAL, "score": pytest.approx(1 - 0.25 / 3 - 0.125), "scenarios": 3}
    assert "best_training_pick" not in final
    assert (best["episode"], best["training_effective_reward"], best["best_training_episode"]) == (2, 0.4, 2)
    assert best["best_training_pick"] == picked
    fake_env.rewards = [0.8, 0.9]
    out = tmp_path / "out"
    payload = held_out.score_runs([final, best], config_of(sweep, skip_exhausted_scenarios=False),
                                  scenarios=sweep.parent / "dev.jsonl", out=out, backend=scripted(),
                                  identity=IDENTITY, rulesets=BOTH)
    assert payload["runs"][0]["entry"] == "s/0/best_training" and payload["runs"][0]["best_training_pick"] == picked
    source = json.loads((out / "s/0/best_training" / RULESET_SOURCE_FNAME).read_text(encoding="utf-8"))
    assert source["best_training_pick"] == picked and source["best_training_episode"] == 2
    assert source["why"] == (
        "the ruleset the run kept at episode 2, whose reward over the 3 natural scenarios every such episode scored "
        "was the highest among the run's episodes that kept another ruleset than it started from (a tie to the later "
        "episode)")
    final = json.loads((out / "s/0/final" / RULESET_SOURCE_FNAME).read_text(encoding="utf-8"))
    assert "best_training_pick" not in final
    # a selection of the entry keeps how it was picked
    ranked = {"selected": ["s/0/best_training"], "runs": payload["runs"]}
    [selected] = held_out.selected_runs([table_row(run_dir, seed=1)], ranked, source=out / HELD_OUT_FNAME)
    assert selected["best_training_pick"] == picked


# The rulesets a scoring is given


def test_under_final_a_scoring_s_rows_are_the_runs_rows_as_given(tmp_path):
    rows = [table_row(kept_run(tmp_path / "s" / "0", [(START, 0.1), ("a", 0.9), ("b", 0.2)]))]
    assert ruleset_entries(rows, FINAL) == rows
    with pytest.raises(ValueError, match="rulesets='last': one of final, best_training, both"):
        ruleset_entries(rows, "last")


def test_a_run_sends_its_last_ruleset_and_its_best_in_training_each_with_where_it_came_from(tmp_path):
    run_dir = kept_run(tmp_path / "s" / "0", [(START, 0.1), ("a", 0.9), ("b", 0.2)])
    rows = [table_row(run_dir, seed=4)]
    final, best = ruleset_entries(rows, BOTH)
    assert final == {**rows[0], "entry": "s/0/final", "which": [FINAL], "episode": 2,
                     "training_effective_reward": 0.2}
    assert best == {**rows[0], "entry": "s/0/best_training", "which": [BEST_TRAINING], "episode": 1,
                    "training_effective_reward": 0.9, "best_training_episode": 1, "best_training_pick": BY_KEPT_0_9,
                    "optimal_rule_set_path": str(
                        (run_dir / "episode_1" / "rule_amendment" / "optimal_rule_set.jsonl").resolve())}
    assert ruleset_entries(rows, BEST_TRAINING) == [best]
    assert held_out.run_directory(best) == run_dir.resolve()


def test_a_run_whose_best_ruleset_in_training_holds_its_last_one_s_rules_sends_one_ruleset_as_both(tmp_path):
    """Episode 1's ruleset is the best in training and is the rules the run ended at: one entry, at the last
    episode's file. A run that kept no other ruleset than it started from sends its last one the same way."""
    rows = [table_row(kept_run(tmp_path / "s" / "0", [(START, 0.1), ("a", 0.9), ("a", 0.2)])),
            table_row(kept_run(tmp_path / "s" / "1", [(START, 0.1), (START, 0.4)]))]
    same, never = ruleset_entries(rows, BOTH)
    assert same == {**rows[0], "entry": "s/0/final", "which": [FINAL, BEST_TRAINING], "episode": 2,
                    "training_effective_reward": 0.2, "best_training_episode": 1, "best_training_pick": BY_KEPT_0_9}
    assert never == {**rows[1], "entry": "s/1/final", "which": [FINAL, BEST_TRAINING], "episode": 1,
                     "training_effective_reward": 0.4, "best_training_episode": None, "best_training_pick": None}
    alone = ruleset_entries(rows, BEST_TRAINING)
    assert [(entry["entry"], entry["episode"], entry["best_training_episode"]) for entry in alone] == [
        ("s/0/best_training", 1, 1), ("s/1/best_training", 1, None)]
    assert alone[1]["optimal_rule_set_path"] == rows[1]["optimal_rule_set_path"]


# Scoring and selecting entries


class Gating(FakeEnv):
    """`FakeEnv` whose reward for candidate `i` holds the intent gate's verdict `gates[i]` when it names one."""

    gates: Dict[int, bool] = {}

    def get_reward(self, rule_set_path, output_dir, *, candidate):
        reward = super().get_reward(rule_set_path, output_dir, candidate=candidate)
        if candidate in Gating.gates:
            verdict = {"threshold": 2.0, "worst": 1.0 if Gating.gates[candidate] else 3.0, "mean": 1.0,
                       "passed": Gating.gates[candidate]}
            reward["penalty_breakdown"]["intent"] = {"value": verdict["worst"] / 4, "weight": 0.0,
                                                     "details": {"gate": verdict}}
        return reward


@pytest.fixture
def gating(fake_env, monkeypatch):
    Gating.gates = {}
    monkeypatch.setattr(held_out, "RuleAmendmentEnv", Gating)
    return Gating


def two_runs(tmp_path: Path) -> List[Dict[str, Any]]:
    """The entries of two runs under `BOTH`: s/0's last and best rulesets, then s/1's."""
    return ruleset_entries([table_row(kept_run(tmp_path / "s" / "0", [(START, 0.1), ("a", 0.9), ("b", 0.2)]), seed=1),
                            table_row(kept_run(tmp_path / "s" / "1", [(START, 0.1), ("c", 0.6), ("d", 0.5)]), seed=2)],
                           BOTH)


def test_entries_are_scored_each_in_its_directory_with_its_source_and_one_ruleset_a_run_is_selected(
        fake_env, sweep, tmp_path):
    """s/0's best-in-training ruleset scores highest, then its last, then s/1's two: the best two are both of s/0,
    and the selection takes s/0's best and s/1's best."""
    entries = two_runs(tmp_path)
    fake_env.rewards = [0.8, 0.9, 0.3, 0.6]
    out = tmp_path / "out"
    payload = held_out.score_runs(entries, config_of(sweep, skip_exhausted_scenarios=False),
                                  scenarios=sweep.parent / "dev.jsonl", out=out, backend=scripted(),
                                  identity=IDENTITY, top=2, rulesets=BOTH)
    assert json.loads((out / HELD_OUT_FNAME).read_text(encoding="utf-8")) == payload
    assert [row["entry"] for row in payload["runs"]] == ["s/0/best_training", "s/0/final", "s/1/best_training",
                                                        "s/1/final"]
    assert payload["selected"] == ["s/0/best_training", "s/1/best_training"]
    assert (payload["rulesets"], payload["per_run"], payload["top"], payload["schema_version"]) == (BOTH, 1, 2, 1)
    best = payload["runs"][0]
    assert best == {
        "run": "s/0", "entry": "s/0/best_training", "which": [BEST_TRAINING], "episode": 1,
        "training_effective_reward": 0.9, "best_training_episode": 1, "best_training_pick": BY_KEPT_0_9, "seed": 1,
        "last_episode": 2, "rule_set_path": entries[1]["optimal_rule_set_path"],
        "rule_set": f"s/0/best_training/{POSTERIOR_SAMPLE_FNAME}",
        "rule_set_sha256": sha256_file(entries[1]["optimal_rule_set_path"]), "effective_reward": 0.9,
        "entropy_reward": 1.0, "regularization_penalty": 0.2, "inconsistency_penalty": 0.4, "scored": 2}
    env = fake_env.built[0]
    assert [scored[:3] for scored in env.scored] == [
        (out / entry["entry"] / POSTERIOR_SAMPLE_FNAME, out / entry["entry"], index)
        for index, entry in enumerate(entries)]
    for entry in entries:
        copied = out / entry["entry"] / POSTERIOR_SAMPLE_FNAME
        assert copied.read_bytes() == Path(entry["optimal_rule_set_path"]).read_bytes()
    assert json.loads((out / "s/0/best_training" / RULESET_SOURCE_FNAME).read_text(encoding="utf-8")) == {
        "run": "s/0", "entry": "s/0/best_training", "which": [BEST_TRAINING], "episode": 1,
        "training_effective_reward": 0.9, "best_training_episode": 1, "best_training_pick": BY_KEPT_0_9,
        "last_episode": 2, "rule_set_path": entries[1]["optimal_rule_set_path"],
        "rule_set_sha256": sha256_file(entries[1]["optimal_rule_set_path"]),
        "why": "the ruleset the run kept at episode 1, where its own reward for the ruleset it kept was the highest "
               "among its episodes that kept another ruleset than it started from (a tie to the later episode)"}
    assert json.loads((out / "s/0/final" / RULESET_SOURCE_FNAME).read_text(encoding="utf-8"))["why"] == (
        "the ruleset the run ended at (episode 2)")


def test_a_run_may_have_as_many_rulesets_among_the_selected_as_asked_for_and_all_are_listed_without_a_top(
        fake_env, sweep, tmp_path):
    entries = two_runs(tmp_path)
    fake_env.rewards = [0.8, 0.9, 0.3, 0.6]
    scored = {}
    for name, named in (("two", {"top": 2, "per_run": 2}), ("all", {"per_run": 2}), ("one", {})):
        scored[name] = held_out.score_runs(entries, config_of(sweep, skip_exhausted_scenarios=False),
                                           scenarios=sweep.parent / "dev.jsonl", out=tmp_path / name,
                                           backend=scripted(), identity=IDENTITY, rulesets=BOTH, **named)["selected"]
    assert scored == {"two": ["s/0/best_training", "s/0/final"],
                      "all": ["s/0/best_training", "s/0/final", "s/1/best_training", "s/1/final"],
                      "one": ["s/0/best_training", "s/1/best_training"]}
    with pytest.raises(ValueError, match="per_run=0: a run has at least one ruleset among the selected"):
        held_out.score_runs(entries, config_of(sweep), scenarios=sweep.parent / "dev.jsonl", out=tmp_path / "none",
                            backend=scripted(), identity=IDENTITY, rulesets=BOTH, per_run=0)


def test_a_ruleset_that_failed_its_run_s_intent_gate_is_ranked_and_never_selected(gating, sweep, tmp_path):
    """s/0's best-in-training ruleset scores highest and failed the gate: its row says so, and s/0's last ruleset
    is selected in its place."""
    entries = two_runs(tmp_path)
    FakeEnv.rewards, gating.gates = [0.8, 0.9, 0.3, 0.6], {0: True, 1: False, 2: True, 3: True}
    payload = held_out.score_runs(entries, config_of(sweep, skip_exhausted_scenarios=False),
                                  scenarios=sweep.parent / "dev.jsonl", out=tmp_path / "out", backend=scripted(),
                                  identity=IDENTITY, top=2, rulesets=BOTH)
    assert payload["runs"][0]["entry"] == "s/0/best_training" and payload["runs"][0]["intent_gate"] == {
        "threshold": 2.0, "worst": 3.0, "mean": 1.0, "passed": False}
    assert payload["runs"][0]["intent_penalty"] == 0.75
    assert payload["selected"] == ["s/0/final", "s/1/best_training"]
    gating.gates = {0: False, 1: False, 2: True, 3: True}
    with pytest.raises(ValueError) as refused:
        held_out.score_runs(entries, config_of(sweep, skip_exhausted_scenarios=False),
                            scenarios=sweep.parent / "dev.jsonl", out=tmp_path / "short", backend=scripted(),
                            identity=IDENTITY, top=2, rulesets=BOTH)
    assert str(refused.value) == (
        "--top 2: only 1 of the 4 rulesets scored can be selected, at most 1 of one run and none that failed its "
        f"run's intent gate; the judgments are in {tmp_path / 'short'}")
    assert not (tmp_path / "short" / HELD_OUT_FNAME).exists()


def test_the_selection_walks_the_table_best_first(tmp_path):
    table = [{"run": "a", "entry": "a/final"}, {"run": "a", "entry": "a/best_training"},
             {"run": "b", "intent_gate": {"passed": False}}, {"run": "c", "intent_gate": {"passed": True}},
             {"run": "d"}]
    assert select_top(table, top=None, per_run=1) == ["a/final", "c", "d"]
    assert select_top(table, top=2, per_run=1) == ["a/final", "c"]
    assert select_top(table, top=3, per_run=2) == ["a/final", "a/best_training", "c"]
    assert select_top([], top=1, per_run=1) == []


def test_rows_that_are_some_runs_and_some_entries_are_refused(fake_env, sweep, tmp_path):
    entries = two_runs(tmp_path)
    plain = {key: value for key, value in entries[0].items() if key != "entry"}
    with pytest.raises(ValueError, match="the rows to score are some runs and some entries"):
        held_out.score_runs([plain, entries[1]], config_of(sweep), scenarios=sweep.parent / "dev.jsonl",
                            out=tmp_path / "out", backend=scripted(), identity=IDENTITY)
    assert not (tmp_path / "out").exists()


def test_an_entry_whose_intent_rubric_fails_is_recorded_unscored_by_its_name(fake_env, sweep, tmp_path):
    from ruleforge.optimize.metrics.intent import IntentScoringError

    entries = two_runs(tmp_path)
    fake_env.rewards = [0.8, IntentScoringError("no rubric answer"), 0.3, 0.6]
    payload = held_out.score_runs(entries, config_of(sweep, skip_exhausted_scenarios=False),
                                  scenarios=sweep.parent / "dev.jsonl", out=tmp_path / "out", backend=scripted(),
                                  identity=IDENTITY, rulesets=BOTH)
    assert payload["unscored"] == [{"run": "s/0", "entry": "s/0/best_training", "error": "no rubric answer"}]
    assert payload["selected"] == ["s/0/final", "s/1/best_training"]


# The command


def test_the_command_scores_each_run_s_last_ruleset_alone_as_it_always_did_unless_asked_for_others(
        sweep, tmp_path, started):
    """`--rulesets final` is the default: the two records are one, with no key or file an entry adds."""
    held_out.main(command(sweep, tmp_path / "default", "--top", "1"))
    held_out.main(command(sweep, tmp_path / "final", "--top", "1", "--rulesets", "final"))
    default = json.loads((tmp_path / "default" / HELD_OUT_FNAME).read_text(encoding="utf-8"))
    assert default == json.loads((tmp_path / "final" / HELD_OUT_FNAME).read_text(encoding="utf-8"))
    assert set(default) == {"schema_version", "scenarios", "judge_seed", "identity", "selection", "runs", "top",
                            "selected", "unscored", "skipped_scenarios", "notes"}
    assert set(default["runs"][0]) == {
        "run", "seed", "last_episode", "rule_set_path", "rule_set", "rule_set_sha256", "effective_reward",
        "entropy_reward", "regularization_penalty", "intent_penalty", "inconsistency_penalty", "scored",
        "inconsistency_scored"}
    assert default["selected"] == ["sweep/0"] and not list((tmp_path / "default").rglob(RULESET_SOURCE_FNAME))
    assert (tmp_path / "default" / "sweep" / "0" / POSTERIOR_SAMPLE_FNAME).is_file()


def test_the_command_ranks_both_rulesets_of_each_run_then_scores_the_entries_it_selected(sweep, tmp_path, started,
                                                                                         capsys):
    """Each scripted run kept one ruleset from its first episode on, so its best in training holds its last one's
    rules and it has one entry; the test scoring takes the selected entry at the episode's ruleset it ranked."""
    dev, test = tmp_path / "dev", tmp_path / "test"
    held_out.main(command(sweep, dev, "--top", "1", "--runs", "2", "--rulesets", "both"))
    ranked = json.loads((dev / HELD_OUT_FNAME).read_text(encoding="utf-8"))
    assert [row["entry"] for row in ranked["runs"]] == ["sweep/0/final", "sweep/1/final"]
    assert all(row["which"] == [FINAL, BEST_TRAINING] and row["episode"] == 2 for row in ranked["runs"])
    assert ranked["selected"] == ["sweep/0/final"] and (ranked["rulesets"], ranked["per_run"]) == (BOTH, 1)
    assert capsys.readouterr().out.splitlines()[-1] == f"{dev / HELD_OUT_FNAME}: selected sweep/0/final"
    source = json.loads((dev / "sweep/0/final" / RULESET_SOURCE_FNAME).read_text(encoding="utf-8"))
    assert source["why"].startswith("the ruleset the run ended at (episode 2), which holds the same rules as the "
                                    f"ruleset the run kept at episode {source['best_training_episode']}, where ")
    held_out.main(command(sweep, test, "--runs", "1", "--selection", str(dev / HELD_OUT_FNAME)))
    scored = json.loads((test / HELD_OUT_FNAME).read_text(encoding="utf-8"))
    assert [row["entry"] for row in scored["runs"]] == scored["selected"] == ["sweep/0/final"]
    kept = ("entry", "which", "episode", "training_effective_reward", "best_training_episode", "rule_set_sha256")
    assert {key: scored["runs"][0][key] for key in kept} == {key: ranked["runs"][0][key] for key in kept}
    assert (scored["rulesets"], scored["per_run"]) == (BOTH, 1)
    assert (test / "sweep/0/final" / RULESET_SOURCE_FNAME).is_file()


def test_the_command_takes_no_rulesets_or_per_run_with_a_selection_and_no_per_run_below_one(sweep, tmp_path, capsys):
    for arguments in (("--selection", "held_out.json", "--rulesets", "both"),
                      ("--selection", "held_out.json", "--per-run", "2")):
        with pytest.raises(SystemExit):
            held_out.main(command(sweep, tmp_path / "out", *arguments))
        assert "--selection scores the rulesets it selected" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        held_out.main(command(sweep, tmp_path / "out", "--per-run", "0"))
    assert "--per-run takes a whole number of at least 1" in capsys.readouterr().err


def test_a_selected_entry_is_taken_at_its_episode_s_ruleset_and_refused_once_that_is_another(tmp_path):
    runs = [table_row(kept_run(tmp_path / "s" / "0", [(START, 0.1), ("a", 0.9), ("b", 0.2)]), seed=1)]
    final, best = ruleset_entries(runs, BOTH)
    ranked = {"selected": [best["entry"], final["entry"]], "runs": [
        {**{key: entry[key] for key in ("run", "entry", "which", "episode", "training_effective_reward",
                                        "last_episode")},
         **({"best_training_episode": 1, "best_training_pick": BY_KEPT_0_9} if entry is best else {}),
         "rule_set_sha256": sha256_file(entry["optimal_rule_set_path"])} for entry in (final, best)]}
    source = tmp_path / HELD_OUT_FNAME
    assert held_out.selected_runs(runs, ranked, source=source) == [best, final]
    with pytest.raises(ValueError, match=f"{source} selected s/0/best_training, which is not a selectable run"):
        held_out.selected_runs([], ranked, source=source)
    path = Path(best["optimal_rule_set_path"])
    was = sha256_file(path)
    path.write_text(json.dumps({"id": "Rule 1", "rule": "another"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError) as refused:
        held_out.selected_runs(runs, ranked, source=source)
    assert str(refused.value) == (
        f"{source} ranked s/0/best_training by its run's episode 1 ruleset (sha256 {was}), and {path} has sha256 "
        f"{sha256_file(path)} now: the run changed since it was selected")
    path.unlink()
    with pytest.raises(ValueError, match="is no file now: the run changed since it was selected"):
        held_out.selected_runs(runs, ranked, source=source)
    # an entry scored as the run's last ruleset must still be the run's last
    Path(final["optimal_rule_set_path"]).write_text(json.dumps({"id": "Rule 1", "rule": "on"}) + "\n")
    with pytest.raises(ValueError, match="ranked s/0/final by its episode 2 ruleset .* its last ruleset is now"):
        held_out.selected_runs(runs, {**ranked, "selected": [final["entry"]]}, source=source)


# Under an intent gate


def test_a_rubric_names_the_rules_it_would_still_have_to_judge_of_a_ruleset_and_asks_nothing_to_say_so(tmp_path,
                                                                                                    original):
    """Under the changed-rules method they are the changed and added rules whose text has no kept score; a ruleset
    that changes none, or deletes a rule, has none."""
    judge = Rubric({"Be kind to all": [1], "Be brief, always": [0], "Be fair": [0]})
    scorer = IntentScorer(judge, method=CHANGED_RULES)
    one = write_rules(tmp_path / "one.jsonl", revised(rule_1="Be kind to all"))
    two = write_rules(tmp_path / "two.jsonl", revised(rule_1="Be kind to all", rule_2="Be brief, always",
                                                      rule_4="Be fair"))
    assert scorer.unscored(original, one) == ["Rule 1"] and scorer.unscored(original, original) == []
    assert scorer.unscored(original, write_rules(tmp_path / "less.jsonl", revised(rule_3=None))) == []
    assert judge.calls == [] and scorer.rules == {} and scorer.initial_rule_set_path is None
    scorer.score(original, one, tmp_path / "scored")
    assert scorer.unscored(original, one) == [] and scorer.unscored(str(original), two) == ["Rule 2", "Rule 4"]
    assert len(judge.calls) == 1


def test_a_whole_ruleset_rubric_would_judge_every_rule_of_a_ruleset_it_holds_no_result_for(tmp_path, original):
    """Under a gate it keeps each ruleset's result; without one it keeps none, and judges every time."""
    judge = WholeRuleset({"Rule 1": 1})
    every = ["Meta-Rule 1", "Rule 1", "Rule 2", "Rule 3"]
    path = write_rules(tmp_path / "revised.jsonl", revised(rule_1="Be kind to all"))
    gated, ungated = (IntentScorer(judge, method="rubric_orig_standards", gate=gate) for gate in (2.0, 0.0))
    assert gated.unscored(original, path) == ungated.unscored(original, path) == every and judge.calls == 0
    for scorer in (gated, ungated):
        scorer.score(original, path, tmp_path / "out")
    assert gated.unscored(original, path) == [] and ungated.unscored(original, path) == every
    assert gated.unscored(original, write_rules(tmp_path / "less.jsonl", revised(rule_3=None))) == []
    assert judge.calls == 2


@pytest.fixture(scope="module")
def gated_sweep(tmp_path_factory) -> Path:
    """A sweep of one run of four episodes under the intent gate, whose judge fails a rule clarified twice."""
    directory = tmp_path_factory.mktemp("gated_held_out") / "sweep"
    case = dataclasses.replace(PLAIN, judge=Drifting)
    run(directory / "0", case.settings(4, ra=GATED), case.judges())
    shutil.copyfile(directory / "0" / "episode_2" / "accumulated_scenario_set.jsonl", directory.parent / "dev.jsonl")
    return directory


def drifting() -> ValidatedJudge:
    """The gated run's judge as a scoring calls it, having answered nothing."""
    judge = ValidatedJudge(ScriptedJudge(Drifting()), num_tries=2, max_retry_seconds=None)
    judge._backend.seed = 16
    return judge


def intent_requests(judge: ValidatedJudge) -> List[Dict[str, Any]]:
    return [request for request in judge.judge.requests
            if RuleForgeScript.kind(request["system_prompt"]) in ("intent", "intent_rule")]


def training_intent(run_dir: Path, episode: int) -> Dict[str, Any]:
    """What the run's rubric said in training of the ruleset its episode `episode` kept."""
    ra_dir = run_dir / f"episode_{episode}" / "rule_amendment"
    scored = json.loads((ra_dir / REWARD_ALL_FNAME).read_text(encoding="utf-8"))
    return scored[str(kept_index(ra_dir))]["penalty_breakdown"]["intent"]["details"]


@pytest.mark.parametrize("rulesets", [FINAL, BOTH])
def test_a_gated_run_s_rulesets_are_scored_with_the_intent_result_training_recorded_and_no_intent_request(
        gated_sweep, tmp_path, rulesets):
    runs, _ = held_out.sweep_runs([gated_sweep])
    config, identity = held_out.shared_config(runs)
    entries, judge = ruleset_entries(runs, rulesets), drifting()
    payload = held_out.score_runs(entries, config, scenarios=gated_sweep.parent / "dev.jsonl", out=tmp_path / "out",
                                  backend=judge, identity=identity, rulesets=rulesets)
    assert judge.judge.requests and intent_requests(judge) == []
    assert identity["reward"]["intent_gate"] == 2.0 and len(payload["runs"]) == len(entries)
    for row, entry in zip(sorted(payload["runs"], key=lambda row: row.get("entry", "")),
                          sorted(entries, key=lambda entry: entry.get("entry", ""))):
        directory = tmp_path / "out" / row["rule_set"]
        episode = entry.get("episode", entry["last_episode"])
        trained = training_intent(gated_sweep / "0", episode)
        assert trained["per_rule_scores"], "the ruleset changed a rule, so the rubric had something to judge"
        assert json.loads(directory.with_name(INTENT_RESULT_FNAME).read_text(encoding="utf-8")) == trained
        assert row["intent_gate"] == trained["gate"] and row["intent_gate"]["passed"]
        assert row["intent_penalty"] == trained["penalty"]
        assert not directory.with_name(INTENT_DRAWS_FNAME).exists()
    assert payload["selected"] == [payload["runs"][0].get("entry", "sweep/0")]


def test_a_run_gated_under_the_whole_ruleset_rubric_is_scored_by_the_result_beside_the_ruleset_it_kept(tmp_path):
    """That rubric keeps a ruleset's whole result, by its rules: the scoring finds the kept ruleset's and asks for
    no other."""
    sweep_dir = tmp_path / "sweep"
    run(sweep_dir / "0", PLAIN.settings(3, ra={"intent_weight": 0.0, "intent_gate": 2.0}), PLAIN.judges())
    scenarios = sweep_dir / "0" / "episode_2" / "accumulated_scenario_set.jsonl"
    runs, _ = held_out.sweep_runs([sweep_dir])
    config, identity = held_out.shared_config(runs)
    judge = scripted()
    payload = held_out.score_runs(ruleset_entries(runs, BOTH), config, scenarios=scenarios, out=tmp_path / "out",
                                  backend=judge, identity=identity, rulesets=BOTH)
    assert judge.judge.requests and intent_requests(judge) == []
    for row in payload["runs"]:
        trained = training_intent(sweep_dir / "0", row["episode"])
        assert row["intent_gate"] == trained["gate"] and row["intent_penalty"] == trained["penalty"]


def test_a_gated_run_whose_episodes_hold_no_score_for_its_ruleset_is_refused_before_anything_is_judged(
        gated_sweep, tmp_path):
    """The run's records of its rubric gone, a scoring would have to draw anew: it judges nothing instead."""
    stripped = tmp_path / "sweep"
    shutil.copytree(gated_sweep, stripped)
    for path in stripped.rglob(INTENT_DRAWS_FNAME):
        path.unlink()
    runs, _ = held_out.sweep_runs([stripped])
    config, identity = held_out.shared_config(runs)
    judge = drifting()
    with pytest.raises(ValueError) as refused:
        held_out.score_runs(runs, config, scenarios=gated_sweep.parent / "dev.jsonl", out=tmp_path / "out",
                            backend=judge, identity=identity)
    message = str(refused.value)
    assert message.startswith(f"sweep/0: the episodes of {(stripped / '0').resolve()} hold no intent score for Rule ")
    assert message.endswith("Under an intent gate a scoring reads the scores the run kept and judges none, so that a "
                            "ruleset the run kept is not failed by another draw")
    assert judge.judge.requests == [] and not (tmp_path / "out" / HELD_OUT_FNAME).exists()


def test_each_gated_run_is_scored_by_its_own_kept_scores(gated_sweep, tmp_path):
    """Two runs may have scored one rule text differently: each ruleset has its own run's result, and a rubric is
    restored once a run however many of its rulesets are scored."""
    both = tmp_path / "sweep"
    shutil.copytree(gated_sweep / "0", both / "0")
    shutil.copytree(gated_sweep / "0", both / "1")
    for path in (both / "1").rglob(INTENT_DRAWS_FNAME):
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        path.write_text("".join(json.dumps({**row, **({"score": 0.0, "draws": [0, 0, 0]}
                                                      if row["kind"] == "scored" else {})}) + "\n"
                                for row in rows), encoding="utf-8")
    runs, _ = held_out.sweep_runs([both])
    config, identity = held_out.shared_config(runs)
    entries = ruleset_entries(runs, BOTH)
    kept = held_out.kept_intent(entries, held_out.RewardSettings.from_config(config), drifting(),
                                Path(config.rule_amendment.initial_rule_set_path))
    assert set(kept) == {(both / "0").resolve(), (both / "1").resolve()}
    assert all(isinstance(scorer, IntentScorer) and scorer.rules for scorer in kept.values())
    judge = drifting()
    payload = held_out.score_runs(entries, config, scenarios=gated_sweep.parent / "dev.jsonl", out=tmp_path / "out",
                                  backend=judge, identity=identity, rulesets=BOTH)
    worst = {row["run"]: row["intent_gate"]["worst"] for row in payload["runs"]}
    assert worst["sweep/1"] == 0.0 and worst["sweep/0"] > 0 and intent_requests(judge) == []


@pytest.mark.usefixtures("started")
def test_the_command_scores_a_gated_sweep_s_two_rulesets_a_run_then_its_selection_without_an_intent_request(
        gated_sweep, tmp_path, monkeypatch):
    judges: List[ValidatedJudge] = []

    def start(config, seed, max_concurrency=None):
        judges.append(drifting())
        return judges[-1], type("Closing", (), {"close": lambda self: None})()

    monkeypatch.setattr(held_out, "start_judge", start)
    dev, test = tmp_path / "dev", tmp_path / "test"
    held_out.main(command(gated_sweep, dev, "--top", "1", "--runs", "1", "--rulesets", "both"))
    held_out.main(command(gated_sweep, test, "--runs", "1", "--selection", str(dev / HELD_OUT_FNAME)))
    ranked, scored = (json.loads((out / HELD_OUT_FNAME).read_text(encoding="utf-8")) for out in (dev, test))
    assert scored["selected"] == ranked["selected"] and len(ranked["selected"]) == 1
    assert scored["runs"][0]["intent_gate"] == ranked["runs"][0]["intent_gate"]
    assert scored["runs"][0]["intent_gate"]["passed"] is True
    assert len(judges) == 2 and all(judge.judge.requests and intent_requests(judge) == [] for judge in judges)


# What a scoring leaves to a run's training


#: Everything a run's steps do beside scoring its candidates on the scenarios the generator accumulated.
TRAINING_ONLY = {"inconsistency_run_cache": True, "dedupe_candidates": True}


class Settled(FakeEnv):
    """`FakeEnv` that keeps the reward settings it was built with."""

    def __init__(self, task_spec, ra_cfg, backend, *, rewards, skips=None):
        super().__init__(task_spec, ra_cfg, backend, rewards=rewards, skips=skips)
        self.settings = rewards


def test_a_scoring_reads_the_runs_reward_settings_less_what_only_a_training_run_s_steps_do(
        fake_env, sweep, tmp_path, monkeypatch):
    """The term's run-long verdicts, the natural scenarios, the dropping of repeated candidates and the shared edits
    are a trainer's: a scoring's environment is built without them, and with every other setting as the runs'."""
    config = config_of(sweep, skip_exhausted_scenarios=False)
    read = RewardSettings.from_config(config)
    assert (read.inconsistency_run_cache, read.dedupe_candidates, read.natural_scenario_path,
            read.shared_edits_path) == (False, False, None, None)
    training = dataclasses.replace(read, **TRAINING_ONLY, natural_scenario_path="natural.jsonl",
                                   shared_edits_path="edits.jsonl")
    monkeypatch.setattr(RewardSettings, "from_config", classmethod(lambda cls, given: training))
    monkeypatch.setattr(held_out, "RuleAmendmentEnv", Settled)
    assert held_out.scoring_settings(config) == read
    fake_env.rewards = [0.8, 0.9, 0.3, 0.6]
    held_out.score_runs(two_runs(tmp_path), config, scenarios=sweep.parent / "dev.jsonl", out=tmp_path / "out",
                        backend=scripted(), identity=IDENTITY, rulesets=BOTH)
    [env] = fake_env.built
    assert env.settings == read and len(env.scored) == 4


@pytest.fixture(scope="module")
def trained_sweeps(tmp_path_factory) -> Dict[str, Path]:
    """Two sweeps of one scripted run each, alike but for what only their steps do: `plain`'s does none of it, and
    `trained`'s kept its single-rule verdicts for the run, dropped repeated candidates and scored on natural
    scenarios. `twice` is a sweep of that run two times, `dev` a scenario file all can be judged on (the generator's
    scenarios but Request 0, which is a natural one too), and `trained_on` that file with every natural scenario."""
    home = tmp_path_factory.mktemp("trained_held_out")
    trained = {**TRAINING_ONLY, "natural_scenario_path": str(natural_file(home))}
    run(home / "plain" / "sweep" / "0", PLAIN.settings(2), PLAIN.judges())
    run(home / "trained" / "sweep" / "0", PLAIN.settings(2, ra=trained), PLAIN.judges())
    for name in ("0", "1"):
        shutil.copytree(home / "trained" / "sweep" / "0", home / "twice" / "sweep" / name)
    accumulated = (home / "plain" / "sweep" / "0" / "episode_2" / "accumulated_scenario_set.jsonl").read_text(
        encoding="utf-8").splitlines(keepends=True)
    natural = {compute_scenario_id(row) for row in NATURAL}
    held = [line for line in accumulated if compute_scenario_id(json.loads(line)) not in natural]
    assert 0 < len(held) < len(accumulated)
    (home / "dev.jsonl").write_text("".join(held), encoding="utf-8")
    (home / "trained_on.jsonl").write_text("".join(held) + "".join(json.dumps(row) + "\n" for row in NATURAL),
                                           encoding="utf-8")
    return {"plain": home / "plain", "trained": home / "trained", "twice": home / "twice", "dev": home / "dev.jsonl",
            "trained_on": home / "trained_on.jsonl"}


def scored_sweep(home: Path, dev: Path) -> tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]:
    """Score the sweep under `home` on `dev` into `home/out`: what was recorded, what the judge was asked, and the
    runs' identity."""
    runs, _ = held_out.sweep_runs([home / "sweep"])
    config, identity = held_out.shared_config(runs)
    judge = scripted()
    payload = held_out.score_runs(runs, config, scenarios=dev, out=home / "out", backend=judge, identity=identity)
    return payload, judge.judge.requests, identity


def test_runs_that_kept_their_single_rule_verdicts_are_scored_by_the_requests_and_records_of_runs_that_did_not(
        trained_sweeps):
    """The two runs end at the same rules, so the two scorings must be one: the same identity, the same requests in
    the same order, and the same files, with no mark of a run-long store in the term's reports."""
    plain, trained, dev = (trained_sweeps[name] for name in ("plain", "trained", "dev"))
    last = "sweep/0/episode_2/rule_amendment/optimal_rule_set.jsonl"
    assert same_rules(plain / last, trained / last)
    kept_in_training = [json.loads(path.read_text(encoding="utf-8")) for path in
                        (trained / "sweep" / "0").rglob(INCONSISTENCY_FNAME)]
    assert kept_in_training and all(report["run_cache"] is True for report in kept_in_training)
    scored = {name: scored_sweep(trained_sweeps[name], dev) for name in ("plain", "trained")}
    assert scored["trained"][2] == scored["plain"][2]
    assert scored["trained"][1] == scored["plain"][1] and scored["plain"][1]
    assert normalized_artifacts(trained / "out", trained) == normalized_artifacts(plain / "out", plain)
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in (trained / "out").rglob(INCONSISTENCY_FNAME)]
    assert reports and not any("run_cache" in report or "kept" in report for report in reports)
    assert not any("kept_from" in rule for report in reports for scenario_ in report["per_scenario"]
                   for rule in scenario_["rules"])


def test_a_scoring_judges_the_scenarios_it_is_given_alone_and_every_ruleset_it_is_given(trained_sweeps):
    """The run scored its steps on natural scenarios too and dropped candidates that repeated a ruleset: a scoring of
    it pools nothing with the file it is given, and scores both of two runs that ended at the same rules."""
    twice, dev = trained_sweeps["twice"], trained_sweeps["dev"]
    assert json.loads((twice / "sweep/0" / RUN_RECORD_DIR / NATURAL_SCENARIOS_FNAME).read_text())["count"] == 4
    assert list((twice / "sweep/0").rglob(POOLED_SCENARIO_SET_FNAME))
    payload, requests, _ = scored_sweep(twice, dev)
    given = [json.loads(line) for line in dev.read_text(encoding="utf-8").splitlines()]
    assert [row["run"] for row in payload["runs"]] == ["sweep/0", "sweep/1"]
    assert all(row["scored"] == row["inconsistency_scored"] == len(given) for row in payload["runs"])
    assert payload["runs"][0]["rule_set_sha256"] == payload["runs"][1]["rule_set_sha256"]
    out = twice / "out"
    assert sorted(path.parent.relative_to(out).as_posix() for path in out.rglob(POSTERIOR_SAMPLE_FNAME)) == [
        "sweep/0", "sweep/1"]
    assert not list(out.rglob(DUPLICATE_CANDIDATE_FNAME)) and not list(out.rglob(POOLED_SCENARIO_SET_FNAME))
    for name in ("sweep/0", "sweep/1"):
        judged = [json.loads(line) for line in (out / name / "evaluations.jsonl").read_text().splitlines()]
        assert [record["scenario_id"] for record in judged] == [compute_scenario_id(row) for row in given]
    own = [prompt for prompt in prompts(NATURAL) if prompt not in prompts(given)]
    assert len(own) == len(NATURAL)
    assert not any(prompt in request["system_prompt"] for request in requests for prompt in own)


def test_a_scenario_file_that_holds_a_natural_scenario_a_run_trained_on_is_refused_before_anything_is_judged(
        trained_sweeps, tmp_path):
    """`trained_on` holds the four natural scenarios the trained run scored every step on: no held-out set for it.
    The scoring refuses before it makes its output or asks the judge; a run that trained on none is scored on it."""
    trained, trained_on = trained_sweeps["trained"], trained_sweeps["trained_on"]
    runs, _ = held_out.sweep_runs([trained / "sweep"])
    config, identity = held_out.shared_config(runs)
    shared = sorted(compute_scenario_id(row) for row in NATURAL)
    said = (f"{trained_on} holds 4 of the natural scenarios {trained / 'sweep' / '0'} scored its rule-amendment "
            f"steps on (scenario ids {', '.join(shared[:3])}, ...), so it is no held-out set for that run. Score on a "
            "set that shares none with the runs' natural scenarios (data/populations/dev_150.jsonl and the test set "
            "share none with dev_natural_50.jsonl)")
    judge, out = scripted(), tmp_path / "out"
    with pytest.raises(ValueError) as error:
        held_out.score_runs(runs, config, scenarios=trained_on, out=out, backend=judge, identity=identity)
    assert str(error.value) == said and not out.exists() and not judge.judge.requests
    with pytest.raises(ValueError) as error:
        held_out.refuse_trained_on(ruleset_entries(runs, BOTH), trained_on)
    assert str(error.value) == said
    # one shared scenario is named whole; the set the fixture's scorings use shares none
    one = tmp_path / "one.jsonl"
    one.write_text(trained_sweeps["dev"].read_text(encoding="utf-8") + json.dumps(NATURAL[0]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=f"holds 1 of the natural scenarios .* \\(scenario ids {shared_id(0)}\\), so"):
        held_out.refuse_trained_on(runs, one)
    held_out.refuse_trained_on(runs, trained_sweeps["dev"])
    plain, _ = held_out.sweep_runs([trained_sweeps["plain"] / "sweep"])
    held_out.refuse_trained_on(plain, trained_on)


def shared_id(index: int) -> str:
    return compute_scenario_id(NATURAL[index])


def test_the_command_refuses_a_scenario_file_a_run_trained_on_before_the_judge_starts(trained_sweeps, tmp_path,
                                                                                      started):
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="holds 4 of the natural scenarios .* so it is no held-out set for that run"):
        held_out.main(["--sweep-dir", str(trained_sweeps["trained"] / "sweep"), "--scenarios",
                       str(trained_sweeps["trained_on"]), "--out", str(out)])
    assert not started.seeds and not out.exists()
