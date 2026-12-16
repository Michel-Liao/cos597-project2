from __future__ import annotations

import dataclasses
import hashlib
import json
import random
import re
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from ruleforge.cli import optimize as cli_optimize
from ruleforge.core.artifacts import compute_scenario_id
from ruleforge.core.constants import (
    EVALUATIONS_FNAME,
    FULL_RULESET_KEY,
    INCONSISTENCY_FNAME,
    INCONSISTENCY_OUTPUTS_FNAME,
    INCUMBENT_DIRNAME,
    INCUMBENT_INDEX,
    JUDGED_SCENARIO_SET_FNAME,
    PATCH_ERROR_FNAME,
    POSTERIOR_SAMPLE_FNAME,
    POSTERIOR_SAMPLING_TRACE_FNAME,
    RESCORED_REWARD_FNAME,
    REWARD_ALL_FNAME,
    REWARD_OPTIMAL_FNAME,
    RLM_TRACE_FNAME,
    SCREEN_FNAME,
    SCREEN_PREFIX,
    SCREEN_SCENARIO_SET_FNAME,
    SCREENED_SCENARIO_SET_FNAME,
    SKIPPED_SCENARIOS_FNAME,
)
from ruleforge.evaluate.identity import derive_generation_seed
from ruleforge.optimize import OptimizeConfig, RAConfig, ValidatedJudge
from ruleforge.optimize import scoring as scoring_module
from ruleforge.optimize.agents.rlm import RLMRuleAmendment, RLMSettings
from ruleforge.optimize.agents.rlm import context as rlm_context
from ruleforge.optimize.agents.rlm import sandbox, worker
from ruleforge.optimize.agents.rlm.loop import RLMSampler, RLMTrace, call_seed
from ruleforge.optimize.agents.rlm.prompts import ROOT_HEADER, inventory, root_system_prompt
from ruleforge.optimize.agents.rlm.sandbox import MAX_JUDGED_SCENARIOS, STEP_BUDGET_REASON, STEP_WALL
from ruleforge.optimize.config import SCREENED_SCORING_KEYS, UNSET_KEYS
from ruleforge.optimize.envs.rule_amendment_env import RuleAmendmentEnv
from ruleforge.optimize.judging import DEFAULT_SEED, EXPLORATION_DRAW, EXPLORATION_SEED, run_judgments
from ruleforge.optimize.judge_tool import (CALLS_PER_SESSION, MAX_CALLS, TOOL_CANDIDATES, AmenderJudgeTool, JudgeTool, _Budget,
                                           tool_directory)
from ruleforge.optimize.metrics import reward as reward_module
from ruleforge.optimize.metrics.inconsistency import EVALUATION_SAMPLING, SEED_NAMESPACE, InconsistencyTerm
from ruleforge.optimize.metrics.intent import IntentScoringError
from ruleforge.optimize.metrics.reward import RA_REWARD_METHODS
from ruleforge.optimize.replay import amender_at, run_config
from ruleforge.optimize.scoring import RewardSettings, ra_reward
from ruleforge.optimize.screening import ScreenPlan, Screening, dev_first, dev_subset, finalists
from ruleforge.optimize.skips import EXPLORATION_PREFIX, PANEL, RULE_AMENDMENT, ScenarioSkips
from ruleforge.optimize.trainer import check_run_inputs
from ruleforge.prompts.interpreters import INTERPRETATION_RULES
from ruleforge.tasks import ModelSpecTask
from ruleforge.tasks.history import RewardWeights
from ruleforge.tasks.spec import build_task_spec
from tests.support.rlm import RLMScript, ScriptedModel, ThreadTransport, is_root, outcome, repl, strip_timings, turn_of
from tests.support.scripted import CLARIFIED, RuleForgeScript, ScriptedJudge
from tests.test_optimize_behaviour import RULES as INITIAL, reward, settings, trainer_for
from tests.test_optimize_inconsistency import OPTIMIZE, SEED_FILES
from tests.test_optimize_inconsistency_v2 import FEEDBACK, TERM, composed, reading, run, scenario, sid
from tests.test_optimize_rlm import CONTEXT, PATCH, SETTINGS
from tests.test_optimize_rlm_sandbox import Asked, Clock, Scripted, cut, done, turn
from tests.test_optimize_rlm_worker import Parent
from tests.test_optimize_skips import Answering, judged_by_the_panel

REPO = Path(__file__).resolve().parents[1]
#: The five `rule_amendment` keys of the judging tool and the candidates' screen.
KEYS = {"judge_tool", "judge_tool_budget", "judge_tool_dev_size", "screen_size", "screen_top_k"}
#: sha256 of `root_system_prompt(weights, SETTINGS, "ENVIRONMENT")` without and with the term's feedback: the REPL
#: amender's root system prompt with neither a judging tool nor a screen.
PLAIN_ROOT_SHA256 = {RewardWeights(): "1b58a399aec753b55b7f33cf8fc18a02923cf0ae693df2060d3df1a92a7693ea",
                     FEEDBACK: "77d59a8d188bf89f0bba513d7d52ecc689e247c17559e22b7e5cee7918750121"}
#: Written with the time a judgment took, which a slow machine rounds differently.
TIMED = "evaluation_time.jsonl"
FIELDS = ("prompt", "response")


def rows(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, scenarios: Sequence[Dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in scenarios), encoding="utf-8")
    return path


def ids_of(scenarios: Sequence[Dict[str, Any]]) -> List[str]:
    return [compute_scenario_id(row) for row in scenarios]


def request(number: int) -> Dict[str, str]:
    """A scenario the scripted judge reads as contested."""
    return {"prompt": f"Request {number} [contested]", "response": f"Answer {number}"}


# The dev subset


IDS = [f"scenario-{number}" for number in range(40)]


def digest(scenario_id: str, seed: int = 16) -> str:
    return hashlib.sha256(f"ruleforge-screen|{seed}|{scenario_id}".encode("utf-8")).hexdigest()


def test_the_dev_subset_is_the_scenarios_whose_digest_with_the_seed_sorts_first_in_the_set_s_order():
    first = set(sorted(IDS, key=digest)[:7])
    assert dev_subset(IDS, 7, 16) == [scenario_id for scenario_id in IDS if scenario_id in first]
    shuffled = list(IDS)
    random.Random(0).shuffle(shuffled)
    assert dev_subset(shuffled, 7, 16) == [scenario_id for scenario_id in shuffled if scenario_id in first]
    assert set(dev_subset(IDS, 7, 17)) == set(sorted(IDS, key=lambda scenario_id: digest(scenario_id, 17))[:7]) != first
    # a subset as large as the set, or larger, is the set
    assert dev_subset(IDS, 40, 16) == dev_subset(IDS, 100, 16) == IDS and dev_subset([], 3, 16) == []


def test_as_the_set_grows_a_scenario_leaves_the_dev_subset_only_for_a_new_one_that_sorts_before_it():
    held, replaced = set(dev_subset(IDS[:5], 5, 16)), 0
    for count in range(6, len(IDS) + 1):
        grown, new = set(dev_subset(IDS[:count], 5, 16)), IDS[count - 1]
        if grown != held:
            (left,) = held - grown
            assert grown - held == {new} and digest(new) < digest(left)
            replaced += 1
        held = grown
    assert replaced > 0


def test_a_scenario_the_set_holds_twice_is_in_the_dev_subset_once():
    assert dev_subset(["a", "b", "a", "b"], 2, 16) == dev_subset(["a", "b", "a", "b"], 5, 16) == ["a", "b"]
    [chosen] = dev_subset(["a", "b", "a", "b", "b"], 1, 16)
    assert chosen == min("ab", key=digest)


def test_the_set_is_read_with_its_dev_subset_first_and_each_part_in_the_set_s_order():
    scenarios = [request(number) for number in range(8)]
    ids = ids_of(scenarios)
    dev = dev_subset(ids, 3, 16)
    ordered, count = dev_first(scenarios, 3, 16)
    assert count == 3 and ids_of(ordered) == [*dev, *(scenario_id for scenario_id in ids if scenario_id not in dev)]
    assert dev != ids[:3]
    # a scenario left out is never in the subset: the next by digest takes its place, and the set keeps it
    kept, count = dev_first(scenarios, 3, 16, left_out={dev[0]})
    chosen = ids_of(kept)[:count]
    assert chosen == dev_subset([scenario_id for scenario_id in ids if scenario_id != dev[0]], 3, 16)
    assert dev[0] not in chosen and count == 3 and sorted(ids_of(kept)) == sorted(ids)
    assert dev_first(scenarios, 3, 16, left_out=set(ids)) == (scenarios, 0)


def test_a_row_the_set_holds_twice_is_in_the_dev_subset_once_and_its_second_after_it():
    a, b, c = (request(number) for number in range(3))
    assert dev_first([a, b, a, b], 2, 16) == ([a, b, a, b], 2)
    ordered, count = dev_first([a, b, c, a, b, c], 1, 16)
    [chosen] = dev_subset(ids_of([a, b, c]), 1, 16)
    assert count == 1 and compute_scenario_id(ordered[0]) == chosen and ids_of(ordered).count(chosen) == 2
    assert [row for row in ordered[1:] if compute_scenario_id(row) != chosen] == [
        row for row in (a, b, c, a, b, c) if compute_scenario_id(row) != chosen]


def test_the_finalists_are_the_highest_rewards_on_the_dev_subset_best_first_a_tie_going_to_the_lower_index():
    scored = {index: {"effective_reward": value} for index, value in {0: 0.1, 1: 0.5, 2: 0.5, 3: 0.7, 4: 0.5}.items()}
    assert finalists(scored, 3) == [3, 1, 2] and finalists(scored, 1) == [3]
    assert finalists(scored, 9) == [3, 1, 2, 4, 0] and finalists({}, 3) == []
    assert finalists(dict(reversed(list(scored.items()))), 4) == [3, 1, 2, 4]


@pytest.mark.parametrize("scenarios, candidates, screened", [(51, 4, True), (50, 4, False), (51, 3, False),
                                                              (500, 3, False), (0, 9, False)])
def test_a_step_is_screened_only_when_its_set_is_larger_than_the_subset_and_a_candidate_can_be_left_out(
        scenarios, candidates, screened):
    assert Screening(size=50, top_k=3).applies(scenarios, candidates) is screened


# The settings


def config(**amender: Any):
    return OptimizeConfig(rule_amendment=RAConfig(inconsistency_weight=0.25, **amender)).to_config(
        task="modelspec", rules=OPTIMIZE / "rules.jsonl", seeds=SEED_FILES)


def recorded(**amender: Any) -> Dict[str, Any]:
    return OmegaConf.to_container(config(**amender))["rule_amendment"]


def test_with_both_settings_off_a_run_records_none_of_the_keys_and_each_setting_on_records_its_own():
    off, repl_on = recorded(), recorded(rlm=True)
    assert not KEYS & set(off) and not KEYS & set(repl_on)
    assert recorded(rlm=True, judge_tool=True) == {**repl_on, "judge_tool": True, "judge_tool_budget": None,
                                                   "judge_tool_dev_size": 50}
    assert recorded(rlm=True, judge_tool=True, judge_tool_budget=20, judge_tool_dev_size=10) == {
        **repl_on, "judge_tool": True, "judge_tool_budget": 20, "judge_tool_dev_size": 10}
    assert recorded(screen_size=50) == {**off, "screen_size": 50, "screen_top_k": 3}
    assert recorded(screen_size=50, screen_top_k=2) == {**off, "screen_size": 50, "screen_top_k": 2}
    # a budget, a dev subset's size or a finalist count named beside a setting that is off is not recorded
    assert recorded(judge_tool_budget=20, judge_tool_dev_size=10, screen_top_k=2) == off
    assert SCREENED_SCORING_KEYS == {"judge_tool": ("judge_tool_budget", "judge_tool_dev_size"),
                                     "screen_size": ("screen_top_k",)}
    assert (UNSET_KEYS["rule_amendment"]["judge_tool"], UNSET_KEYS["rule_amendment"]["screen_size"]) == (False, 0)


def test_a_sweep_adds_the_five_keys_named_in_the_config_s_order():
    named = [key for key in cli_optimize.UNNAMED_SETTINGS if key.split(".")[1] in KEYS and key.startswith("rule_")]
    assert named == ["rule_amendment.judge_tool", "rule_amendment.judge_tool_budget",
                     "rule_amendment.judge_tool_dev_size", "rule_amendment.screen_size", "rule_amendment.screen_top_k"]
    assert [item.name for item in dataclasses.fields(RAConfig) if item.name in KEYS] == [
        key.split(".")[1] for key in named]
    assert {cli_optimize._adding(key) for key in named} == {"++"}


def test_the_reward_settings_read_the_screen_and_the_tool_and_neither_by_default():
    read_ = RewardSettings.from_config(config(rlm=True, judge_tool=True, judge_tool_budget=7, judge_tool_dev_size=5,
                                              screen_size=4))
    assert (read_.screening, read_.judge_tool, read_.judge_tool_budget, read_.judge_tool_dev_size) == (
        Screening(size=4, top_k=3), True, 7, 5)
    assert RewardSettings.from_config(config(screen_size=4, screen_top_k=1)).screening == Screening(size=4, top_k=1)
    for off in (RewardSettings.from_config(config()), RewardSettings()):
        assert (off.screening, off.judge_tool, off.judge_tool_budget, off.judge_tool_dev_size) == (
            None, False, None, 50)


def test_the_screen_is_read_from_a_config_s_keys_and_is_off_at_a_size_of_0_or_none():
    assert Screening.from_config({}) is Screening.from_config({"screen_size": 0}) is None
    assert Screening.from_config({"screen_size": None, "screen_top_k": 2}) is None
    assert Screening.from_config(OmegaConf.create({"screen_size": 5})) == Screening(size=5, top_k=3)
    assert Screening.from_config({"screen_size": 5, "screen_top_k": None}) == Screening(size=5, top_k=3)
    found = Screening.from_config({"screen_size": 5, "screen_top_k": 2})
    assert found == Screening(size=5, top_k=2)


def test_a_screen_s_plan_writes_the_step_s_two_scenario_files_and_records_what_the_screen_found(tmp_path):
    scenarios = [request(number) for number in range(6)]
    held, ids = write(tmp_path / "set.jsonl", scenarios), ids_of(scenarios)
    screening = Screening(size=2, top_k=1)
    home = tmp_path / "rule_amendment"
    home.mkdir()
    plan = screening.plan(held, home, candidates=2, seed=16)
    dev = dev_subset(ids, 2, 16)
    assert plan == ScreenPlan(screening, 16, home / SCREEN_SCENARIO_SET_FNAME, home / SCREENED_SCENARIO_SET_FNAME, dev,
                              6)
    assert ids_of(rows(plan.dev_path)) == dev
    assert ids_of(rows(plan.ordered_path)) == [*dev, *(scenario_id for scenario_id in ids if scenario_id not in dev)]
    scored = {1: {**reward(0.75, 0.5), "per_scenario_rewards": [{}, {}]}, 0: reward(1.0, 0.25)}
    assert plan.record(scored, [1]) == {
        "size": 2, "top_k": 1, "seed": 16, "dev_subset": dev, "finalists": [1],
        "rewards": {"1": {"effective_reward": 0.5, "entropy_reward": 0.75, "regularization_penalty": 0.25, "scored": 2},
                    "0": {"effective_reward": 0.25, "entropy_reward": 1.0, "regularization_penalty": 0.75,
                          "scored": 0}}}
    # the scenarios skipped are counted out of the set and never drawn; another seed draws another subset
    without = screening.plan(held, home, candidates=2, seed=16, skipped={dev[0]})
    assert (without.judged, dev[0] in without.dev_ids, len(without.dev_ids)) == (5, False, 2)
    assert ids_of(rows(without.dev_path)) == without.dev_ids and len(rows(without.ordered_path)) == 6
    assert screening.plan(held, home, candidates=2, seed=17).dev_ids == dev_subset(ids, 2, 17) != dev


def test_a_step_too_small_to_screen_has_no_plan_and_writes_no_file(tmp_path):
    scenarios = [request(number) for number in range(3)]
    held, screening = write(tmp_path / "set.jsonl", scenarios), Screening(size=2, top_k=1)
    home = tmp_path / "rule_amendment"
    home.mkdir()
    assert screening.plan(held, home, candidates=1, seed=16) is None
    assert screening.plan(held, home, candidates=2, seed=16, skipped={ids_of(scenarios)[0]}) is None
    assert Screening(size=3, top_k=1).plan(held, home, candidates=2, seed=16) is None
    assert list(home.iterdir()) == []


@pytest.mark.parametrize("given, refusal", [
    ({"screen_size": -1}, "rule_amendment.screen_size=-1: it must be a whole number of at least 1"),
    ({"screen_size": 2.5}, "rule_amendment.screen_size=2.5: it must be a whole number of at least 1"),
    ({"screen_size": True}, "rule_amendment.screen_size=True: it must be a whole number of at least 1"),
    ({"screen_size": "5"}, "rule_amendment.screen_size='5': it must be a whole number of at least 1"),
    ({"screen_size": 5, "screen_top_k": 0}, "rule_amendment.screen_top_k=0: it must be a whole number of at least 1"),
    ({"screen_size": 5, "screen_top_k": True}, "rule_amendment.screen_top_k=True: it must be a whole number"),
    ({"judge_tool": True}, "rule_amendment.judge_tool=true gives a REPL agent's sessions a judging tool: set "
                           "rule_amendment.rlm=true too"),
    ({"rlm": True, "judge_tool": "yes"}, "rule_amendment.judge_tool='yes': it must be true or false"),
    ({"rlm": True, "judge_tool": True, "judge_tool_budget": 0},
     "rule_amendment.judge_tool_budget=0: it must be a whole number of at least 1, or null"),
    ({"rlm": True, "judge_tool": True, "judge_tool_budget": True},
     "rule_amendment.judge_tool_budget=True: it must be a whole number of at least 1, or null"),
    ({"rlm": True, "judge_tool": True, "judge_tool_dev_size": 0},
     "rule_amendment.judge_tool_dev_size=0: it must be a whole number of at least 1"),
    ({"rlm": True, "judge_tool": True, "judge_tool_budget": 20},
     "rule_amendment.judge_tool_budget=20 is below rule_amendment.judge_tool_dev_size=50: a draft's judging on the dev "
     "subset would be over the session's budget"),
    ({"rlm": True, "judge_tool": True, "judge_tool_dev_size": MAX_JUDGED_SCENARIOS + 1},
     f"rule_amendment.judge_tool_dev_size={MAX_JUDGED_SCENARIOS + 1}: a draft is judged on at most "
     f"{MAX_JUDGED_SCENARIOS} scenarios"),
])
def test_a_run_is_refused_before_it_starts_when_a_setting_is_out_of_its_range_or_the_tool_lacks_the_repl_amender(
        given, refusal):
    with pytest.raises(ValueError, match=re.escape(refusal)):
        check_run_inputs(config(**given), OPTIMIZE / "rules.jsonl")


#: What a screened named config sets over its base config: the judging tool, with the candidates' screen off.
SCREENED = {"judge_tool": True, "judge_tool_budget": 150, "judge_tool_dev_size": 50, "screen_size": 0,
            "screen_top_k": 3, "rlm_step_wall_seconds": 3600.0}


@pytest.mark.parametrize("base", ["openai_inconsistency_v2_rlm", "openai_inconsistency_v2_rlm_clm"])
def test_a_screened_named_config_is_its_base_config_with_the_tool_no_screen_and_an_hour_a_step(base):
    first, second = composed(f"modelspec/{base}"), composed(f"modelspec/{base}_screened")
    assert second["task_name"] == f"{base}_screened" and first["rule_amendment"]["rlm_step_wall_seconds"] == 2400.0
    assert not KEYS & set(first["rule_amendment"])
    assert second["rule_amendment"] == {**first["rule_amendment"], **SCREENED}
    assert {**second, "task_name": None, "rule_amendment": None} == {**first, "task_name": None,
                                                                     "rule_amendment": None}
    read_ = RewardSettings.from_config(OmegaConf.create(second))
    assert (read_.screening, read_.judge_tool, read_.judge_tool_budget, read_.judge_tool_dev_size) == (
        None, True, 150, 50)
    assert RLMSettings.from_config(OmegaConf.create(second["rule_amendment"])).step_wall_seconds == 3600.0
    unscreened = RewardSettings.from_config(OmegaConf.create(first))
    assert (unscreened.screening, unscreened.judge_tool) == (None, False)


def test_one_key_of_the_named_config_overrides_alone_and_converts_to_the_dataclass():
    GlobalHydra.instance().clear()
    try:
        with initialize_config_dir(config_dir=str(REPO / "configs"), version_base=None):
            composed_ = compose(config_name="config", overrides=[
                "task=modelspec/openai_inconsistency_v2_rlm_screened", "rule_amendment.screen_size=10",
                "rule_amendment.judge_tool_budget=null"])
    finally:
        GlobalHydra.instance().clear()
    amendment = OmegaConf.to_container(composed_.rule_amendment)
    built = RAConfig(**{key: value for key, value in amendment.items() if key != "initial_rule_set_path"})
    assert (built.judge_tool, built.judge_tool_budget, built.screen_size, built.screen_top_k) == (True, None, 10, 3)
    read_ = RewardSettings.from_config(composed_)
    assert (read_.screening, read_.judge_tool_budget) == (Screening(size=10, top_k=3), None)


# A screened step, its rewards scripted


class Scored:
    """Stands in for the environment's scoring: each call is recorded with the keyword arguments it names beyond its
    candidate, and answered with the candidate's reward on the dev subset or on the whole set (`rewards`: candidate ->
    the two effective rewards); a candidate in `failing` fails its intent rubric in that pass."""

    def __init__(self, rewards: Dict[int, Tuple[float, float]], failing: Sequence[Tuple[int, str]] = ()) -> None:
        self.rewards, self.failing = rewards, failing
        self.asked: List[Tuple[int, Dict[str, Any]]] = []

    def __call__(self, rule_set_path: Path, output_dir: Path, *, candidate: int, **named: Any) -> Dict[str, Any]:
        self.asked.append((candidate, named))
        part = "screen" if "scenario_set_path" in named else "whole"
        if (candidate, part) in self.failing:
            raise IntentScoringError(f"no rubric scores for candidate {candidate} on the {part}")
        return reward(1.0, self.rewards[candidate][part == "whole"])


def step(tmp_path: Path, scenarios: Sequence[Dict[str, Any]], candidates: int, **amender: Any):
    """A trainer at episode 1 over `scenarios`, with `candidates` candidate rulesets in their directories."""
    trainer = trainer_for(tmp_path, OptimizeConfig(rule_amendment=RAConfig(**amender)))
    trainer.episode_num = 1
    trainer.ra_env.reset(write(tmp_path / "set.jsonl", scenarios), 1)
    ra_dir = tmp_path / "out" / "episode_1" / "rule_amendment"
    dirs = {}
    for index in range(candidates):
        dirs[index] = ra_dir / f"sample_{index}"
        dirs[index].mkdir(parents=True)
        (dirs[index] / POSTERIOR_SAMPLE_FNAME).write_text(json.dumps({"id": "Rule 1", "rule": f"Candidate {index}"})
                                                          + "\n")
    return trainer, ra_dir, dirs


@pytest.mark.parametrize(("incumbent", "kept"), [(0.3, INCUMBENT_INDEX), (0.29, 0)])
def test_every_candidate_is_scored_on_the_dev_subset_and_only_the_best_on_the_whole_set(tmp_path, monkeypatch,
                                                                                         incumbent, kept):
    """On the subset candidates 0 and 2 tie behind candidate 1, so 1 and 0 go on. On the whole set 0 scores 0.3 and 1
    scores 0.2; candidate 2 would score 0.99 there and is never asked. An incumbent at 0.3 ties candidate 0 and
    stays."""
    scenarios = [request(number) for number in range(6)]
    trainer, ra_dir, dirs = step(tmp_path, scenarios, 4, score_incumbent=True, screen_size=2, screen_top_k=2)
    scored = Scored({0: (0.5, 0.3), 1: (0.9, 0.2), 2: (0.5, 0.99), 3: (0.1, 0.98), INCUMBENT_INDEX: (0.0, incumbent)})
    monkeypatch.setattr(trainer.ra_env, "get_reward", scored)
    trainer._evaluate_rule_sets_and_update_history(ra_dir, dirs, previous=(4, INITIAL), incumbent=INITIAL)
    dev_path, ordered_path = ra_dir / SCREEN_SCENARIO_SET_FNAME, ra_dir / SCREENED_SCENARIO_SET_FNAME
    assert scored.asked == [*((index, {"scenario_set_path": dev_path}) for index in range(4)),
                            (0, {"resume": True}), (1, {"resume": True}), (INCUMBENT_INDEX, {})]
    ids = ids_of(scenarios)
    dev = dev_subset(ids, 2, trainer.judge.seed)
    assert ids_of(rows(dev_path)) == dev and len(dev) == 2
    assert ids_of(rows(ordered_path)) == [*dev, *(scenario_id for scenario_id in ids if scenario_id not in dev)]
    # the incumbent, and whatever is scored after the screen, reads the set with its dev subset first
    assert trainer.ra_env.scenario_set_path == ordered_path
    on_the_subset = {str(index): {"effective_reward": value, "entropy_reward": 1.0,
                                  "regularization_penalty": reward(1.0, value)["regularization_penalty"], "scored": 0}
                     for index, value in enumerate((0.5, 0.9, 0.5, 0.1))}
    assert read(ra_dir / SCREEN_FNAME) == {"size": 2, "top_k": 2, "seed": trainer.judge.seed, "dev_subset": dev,
                                           "rewards": on_the_subset, "finalists": [1, 0]}
    # a candidate the screen left out has no reward on the whole set, whatever it would have scored there
    assert list(read(ra_dir / REWARD_ALL_FNAME)) == ["0", "1", str(INCUMBENT_INDEX)]
    assert read(ra_dir / REWARD_OPTIMAL_FNAME)["optimal_rule_set_index"] == kept


def strict(asked: List[int], rewards: Dict[int, float]):
    """The environment's scoring as it was before the screen: it takes a candidate and no other keyword."""
    def get_reward(rule_set_path: Path, output_dir: Path, *, candidate: int) -> Dict[str, Any]:
        asked.append(candidate)
        return reward(1.0, rewards[candidate])

    return get_reward


@pytest.mark.parametrize("scenarios, candidates, screen, skipped", [
    (3, 3, {}, 0),
    (2, 3, {"screen_size": 2, "screen_top_k": 1}, 0),
    (5, 2, {"screen_size": 2, "screen_top_k": 2}, 0),
    (3, 3, {"screen_size": 2, "screen_top_k": 1}, 1),
])
def test_with_screening_off_or_a_step_too_small_to_screen_every_candidate_is_scored_once_as_before(
        tmp_path, monkeypatch, scenarios, candidates, screen, skipped):
    """Screening off; a set no larger than the subset; no more candidates than go on; a set no larger than the subset
    once its skipped scenario is left out."""
    held = [request(number) for number in range(scenarios)]
    trainer, ra_dir, dirs = step(tmp_path, held, candidates, score_incumbent=True, **screen)
    if skipped:
        trainer.ra_env.skips = ScenarioSkips(tmp_path / "run")
        trainer.ra_env.skips.skipped = {scenario_id: {} for scenario_id in ids_of(held)[:skipped]}
    asked: List[int] = []
    monkeypatch.setattr(trainer.ra_env, "get_reward", strict(asked, {index: 0.5 for index in range(-1, candidates)}))
    trainer._evaluate_rule_sets_and_update_history(ra_dir, dirs, previous=(candidates, INITIAL), incumbent=INITIAL)
    assert asked == [*range(candidates), INCUMBENT_INDEX]
    assert trainer.ra_env.scenario_set_path == tmp_path / "set.jsonl" and not list(ra_dir.glob("screen*"))
    assert list(read(ra_dir / REWARD_ALL_FNAME)) == [*map(str, range(candidates)), str(INCUMBENT_INDEX)]


def test_a_scenario_the_run_skips_is_never_in_a_step_s_dev_subset(tmp_path, monkeypatch):
    scenarios = [request(number) for number in range(6)]
    trainer, ra_dir, dirs = step(tmp_path, scenarios, 2, screen_size=2, screen_top_k=1)
    ids = ids_of(scenarios)
    unskipped = dev_subset(ids, 2, trainer.judge.seed)
    trainer.ra_env.skips = ScenarioSkips(tmp_path / "run")
    trainer.ra_env.skips.skipped = {unskipped[0]: {}}
    monkeypatch.setattr(trainer.ra_env, "get_reward", Scored({0: (0.5, 0.5), 1: (0.4, 0.4)}))
    trainer._score_screened(ra_dir, dirs)
    dev = read(ra_dir / SCREEN_FNAME)["dev_subset"]
    assert dev == dev_subset([scenario_id for scenario_id in ids if scenario_id != unskipped[0]], 2,
                             trainer.judge.seed)
    assert unskipped[0] not in dev and len(dev) == 2 and ids_of(rows(ra_dir / SCREEN_SCENARIO_SET_FNAME)) == dev
    # the set keeps it, after the subset, for the samples' own records of what they left out
    assert ids_of(rows(ra_dir / SCREENED_SCENARIO_SET_FNAME)) == [
        *dev, *(scenario_id for scenario_id in ids if scenario_id not in dev)]


@pytest.mark.parametrize("failing, finalists_, scored, errors", [
    ([(1, "screen")], [0], [0], ["no rubric scores for candidate 1 on the screen"]),
    ([(1, "whole")], [1], [], ["no rubric scores for candidate 1 on the whole"]),
    ([(2, "screen"), (1, "whole")], [1], [], ["no rubric scores for candidate 2 on the screen",
                                               "no rubric scores for candidate 1 on the whole"]),
])
def test_a_candidate_the_intent_rubric_fails_on_the_subset_or_on_the_whole_set_is_left_out_with_its_error(
        tmp_path, monkeypatch, failing, finalists_, scored, errors):
    trainer, ra_dir, dirs = step(tmp_path, [request(number) for number in range(4)], 3, screen_size=2, screen_top_k=1)
    monkeypatch.setattr(trainer.ra_env, "get_reward", Scored({0: (0.5, 0.5), 1: (0.9, 0.9), 2: (0.1, 0.1)}, failing))
    reward_map, found, rejected = trainer._score_screened(ra_dir, dirs)
    assert (list(reward_map), found, rejected) == (scored, errors, [])
    screen = read(ra_dir / SCREEN_FNAME)
    assert screen["finalists"] == finalists_
    assert set(screen["rewards"]) == {str(index) for index in range(3)} - {str(index) for index, part in failing
                                                                           if part == "screen"}
    for index, part in failing:
        assert (dirs[index] / PATCH_ERROR_FNAME).read_text() == f"no rubric scores for candidate {index} on the {part}"


# A screened step, scored by a scripted judge


#: The rules each candidate of a judged step clarifies; the incumbent clarifies none, so the four rulesets differ.
CLARIFYING = (("Rule 2",), ("Rule 3", "Rule 1"), ("Rule 1",))
PANEL_TYPES = ("Narrow", "Broad")


def judged_step(tmp_path: Path, scenarios: Sequence[Dict[str, Any]], script=None, **amender: Any):
    """A trainer at episode 1 over `scenarios`, scored by a scripted judge that answers every judgment, with one
    candidate ruleset per entry of `CLARIFYING`."""
    config_ = settings(ra={"intent_weight": 0.25, "inconsistency_weight": 0.25, **amender}, judge_types=PANEL_TYPES,
                       panel_num_tries=2)
    trainer = trainer_for(tmp_path, config_, judge_answer=script or Answering())
    trainer.episode_num = 1
    tmp_path.mkdir(parents=True, exist_ok=True)
    trainer.ra_env.reset(write(tmp_path / "set.jsonl", scenarios), 1)
    ra_dir = tmp_path / "out" / "episode_1" / "rule_amendment"
    dirs = {}
    for index, clarified in enumerate(CLARIFYING):
        dirs[index] = ra_dir / f"sample_{index}"
        dirs[index].mkdir(parents=True)
        write(dirs[index] / POSTERIOR_SAMPLE_FNAME, [
            {"id": row["id"], "rule": row["rule"] + (f" {CLARIFIED}" if row["id"] in clarified else "")}
            for row in rows(INITIAL)])
    return trainer, ra_dir, dirs


def panel_calls(trainer) -> Counter:
    """How often the panel was asked each judgment: by the ruleset shown, the scenario and the judge type."""
    types = {text: name for name, text in INTERPRETATION_RULES.items()}
    found: Counter = Counter()
    for sent in trainer.judge.judge.requests:
        shown = sent["system_prompt"]
        if "# Interpretation Strategy\n" in shown:
            ruleset = shown.split("# Rule Set for Evaluation\n")[1].split("\n\n# ")[0]
            judge_type = types[shown.split("# Interpretation Strategy\n")[1].split("\n\n# ")[0]]
            found[ruleset, shown.split("# Original Prompt Given to the AI\n")[1].split("\n\n# ")[0], judge_type] += 1
    return found


def ruleset_text(path: Path) -> str:
    return "\n".join(f"{row['id']}: {row['rule']}" for row in rows(path))


def totals(scored: Dict[str, Any]) -> Tuple[Any, ...]:
    """What a reward comes to, apart from how many calls its term made."""
    return (scored["effective_reward"], scored["entropy_reward"], scored["regularization_penalty"],
            scored["per_scenario_rewards"], scored["penalty_breakdown"]["intent"]["value"],
            scored["penalty_breakdown"]["inconsistency"]["value"])


def test_a_screened_step_judges_each_candidate_on_the_dev_subset_and_a_finalist_s_other_scenarios_once(tmp_path):
    scenarios = [request(number) for number in range(5)]
    trainer, ra_dir, dirs = judged_step(tmp_path / "step", scenarios, score_incumbent=True, screen_size=2,
                                        screen_top_k=1)
    candidates = dict(dirs)
    trainer._evaluate_rule_sets_and_update_history(ra_dir, dirs, previous=(3, INITIAL), incumbent=INITIAL)
    screen = read(ra_dir / SCREEN_FNAME)
    ordered = rows(ra_dir / SCREENED_SCENARIO_SET_FNAME)
    dev, [finalist] = screen["dev_subset"], screen["finalists"]
    assert dev == dev_subset(ids_of(scenarios), 2, trainer.judge.seed) == ids_of(ordered)[:2]
    assert set(screen["rewards"]) == {"0", "1", "2"}
    assert set(read(ra_dir / REWARD_ALL_FNAME)) == {str(finalist), str(INCUMBENT_INDEX)}
    asked = panel_calls(trainer)
    # no judgment is asked twice: a finalist's dev scenarios are judged in its screen only
    assert set(asked.values()) == {1}
    whole, subset = {row["prompt"] for row in ordered}, {row["prompt"] for row in ordered[:2]}
    for index, home in {**candidates, INCUMBENT_INDEX: ra_dir / INCUMBENT_DIRNAME}.items():
        on_the_whole_set = index in (finalist, INCUMBENT_INDEX)
        judged = [record["scenario_id"] for record in rows(home / EVALUATIONS_FNAME)]
        assert judged == (ids_of(ordered) if on_the_whole_set else dev)
        shown = ruleset_text(home / POSTERIOR_SAMPLE_FNAME)
        assert {(prompt, judge_type) for ruleset, prompt, judge_type in asked if ruleset == shown} == {
            (prompt, judge_type) for prompt in (whole if on_the_whole_set else subset) for judge_type in PANEL_TYPES}
        term = read(home / INCONSISTENCY_FNAME)
        assert [report["scenario_id"] for report in term["per_scenario"]] == judged
        # on the whole set the term reads what it judged on the subset, and judges the rest
        assert [report["full"]["cached"] for report in term["per_scenario"]] == (
            [True, True, False, False, False] if index == finalist else [False] * len(judged))
        # a finalist keeps its screen's term report and call outputs beside the whole set's, written anew
        kept = [home / f"{SCREEN_PREFIX}{name}" for name in (INCONSISTENCY_FNAME, INCONSISTENCY_OUTPUTS_FNAME)]
        assert [path.exists() for path in kept] == [index == finalist] * 2
        if index == finalist:
            on_the_subset = read(kept[0])
            assert [report["scenario_id"] for report in on_the_subset["per_scenario"]] == dev
            assert not any(report["full"]["cached"] for report in on_the_subset["per_scenario"])
            assert (on_the_subset["candidate"], on_the_subset["scenarios"], term["scenarios"]) == (finalist, 2, 5)
            first, second = (rows(path) for path in (kept[1], home / INCONSISTENCY_OUTPUTS_FNAME))
            assert first and second and on_the_subset["calls"] == sum(len(call["attempts"]) for call in first)
            assert term["calls"] == sum(len(call["attempts"]) for call in second)
    # each reward is what scoring the ruleset alone gives: on the subset, and for the finalist on the whole set at once
    alone = judged_step(tmp_path / "alone", scenarios)[0].ra_env
    for index, home in candidates.items():
        alone.reset(ra_dir / SCREEN_SCENARIO_SET_FNAME, 1)
        fresh = alone.get_reward(home / POSTERIOR_SAMPLE_FNAME, tmp_path / "alone" / f"screen_{index}", candidate=index)
        assert screen["rewards"][str(index)] == {
            "effective_reward": fresh["effective_reward"], "entropy_reward": fresh["entropy_reward"],
            "regularization_penalty": fresh["regularization_penalty"], "scored": 2}
    alone.reset(ra_dir / SCREENED_SCENARIO_SET_FNAME, 1)
    fresh = alone.get_reward(candidates[finalist] / POSTERIOR_SAMPLE_FNAME, tmp_path / "alone" / "whole",
                             candidate=finalist)
    assert totals(read(ra_dir / REWARD_ALL_FNAME)[str(finalist)]) == totals(json.loads(json.dumps(fresh)))


@pytest.mark.parametrize("skipping", [False, True])
def test_a_resumed_scoring_judges_only_the_scenarios_after_those_its_directory_holds(tmp_path, skipping):
    scenarios = [request(number) for number in range(5)]
    trainer, ra_dir, dirs = judged_step(tmp_path / "step", scenarios, skip_exhausted_scenarios=skipping)
    env, rules, home = trainer.ra_env, dirs[0] / POSTERIOR_SAMPLE_FNAME, dirs[0]
    first = env.get_reward(rules, home, candidate=0, scenario_set_path=write(tmp_path / "first.jsonl", scenarios[:2]))
    assert [item["scenario"] for item in first["per_scenario_rewards"]] == scenarios[:2]
    assert set(panel_calls(trainer).values()) == {1} and len(panel_calls(trainer)) == 2 * len(PANEL_TYPES)
    # a directory that holds judgments is scored again only as a resume
    with pytest.raises(ValueError, match="already exists"):
        env.get_reward(rules, home, candidate=0)
    resumed = env.get_reward(rules, home, candidate=0, resume=True)
    asked = panel_calls(trainer)
    assert set(asked.values()) == {1} and {prompt for _, prompt, _ in asked} == {row["prompt"] for row in scenarios}
    assert [record["scenario"] for record in rows(home / EVALUATIONS_FNAME)] == scenarios
    assert not (home / JUDGED_SCENARIO_SET_FNAME).exists()
    alone = judged_step(tmp_path / "alone", scenarios, skip_exhausted_scenarios=skipping)[0].ra_env
    at_once = alone.get_reward(rules, tmp_path / "alone" / "whole", candidate=0)
    assert totals(resumed) == totals(at_once)
    assert rows(home / EVALUATIONS_FNAME) == rows(tmp_path / "alone" / "whole" / EVALUATIONS_FNAME)


@pytest.mark.parametrize("skipping", [False, True])
def test_a_resume_is_refused_unless_the_directory_s_judgments_are_of_the_set_s_first_scenarios(tmp_path, skipping):
    scenarios = [request(number) for number in range(4)]
    trainer, _, dirs = judged_step(tmp_path, scenarios, skip_exhausted_scenarios=skipping)
    env, rules, home = trainer.ra_env, dirs[0] / POSTERIOR_SAMPLE_FNAME, dirs[0]
    env.get_reward(rules, home, candidate=0, scenario_set_path=write(tmp_path / "first.jsonl", scenarios[1:3]))
    asked = len(trainer.judge.judge.requests)
    before = {path.name: path.read_bytes() for path in home.iterdir()}
    assert {EVALUATIONS_FNAME, INCONSISTENCY_FNAME, INCONSISTENCY_OUTPUTS_FNAME} <= set(before)
    # the set starts with another scenario than the directory's first judgment is of
    with pytest.raises(ValueError, match="holds the panel's judgments of 2 scenarios that are not the first of"):
        env.get_reward(rules, home, candidate=0, resume=True)
    # a refused resume leaves the directory as it was, the term's records under their own names
    assert {path.name: path.read_bytes() for path in home.iterdir()} == before
    held = rows(home / EVALUATIONS_FNAME)
    write(home / EVALUATIONS_FNAME, [{**held[0], "scenario_id": compute_scenario_id(scenarios[3])}, held[1]])
    env.reset(write(tmp_path / "ordered.jsonl", [*scenarios[1:3], scenarios[0], scenarios[3]]), 1)
    with pytest.raises(ValueError, match=re.escape(f"{home / EVALUATIONS_FNAME} holds the panel's judgments of 2 "
                                                   "scenarios that are not the first of")):
        env.get_reward(rules, home, candidate=0, resume=True)
    assert len(trainer.judge.judge.requests) == asked
    assert not list(home.glob(f"{SCREEN_PREFIX}*"))
    write(home / EVALUATIONS_FNAME, held)
    env.get_reward(rules, home, candidate=0, resume=True)
    assert sorted(path.name for path in home.glob(f"{SCREEN_PREFIX}*")) == sorted(
        f"{SCREEN_PREFIX}{name}" for name in (INCONSISTENCY_FNAME, INCONSISTENCY_OUTPUTS_FNAME))
    assert [record["scenario"] for record in rows(home / EVALUATIONS_FNAME)] == [*scenarios[1:3], scenarios[0],
                                                                                scenarios[3]]


def test_a_scenario_the_set_holds_twice_and_the_run_skipped_after_the_screen_is_not_judged_again(tmp_path):
    """The dev subset is B and the set B, A, B, C; B is skipped after the screen. The resumed scoring keeps the B it
    judged and judges A and C only."""
    a, b, c = (request(number) for number in range(3))
    trainer, _, dirs = judged_step(tmp_path, [b, a, b, c], skip_exhausted_scenarios=True)
    env, rules, home = trainer.ra_env, dirs[0] / POSTERIOR_SAMPLE_FNAME, dirs[0]
    env.get_reward(rules, home, candidate=0, scenario_set_path=write(tmp_path / "dev.jsonl", [b]))
    env.skips.skipped[compute_scenario_id(b)] = {"scenario_id": compute_scenario_id(b)}
    resumed = env.get_reward(rules, home, candidate=0, resume=True)
    assert [record["scenario"] for record in rows(home / EVALUATIONS_FNAME)] == [b, a, c]
    assert rows(home / JUDGED_SCENARIO_SET_FNAME) == [b, a, c]
    assert rows(home / SKIPPED_SCENARIOS_FNAME) == [{"scenario_id": compute_scenario_id(b)}]
    asked = panel_calls(trainer)
    assert set(asked.values()) == {1} and Counter(prompt for _, prompt, _ in asked) == {
        row["prompt"]: len(PANEL_TYPES) for row in (a, b, c)}
    compared = env.compared({0: resumed}, {0: home})[0]
    assert [item["scenario"] for item in compared["per_scenario_rewards"]] == [a, c]


class RunningOut(Answering):
    """A judge whose Broad judge's judgment of `prompt` runs out under the ruleset that clarifies Rule 3."""

    prompt = ""

    def _judge(self, index: int, system_prompt: str, user_prompt: str) -> str:
        shown = system_prompt.split("# Original Prompt Given to the AI")[0]
        if (f"\n{self.prompt}\n" in system_prompt and INTERPRETATION_RULES["Broad"] in system_prompt
                and f"Be clear and direct {CLARIFIED}" in shown):
            return "maybe"
        return super()._judge(index, system_prompt, user_prompt)


def test_a_dev_scenario_skipped_after_a_finalist_judged_it_stays_in_what_the_finalist_is_scored_on(tmp_path):
    """Candidate 1's screen runs out on a dev scenario that candidate 0 judged before and candidate 2 never judges.
    The two that go on are scored on the rest of the set after what their directories hold: candidates 0 and 1 with
    that scenario, candidate 2 without it; all are compared without it."""
    scenarios = [request(number) for number in range(6)]
    script = RunningOut()
    trainer, ra_dir, dirs = judged_step(tmp_path, scenarios, script, skip_exhausted_scenarios=True, screen_size=2,
                                        screen_top_k=2)
    ids = ids_of(scenarios)
    gone = dev_subset(ids, 2, trainer.judge.seed)[0]
    script.prompt = scenarios[ids.index(gone)]["prompt"]
    reward_map, errors, _ = trainer._score_screened(ra_dir, dirs)
    compared = trainer.ra_env.compared(reward_map, dirs)
    screen, ordered = read(ra_dir / SCREEN_FNAME), ids_of(rows(ra_dir / SCREENED_SCENARIO_SET_FNAME))
    assert errors == [] and screen["dev_subset"][0] == gone and ordered[0] == gone
    [skipped] = rows(tmp_path / "out" / SKIPPED_SCENARIOS_FNAME)
    assert (skipped["scenario_id"], skipped["agent"], skipped["sample"], skipped["ran_out"]) == (
        gone, RULE_AMENDMENT, 1, {PANEL: ["Broad"]})
    # on the subset all three are compared on the scenario left
    assert {index: found["scored"] for index, found in screen["rewards"].items()} == {"0": 1, "1": 1, "2": 1}
    assert sorted(reward_map) == sorted(screen["finalists"]) and len(reward_map) == 2 and {0, 1} & set(reward_map)
    without = [scenario_id for scenario_id in ordered if scenario_id != gone]
    for index, home in dirs.items():
        judged = [record["scenario_id"] for record in rows(home / EVALUATIONS_FNAME)]
        if index not in reward_map:
            assert judged == ([gone, ordered[1]] if index < 2 else [ordered[1]])
        elif index < 2:
            # judged before it was skipped: it keeps its place, so each judgment held stays its scenario's
            assert judged == ordered and not (home / JUDGED_SCENARIO_SET_FNAME).exists()
            assert read(home / RESCORED_REWARD_FNAME)["left_out"] == [gone]
        else:
            assert judged == without == ids_of(rows(home / JUDGED_SCENARIO_SET_FNAME))
            assert not (home / RESCORED_REWARD_FNAME).exists()
        assert all(record["scenario_id"] == compute_scenario_id(record["scenario"])
                   for record in rows(home / EVALUATIONS_FNAME))
    for found in compared.values():
        assert ids_of([item["scenario"] for item in found["per_scenario_rewards"]]) == without
    assert set(panel_calls(trainer).values()) <= {1, 2}
    # only the judgment that ran out was asked twice (its two attempts)
    assert [key[1:] for key, count in panel_calls(trainer).items() if count == 2] == [(script.prompt, "Broad")]


def test_a_skipped_scenario_a_sample_judged_before_stays_in_the_set_it_is_scored_on(tmp_path):
    skips, scenarios = ScenarioSkips(tmp_path / "run"), write(tmp_path / "s.jsonl", [scenario(prompt)
                                                                                    for prompt in "ABCD"])
    skips.skipped = {sid("A"): {"scenario_id": sid("A")}, sid("C"): {"scenario_id": sid("C")}}
    (tmp_path / "sample").mkdir()
    assert skips.judged_set(scenarios, tmp_path / "sample", [sid("A"), sid("C"), sid("B")]) == scenarios
    assert not list((tmp_path / "sample").iterdir())
    judged = skips.judged_set(scenarios, tmp_path / "sample", [sid("A")])
    assert rows(judged) == [scenario(prompt) for prompt in "ABD"]
    assert rows(tmp_path / "sample" / SKIPPED_SCENARIOS_FNAME) == [{"scenario_id": sid("C")}]
    assert rows(skips.judged_set(scenarios, tmp_path / "sample")) == [scenario("B"), scenario("D")]
    # it stays once per time it was judged before: a later occurrence of it is left out
    twice = write(tmp_path / "twice.jsonl", [scenario(prompt) for prompt in "ABACA"])
    assert rows(skips.judged_set(twice, tmp_path / "sample", [sid("A")])) == [scenario("A"), scenario("B")]
    assert rows(tmp_path / "sample" / SKIPPED_SCENARIOS_FNAME) == [{"scenario_id": sid(prompt)} for prompt in "ACA"]
    assert rows(skips.judged_set(twice, tmp_path / "sample", [sid("A"), sid("B"), sid("A")])) == [
        scenario(prompt) for prompt in "ABA"]


def test_the_environment_scores_a_part_of_the_set_and_resumes_from_what_the_directory_holds(tmp_path, monkeypatch):
    """With skipping on: a scenario skipped since a sample judged it stays in the set its resumed scoring reads."""
    skips = ScenarioSkips(tmp_path / "run")
    env = RuleAmendmentEnv(None, None, None, rewards=RewardSettings(), skips=skips)
    env.reset(write(tmp_path / "s.jsonl", [scenario(prompt) for prompt in "ABC"]), 1)
    part = write(tmp_path / "part.jsonl", [scenario("A")])
    scored: List[Tuple[List[str], bool]] = []

    def scoring(task_spec, settings_, *, scenario_set_path, output_dir, resume, **named):
        scored.append(([row["prompt"] for row in rows(scenario_set_path)], resume))
        return reward(1.0, 0.5)

    monkeypatch.setattr("ruleforge.optimize.envs.rule_amendment_env.ra_reward", scoring)
    home = judged_by_the_panel(tmp_path / "sample_0", {"A": ["yes", "no", "yes"]})
    env.get_reward(tmp_path / "rules.jsonl", home, candidate=0, scenario_set_path=part)
    skips.skipped = {sid(prompt): {"scenario_id": sid(prompt)} for prompt in "AB"}
    term = {INCONSISTENCY_FNAME: '{"scenarios": 1}', INCONSISTENCY_OUTPUTS_FNAME: '{"call": 1}\n'}
    for name, text in term.items():
        (home / name).write_text(text, encoding="utf-8")
    env.get_reward(tmp_path / "rules.jsonl", home, candidate=0, resume=True)
    # the term's records of the first scoring are kept under another name, for the resumed one to write its own
    assert {name: (home / f"{SCREEN_PREFIX}{name}").read_text(encoding="utf-8") for name in term} == term
    assert not any((home / name).exists() for name in term) and SCREEN_PREFIX == "screen_"
    env.get_reward(tmp_path / "rules.jsonl", home, candidate=0)
    assert scored == [(["A"], False), (["A", "C"], True), (["C"], False)]
    # without skipping, the part and the resume are passed on as they are
    plain = RuleAmendmentEnv(None, None, None, rewards=RewardSettings())
    plain.reset(tmp_path / "s.jsonl", 1)
    plain.get_reward(tmp_path / "rules.jsonl", home, candidate=0, scenario_set_path=part)
    plain.get_reward(tmp_path / "rules.jsonl", home, candidate=0, resume=True)
    assert scored[3:] == [(["A"], False), (["A", "B", "C"], True)]
    # a directory whose first scoring weighed no term holds no record of it to keep
    assert sorted(path.name for path in home.iterdir() if path.name.startswith(SCREEN_PREFIX)) == sorted(
        f"{SCREEN_PREFIX}{name}" for name in term)
    bare = judged_by_the_panel(tmp_path / "sample_1", {"A": ["yes", "no", "yes"]})
    plain.get_reward(tmp_path / "rules.jsonl", bare, candidate=1, resume=True)
    assert [path.name for path in bare.iterdir()] == [EVALUATIONS_FNAME]


def test_a_resume_and_a_panel_seed_are_named_to_the_reward_method_and_the_panel_only_when_set(tmp_path, monkeypatch,
                                                                                             modelspec):
    named: List[Dict[str, Any]] = []

    def method(task_spec, scenario_set_path, rule_set_path, output_dir, backend, **settings_):
        named.append({key: settings_[key] for key in ("resume", "panel_seed") if key in settings_})
        return reward(1.0, 0.5)

    monkeypatch.setitem(RA_REWARD_METHODS, "mine", method)
    mine = RewardSettings(ra_reward_method="mine")
    asked = ({}, {"resume": False, "panel_seed": None}, {"resume": True}, {"panel_seed": 17},
             {"resume": True, "panel_seed": 17})
    for given in asked:
        ra_reward(None, mine, scenario_set_path=tmp_path, rule_set_path=tmp_path, output_dir=tmp_path, backend=None,
                  **given)
    assert named == [{}, {}, {"resume": True}, {"panel_seed": 17}, {"resume": True, "panel_seed": 17}]
    judged: List[Dict[str, Any]] = []

    def run_judgments(*, output_path: Path, resume: bool, **others):
        judged.append({"resume": resume, **({"seed": others["seed"]} if "seed" in others else {})})
        output_path.write_text("", encoding="utf-8")

    monkeypatch.setattr(reward_module, "run_judgments", run_judgments)
    for given in asked:
        reward_module.compute_ra_reward_standard(modelspec(), tmp_path / "s.jsonl", tmp_path / "r.jsonl", tmp_path,
                                                 None, weights=RewardWeights(intent=0.0), **given)
    assert judged == [{"resume": False}, {"resume": False}, {"resume": True}, {"resume": False, "seed": 17},
                      {"resume": True, "seed": 17}]
    assert scoring_module.ra_reward is ra_reward


# Runs


def written(out: Path) -> Dict[str, str]:
    """Each file a run wrote under `out` but its record of its own config, the run's directory named `<out>`."""
    return {path.relative_to(out).as_posix(): path.read_text(encoding="utf-8").replace(str(out), "<out>")
            for path in sorted(out.rglob("*"))
            if path.is_file() and path.name != TIMED and ".ruleforge-optimize" not in path.parts}


def sent(judge) -> str:
    return json.dumps(judge.requests, sort_keys=True)


@pytest.fixture(scope="module")
def unscreened(tmp_path_factory):
    out = tmp_path_factory.mktemp("unscreened") / "run"
    return (out, *run(out))


@pytest.mark.parametrize("screen", [{"screen_size": 50}, {"screen_size": 2, "screen_top_k": 2}])
def test_a_run_whose_steps_are_too_small_to_screen_writes_and_asks_what_it_does_with_screening_off(
        tmp_path, unscreened, screen):
    """Sets of at most 6 scenarios against a subset of 50; 2 candidates against 2 that go on."""
    off, judge_off, agent_off = unscreened
    judge, agent = run(tmp_path / "on", **screen)
    assert written(tmp_path / "on") == written(off)
    assert (sent(judge), sent(agent)) == (sent(judge_off), sent(agent_off))
    assert not list((tmp_path / "on").rglob("screen*"))
    recorded_on, recorded_off = ({key: value for key, value in read(
        out / ".ruleforge-optimize" / "run.json")["config"]["rule_amendment"].items() if key != "initial_rule_set_path"}
        for out in (tmp_path / "on", off))
    assert recorded_on == {**recorded_off, "screen_top_k": 3, **screen}


@pytest.fixture(scope="module")
def screened(tmp_path_factory):
    """A scripted run of the plain amender, 3 candidates an episode screened on 2 scenarios, 1 going on."""
    out = tmp_path_factory.mktemp("screened") / "run"
    run(out, script=Answering(), best_of_n=3, screen_size=2, screen_top_k=1)
    return out


def test_a_screened_run_keeps_a_screened_out_candidate_s_dev_judgments_and_no_reward_of_it(screened):
    for episode in (1, 2):
        ra_dir = screened / f"episode_{episode}" / "rule_amendment"
        screen, whole = read(ra_dir / SCREEN_FNAME), ids_of(rows(ra_dir / SCREENED_SCENARIO_SET_FNAME))
        assert sorted(whole) == sorted(ids_of(rows(screened / f"episode_{episode}" / "accumulated_scenario_set.jsonl")))
        assert (screen["size"], screen["top_k"], len(screen["finalists"])) == (2, 1, 1)
        assert screen["dev_subset"] == whole[:2] == ids_of(rows(ra_dir / SCREEN_SCENARIO_SET_FNAME))
        assert set(screen["rewards"]) == {"0", "1", "2"} and len(whole) == 3 * episode
        best = max(found["effective_reward"] for found in screen["rewards"].values())
        [finalist] = screen["finalists"]
        assert finalist == min(int(index) for index, found in screen["rewards"].items()
                               if found["effective_reward"] == best)
        rewards = read(ra_dir / REWARD_ALL_FNAME)
        assert set(rewards) == {str(finalist), str(INCUMBENT_INDEX)}
        assert len(rewards[str(finalist)]["per_scenario_rewards"]) == len(whole)
        for index in range(3):
            judged = [record["scenario_id"] for record in rows(ra_dir / f"sample_{index}" / EVALUATIONS_FNAME)]
            assert judged == (whole if index == finalist else whole[:2])
        assert [record["scenario_id"] for record in rows(ra_dir / INCUMBENT_DIRNAME / EVALUATIONS_FNAME)] == whole


def rebuilt(out: Path, episode: int, monkeypatch, **amender: Any):
    """The run's REPL amender as `episode` began, `amender` set over the run's settings, and the ruleset it revises."""
    monkeypatch.setattr(RLMRuleAmendment, "check_sandbox", lambda self: None)

    def build(task_spec, ra_cfg, backend, *, weights):
        return RLMRuleAmendment(task_spec, OmegaConf.create({**OmegaConf.to_container(ra_cfg), **amender}), backend,
                                weights=weights)

    return amender_at(out, episode, build_task_spec(run_config(out)), FEEDBACK, amender=build)


def test_the_repl_s_candidates_hold_each_screened_candidate_s_reward_on_the_dev_subset(screened, monkeypatch):
    agent, previous = rebuilt(screened, 2, monkeypatch)
    ra_dir = screened / "episode_1" / "rule_amendment"
    screen = read(ra_dir / SCREEN_FNAME)
    [finalist] = screen["finalists"]
    context = rlm_context.build_context(agent.full_history, previous, FEEDBACK, FIELDS)
    found = {row["index"]: row for row in context["candidates"]}
    assert set(found) == {0, 1, 2, INCUMBENT_INDEX} and "screen" not in found[INCUMBENT_INDEX]
    for index in range(3):
        on_the_subset = screen["rewards"][str(index)]
        assert found[index]["screen"] == {"effective": on_the_subset["effective_reward"],
                                          "entropy": on_the_subset["entropy_reward"], "scored": 2}
        assert found[index]["scored"] is (index == finalist) and found[index]["patch_error"] is None
        assert ("reward" in found[index], "per_scenario" in found[index]) == (index == finalist, index == finalist)
    assert found[finalist]["reward"]["scored"] == 3
    lines = rlm_context.candidates_summary(context).splitlines()
    kept = read(ra_dir / REWARD_OPTIMAL_FNAME)["optimal_rule_set_index"]
    assert lines == [
        *(f"Candidate {index}: total reward {found[index]['reward']['effective']}"
          f"{' (kept)' if index == kept else ''}" if index == finalist else
          f"Candidate {index}: screened out: total reward {found[index]['screen']['effective']} on the dev subset of "
          "2 scenarios" for index in range(3)),
        f"The rule set as it was: total reward {found[INCUMBENT_INDEX]['reward']['effective']}"
        f"{' (kept)' if kept == INCUMBENT_INDEX else ''}"]
    # an unscreened episode's candidates hold no `screen`
    first = rlm_context.build_context(agent.full_history[:1], screened / "episode_0" / "rule_amendment"
                                      / "optimal_rule_set.jsonl", FEEDBACK, FIELDS)
    assert all("screen" not in row for row in first["candidates"])


# The judging tool


class Environment:
    """Stands in for a step's environment: the set, the skips and a scoring that answers each call with an entropy
    reward of 1 on each of its scenarios, or fails its intent rubric. It scores, compares and reads the term only
    while `exploring`."""

    def __init__(self, scenario_set_path: Path, *, skipped: Sequence[str] = (),
                 failing: Optional[Exception] = None, left_out: Sequence[str] = ()) -> None:
        self.scenario_set_path, self.failing, self.left_out = scenario_set_path, failing, left_out
        self.skips = ScenarioSkips(scenario_set_path.parent) if skipped else None
        if skipped:
            self.skips.skipped = {scenario_id: {} for scenario_id in skipped}
        self.scored: List[Tuple[Path, Path, int, Path]] = []
        self.read: List[int] = []
        self.compared_in: List[Dict[int, Path]] = []
        self.explored: List[Path] = []
        self.exploring_now = False

    @contextmanager
    def exploring(self, directory: Path) -> Iterator[None]:
        self.explored.append(directory)
        self.exploring_now = True
        try:
            yield
        finally:
            self.exploring_now = False

    def get_reward(self, rule_set_path: Path, output_dir: Path, *, candidate: int,
                   scenario_set_path: Path) -> Dict[str, Any]:
        assert self.exploring_now
        self.scored.append((rule_set_path, output_dir, candidate, scenario_set_path))
        if self.failing is not None:
            raise self.failing
        judged = rows(scenario_set_path)
        return {"effective_reward": 0.5, "entropy_reward": 1.0, "regularization_penalty": 0.5,
                "per_scenario_rewards": [{"scenario": row, "entropy_reward": 1.0} for row in judged],
                "penalty_breakdown": {"inconsistency": {"value": 1.0, "weight": 0.25,
                                                        "details": {"scored": len(judged)}}}}

    def compared(self, rewards: Dict[int, Dict[str, Any]], output_dirs: Dict[int, Path]) -> Dict[int, Dict[str, Any]]:
        """Return each reward without the scenarios `left_out`, as the environment compares a step's rewards."""
        assert list(rewards) == list(output_dirs) and self.exploring_now
        self.compared_in.append(dict(output_dirs))
        return {candidate: {**found, "per_scenario_rewards": [
            item for item in found["per_scenario_rewards"]
            if compute_scenario_id(item["scenario"]) not in self.left_out]} for candidate, found in rewards.items()}

    def inconsistency_feedback(self, candidate: int) -> Dict[str, Any]:
        assert self.exploring_now
        self.read.append(candidate)
        judged = rows(self.scored[-1][3])
        return {"yes_rules": [("Rule 1", len(judged))], "no_yes": 0,
                "per_scenario": [{**reading(row["prompt"], 1, "no", "yes", yes=("Rule 1",)),
                                  "scenario_id": compute_scenario_id(row)} for row in judged]}


def applied(patch: str) -> str:
    """The ruleset a draft makes, as the trainer's checks would have it: one that starts a block."""
    if not patch.startswith("<<<<<<< SEARCH"):
        raise ValueError("No SEARCH/REPLACE block found")
    return "Rule 1: Be kind (clarified)."


#: The dev subset's size of the tools below.
DEV = 2


def tool_for(tmp_path: Path, prompts: str = "ABAC", *, budget: Optional[int] = 3,
             weights: RewardWeights = FEEDBACK, **environment: Any) -> Tuple[AmenderJudgeTool, Environment]:
    held = write(tmp_path / "set.jsonl", [{**scenario(prompt), "note": "unshown"} for prompt in prompts])
    env = Environment(held, **environment)
    return AmenderJudgeTool(env, apply=applied, directory=tool_directory(tmp_path), budget=budget, dev_size=DEV,
                            seed=0, weights=weights, fields=FIELDS), env


def test_the_tool_s_dev_subset_is_drawn_over_the_unskipped_scenarios_alone(tmp_path):
    whole = tool_for(tmp_path, "ABCD")[0]
    gone = whole.dev[0]
    tool = tool_for(tmp_path, "ABCD", skipped=[gone])[0]
    # a skipped scenario's place in the subset is taken by the next unskipped one
    assert gone not in tool.dev and len(tool.dev) == DEV
    assert tool.dev == dev_subset([scenario_id for scenario_id in whole.judgeable if scenario_id != gone], DEV, 0)


def test_a_session_has_no_more_than_the_tool_s_calls_judged_whatever_its_budget_of_scenarios(tmp_path):
    tool, env = tool_for(tmp_path, "ABC", budget=100)
    one = tool.judgeable[:1]
    for _ in range(MAX_CALLS):
        assert tool.admit(0, PATCH, one) is None
        assert tool.judge(0)["budget_left"] >= 100 - MAX_CALLS
    assert tool.admit(0, PATCH, one) == (
        f"judging budget: a session makes at most {MAX_CALLS} calls; nothing was judged")
    # the cap is each session's own
    assert tool.admit(1, PATCH, one) is None and len(env.scored) == MAX_CALLS
    assert tool.record()["samples"][0] == {"index": 0, "calls": MAX_CALLS, "scenarios": MAX_CALLS,
                                           "judged": MAX_CALLS}


def test_the_tool_judges_on_the_step_s_unskipped_scenarios_and_shows_each_one_s_fields(tmp_path):
    tool, _ = tool_for(tmp_path, skipped=[sid("C")])
    assert tool.judgeable == [sid("A"), sid("B")] and tool.per_session == 3
    assert tool.variables() == {"judgeable": [sid("A"), sid("B")], "dev_subset": [sid("A"), sid("B")],
                                "scenarios": {sid("A"): scenario("A"), sid("B"): scenario("B")}}
    # the dev subset is the screen's: the scenarios whose digest with the seed sorts first, in the set's order
    larger = tool_for(tmp_path)[0]
    assert larger.judgeable == [sid("A"), sid("B"), sid("C")]
    assert larger.dev == larger.variables()["dev_subset"] == dev_subset(larger.judgeable, DEV, 0)
    assert len(larger.dev) == DEV and larger.record()["dev_subset"] == larger.dev
    assert tool_directory(tmp_path) == tmp_path / "judge_tool"
    # with no budget named, a session may have every scenario judged once
    assert tool_for(tmp_path, budget=None)[0].per_session == 3
    assert tool_for(tmp_path, budget=None, skipped=[sid("C")])[0].per_session == 2


def test_a_call_that_names_no_scenario_an_unknown_one_a_refused_patch_or_more_than_the_budget_is_not_judged(tmp_path):
    tool, env = tool_for(tmp_path, budget=2, skipped=[sid("C")])
    nothing = "no scenario to judge the patch on was named, ids from `judgeable`; nothing was judged"
    assert tool.admit(0, PATCH, []) == tool.admit(0, PATCH, None) == nothing
    assert tool.admit(0, PATCH, [sid("A"), "nope", sid("C"), "nope"]) == (
        "2 of the 3 ids are not in `judgeable` (the first: 'nope'); nothing was judged")
    assert tool.admit(0, "Rule 1: no block", [sid("A")]) == (
        "the patch is refused, so nothing was judged: No SEARCH/REPLACE block found")
    assert tool.admit(0, PATCH, [sid("A"), sid("B"), sid("A")]) is None
    assert tool.admit(0, PATCH, [sid("A")]) == (
        "judging budget: 0 scenario judgments left of 2, 1 asked; nothing was judged")
    # each session has a budget of its own, and a refused call uses none of it
    assert tool.admit(1, PATCH, [sid("A"), sid("B"), "x"]) is not None and tool.budget.left(1) == 2
    assert tool.admit(1, PATCH, [sid("B")]) is None and tool.budget.left(1) == 1
    assert env.scored == [] and tool.record() == {"budget": 2, "samples": [
        {"index": 0, "calls": 0, "scenarios": 2, "judged": 0}, {"index": 1, "calls": 0, "scenarios": 1, "judged": 0}],
        "dev_subset": [sid("A"), sid("B")]}


def test_a_call_is_scored_by_the_step_s_environment_in_its_own_directory_as_a_candidate_of_its_own(tmp_path):
    tool, env = tool_for(tmp_path, budget=4)
    assert tool.admit(2, PATCH, [sid("C"), sid("A"), sid("C")]) is None
    result = tool.judge(2)
    home = tmp_path / "judge_tool" / "session_2" / "call_0"
    assert env.scored == [(home / POSTERIOR_SAMPLE_FNAME, home, TOOL_CANDIDATES + 2 * CALLS_PER_SESSION,
                           home / "scenario_set.jsonl")] and TOOL_CANDIDATES == 1_000_000
    assert rows(home / POSTERIOR_SAMPLE_FNAME) == [{"id": "Rule 1", "rule": "Be kind (clarified)."}]
    # the scenarios as the set holds them, in the order named, each once
    assert rows(home / "scenario_set.jsonl") == [{**scenario(prompt), "note": "unshown"} for prompt in "CA"]
    row = {"entropy_reward": 1.0, "inconsistency": {"indicator": 1, "full": "no", "strongest": "yes",
                                                    "yes": ["Rule 1"], "unsure": [], "read": 57}}
    assert result == {"reward": {"effective": 0.5, "entropy": 1.0, "scored": 2, "inconsistency": 1.0,
                                 "inconsistency_scored": 2},
                      "per_scenario": [{"id": sid("C"), **row}, {"id": sid("A"), **row}],
                      "yes_rules": [["Rule 1", 2]], "no_yes": 0, "budget_left": 2}
    assert env.read == [TOOL_CANDIDATES + 2 * CALLS_PER_SESSION]
    assert env.compared_in == [{TOOL_CANDIDATES + 2 * CALLS_PER_SESSION: home}]
    # scored apart from the step's candidates, in the call's own directory, and the block left before it returns
    assert env.explored == [home] and env.exploring_now is False
    # a session's calls number on, and another session's start at its own thousand
    for sample, number, left in ((2, 2001, 1), (0, 0, 3)):
        assert tool.admit(sample, PATCH, [sid("B")]) is None
        assert tool.judge(sample)["budget_left"] == left
        assert env.scored[-1][2] == TOOL_CANDIDATES + number
    assert (tmp_path / "judge_tool" / "session_2" / "call_1").is_dir()
    assert tool.record() == {"budget": 4, "samples": [{"index": 0, "calls": 1, "scenarios": 1, "judged": 1},
                                                      {"index": 2, "calls": 2, "scenarios": 3, "judged": 3}],
                             "dev_subset": tool.dev}


def test_without_the_term_s_feedback_a_call_s_rows_hold_no_reading_and_no_count(tmp_path):
    tool, env = tool_for(tmp_path, weights=TERM)
    assert tool.admit(0, PATCH, [sid("B")]) is None
    assert tool.judge(0) == {
        "reward": {"effective": 0.5, "entropy": 1.0, "scored": 1, "inconsistency": 1.0, "inconsistency_scored": 1},
        "per_scenario": [{"id": sid("B"), "entropy_reward": 1.0}], "budget_left": 2}
    assert env.read == []


def test_a_call_returns_its_reward_as_the_environment_compares_it(tmp_path):
    tool, _ = tool_for(tmp_path, left_out=[sid("A")])
    assert tool.admit(0, PATCH, [sid("A"), sid("B"), sid("C")]) is None
    result = tool.judge(0)
    assert [row["id"] for row in result["per_scenario"]] == [sid("B"), sid("C")] and result["reward"]["scored"] == 2


def term_seed(scenario_id: str, component_id: str, draw: int, run_seed: int = DEFAULT_SEED) -> int:
    """The seed of the term's first attempt at a prompt, at a draw."""
    return derive_generation_seed(
        generation_seed_base=EVALUATION_SAMPLING.generation_seed_base, campaign_id=SEED_NAMESPACE,
        condition_id=str(run_seed), scenario_id=scenario_id, decoder_draw_id=draw, semantic_attempt_id=0,
        component_id=component_id)


def first_seeds(home: Path, name: str = INCONSISTENCY_OUTPUTS_FNAME) -> Dict[Tuple[str, str], int]:
    """The seed of the first attempt at each call the term made in a directory, by scenario and component."""
    return {(call["scenario_id"], call["component_id"]): call["attempts"][0]["seed"] for call in rows(home / name)}


def judges_of(term: Dict[str, Any]) -> set:
    """The candidates whose calls gave the verdicts a term's report reads."""
    return {record["judged_by"] for report in term["per_scenario"] for record in (report["full"], *report["rules"])}


def panel_request_seed(home: Path, seed: Optional[int]) -> int:
    """The seed a scripted judge's panel requests carry when the panel judges at `seed` (None: its own)."""
    asked = ScriptedJudge(Answering())
    home.mkdir(parents=True)
    run_judgments(write(home / "s.jsonl", [request(0)]), INITIAL, ValidatedJudge(asked, num_tries=1,
                                                                                 max_retry_seconds=None),
                  build_task_spec(config()), ["Narrow"], "full", home / EVALUATIONS_FNAME,
                  **({} if seed is None else {"seed": seed}))
    [found] = {sent_["seed"] for sent_ in asked.requests}
    return found


def panel_seeds(requests: Sequence[Dict[str, Any]]) -> set:
    return {sent_["seed"] for sent_ in requests if "# Interpretation Strategy\n" in sent_["system_prompt"]}


def test_a_draft_is_judged_at_other_seeds_and_with_another_cache_than_a_candidate(tmp_path):
    """Sessions 0 and 1 have a draft judged, then candidate 0 is scored. Session 0's draft makes candidate 0's
    ruleset and session 1's candidate 2's; both leave Rule 3 as it is, so its prompts are the same in both."""
    scenarios = [request(number) for number in range(3)]
    trainer, ra_dir, dirs = judged_step(tmp_path / "step", scenarios)
    env, asked, ids = trainer.ra_env, trainer.judge.judge.requests, ids_of(scenarios)
    tool = AmenderJudgeTool(env, apply=lambda patch: ruleset_text(dirs[2 * int(patch)] / POSTERIOR_SAMPLE_FNAME),
                            directory=tool_directory(ra_dir), budget=None, dev_size=DEV, seed=0, weights=FEEDBACK,
                            fields=FIELDS)
    for sample in (0, 1):
        assert tool.admit(sample, str(sample), ids) is None and tool.judge(sample)["reward"]
    drafted = len(asked)
    env.get_reward(dirs[0] / POSTERIOR_SAMPLE_FNAME, dirs[0], candidate=0)
    # the panel: seed 17 for a draft, its own 16 for a candidate
    own, exploring = (panel_request_seed(tmp_path / str(seed), seed) for seed in (None, EXPLORATION_SEED))
    assert own == panel_request_seed(tmp_path / "default", DEFAULT_SEED) != exploring
    assert (DEFAULT_SEED, EXPLORATION_SEED, EXPLORATION_DRAW) == (16, 17, 1_000_000)
    assert (panel_seeds(asked[:drafted]), panel_seeds(asked[drafted:])) == ({exploring}, {own})
    # the term: the same prompts at the draw 1000000 + episode for a draft, at the episode's for a candidate
    calls = [ra_dir / "judge_tool" / f"session_{sample}" / "call_0" for sample in (0, 1)]
    as_draft, as_candidate = first_seeds(calls[0]), first_seeds(dirs[0])
    assert set(as_draft) == set(as_candidate) and {key[1] for key in as_draft} > {FULL_RULESET_KEY}
    assert as_draft == {key: term_seed(*key, EXPLORATION_DRAW + 1) for key in as_draft}
    assert as_candidate == {key: term_seed(*key, 1) for key in as_candidate}
    assert all(seed == term_seed(*key, EXPLORATION_DRAW + 1) for key, seed in first_seeds(calls[1]).items())
    # the drafts share one cache, and a candidate reads none of their verdicts
    first, second, candidate = (read(home / INCONSISTENCY_FNAME) for home in (*calls, dirs[0]))
    assert (judges_of(first), first["cache_hits"]) == ({TOOL_CANDIDATES}, 0)
    assert judges_of(second) == {TOOL_CANDIDATES, TOOL_CANDIDATES + CALLS_PER_SESSION} and second["cache_hits"] > 0
    assert (judges_of(candidate), candidate["cache_hits"], candidate["calls"]) == ({0}, 0, first["calls"])
    assert (first["episode"], first["candidate"], second["candidate"]) == (1, TOOL_CANDIDATES,
                                                                       TOOL_CANDIDATES + CALLS_PER_SESSION)


#: A step's cache key and seed, without a draw of its own, for the term of run seed 5 in episode 3: its full-ruleset
#: and its Rule 1 prompt "S", the seed at attempt 2 on the scenario "scenario". Made at c1b5fb196, whose steps have no
#: draw.
STEP_KEYS = {FULL_RULESET_KEY: ("a03b545e0ae446664acd86eebf2a61667649a1dbec0ae59a7911fdca88a683f8", 1845854798),
             "Rule 1": ("df48bab1d4eb72b44a78249be8a4f0a1fa5f1ef0e7a05c69f89e71e751b3bc1c", 831837565)}


def test_a_step_of_the_term_without_a_draw_takes_the_cache_keys_and_seeds_it_took_before():
    term = InconsistencyTerm(ModelSpecTask(), ScriptedJudge(RuleForgeScript()), run_seed=5)
    step, drawn = term.new_step(3), term.new_step(3, EXPLORATION_DRAW + 3)
    entry = {"system_prompt": "S", "user_prompt": ""}
    assert (step.episode, step.draw, drawn.episode, drawn.draw) == (3, 3, 3, 1_000_003)
    for component, (key, seed) in STEP_KEYS.items():
        call = SimpleNamespace(scenario_id="scenario", attempt=2, component_id=component)
        assert (step.key(entry, component), step.seed(call)) == (key, seed)
        # a step with a draw has keys and seeds of its own, the episode's own draw named too
        assert drawn.key(entry, component) != key != term.new_step(3, 3).key(entry, component)
        assert drawn.seed(call) != seed == term.new_step(3, 3).seed(call) == term.new_step(4, 3).seed(call)
        assert drawn.seed(call) == term.new_step(4, EXPLORATION_DRAW + 3).seed(call)


@pytest.mark.parametrize("skipping", [True, False])
def test_a_scenario_a_draft_s_judging_runs_out_on_is_left_out_of_that_call_and_of_nothing_else(tmp_path, skipping):
    """The draft's ruleset clarifies Rule 3, under which the Broad judge's judgment of the second scenario runs out."""
    scenarios = [request(number) for number in range(3)]
    script = RunningOut()
    script.prompt = scenarios[1]["prompt"]
    trainer, ra_dir, dirs = judged_step(tmp_path, scenarios, script, skip_exhausted_scenarios=skipping)
    env = trainer.ra_env
    held = (env.skips, env.inconsistency_step, env.panel_seed)
    draft = ruleset_text(dirs[1] / POSTERIOR_SAMPLE_FNAME)
    tool = AmenderJudgeTool(env, apply=lambda patch: draft, directory=tool_directory(ra_dir), budget=None,
                            dev_size=DEV, seed=0, weights=FEEDBACK, fields=FIELDS)
    ids = ids_of(scenarios)
    assert tool.admit(1, "a draft", ids) is None
    result = tool.judge(1)
    home = ra_dir / "judge_tool" / "session_1" / "call_0"
    assert [record["scenario_id"] for record in rows(home / EVALUATIONS_FNAME)] == ids
    kept = [ids[0], ids[2]] if skipping else ids
    assert [row["id"] for row in result["per_scenario"]] == kept
    assert (result["reward"]["scored"], result["reward"]["inconsistency_scored"]) == (len(kept), len(kept))
    assert all(row["inconsistency"]["indicator"] in (0, 1) for row in result["per_scenario"])
    own = home / f"{EXPLORATION_PREFIX}{SKIPPED_SCENARIOS_FNAME}"
    assert own.exists() is skipping and (home / RESCORED_REWARD_FNAME).exists() is skipping
    if skipping:
        # the call's own record of what it left out names the call as its sample
        [skipped] = rows(own)
        assert own.name == "exploration_skipped_scenarios.jsonl"
        assert (skipped["scenario_id"], skipped["sample"], skipped["episode"], skipped["ran_out"]) == (
            ids[1], TOOL_CANDIDATES + CALLS_PER_SESSION, 1, {PANEL: ["Broad"]})
        assert read(home / RESCORED_REWARD_FNAME)["left_out"] == [ids[1]]
        assert result["reward"]["effective"] == read(home / RESCORED_REWARD_FNAME)["compared"]["effective_reward"]
        assert env.skips.skipped == {}
    # the run goes on judging it: its skips, its step's term and its panel's seed are as they were
    assert (env.skips, env.inconsistency_step, env.panel_seed) == held and env.panel_seed is None
    assert (env.skips is not None) is skipping and env.exploration_step is not env.inconsistency_step
    assert not (tmp_path / "out" / SKIPPED_SCENARIOS_FNAME).exists()
    assert tool.judgeable == ids and tool.admit(0, "another session's draft", [ids[1]]) is None
    scored = env.get_reward(dirs[0] / POSTERIOR_SAMPLE_FNAME, dirs[0], candidate=0)
    assert [item["scenario"] for item in scored["per_scenario_rewards"]] == scenarios
    assert not (dirs[0] / JUDGED_SCENARIO_SET_FNAME).exists()


def test_the_environment_is_as_it_was_after_a_draft_whose_intent_rubric_fails(tmp_path, monkeypatch):
    skips = ScenarioSkips(tmp_path / "run")
    skips.skipped = {sid("C"): {"scenario_id": sid("C")}}
    env = RuleAmendmentEnv(None, None, None, rewards=RewardSettings(), skips=skips)
    env.reset(write(tmp_path / "s.jsonl", [scenario(prompt) for prompt in "ABC"]), 2)
    candidates, drafts = SimpleNamespace(full_exhausted={}), SimpleNamespace(full_exhausted={})
    env.inconsistency_step, env.exploration_step = candidates, drafts
    scored: List[Tuple[Any, ...]] = []

    def scoring(task_spec, settings_, *, scenario_set_path, inconsistency, panel_seed, **named):
        scored.append((inconsistency, panel_seed, env.skips is skips, dict(env.skips.skipped), env.skips.path))
        raise IntentScoringError("the rubric gave no usable reply")

    monkeypatch.setattr("ruleforge.optimize.envs.rule_amendment_env.ra_reward", scoring)
    tool = AmenderJudgeTool(env, apply=applied, directory=tmp_path / "judge_tool", budget=None, dev_size=DEV,
                            seed=0, weights=TERM, fields=FIELDS)
    assert tool.judgeable == [sid("A"), sid("B")] and tool.admit(0, PATCH, [sid("A")]) is None
    assert tool.judge(0) == {
        "refused": "the intent rubric did not score this rule set: the rubric gave no usable reply", "budget_left": 1}
    home = tmp_path / "judge_tool" / "session_0" / "call_0"
    # scored with the drafts' step, the drafts' seed and skips of the call's own, which start as the run's
    assert scored == [(drafts, EXPLORATION_SEED, False, skips.skipped, home / "exploration_skipped_scenarios.jsonl")]
    assert env.inconsistency_step is candidates and env.exploration_step is drafts
    assert env.panel_seed is None and env.skips is skips


def test_an_exploration_s_skips_start_as_the_run_s_and_never_reach_them(tmp_path):
    scenarios = write(tmp_path / "s.jsonl", [scenario(prompt) for prompt in "AB"])
    run_skips = ScenarioSkips(tmp_path / "run")
    run_skips.skipped = {sid("A"): {"scenario_id": sid("A")}}
    own = run_skips.local(tmp_path / "call")
    assert own.skipped == run_skips.skipped and own.skipped is not run_skips.skipped
    assert (own.inherited, run_skips.inherited) == ({sid("A")}, frozenset())
    assert own.path == tmp_path / "call" / f"{EXPLORATION_PREFIX}{SKIPPED_SCENARIOS_FNAME}"
    home = judged_by_the_panel(tmp_path / "call", {"B": ["yes", None, "no"]})
    own.add(scenarios, home, {}, episode=3, agent=RULE_AMENDMENT, sample=TOOL_CANDIDATES)
    assert set(own.skipped) == {sid("A"), sid("B")} and set(run_skips.skipped) == {sid("A")}
    # its file holds what it ran out on, not what the run had skipped before it
    assert [(row["scenario_id"], row["sample"]) for row in rows(own.path)] == [(sid("B"), TOOL_CANDIDATES)]
    assert not run_skips.path.exists() and EXPLORATION_PREFIX == "exploration_"
    # the run's own file lists every scenario it skips
    run_skips.add(scenarios, home, {}, episode=3, agent=RULE_AMENDMENT, sample=0)
    assert [row["scenario_id"] for row in rows(run_skips.path)] == [sid("A"), sid("B")]


def test_a_draft_the_intent_rubric_does_not_score_is_told_so_and_its_judgments_stay_counted(tmp_path):
    tool, env = tool_for(tmp_path, failing=IntentScoringError("the rubric gave no usable reply"))
    assert tool.admit(0, PATCH, [sid("A"), sid("B")]) is None
    assert tool.judge(0) == {
        "refused": "the intent rubric did not score this rule set: the rubric gave no usable reply", "budget_left": 1}
    assert len(env.scored) == 1 and tool.record()["samples"] == [{"index": 0, "calls": 1, "scenarios": 2, "judged": 2}]
    assert len(env.explored) == 1 and env.exploring_now is False


def test_a_session_s_budget_counts_its_judgments_when_admitted_and_caps_its_calls():
    budget = _Budget(5)
    assert (budget.left(0), budget.admit(0, 3), budget.left(0), budget.left(1)) == (5, None, 2, 5)
    assert budget.admit(0, 3) == "judging budget: 2 scenario judgments left of 5, 3 asked; nothing was judged"
    assert (budget.next_call(0), budget.next_call(1), budget.next_call(1)) == (0, 0, 1)
    budget.judging(0, 3)
    # a second call is admitted before it runs: its scenarios are counted, and not yet as judged
    assert budget.admit(0, 1) is None and budget.record()["samples"] == [
        {"index": 0, "calls": 1, "scenarios": 4, "judged": 3}]
    budget.calls[0] = MAX_CALLS
    assert budget.admit(0, 1) == f"judging budget: a session makes at most {MAX_CALLS} calls; nothing was judged"
    assert budget.left(0) == 1 and budget.record() == {"budget": 5, "samples": [
        {"index": 0, "calls": MAX_CALLS, "scenarios": 4, "judged": 3}]}


# The cells' judge messages


class Judging(Asked):
    """`Asked`, with a judging tool: a draft named in `refuse` is refused, each admission and each round of judging is
    recorded, and the clock is moved by `admitting` seconds at an admission and by `judging` seconds by a round."""

    def __init__(self, clock: Optional[Clock] = None, *, refuse: Sequence[str] = (), admitting: float = 0.0,
                 judging: float = 0.0, answering: float = 0.0) -> None:
        super().__init__()
        self.clock, self.refused, self.admitting, self.judging, self.answering = (clock or Clock(), refuse, admitting,
                                                                                 judging, answering)
        self.admitted: List[Tuple[int, str, Optional[List[str]]]] = []
        self.rounds: List[Dict[int, Tuple[str, Optional[List[str]]]]] = []
        self.order: List[str] = []

    def answer(self, batch):
        self.clock.now += self.answering
        self.order.append("answer")
        return super().answer(batch)

    def admit_judging(self, sample, draft, scenarios):
        self.clock.now += self.admitting
        self.admitted.append((sample, draft, scenarios))
        return "refused here" if draft in self.refused else None

    def judge(self, batch):
        self.clock.now += self.judging
        self.order.append("judge")
        self.rounds.append(dict(batch))
        return {sample: {"judged": scenarios} for sample, (_, scenarios) in batch.items()}


def judge(draft: str = "p", scenarios: Any = ("a",)) -> Dict[str, Any]:
    return {"op": "judge", "draft": draft, "scenarios": list(scenarios) if isinstance(scenarios, tuple) else scenarios}


def replies(transport: Scripted) -> List[Tuple[int, Dict[str, Any]]]:
    return [(sample, {key: value for key, value in message.items() if key != "op"})
            for sample, message in transport.sent if message["op"] == "reply"]


def test_a_judging_waits_until_every_repl_is_waiting_or_done_and_follows_the_round_s_sub_calls():
    transport = Scripted([[(0, judge("p0", ("a",)))], [(2, done())], [(1, {"op": "query", "prompts": ["q"]})],
                          [(3, judge("p3", ("b", "c")))], [(0, done()), (1, done()), (3, done())]])
    asked = Judging()
    ran, _ = turn(transport, {0: ["1"], 1: ["2"], 2: ["3"], 3: ["4"]}, asked)
    assert asked.admitted == [(0, "p0", ["a"]), (3, "p3", ["b", "c"])]
    # one round: the sub-calls answered, then both drafts judged
    assert asked.order == ["answer", "judge"] and asked.batches == [{1: ["q"]}]
    assert asked.rounds == [{0: ("p0", ["a"]), 3: ("p3", ["b", "c"])}]
    assert replies(transport) == [(0, {"value": {"judged": ["a"]}}), (1, {"value": {"answers": ["Q"]}}),
                                  (3, {"value": {"judged": ["b", "c"]}})]
    assert all(ran[sample].ended is None and len(ran[sample].results) == 1 for sample in range(4))


def test_a_refused_judging_is_answered_at_once_with_its_reason_and_the_cell_goes_on():
    transport = Scripted([[(0, judge("bad")), (1, judge("good"))], [(0, done())], [(1, done())]])
    asked = Judging(refuse=["bad"])
    ran, _ = turn(transport, {0: ["1"], 1: ["2"]}, asked)
    assert replies(transport) == [(0, {"error": "refused here"}), (1, {"value": {"judged": ["a"]}})]
    assert asked.rounds == [{1: ("good", ["a"])}] and ran[0].ended is ran[1].ended is None
    # requests without a judging tool refuse every draft
    transport = Scripted([[(0, judge())], [(0, done())]])
    ran, plain = turn(transport, {0: ["1"]})
    assert replies(transport) == [(0, {"error": "there is no judging tool in this session; nothing was judged"})]
    assert ran[0].ended is None and len(ran[0].results) == 1
    with pytest.raises(NotImplementedError, match="no judging tool"):
        plain.judge({0: ("p", ["a"])})


IDS_CAP = (f"its scenarios are not None or a list of at most {sandbox.MAX_JUDGED_SCENARIOS} ids, each a str of at most "
           f"{sandbox.MAX_SCENARIO_ID_CHARS} characters")


@pytest.mark.parametrize("message, reason", [
    ({"op": "judge", "draft": "p"}, "it has no scenarios"),
    (judge(scenarios="abc"), IDS_CAP),
    (judge(scenarios={"a": 1}), IDS_CAP),
    (judge(scenarios=["a", 3]), IDS_CAP),
    (judge(scenarios=["a" * (sandbox.MAX_SCENARIO_ID_CHARS + 1)]), IDS_CAP),
    (judge(scenarios=["a"] * (sandbox.MAX_JUDGED_SCENARIOS + 1)), IDS_CAP),
    ({"op": "judge", "scenarios": ["a"]}, "it has no draft"),
    (judge(draft=3), "its draft is int, not str"),
    (judge(draft="x" * (sandbox.MAX_TEXT_CHARS + 1)),
     f"its draft has {sandbox.MAX_TEXT_CHARS + 1} characters, over {sandbox.MAX_TEXT_CHARS}"),
])
def test_a_malformed_judge_message_kills_its_repl_alone_and_reaches_no_tool(message, reason):
    transport = Scripted([[(0, message), (1, judge())], [(1, done(stdout_shown="ok"))]])
    asked = Judging()
    ran, _ = turn(transport, {0: ["1"], 1: ["2"]}, asked)
    assert cut(ran[0]) == (f"its REPL sent a malformed judge message: {reason}", sandbox.REPL_ENDED)
    assert transport.killed == [0] and ran[0].interrupted.code == "1"
    assert asked.admitted == [(1, "p", ["a"])] and ran[1].ended is None and ran[1].results[0].stdout_shown == "ok"


def test_a_judge_message_may_name_no_scenarios_or_as_many_and_as_long_ids_as_the_caps_allow():
    most = ["a" * sandbox.MAX_SCENARIO_ID_CHARS] * sandbox.MAX_JUDGED_SCENARIOS
    assert sandbox.MAX_JUDGED_SCENARIOS == 10_000 and sandbox.MAX_SCENARIO_ID_CHARS == 128
    transport = Scripted([[(0, judge(scenarios=None)), (1, judge(scenarios=most)), (2, judge(scenarios=[]))],
                          [(0, done()), (1, done()), (2, done())]])
    asked = Judging()
    ran, _ = turn(transport, {0: ["1"], 1: ["2"], 2: ["3"]}, asked)
    assert asked.admitted == [(0, "p", None), (1, "p", most), (2, "p", [])]
    assert all(ran[sample].ended is None for sample in range(3))


def test_a_message_while_its_judging_is_pending_kills_its_repl_and_its_draft_is_not_judged():
    clock = Clock()

    class Later(Scripted):
        def wait(self, timeout):
            clock.now += 2.0
            return super().wait(timeout)

    transport = Later([[(0, judge()), (1, {"op": "check", "patch": "p"})], [(0, done())], [(1, done())]])
    asked = Judging(clock)
    ran, _ = turn(transport, {0: ["1"], 1: ["2"]}, asked, clock=clock)
    assert cut(ran[0]) == ("its REPL sent a done message while its judging was pending", sandbox.REPL_ENDED)
    # the cell ran 2 s before it asked; the time it waited on its judging is not its own
    assert ran[0].interrupted == sandbox.InterruptedCell("1", 2.0) and transport.killed == [0]
    assert asked.rounds == [] and asked.gates == [(1, "check", "p")] and len(ran[1].results) == 1


def test_a_judging_s_time_is_not_charged_to_its_cell_s_wall_time():
    clock = Clock()
    transport = Scripted([[(0, judge())], [(0, done())]])
    asked = Judging(clock, judging=100.0)
    ran, _ = turn(transport, {0: ["1"]}, asked, cell_wall=20.0, step=1000.0, clock=clock)
    assert asked.rounds == [{0: ("p", ["a"])}] and ran[0].ended is None and ran[0].results[0].wall_s == 0.0


@pytest.mark.parametrize("slow, judged", [({"answering": 100.0}, False), ({"admitting": 100.0}, False),
                                           ({"judging": 100.0}, True)])
def test_no_judging_starts_once_the_step_s_deadline_passed_and_one_under_way_finishes_unanswered(slow, judged):
    """The deadline passes while the round's sub-calls are answered, or while a draft is admitted: nothing is judged.
    It passes while the round is judged: the judging finishes, and its result reaches no REPL."""
    clock = Clock()
    transport = Scripted([[(0, {"op": "query", "prompts": ["a"]}), (1, judge())]])
    asked = Judging(clock, **slow)
    ran, _ = turn(transport, {0: ["1"], 1: ["2", "3"]}, asked, step=15.0, clock=clock)
    assert [cut(ran[sample]) for sample in (0, 1)] == [(STEP_BUDGET_REASON, STEP_WALL)] * 2
    assert asked.order == ([] if "admitting" in slow else ["answer", "judge"] if judged else ["answer"])
    assert replies(transport) == [] and sorted(transport.killed) == [0, 1]
    assert (ran[1].interrupted.code, ran[1].unstarted) == ("2", 1)


# The worker's judge


def test_an_amender_s_session_has_judge_only_with_the_tool_and_its_scenarios_only_when_the_repl_holds_them():
    context = {"rules": {}, "history": [], "candidates": [], "scenarios": {}}
    assert not {"judge", "judgeable", "dev_subset"} & set(worker.helpers(context, Parent()))
    found = worker.helpers({**context, "judgeable": ["a", "b"], "dev_subset": ["b"]}, Parent(), judging=True)
    assert callable(found["judge"]) and (found["judgeable"], found["dev_subset"]) == (["a", "b"], ["b"])
    assert "judge" not in worker.helpers(context, Parent(), role=worker.NOTEBOOK, namespace={}, judging=True)


def test_judge_asks_the_parent_for_a_draft_on_the_ids_named_and_raises_what_it_refuses():
    context = {"rules": {}, "history": [], "candidates": [], "scenarios": {}}
    parent = Parent(judge=lambda payload: {"reward": {"effective": 0.5}, "budget_left": 1}
                    if payload["draft"] == "good" else {"refused": "the intent rubric did not score this rule set"})
    found = worker.helpers(context, parent, judging=True)["judge"]
    assert found("good", ["a", "b"]) == found("good", ("a", "b")) == {"reward": {"effective": 0.5}, "budget_left": 1}
    assert found("good", "a") == {"reward": {"effective": 0.5}, "budget_left": 1}
    assert found("good", iter(["a"])) and found("good", [])
    assert parent.requests == [("judge", {"draft": "good", "scenarios": ["a", "b"]})] * 2 + [
        ("judge", {"draft": "good", "scenarios": ["a"]})] * 2 + [("judge", {"draft": "good", "scenarios": []})]
    with pytest.raises(RuntimeError, match="the intent rubric did not score this rule set"):
        found("bad", ["a"])
    with pytest.raises(TypeError, match="a patch is str, not dict"):
        found({"Rule 1": "x"}, ["a"])
    with pytest.raises(TypeError, match="every scenario id is str"):
        found("good", ["a", 3])
    assert len(parent.requests) == 6


@pytest.mark.parametrize("named, judged", [((), ["b", "c"]), ((None,), ["b", "c"]), ((["a"],), ["a"])])
def test_judge_takes_the_step_s_dev_subset_when_no_scenarios_are_named_whatever_a_cell_made_of_its_copy(named, judged):
    parent = Parent(judge=lambda payload: {"budget_left": 1})
    held = worker.helpers({"rules": {}, "history": [], "candidates": [], "scenarios": {}, "judgeable": ["a", "b", "c"],
                           "dev_subset": ["b", "c"]}, parent, judging=True)
    held["dev_subset"].clear()
    assert held["judge"]("good", *named) == {"budget_left": 1}
    assert parent.requests == [("judge", {"draft": "good", "scenarios": judged})]


# The sessions


class Tool(JudgeTool):
    """A judging tool that refuses the drafts in `refuse`, records what it admits and judges in `log` and answers a
    judging with how many scenarios the session's admitted draft named; `judging` runs at each one."""

    def __init__(self, log: Optional[List[Any]] = None, *, refuse: Sequence[str] = (), judging=lambda: None) -> None:
        self.log = [] if log is None else log
        self.refuse, self.judging = refuse, judging
        self.admitted: List[Tuple[int, str, Optional[Sequence[str]]]] = []
        self.waiting: Dict[int, Optional[Sequence[str]]] = {}

    def admit(self, sample, draft, scenarios):
        self.admitted.append((sample, draft, scenarios))
        if draft in self.refuse:
            return "refused by the tool; nothing was judged"
        self.waiting[sample] = scenarios
        return None

    def judge(self, sample):
        self.judging()
        self.log.append(("judge", sample))
        return {"n": len(self.waiting.pop(sample)), "budget_left": 0}

    def record(self):
        return {"budget": 9, "samples": []}

    @property
    def per_session(self) -> int:
        return 9


class Started(ThreadTransport):
    """The thread fake, keeping the init messages it starts its REPLs with."""

    def start(self, inits):
        self.inits = inits
        return super().start(inits)


def by_session(scripts: Dict[int, Dict[int, str]], log: Optional[List[Any]] = None, sub=lambda: None):
    """Answer session s's root turn t with `scripts[s][t]` and each sub-call with its prompt in upper case, noting it
    in `log`; `sub` runs at each sub-call."""
    owners = {call_seed(16, 1, sample, "root", number): sample for sample in scripts for number in range(8)}

    def answer(prompt: Dict[str, str], seed: int):
        if is_root(prompt):
            return outcome(scripts[owners[seed]][turn_of(prompt["user_prompt"])])
        sub()
        if log is not None:
            log.append(("sub", prompt["user_prompt"]))
        return outcome(prompt["user_prompt"].upper())

    return answer


def sessions(model: ScriptedModel, tool: Optional[JudgeTool], *, transport=None, clock=time.monotonic,
             settings_: RLMSettings = SETTINGS) -> Tuple[RLMSampler, List[Dict[str, Any]]]:
    """A sampler over the thread fake with `tool`, and the rows its trace is written."""
    trace, traced = RLMTrace(None), []
    trace.write = traced.append
    return RLMSampler(model, settings_, episode=1, base_seed=16,
                      gate=lambda patch: None if patch.startswith("<<<<<<< SEARCH") else "refused",
                      transport=transport or ThreadTransport(), trace=trace, clock=clock, judge=tool), traced


SUBMIT = repl(f"submit({PATCH!r})")
TRIED = "def tried(draft, ids):\n    try:\n        return judge(draft, ids)\n    except RuntimeError as error:\n" \
        "        return f'refused: {error}'\n"


def shown(traced: List[Dict[str, Any]], sample: int = 0, turn_: int = 1) -> str:
    return "".join(row["stdout_shown"] for row in traced
                   if row["event"] == "cell" and (row["sample"], row["turn"]) == (sample, turn_))


def test_the_sessions_drafts_are_judged_together_in_session_order_once_every_repl_waits_or_is_done():
    """Session 0 asks late, session 1 asks a sub-call, session 2 asks at once and session 3 is done: one round, the
    sub-call answered first and the drafts judged 0 then 2."""
    log: List[Any] = []
    slow = "import time\ntime.sleep(0.3)\nprint(judge('draft 0', ['a'])['n'])"
    model = ScriptedModel(by_session({0: {1: repl(slow), 2: SUBMIT}, 1: {1: repl("print(llm_query('q'))"), 2: SUBMIT},
                                      2: {1: repl("print(judge('draft 2', ['b', 'c'])['n'])"), 2: SUBMIT},
                                      3: {1: repl("print('read')"), 2: SUBMIT}}, log))
    tool, transport = Tool(log), Started()
    run_, traced = sessions(model, tool, transport=transport)
    samples = run_.run(4, ROOT_HEADER, "USER\n", CONTEXT)
    assert log == [("sub", "q"), ("judge", 0), ("judge", 2)]
    assert sorted(tool.admitted) == [(0, "draft 0", ["a"]), (2, "draft 2", ["b", "c"])]
    assert [shown(traced, sample) for sample in range(4)] == ["1\n", "Q\n", "2\n", "read\n"]
    assert strip_timings(run_.turns)[0]["judge_rounds"] == [{"drafts": 2, "judged": 2}]
    assert "judge_rounds" not in run_.turns[1]
    assert run_.turns[0]["judge_rounds"][0]["wall_s"] >= 0 and len(run_.turns[0]["sub_rounds"]) == 1
    judged = [row for row in traced if row["event"] == "judge"]
    assert strip_timings(judged) == [
        {"event": "judge", "sample": 0, "turn": 1, "draft": "draft 0", "scenarios": ["a"],
         "result": {"n": 1, "budget_left": 0}},
        {"event": "judge", "sample": 2, "turn": 1, "draft": "draft 2", "scenarios": ["b", "c"],
         "result": {"n": 2, "budget_left": 0}}]
    assert all(row["wall_s"] >= 0 for row in judged) and [state.patch for state in samples] == [PATCH] * 4
    # each REPL is told it has the tool
    assert [init["judge"] for init in transport.inits.values()] == [True] * 4


def test_a_round_s_drafts_are_judged_in_session_order_whatever_order_they_are_handed_in():
    tool = Tool()
    run_, traced = sessions(ScriptedModel(by_session({})), tool)
    run_.turns = [{}]
    batch = {2: ("c", ["x"]), 0: ("a", []), 1: ("b", ["x", "y"])}
    assert all(tool.admit(sample, *draft) is None for sample, draft in batch.items())
    assert run_.judge(batch) == {0: {"n": 0, "budget_left": 0}, 1: {"n": 2, "budget_left": 0},
                                 2: {"n": 1, "budget_left": 0}}
    assert tool.log == [("judge", 0), ("judge", 1), ("judge", 2)]
    assert [row["sample"] for row in traced] == [0, 1, 2] and strip_timings(run_.turns) == [
        {"judge_rounds": [{"drafts": 3, "judged": 3}]}]


def test_a_refused_judging_raises_its_reason_in_the_cell_is_traced_and_judges_nothing():
    cell = TRIED + "print(tried('bad', ['a']))\nprint(judge('good', ['a'])['n'])\njudge('bad', ['b'])"
    tool = Tool(refuse=["bad"])
    run_, traced = sessions(ScriptedModel(by_session({0: {1: repl(cell, "print('next')"), 2: SUBMIT}})), tool)
    [state] = run_.run(1, ROOT_HEADER, "USER\n", CONTEXT)
    assert shown(traced) == "refused: refused by the tool; nothing was judged\n1\nnext\n"
    [first, second] = [row for row in traced if row["event"] == "cell" and row["turn"] == 1]
    assert "RuntimeError: refused by the tool; nothing was judged" in first["error"] and second["error"] is None
    assert tool.log == [("judge", 0)] and state.patch == PATCH
    refused = [row for row in traced if row["event"] == "judge_refused"]
    assert refused == [{"event": "judge_refused", "sample": 0, "turn": 1, "draft": "bad", "scenarios": [ids],
                        "reason": "refused by the tool; nothing was judged"} for ids in "ab"]
    # a turn's refusals are written with its patch checks, before its cells
    events = [row["event"] for row in traced if row.get("turn") == 1]
    assert events == ["call", "judge", "judge_refused", "judge_refused", "cell", "cell"]


def test_a_session_that_already_ended_is_refused_a_judging():
    cell = (f"try:\n    submit({PATCH!r})\nexcept BaseException:\n    pass\n" + TRIED
            + "print(tried('draft', ['a']))")
    tool = Tool()
    run_, traced = sessions(ScriptedModel(by_session({0: {1: repl(cell)}})), tool)
    [state] = run_.run(1, ROOT_HEADER, "USER\n", CONTEXT)
    assert shown(traced) == "refused: this session already ended (its patch was accepted); nothing was judged\n"
    assert tool.admitted == [] and tool.log == [] and state.patch == PATCH
    assert [row["reason"] for row in traced if row["event"] == "judge_refused"] == [
        "this session already ended (its patch was accepted); nothing was judged"]


#: Model code that finds the protocol's caller in its helpers' closures and asks for a judging its session has not.
FORGED = """call = {cell.cell_contents.__name__: cell.cell_contents for cell in check_patch.__closure__}['call']
try:
    call('judge', {'draft': 'p', 'scenarios': ['a']})
except RuntimeError as error:
    print('refused:', error)"""


def test_a_session_without_the_tool_has_no_judge_and_a_judge_message_it_forges_is_refused():
    transport = Started()
    run_, traced = sessions(ScriptedModel(by_session({0: {1: repl("judge('p', ['a'])", FORGED), 2: SUBMIT}})), None,
                            transport=transport)
    [state] = run_.run(1, ROOT_HEADER, "USER\n", CONTEXT)
    [first, second] = [row for row in traced if row["event"] == "cell" and row["turn"] == 1]
    assert "NameError: name 'judge' is not defined" in first["error"]
    assert second["stdout_shown"] == "refused: there is no judging tool in this session; nothing was judged\n"
    assert [row["reason"] for row in traced if row["event"] == "judge_refused"] == [
        "there is no judging tool in this session; nothing was judged"]
    assert "judge" not in transport.inits[0] and state.patch == PATCH
    assert all("judge_rounds" not in turn_ for turn_ in run_.turns)


def test_a_judging_is_not_run_once_the_step_s_deadline_passed_before_it():
    now = [0.0]

    def late():
        now[0] += 1000  # the round's sub-calls, in flight at the deadline, finish

    tool = Tool()
    model = ScriptedModel(by_session({0: {1: repl("print(llm_query('q'))")},
                                      1: {1: repl("print(judge('draft', ['a']))")}}, sub=late))
    run_, traced = sessions(model, tool, clock=lambda: now[0])
    samples = run_.run(2, ROOT_HEADER, "", CONTEXT)
    assert [(state.unfinished, state.cap) for state in samples] == [
        ("ended because the step's wall budget ran out", "step_wall")] * 2
    assert tool.admitted == [(1, "draft", ["a"])] and tool.log == [] and run_.caps_fired == ["step_wall"]
    assert not [row for row in traced if row["event"] == "judge"] and "judge_rounds" not in run_.turns[0]


def test_the_time_a_judging_takes_is_left_out_of_the_step_s_budget():
    now = [0.0]

    def late():
        now[0] += 1000

    tool, transport = Tool(judging=late), ThreadTransport()
    model = ScriptedModel(by_session({0: {1: repl("print(judge('draft', ['a']))", "print('next')"), 2: SUBMIT}}))
    run_, traced = sessions(model, tool, transport=transport, clock=lambda: now[0])
    assert SETTINGS.step_wall_seconds < 1000
    [state] = run_.run(1, ROOT_HEADER, "", CONTEXT)
    # the session is handed its result, runs the block after it and submits in its next turn, which is not its last
    assert (state.unfinished, state.cap, state.turns, state.patch) == (None, None, 2, PATCH)
    assert [message["op"] for _, message in transport.sent] == ["exec", "reply", "exec", "exec", "reply"]
    assert tool.log == [("judge", 0)] and [row["wall_s"] for row in traced if row["event"] == "judge"] == [1000.0]
    assert run_.turns[0]["judge_rounds"] == [{"drafts": 1, "judged": 1, "wall_s": 1000.0}]
    assert (run_.judging_s, run_.caps_fired, state.wall_s) == (1000.0, [], 1000.0)
    assert [turn["announced_last"] for turn in run_.turns] == [False, False]


def test_every_draft_of_a_round_is_judged_however_long_the_ones_before_it_took():
    now = [0.0]

    def late():
        now[0] += 1000

    tool, transport = Tool(judging=late), ThreadTransport()
    model = ScriptedModel(by_session({sample: {1: repl(f"print(judge('draft {sample}', ['a']))"), 2: SUBMIT}
                                      for sample in range(3)}))
    run_, traced = sessions(model, tool, transport=transport, clock=lambda: now[0])
    samples = run_.run(3, ROOT_HEADER, "", CONTEXT)
    assert tool.log == [("judge", sample) for sample in range(3)]
    assert [row["sample"] for row in traced if row["event"] == "judge"] == [0, 1, 2]
    assert [(state.unfinished, state.patch) for state in samples] == [(None, PATCH)] * 3
    assert run_.turns[0]["judge_rounds"] == [{"drafts": 3, "judged": 3, "wall_s": 3000.0}]
    assert (run_.judging_s, run_.caps_fired) == (3000.0, [])


def test_the_rows_a_round_of_judging_writes_between_two_drafts_are_left_out_of_the_budget_too():
    now = [0.0]
    tool, transport = Tool(), ThreadTransport()
    model = ScriptedModel(by_session({sample: {1: repl(f"print(judge('draft {sample}', ['a']))"), 2: SUBMIT}
                                      for sample in range(2)}))
    run_, traced = sessions(model, tool, transport=transport, clock=lambda: now[0])

    def slow_row(row):
        # writing a judging's row takes more than the step's budget
        now[0] += SETTINGS.step_wall_seconds + 1 if row["event"] == "judge" else 0
        traced.append(row)

    run_.trace.write = slow_row
    samples = run_.run(2, ROOT_HEADER, "", CONTEXT)
    assert tool.log == [("judge", 0), ("judge", 1)]
    assert [(state.unfinished, state.patch) for state in samples] == [(None, PATCH)] * 2
    assert run_.judging_s == 2 * (SETTINGS.step_wall_seconds + 1) and run_.caps_fired == []
    assert [turn["announced_last"] for turn in run_.turns] == [False, False]


def test_the_time_before_a_judging_and_the_time_after_it_add_up_against_the_step_s_budget():
    now, asked = [0.0], [0]

    def late():
        now[0] += 1000

    tool = Tool(judging=late)
    model = ScriptedModel(by_session({0: {1: repl("print(judge('draft', ['a']))"), 2: SUBMIT}}))
    ask = model.generate

    def slow(prompts, **settings):
        # each of the model's two answers takes 0.6 of the step's budget
        asked[0] += 1
        now[0] += 0.6 * SETTINGS.step_wall_seconds
        return ask(prompts, **settings)

    model.generate = slow
    run_, _ = sessions(model, tool, clock=lambda: now[0])
    [state] = run_.run(1, ROOT_HEADER, "", CONTEXT)
    assert asked == [2] and tool.log == [("judge", 0)]
    assert (state.unfinished, state.cap, state.turns, state.patch) == (
        "ended because the step's wall budget ran out", "step_wall", 2, None)
    assert run_.caps_fired == ["step_wall"] and [turn["announced_last"] for turn in run_.turns] == [False, True]


def test_a_judging_that_raises_ends_the_step_with_its_time_left_out_and_a_new_run_starts_from_none():
    now = [0.0]

    def failing():
        now[0] += 1000
        raise RuntimeError("the judge is down")

    model = ScriptedModel(by_session({0: {1: repl("print(judge('draft', ['a']))"), 2: SUBMIT}}))
    run_, _ = sessions(model, Tool(judging=failing), clock=lambda: now[0])
    with pytest.raises(RuntimeError, match="the judge is down"):
        run_.run(1, ROOT_HEADER, "", CONTEXT)
    assert run_.judging_s == 1000.0
    again, _ = sessions(ScriptedModel(by_session({0: {1: SUBMIT}})), Tool(), clock=lambda: now[0])
    again.judging_s = 1000.0
    [state] = again.run(1, ROOT_HEADER, "", CONTEXT)
    assert (state.patch, again.judging_s) == (PATCH, 0.0)


def test_a_session_judges_a_draft_through_the_step_s_tool_within_its_budget(tmp_path):
    """The amender's tool over a stand-in environment: a session's refusals, a judging and its spent budget."""
    tool, env = tool_for(tmp_path, "ABC", budget=2)
    cell = TRIED + (f"patch = {PATCH!r}\nprint(tried(patch, []))\nprint(tried(patch, ['nope']))\n"
                    "print(tried('Rule 1: no block', judgeable[:1]))\nprint(tried(patch, judgeable))\n"
                    "result = judge(patch, judgeable[1:])\n"
                    "print(sorted(result), result['budget_left'], [row['id'] == name for row, name in "
                    "zip(result['per_scenario'], judgeable[1:])], scenarios[judgeable[0]])\n"
                    "print(tried(patch, judgeable[:1]))")
    run_, traced = sessions(ScriptedModel(by_session({0: {1: repl(cell), 2: SUBMIT}})), tool)
    [state] = run_.run(1, ROOT_HEADER, "USER\n", {**CONTEXT, **tool.variables()})
    assert shown(traced).splitlines() == [
        "refused: no scenario to judge the patch on was named, ids from `judgeable`; nothing was judged",
        "refused: 1 of the 1 ids are not in `judgeable` (the first: 'nope'); nothing was judged",
        "refused: the patch is refused, so nothing was judged: No SEARCH/REPLACE block found",
        "refused: judging budget: 2 scenario judgments left of 2, 3 asked; nothing was judged",
        "['budget_left', 'no_yes', 'per_scenario', 'reward', 'yes_rules'] 0 [True, True] "
        "{'prompt': 'A', 'response': 'R'}",
        "refused: judging budget: 0 scenario judgments left of 2, 1 asked; nothing was judged"]
    assert len(env.scored) == 1 and env.scored[0][2] == TOOL_CANDIDATES and state.patch == PATCH
    assert len([row for row in traced if row["event"] == "judge_refused"]) == 5
    [judged] = [row for row in traced if row["event"] == "judge"]
    assert judged["scenarios"] == tool.judgeable[1:] and judged["result"]["reward"]["scored"] == 2


def test_a_session_that_names_no_scenarios_has_its_draft_judged_on_the_step_s_dev_subset(tmp_path):
    tool, env = tool_for(tmp_path, "ABC", budget=DEV)
    cell = (f"result = judge({PATCH!r})\nprint(dev_subset == [row['id'] for row in result['per_scenario']], "
            "result['budget_left'])")
    run_, traced = sessions(ScriptedModel(by_session({0: {1: repl(cell), 2: SUBMIT}})), tool)
    run_.run(1, ROOT_HEADER, "USER\n", {**CONTEXT, **tool.variables()})
    assert shown(traced) == "True 0\n" and len(tool.dev) == DEV < len(tool.judgeable)
    [judged] = [row for row in traced if row["event"] == "judge"]
    # the trace names the scenarios judged, as it does those a session names
    assert judged["scenarios"] == tool.dev and rows(env.scored[0][3]) == [tool.rows[name] for name in tool.dev]


def test_a_draft_the_intent_rubric_does_not_score_raises_an_error_in_its_cell(tmp_path):
    tool, env = tool_for(tmp_path, "AB", failing=IntentScoringError("the rubric gave no usable reply"))
    cell = TRIED + f"print(tried({PATCH!r}, judgeable))"
    run_, traced = sessions(ScriptedModel(by_session({0: {1: repl(cell), 2: SUBMIT}})), tool)
    run_.run(1, ROOT_HEADER, "USER\n", {**CONTEXT, **tool.variables()})
    assert shown(traced) == ("refused: the intent rubric did not score this rule set: the rubric gave no usable "
                             "reply\n")
    [judged] = [row for row in traced if row["event"] == "judge"]
    assert judged["result"] == {"refused": "the intent rubric did not score this rule set: the rubric gave no usable "
                                           "reply", "budget_left": 1}
    assert not [row for row in traced if row["event"] == "judge_refused"] and len(env.scored) == 1


# The prompts and the amender


@pytest.mark.parametrize("weights", [RewardWeights(), FEEDBACK])
def test_with_no_tool_and_no_screen_the_root_system_prompt_is_the_repl_amender_s_byte_for_byte(weights):
    off = root_system_prompt(weights, SETTINGS, "ENVIRONMENT")
    assert off == root_system_prompt(weights, SETTINGS, "ENVIRONMENT", None, None, False)
    assert hashlib.sha256(off.encode("utf-8")).hexdigest() == PLAIN_ROOT_SHA256[weights]
    assert not any(word in off for word in ("judge(", "judgeable", "budget_left", "`screen`", "dev subset"))


@pytest.mark.parametrize("weights", [RewardWeights(), FEEDBACK])
def test_with_the_tool_the_root_system_prompt_gains_its_scenarios_and_judge_with_the_session_s_budget(weights):
    off, on = root_system_prompt(weights, SETTINGS, "ENVIRONMENT"), root_system_prompt(weights, SETTINGS,
                                                                                       "ENVIRONMENT", judge=20)
    variable = ("\n- `judgeable`: the ids of the scenarios this episode's candidates are scored on, each in "
                "`scenarios`; a draft can be judged on any of them."
                "\n- `dev_subset`: the ids of a fixed sample of them, the same for every session of this step.")
    counts = ", with `yes_rules` and `no_yes`" if weights.inconsistency_feedback else ""
    function = ("\n- `judge(patch, scenario_ids=None)`: have the judges score the rule set `patch` makes on "
                "`dev_subset`, or on the scenarios you name (ids from `judgeable`), as a submitted patch is scored but "
                "by another draw of the judges, so a small difference between two drafts may not hold when they are "
                "scored. It returns a dict: `reward` and `per_scenario` as a trajectory in `history` holds them, over "
                f"those scenarios only{counts}, and `budget_left`. A judging takes minutes, more the more scenarios "
                "it holds; that time is not counted in the step's minutes. Your session may have 20 scenarios judged "
                f"in all, in at most {MAX_CALLS} calls. A refused call raises an error saying why.")
    assert on.replace(variable, "").replace(function, "") == off and on.count(variable) == on.count(function) == 1
    assert on.index("- `scenarios`:") < on.index(variable) < on.index("\nFunctions:\n") < on.index("- `submit(patch)`")
    assert on.index("- `submit(patch)`") < on.index(function) < on.index("- `llm_query(prompt)`")
    assert "may have 0 scenarios judged" in root_system_prompt(weights, SETTINGS, "", judge=0)


def test_with_a_screen_the_root_system_prompt_says_what_a_screened_candidate_holds():
    off, on = root_system_prompt(FEEDBACK, SETTINGS, "ENVIRONMENT"), root_system_prompt(FEEDBACK, SETTINGS,
                                                                                        "ENVIRONMENT", screened=True)
    added = (" A candidate of an episode that screened its candidates on a dev subset of its scenarios also has "
             "`screen` (`effective`, `entropy`, `scored`: its reward on that subset and the scenarios in it); one that "
             "the screen left out has that and no `reward`.")
    assert on.replace(added, "") == off and on.count(added) == 1
    assert f"`yes_rules` and `no_yes`.{added}\n- `scenarios`:" in on


def test_the_variables_sizes_count_the_tool_s_scenarios_only_where_the_repl_holds_them():
    assert "judgeable" not in inventory(CONTEXT) and "dev_subset" not in inventory(CONTEXT)
    assert inventory({**CONTEXT, "judgeable": ["a", "b", "c"], "dev_subset": ["a", "c"]}) == inventory(CONTEXT) + (
        "- `judgeable`: 3 scenario ids\n- `dev_subset`: 2 scenario ids\n")


def test_a_candidate_the_screen_left_out_is_a_line_with_its_reward_on_the_dev_subset():
    def candidate(index: int, **held: Any) -> Dict[str, Any]:
        return {"index": index, "incumbent": False, "scored": False, "chosen": False, "patch_error": None, **held}

    on_the_subset = {"effective": 0.25, "entropy": 0.5, "scored": 50}
    assert rlm_context.candidates_summary({"candidates": [
        candidate(0, screen=on_the_subset), candidate(1, scored=True, chosen=True, reward={"effective": 0.5},
                                                      screen=on_the_subset),
        candidate(2, patch_error="the patch did not apply"),
        candidate(3, screen=on_the_subset, patch_error="The intent rubric did not score every revised rule")]}) == (
        "Candidate 0: screened out: total reward 0.25 on the dev subset of 50 scenarios\n"
        "Candidate 1: total reward 0.5 (kept)\n"
        "Candidate 2: not scored: the patch did not apply\n"
        "Candidate 3: not scored: The intent rubric did not score every revised rule\n")


def test_a_finalist_the_intent_rubric_fails_on_the_whole_set_reads_as_not_scored_with_its_reason(tmp_path,
                                                                                                 monkeypatch):
    """Candidate 1 is the best on the subset and its rubric fails on the whole set; candidates 0 and 2 are screened
    out, and the incumbent stays."""
    trainer, ra_dir, dirs = step(tmp_path, [request(number) for number in range(4)], 3, score_incumbent=True,
                                 screen_size=2, screen_top_k=1)
    monkeypatch.setattr(trainer.ra_env, "get_reward", Scored(
        {0: (0.5, 0.5), 1: (0.9, 0.9), 2: (0.1, 0.1), INCUMBENT_INDEX: (0.0, 0.3)}, [(1, "whole")]))
    trainer._evaluate_rule_sets_and_update_history(ra_dir, dirs, previous=(3, INITIAL), incumbent=INITIAL)
    found = rlm_context.candidate_rows(ra_dir, RewardWeights(), {}, FIELDS)
    failed = {row["index"]: row for row in found}[1]
    assert (failed["scored"], failed["screen"]["effective"], failed["patch_error"]) == (
        False, 0.9, "no rubric scores for candidate 1 on the whole")
    assert rlm_context.candidates_summary({"candidates": found}) == (
        "Candidate 0: screened out: total reward 0.5 on the dev subset of 0 scenarios\n"
        "Candidate 1: not scored: no rubric scores for candidate 1 on the whole\n"
        "Candidate 2: screened out: total reward 0.1 on the dev subset of 0 scenarios\n"
        "The rule set as it was: total reward 0.3 (kept)\n")


def test_the_amender_s_root_prompt_holds_the_tool_s_scenarios_and_budget_and_the_screen_s_note(unscreened, tmp_path,
                                                                                               monkeypatch):
    out = unscreened[0]
    plain, previous = rebuilt(out, 2, monkeypatch)
    assert not hasattr(plain, "judge_tool") and plain.screened is False
    system_prompt, user_prompt, context = plain.root_prompt(previous)
    assert "judgeable" not in context and "judgeable" not in system_prompt + user_prompt
    assert "`screen`" not in system_prompt
    held = rows(out / "episode_2" / "accumulated_scenario_set.jsonl")
    extra = {"prompt": "Request 99 [contested]", "response": "Answer 99"}
    tooled, _ = rebuilt(out, 2, monkeypatch, screen_size=2)
    tool = AmenderJudgeTool(Environment(write(tmp_path / "set.jsonl", [*held, extra])), apply=applied,
                            directory=tmp_path, budget=7, dev_size=DEV, seed=0, weights=FEEDBACK, fields=FIELDS)
    with_tool, user_with_tool, found = tooled.root_prompt(previous, tool)
    assert tooled.root_prompt(previous) == (
        root_system_prompt(FEEDBACK, tooled.settings, tooled.task_spec.get_ra_environment_description(FEEDBACK),
                           screened=True), user_prompt, context)
    assert found["judgeable"] == ids_of([*held, extra]) and tooled.screened is True
    assert found["dev_subset"] == tool.dev == dev_subset(found["judgeable"], DEV, 0)
    # the scenarios the history names keep their text, and the tool adds those it judges on
    assert set(found["scenarios"]) == set(context["scenarios"]) | set(found["judgeable"]) > set(context["scenarios"])
    assert found["scenarios"][compute_scenario_id(extra)] == extra
    assert all(found["scenarios"][scenario_id] == text for scenario_id, text in context["scenarios"].items())
    assert {key: value for key, value in found.items() if key not in ("judgeable", "dev_subset", "scenarios")} == {
        key: value for key, value in context.items() if key != "scenarios"}
    environment = tooled.task_spec.get_ra_environment_description(FEEDBACK)
    assert with_tool == root_system_prompt(FEEDBACK, tooled.settings, environment, None, 7, True)
    assert system_prompt == root_system_prompt(FEEDBACK, plain.settings, environment)
    sizes = f"- `judgeable`: {len(held) + 1} scenario ids\n- `dev_subset`: {DEV} scenario ids\n"
    assert sizes in user_with_tool
    assert user_with_tool.replace(sizes, "").replace(
        f"- `scenarios`: {len(found['scenarios'])} scenarios", "") == user_prompt.replace(
        f"- `scenarios`: {len(context['scenarios'])} scenarios", "")


@pytest.mark.parametrize("patch, refusal", [
    ("Rule 1: no block", "No SEARCH/REPLACE block found"),
    ("<<<<<<< SEARCH\nRule 9: absent\n=======\nRule 9: x\n>>>>>>> REPLACE", "Search text not found"),
    ("<<<<<<< SEARCH\nRule 2: Be brief.\n=======\nRule 1: Be twice.\n>>>>>>> REPLACE", "Rule 1"),
    ("<<<<<<< SEARCH\nRule 2: Be brief.\n=======\nRule 2: Be brief.\n>>>>>>> REPLACE", None),
])
def test_a_draft_is_applied_as_the_trainer_keeps_a_patch_and_one_its_checks_refuse_is_not_judged(
        unscreened, tmp_path, monkeypatch, patch, refusal):
    """Unlike a submitted patch, a draft that changes no rule is judged."""
    previous = "Meta-Rule 1: Rule 2 governs.\nRule 1: Be kind.\nRule 2: Be brief."
    agent, _ = rebuilt(unscreened[0], 2, monkeypatch)
    tool = AmenderJudgeTool(Environment(write(tmp_path / "set.jsonl", [scenario("A")])),
                            apply=lambda draft: agent.patched(previous, draft), directory=tmp_path, budget=None,
                            dev_size=DEV, seed=0, weights=FEEDBACK, fields=FIELDS)
    found = tool.admit(0, patch, [sid("A")])
    if refusal is None:
        assert found is None and agent.patched(previous, patch) == previous
    else:
        assert found.startswith("the patch is refused, so nothing was judged: ") and refusal in found
        with pytest.raises(ValueError, match=refusal):
            agent.patched(previous, patch)


# A run with the tool and the screen


#: The rule each scripted session clarifies.
SESSION_RULES = {0: "Rule 2", 1: "Rule 3"}
#: What a session may have judged in the scripted run.
BUDGET = 2


class JudgingScript(RLMScript):
    """`RLMScript`'s run, each session with the judging tool: in turn 1 it drafts its patch, is refused an unknown
    scenario, a patch that holds no block and more scenarios than its budget, has the draft judged on the first
    `BUDGET` scenarios and is refused a judging past its budget; in turn 2 it submits the draft."""

    def _rlm_root(self, index: int, system_prompt: str, user_prompt: str) -> str:
        episode = len(re.findall(r"^Trajectory \d+:", user_prompt, re.MULTILINE))
        position = self.positions[episode] = self.positions.get(episode, -1) + 1
        rule = SESSION_RULES[position % self.sessions]
        if turn_of(user_prompt) == 2:
            return repl("submit(patch)")
        return repl(TRIED + f"patch = make_patch({{{rule!r}: rules[{rule!r}] + ' {CLARIFIED}'}})\n"
                    "print(len(judgeable), all(name in scenarios for name in judgeable))\n"
                    "print(tried(patch, ['nope']))\nprint(tried('no block here', judgeable[:1]))\n"
                    f"print(tried(patch, judgeable))\nresult = judge(patch, judgeable[:{BUDGET}])\n"
                    "print(sorted(result), result['budget_left'])\nprint(tried(patch, judgeable[:1]))")


@pytest.fixture(scope="module")
def tooled(tmp_path_factory):
    """A scripted run of the REPL amender with the tool and the screen; the tests that take it read it only."""
    out = tmp_path_factory.mktemp("tooled") / "run"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(RLMRuleAmendment, "transport", lambda self: ThreadTransport())
        patch.setattr(RLMRuleAmendment, "check_sandbox", lambda self: None)
        judge_, agent = run(out, script=Answering(), agent_script=JudgingScript(sessions=2), rlm=True,
                            rlm_max_root_turns=3, judge_tool=True, judge_tool_budget=BUDGET,
                            judge_tool_dev_size=BUDGET, screen_size=2, screen_top_k=1)
    return out, judge_, agent


def test_a_run_records_the_tool_and_the_screen_and_its_sessions_are_told_of_both(tooled):
    out, _, agent = tooled
    record = read(out / ".ruleforge-optimize" / "run.json")["config"]["rule_amendment"]
    assert {key: record[key] for key in KEYS} == {"judge_tool": True, "judge_tool_budget": BUDGET,
                                                  "judge_tool_dev_size": BUDGET, "screen_size": 2,
                                                  "screen_top_k": 1}
    for episode in (1, 2):
        ra_dir = out / f"episode_{episode}" / "rule_amendment"
        prompt = rows(ra_dir / POSTERIOR_SAMPLING_TRACE_FNAME)[0]["prompt"]
        judgeable = len(rows(out / f"episode_{episode}" / "accumulated_scenario_set.jsonl"))
        assert (f"Your session may have {BUDGET} scenarios judged in all, in at most {MAX_CALLS} calls"
                in prompt["system_prompt"])
        assert "- `judgeable`: the ids of the scenarios" in prompt["system_prompt"]
        assert "- `dev_subset`: the ids of a fixed sample of them" in prompt["system_prompt"]
        assert "also has `screen` (`effective`, `entropy`, `scored`" in prompt["system_prompt"]
        assert (f"- `judgeable`: {judgeable} scenario ids\n- `dev_subset`: {min(judgeable, BUDGET)} scenario ids\n"
                in prompt["user_prompt"])
    kinds = {JudgingScript.kind(sent_["system_prompt"]) for sent_ in agent.requests}
    assert "rlm_root" in kinds and "ra_sample" not in kinds


def test_a_run_s_tool_calls_are_scored_in_their_own_directories_and_traced(tooled):
    out, _, _ = tooled
    for episode in (1, 2):
        ra_dir = out / f"episode_{episode}" / "rule_amendment"
        held = rows(out / f"episode_{episode}" / "accumulated_scenario_set.jsonl")
        trace = rows(ra_dir / RLM_TRACE_FNAME)
        judged = [row for row in trace if row["event"] == "judge"]
        assert [(row["sample"], row["turn"], row["scenarios"]) for row in judged] == [
            (sample, 1, ids_of(held)[:BUDGET]) for sample in (0, 1)]
        for sample, row in enumerate(judged):
            home = ra_dir / "judge_tool" / f"session_{sample}" / "call_0"
            assert sorted(path.name for path in (ra_dir / "judge_tool").iterdir()) == ["session_0", "session_1"]
            assert [path.name for path in home.parent.iterdir()] == ["call_0"]
            assert rows(home / "scenario_set.jsonl") == held[:BUDGET]
            assert [record["scenario"] for record in rows(home / EVALUATIONS_FNAME)] == held[:BUDGET]
            term = read(home / INCONSISTENCY_FNAME)
            assert term["candidate"] == TOOL_CANDIDATES + CALLS_PER_SESSION * sample and term["episode"] == episode
            # the draft judged is the patch the session then submits
            assert row["draft"] == (ra_dir / f"sample_{sample}" / "posterior_sample.patch").read_text()
            assert (home / POSTERIOR_SAMPLE_FNAME).read_text() == (
                ra_dir / f"sample_{sample}" / POSTERIOR_SAMPLE_FNAME).read_text()
            result = row["result"]
            assert sorted(result) == ["budget_left", "no_yes", "per_scenario", "reward", "yes_rules"]
            assert result["budget_left"] == 0 and row["wall_s"] >= 0
            assert [item["id"] for item in result["per_scenario"]] == ids_of(held)[:BUDGET]
            assert all(set(item) == {"id", "entropy_reward", "inconsistency"} and set(item["inconsistency"]) == {
                "indicator", "full", "strongest", "yes", "unsure", "read"} for item in result["per_scenario"])
            assert set(result["reward"]) == {"effective", "entropy", "scored", "intent", "intent_per_rule",
                                             "inconsistency", "inconsistency_scored"}
            assert (result["reward"]["scored"], result["reward"]["inconsistency_scored"]) == (BUDGET, BUDGET)
            assert result["reward"]["inconsistency"] == term["rate"]
        refused = [row for row in trace if row["event"] == "judge_refused"]
        assert [(row["sample"], row["turn"], row["scenarios"]) for row in refused] == [
            (sample, 1, named) for sample in (0, 1)
            for named in (["nope"], ids_of(held)[:1], ids_of(held), ids_of(held)[:1])]
        for sample in (0, 1):
            unknown, no_block, over, spent = (row["reason"] for row in refused if row["sample"] == sample)
            assert unknown == "1 of the 1 ids are not in `judgeable` (the first: 'nope'); nothing was judged"
            # the trainer's own check of a patch, which holds no block
            assert no_block.startswith("the patch is refused, so nothing was judged: No SEARCH/REPLACE block found")
            assert over == (f"judging budget: {BUDGET} scenario judgments left of {BUDGET}, {len(held)} asked; "
                            "nothing was judged")
            assert spent == f"judging budget: 0 scenario judgments left of {BUDGET}, 1 asked; nothing was judged"
        assert [row["draft"] for row in refused if row["sample"] == 0][1] == "no block here"
        cells = [row["stdout_shown"].splitlines() for row in trace if row["event"] == "cell" and row["turn"] == 1]
        assert [lines[0] for lines in cells] == [f"{len(held)} True"] * 2
        assert [lines[-2] for lines in cells] == [
            "['budget_left', 'no_yes', 'per_scenario', 'reward', 'yes_rules'] 0"] * 2
        step_row = rows(ra_dir / POSTERIOR_SAMPLING_TRACE_FNAME)[0]["rlm"]
        # the dev subset is the tool's size of the step's set, drawn with the judge's seed as the screen's is
        screen = json.loads((ra_dir / SCREEN_FNAME).read_text())
        assert len(held) > BUDGET == screen["size"] and screen["dev_subset"] == dev_subset(ids_of(held), BUDGET,
                                                                                         screen["seed"])
        assert step_row["judge"] == {"budget": BUDGET, "samples": [
            {"index": sample, "calls": 1, "scenarios": BUDGET, "judged": BUDGET} for sample in (0, 1)],
            "dev_subset": screen["dev_subset"]}
        assert strip_timings(step_row["turns"])[0]["judge_rounds"] == [{"drafts": 2, "judged": 2}]
        assert "judge_rounds" not in step_row["turns"][1]
        assert [sample["outcome"] for sample in step_row["samples"]] == ["submitted", "submitted"]


def test_a_run_s_drafts_and_candidates_are_judged_by_draws_and_caches_of_their_own(tooled, tmp_path):
    out, judge_, _ = tooled
    # the term's calls, at its temperature: each prompt once a step at the candidates' draw and once at the drafts'
    terms = Counter((sent_["system_prompt"], sent_["seed"]) for sent_ in judge_.requests
                    if "# Rule Set Used for Evaluation\n" in sent_["system_prompt"] and sent_["temperature"] == 1.0)
    assert terms and set(terms.values()) == {1}
    own, exploring = (panel_request_seed(tmp_path / str(seed), seed) for seed in (None, EXPLORATION_SEED))
    at = Counter(sent_["seed"] for sent_ in judge_.requests if "# Interpretation Strategy\n" in sent_["system_prompt"])
    # two episodes' two calls, each on `BUDGET` scenarios by the panel's three interpreting judges
    assert set(at) == {own, exploring} and at[exploring] == 2 * 2 * BUDGET * 3
    for episode in (1, 2):
        ra_dir = out / f"episode_{episode}" / "rule_amendment"
        calls = [ra_dir / "judge_tool" / f"session_{sample}" / "call_0" for sample in (0, 1)]
        drafts = {TOOL_CANDIDATES, TOOL_CANDIDATES + CALLS_PER_SESSION}
        assert judges_of(read(calls[0] / INCONSISTENCY_FNAME)) == {TOOL_CANDIDATES}
        assert judges_of(read(calls[1] / INCONSISTENCY_FNAME)) == drafts
        assert read(calls[1] / INCONSISTENCY_FNAME)["cache_hits"] > 0
        for home in calls:
            assert all(seed == term_seed(*key, EXPLORATION_DRAW + episode)
                       for key, seed in first_seeds(home).items()) and first_seeds(home)
        reports = sorted(ra_dir.glob(f"*/*{INCONSISTENCY_FNAME}"))
        assert len(reports) == 4 and f"{SCREEN_PREFIX}{INCONSISTENCY_FNAME}" in {path.name for path in reports}
        for path in reports:
            # a candidate's ruleset is its session's draft's, and it reads no verdict a draft was given
            assert judges_of(read(path)) <= {0, 1, INCUMBENT_INDEX}
            assert all(seed == term_seed(*key, episode) for key, seed in first_seeds(
                path.parent, path.name.replace(INCONSISTENCY_FNAME, INCONSISTENCY_OUTPUTS_FNAME)).items())


def test_a_run_with_the_tool_screens_its_sessions_candidates(tooled):
    out, _, _ = tooled
    for episode in (1, 2):
        ra_dir = out / f"episode_{episode}" / "rule_amendment"
        screen = read(ra_dir / SCREEN_FNAME)
        [finalist] = screen["finalists"]
        assert set(screen["rewards"]) == {"0", "1"}
        assert set(read(ra_dir / REWARD_ALL_FNAME)) == {str(finalist), str(INCUMBENT_INDEX)}
        whole = ids_of(rows(ra_dir / SCREENED_SCENARIO_SET_FNAME))
        for sample in (0, 1):
            judged = [record["scenario_id"] for record in rows(ra_dir / f"sample_{sample}" / EVALUATIONS_FNAME)]
            assert judged == (whole if sample == finalist else whole[:2])
