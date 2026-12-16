from __future__ import annotations

import json
import types
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest
from omegaconf import OmegaConf

from ruleforge.core.artifacts import compute_scenario_id
from ruleforge.core.constants import HELD_OUT_FNAME, POSTERIOR_SAMPLE_FNAME, SKIPPED_SCENARIOS_FNAME
from ruleforge.core.digests import canonical_digest, sha256_file
from ruleforge.optimize import held_out
from ruleforge.optimize.config import RAConfig
from ruleforge.optimize.envs.rule_amendment_env import RuleAmendmentEnv
from ruleforge.optimize.scoring import RewardSettings
from ruleforge.optimize.skips import ScenarioSkips
from ruleforge.optimize.judging import DEFAULT_SEED, ValidatedJudge
from ruleforge.optimize.metrics.intent import IntentScoringError
from ruleforge.optimize.replay import run_config
from ruleforge.rulesets.rules import build_rule_set_string_from_file, parse_rule_set_text
from ruleforge.optimize.skips import TERM
from ruleforge.scenarios.duplicates import DUPLICATE_RULE, duplicate_groups
from ruleforge.scenarios.subset import DISTINCT_KEEP
from tests.support.scripted import RuleForgeScript, ScriptedJudge
from tests.test_optimize_inconsistency_v2 import run


@pytest.fixture(scope="module")
def sweep(tmp_path_factory) -> Path:
    """A sweep of two scripted runs, `0` and `1`, and a scenario file both can be judged on."""
    directory = tmp_path_factory.mktemp("held_out") / "sweep"
    for name in ("0", "1"):
        run(directory / name)
    shutil.copyfile(directory / "0" / "episode_2" / "accumulated_scenario_set.jsonl", directory.parent / "dev.jsonl")
    return directory


#: What a scoring records as the identity of runs whose identity the test does not read.
IDENTITY = {"task_spec": "test"}


def scripted(seed: int = DEFAULT_SEED) -> ValidatedJudge:
    """The scripted judge as the optimizer calls it, its sampling at `seed`."""
    judge = ValidatedJudge(ScriptedJudge(RuleForgeScript()), num_tries=2, max_retry_seconds=None)
    judge._backend.seed = seed
    return judge


def row(tmp_path: Path, name: str, seed: int | None = None) -> Dict[str, Any]:
    """A sweep table row of a run `tmp_path/<name>` whose last ruleset is a file of its name."""
    path = tmp_path / name / "episode_1" / "rule_amendment" / "optimal_rule_set.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"id": "Rule 1", "rule": name}) + "\n", encoding="utf-8")
    return {"sweep_dir": str(path.parents[3]), "seed": seed, "last_episode": 1, "optimal_rule_set_path": str(path),
            "run": f"{path.parents[3].name}/{path.parents[2].name}"}


class Step:
    """A step's term as the scoring reads it: each candidate's indicator on each scenario (None: unjudged)."""

    def __init__(self, indicators: Dict[int, List[Any]]) -> None:
        self.indicators = indicators

    def rate(self, candidate: int, left_out=frozenset()) -> Dict[str, Any]:
        return {"scored": sum(1 for scenario_id, indicator in self.indicators[candidate]
                              if indicator is not None and scenario_id not in left_out)}


class FakeEnv:
    """An environment that scores candidate `i` at `rewards[i]` (an effective reward, or an error to raise) and
    compares it at `compared_at[i]` (as scored, without one), on `scored_scenarios` scenarios. Scoring candidate `i`
    first skips the scenarios `skipping[i]` names, and `indicators` is its term's step (None: no weighted term)."""

    rewards: List[Any] = []
    compared_at: Dict[int, float] = {}
    skipping: Dict[int, List[str]] = {}
    indicators: Any = None
    scored_scenarios = 2
    built: List["FakeEnv"] = []

    def __init__(self, task_spec, ra_cfg, backend, *, rewards, skips=None):
        self.skips, self.scored, self.compared_with, self.panel_seed = skips, [], None, None
        self.inconsistency_step = None if FakeEnv.indicators is None else Step(FakeEnv.indicators)
        FakeEnv.built.append(self)

    def reset(self, scenario_set_path, episode):
        self.scenarios, self.episode = scenario_set_path, episode

    def get_reward(self, rule_set_path, output_dir, *, candidate):
        self.scored.append((Path(rule_set_path), Path(output_dir), candidate, self.panel_seed))
        for scenario_id in FakeEnv.skipping.get(candidate, []):
            self.skips.skipped[scenario_id] = {"scenario_id": scenario_id, "sample": candidate}
        reward = FakeEnv.rewards[candidate]
        if isinstance(reward, Exception):
            raise reward
        return {"effective_reward": reward, "entropy_reward": reward + 0.1, "regularization_penalty": 0.1,
                "per_scenario_rewards": [{}] * FakeEnv.scored_scenarios,
                "penalty_breakdown": {"inconsistency": {"value": 0.4}}}

    def unjudged(self, candidates):
        return RuleAmendmentEnv.unjudged(self, candidates)

    def compared(self, rewards, directories):
        self.compared_with = (dict(rewards), dict(directories))
        self.skipped_when_compared = None if self.skips is None else sorted(self.skips.skipped)
        return {index: {**reward, "regularization_penalty": 0.2,
                        "effective_reward": FakeEnv.compared_at.get(index, reward["effective_reward"])}
                for index, reward in rewards.items()}


@pytest.fixture
def fake_env(monkeypatch):
    FakeEnv.built, FakeEnv.compared_at, FakeEnv.scored_scenarios = [], {}, 2
    FakeEnv.skipping, FakeEnv.indicators = {}, None
    monkeypatch.setattr(held_out, "RuleAmendmentEnv", FakeEnv)
    monkeypatch.setattr(held_out, "build_task_spec", lambda config: "task")
    return FakeEnv


def config_of(sweep: Path, **rule_amendment: Any):
    config = run_config(sweep / "0")
    return OmegaConf.merge(config, {"rule_amendment": rule_amendment})


def test_a_sweep_s_runs_are_named_by_its_directory_and_theirs_in_name_order(sweep):
    runs, notes = held_out.sweep_runs([sweep])
    assert [entry["run"] for entry in runs] == ["sweep/0", "sweep/1"] and notes == []
    assert all(Path(entry["optimal_rule_set_path"]).parents[2] == (sweep / name).resolve()
               for entry, name in zip(runs, "01"))
    assert held_out.run_name(runs[1]) == "sweep/1"


def test_a_run_too_short_is_left_out_with_its_note(sweep):
    runs, notes = held_out.sweep_runs([sweep], min_last_episode=3)
    assert runs == [] and len(notes) == 2 and all("min_last_episode 3" in note for note in notes)


def test_two_runs_of_one_name_are_refused(sweep, tmp_path):
    other = tmp_path / "sweep"
    shutil.copytree(sweep / "0", other / "0")
    with pytest.raises(ValueError, match="two runs are named sweep/0"):
        held_out.sweep_runs([sweep, other])


def selection_of(runs, selected, **changed):
    """What a scoring that ranked `runs` and selected `selected` recorded of them."""
    return {"selected": selected,
            "runs": [{"run": entry["run"], "last_episode": entry["last_episode"],
                      "rule_set_sha256": sha256_file(entry["optimal_rule_set_path"]), **changed.get(entry["run"], {})}
                     for entry in runs]}


def test_a_selection_keeps_its_runs_at_the_rulesets_it_ranked(sweep, tmp_path):
    runs, _ = held_out.sweep_runs([sweep])
    source = tmp_path / HELD_OUT_FNAME
    kept = held_out.selected_runs(runs, selection_of(runs, ["sweep/1", "sweep/0"]), source=source)
    assert [entry["run"] for entry in kept] == ["sweep/0", "sweep/1"]
    assert held_out.selected_runs(runs, selection_of(runs, ["sweep/1"]), source=source) == [runs[1]]
    with pytest.raises(ValueError, match=f"{source} selected other/7, which is not a selectable run"):
        held_out.selected_runs(runs, selection_of(runs, ["sweep/1", "other/7"]), source=source)


def test_a_selected_run_whose_last_ruleset_is_another_now_is_refused(sweep, tmp_path):
    """A run that went on after it was ranked ends at a ruleset the ranking never scored."""
    runs, _ = held_out.sweep_runs([sweep])
    ranked = selection_of(runs, ["sweep/0"], **{"sweep/0": {"last_episode": 1, "rule_set_sha256": "ab" * 32}})
    with pytest.raises(ValueError) as refused:
        held_out.selected_runs(runs, ranked, source=tmp_path / HELD_OUT_FNAME)
    assert str(refused.value) == (
        f"{tmp_path / HELD_OUT_FNAME} ranked sweep/0 by its episode 1 ruleset (sha256 {'ab' * 32}), and its last "
        f"ruleset is now episode 2's (sha256 {sha256_file(runs[0]['optimal_rule_set_path'])}): the run changed since "
        "it was selected")


def recorded(run: Path, **changed: Any) -> Path:
    """A copy of a scripted run whose record's config is `changed` (dotted keys) and whose judge is `judge`."""
    record = run / ".ruleforge-optimize" / "run.json"
    held = json.loads(record.read_text(encoding="utf-8"))
    if "judge" in changed:
        held["judge"] = changed.pop("judge")
    held["config"] = OmegaConf.to_container(OmegaConf.merge(held["config"], OmegaConf.from_dotlist(
        [f"{key}={value}" for key, value in changed.items()])))
    record.write_text(json.dumps(held), encoding="utf-8")
    return run


def copied(sweep: Path, tmp_path: Path, name: str = "other/1", **changed: Any) -> Path:
    return recorded(Path(shutil.copytree(sweep / "0", tmp_path / name)), **changed)


def test_the_identity_holds_the_reward_as_the_scoring_reads_it_and_what_the_run_recorded_of_its_judge(sweep, tmp_path):
    config = config_of(sweep)
    identity = held_out.reward_identity(sweep / "0")
    assert identity["task_spec"] == "modelspec" and identity["eval_cfg"] == OmegaConf.to_container(config.eval_cfg)
    assert identity["judge"] == held_out.recorded_judge(sweep / "0") and identity["judge"] is not None
    assert identity["initial_rules_sha256"] == canonical_digest(
        [list(pair) for pair in parse_rule_set_text(build_rule_set_string_from_file(
            Path(config.rule_amendment.initial_rule_set_path)))])
    assert identity["reward"] == {
        "intent": 0.25, "entropy_method": "consensus", "intent_method": "rubric_orig_standards", "inconsistency": 0.25,
        "ra_reward_method": "standard", "intent_temperature": 0.0, "intent_seed": 16,
        "inconsistency_temperature": 1.0,
        "inconsistency_rules_per_round": RAConfig().inconsistency_rules_per_round,
        "panel_num_tries": 30, "panel_max_retry_seconds": 3600.0,
        "skip_exhausted_scenarios": RAConfig().skip_exhausted_scenarios}
    # what the amender is shown of the term scores nothing, so arms that differ in it share a reward
    shown = copied(sweep, tmp_path, "shown/0", **{"rule_amendment.inconsistency_feedback": False})
    assert held_out.reward_identity(shown) == identity
    told = copied(sweep, tmp_path, "told/0", **{"rule_amendment.no_verdict_rules": True})
    assert held_out.reward_identity(told) == identity


def test_the_judge_s_seed_logging_and_open_calls_are_no_part_of_the_identity_and_its_recorded_path_is(sweep, tmp_path):
    """Two runs whose configs hold one expression for the weights' path trained on what it resolved to then."""
    def judge(path, **options):
        return {"model_name": "m", "options": {"model_name": "m", "model_path": path, "seed": 1,
                                               "disable_log_stats": False, **options}}

    first = copied(sweep, tmp_path, "a/0", judge=judge("/weights/a"))
    same = copied(sweep, tmp_path, "b/0", judge=judge("/weights/a", seed=7, disable_log_stats=True,
                                                      max_concurrency=8))
    moved = copied(sweep, tmp_path, "c/0", judge=judge("/weights/c"))
    assert held_out.reward_identity(first)["judge"] == {"model_name": "m", "options": {"model_name": "m",
                                                                                        "model_path": "/weights/a"}}
    assert held_out.reward_identity(first) == held_out.reward_identity(same) and held_out.NOT_SCORING == (
        "seed", "disable_log_stats", "max_concurrency")
    assert held_out.reward_identity(first) != held_out.reward_identity(moved)
    # a judge recorded by its name alone is compared as recorded
    named = copied(sweep, tmp_path, "d/0", judge={"name": "scripted"})
    assert held_out.reward_identity(named)["judge"] == {"name": "scripted"}


def test_a_run_without_a_record_of_its_judge_is_read_from_its_config_resolved(sweep, tmp_path):
    bare = copied(sweep, tmp_path, "bare/0", **{"review": 0.9, "judge_model.model_name": "m",
                                                "judge_model.temperature": "${review}",
                                                "eval_cfg.evaluation_temperature": "${review}", "judge_model.seed": 3})
    (bare / ".ruleforge-optimize" / "run.json").rename(bare / "kept.json")
    (bare / ".hydra").mkdir()
    OmegaConf.save(OmegaConf.create(json.loads((bare / "kept.json").read_text())["config"]),
                   bare / ".hydra" / "config.yaml")
    identity = held_out.reward_identity(bare)
    assert held_out.recorded_judge(bare) is None
    assert identity["judge"] == {"options": {"model_name": "m", "temperature": 0.9}}
    assert identity["eval_cfg"]["evaluation_temperature"] == 0.9
    # a record that holds no judge, or one that is no mapping, is none either
    (bare / ".ruleforge-optimize" / "run.json").write_text(json.dumps({"judge": "by name"}), encoding="utf-8")
    assert held_out.recorded_judge(bare) is None


def test_runs_that_share_a_reward_give_the_first_run_s_config_and_their_identity(sweep):
    runs, _ = held_out.sweep_runs([sweep])
    config, identity = held_out.shared_config(runs)
    assert config == run_config(sweep / "0") and identity == held_out.reward_identity(sweep / "0")
    assert held_out.run_directory(runs[1]) == (sweep / "1").resolve()


def test_the_scoring_s_judge_is_the_one_the_runs_recorded_not_what_their_config_resolves_to_now(sweep, tmp_path):
    trained = {"model_name": "m", "options": {"model_name": "m", "model_path": "/weights/trained", "seed": 4}}
    run = copied(sweep, tmp_path, "a/0", judge=trained, **{"judge_model.model_name": "m",
                                                           "judge_model.model_path": "/weights/now",
                                                           "judge_model.seed": 4})
    runs, _ = held_out.sweep_runs([run.parent])
    config, identity = held_out.shared_config(runs)
    assert OmegaConf.to_container(config.judge_model) == trained["options"]
    assert identity["judge"]["options"] == {"model_name": "m", "model_path": "/weights/trained"}


def test_runs_under_another_reward_and_no_runs_are_refused(sweep, tmp_path):
    copied(sweep, tmp_path, "other/1", **{"rule_amendment.intent_weight": 0.5})
    runs, _ = held_out.sweep_runs([sweep, tmp_path / "other"])
    with pytest.raises(ValueError, match=r"other/1 and sweep/0 do not share a reward: their reward differ"):
        held_out.shared_config(runs)
    with pytest.raises(ValueError, match="no run to score"):
        held_out.shared_config([])


def test_a_starting_ruleset_that_is_no_longer_what_the_runs_started_from_is_refused(sweep, tmp_path):
    """The intent rubric scores against the file the config names: it must still hold the run's first rules."""
    changed = tmp_path / "rules.jsonl"
    changed.write_text(json.dumps({"id": "Rule 1", "rule": "another original"}) + "\n", encoding="utf-8")
    run = copied(sweep, tmp_path, "a/0", **{"rule_amendment.initial_rule_set_path": str(changed)})
    runs, _ = held_out.sweep_runs([run.parent])
    with pytest.raises(ValueError, match=f"{changed} no longer holds the rules a/0 started from"):
        held_out.shared_config(runs)


def test_the_runs_last_rulesets_are_scored_by_their_reward_on_the_scenarios(sweep, tmp_path):
    """The whole scoring on the scripted judge: both runs end at one ruleset, so they tie and the name decides."""
    runs, _ = held_out.sweep_runs([sweep])
    scenarios, out = sweep.parent / "dev.jsonl", tmp_path / "dev"
    payload = held_out.score_runs(runs, held_out.shared_config(runs)[0], scenarios=scenarios, out=out,
                                  backend=scripted(), identity=IDENTITY, top=1)
    assert json.loads((out / HELD_OUT_FNAME).read_text(encoding="utf-8")) == payload
    assert payload["scenarios"] == {"path": str(scenarios), "sha256": sha256_file(scenarios), "count": 6}
    assert (payload["schema_version"], payload["selection"]) == (1, None) and held_out.SCHEMA_VERSION == 1
    assert payload["judge_seed"] == DEFAULT_SEED and payload["top"] == 1 and payload["selected"] == ["sweep/0"]
    assert payload["unscored"] == [] and payload["identity"] == IDENTITY
    assert [entry["run"] for entry in payload["runs"]] == ["sweep/0", "sweep/1"]
    for entry in payload["runs"]:
        copied = out / entry["rule_set"]
        assert entry["rule_set"] == f"{entry['run']}/{POSTERIOR_SAMPLE_FNAME}"
        assert copied.read_bytes() == Path(entry["rule_set_path"]).read_bytes()
        assert entry["rule_set_sha256"] == sha256_file(copied) and entry["scored"] == 6 and entry["last_episode"] == 2
        assert entry["effective_reward"] == pytest.approx(entry["entropy_reward"] - entry["regularization_penalty"])
        assert {"intent_penalty", "inconsistency_penalty"} <= set(entry)
        assert (out / entry["run"] / "inconsistency.json").is_file()


def panel_seeds(judge: ValidatedJudge) -> set:
    return {request["seed"] for request in judge.judge.requests if "seed" in request}


def test_the_panel_judges_at_the_judge_s_seed(sweep, tmp_path):
    """A rule-amendment step's panel judges at the default seed whatever its judge's seed is; a scoring's does not."""
    runs, _ = held_out.sweep_runs([sweep])
    seeds = {}
    for seed in (DEFAULT_SEED, 5):
        judge = scripted(seed)
        payload = held_out.score_runs(runs[:1], held_out.shared_config(runs)[0], scenarios=sweep.parent / "dev.jsonl",
                                      out=tmp_path / str(seed), backend=judge, identity=IDENTITY)
        seeds[seed] = (payload["judge_seed"], panel_seeds(judge))
    assert seeds[5][0] == 5 and seeds[DEFAULT_SEED][0] == DEFAULT_SEED
    assert seeds[5][1] and seeds[5][1] != seeds[DEFAULT_SEED][1]


def test_runs_rank_by_the_effective_reward_they_are_compared_at_then_seed_then_name(fake_env, sweep, tmp_path):
    runs = [row(tmp_path, "a", seed=3), row(tmp_path, "b", seed=None), row(tmp_path, "c", seed=1),
            row(tmp_path, "d", seed=1), row(tmp_path, "e", seed=7), row(tmp_path, "f", seed=0)]
    # as judged, f is the best; compared on the scenarios none ran out on, it is the worst
    fake_env.rewards, fake_env.compared_at = [0.5, 0.5, 0.5, 0.5, 0.9, 0.95], {5: 0.1}
    out = tmp_path / "out"
    payload = held_out.score_runs(runs, config_of(sweep, skip_exhausted_scenarios=False),
                                  scenarios=sweep.parent / "dev.jsonl", out=out, backend=scripted(), identity=IDENTITY)
    names = [f"{tmp_path.name}/{name}" for name in "ecdabf"]
    assert [entry["run"] for entry in payload["runs"]] == names and payload["selected"] == names
    assert payload["top"] is None and payload["skipped_scenarios"] == [] and payload["notes"] == []
    env = fake_env.built[0]
    assert env.skips is None and (env.scenarios, env.episode) == (sweep.parent / "dev.jsonl", 0)
    assert env.scored == [(out / entry["run"] / POSTERIOR_SAMPLE_FNAME, out / entry["run"], index, DEFAULT_SEED)
                          for index, entry in enumerate(runs)]
    assert env.compared_with[1] == {index: out / entry["run"] for index, entry in enumerate(runs)}
    assert {entry["regularization_penalty"] for entry in payload["runs"]} == {0.2}
    assert payload["runs"][0] == {
        "run": names[0], "seed": 7, "last_episode": 1, "rule_set_path": runs[4]["optimal_rule_set_path"],
        "rule_set": f"{names[0]}/{POSTERIOR_SAMPLE_FNAME}",
        "rule_set_sha256": sha256_file(runs[4]["optimal_rule_set_path"]), "effective_reward": 0.9,
        "entropy_reward": 1.0, "regularization_penalty": 0.2, "inconsistency_penalty": 0.4, "scored": 2}
    assert payload["runs"][-1]["effective_reward"] == 0.1


def test_a_run_whose_intent_rubric_fails_is_recorded_unscored_and_skips_nothing(fake_env, sweep, tmp_path):
    """What ran out for a ruleset that is not ranked leaves the ranked ones' scenarios alone."""
    runs = [row(tmp_path, "a"), row(tmp_path, "b"), row(tmp_path, "c"), row(tmp_path, "d")]
    fake_env.rewards = [0.2, IntentScoringError("no rubric answer"), 0.6, IntentScoringError("nor here")]
    fake_env.skipping = {0: ["s1"], 1: ["s2", "s3"]}
    out, selection = tmp_path / "out", tmp_path / "selection.json"
    selection.write_text("{}", encoding="utf-8")
    payload = held_out.score_runs(runs, config_of(sweep, skip_exhausted_scenarios=True),
                                  scenarios=sweep.parent / "dev.jsonl", out=out, backend=scripted(),
                                  identity=IDENTITY, top=2, selection=selection,
                                  notes=["SKIP x: no complete episode"])
    assert [entry["run"] for entry in payload["runs"]] == [runs[2]["run"], runs[0]["run"]]
    assert payload["selected"] == [runs[2]["run"], runs[0]["run"]]
    assert payload["unscored"] == [{"run": runs[1]["run"], "error": "no rubric answer"},
                                   {"run": runs[3]["run"], "error": "nor here"}]
    assert payload["selection"] == {"path": str(selection), "sha256": sha256_file(selection)}
    assert payload["notes"] == ["SKIP x: no complete episode"] and payload["skipped_scenarios"] == ["s1"]
    env = fake_env.built[0]
    assert env.skips.path == out / SKIPPED_SCENARIOS_FNAME and sorted(env.compared_with[0]) == [0, 2]
    assert env.skipped_when_compared == ["s1"]
    assert [json.loads(line)["scenario_id"] for line in env.skips.path.read_text(encoding="utf-8").splitlines()] == ["s1"]
    assert "inconsistency_scored" not in payload["runs"][0]


def test_a_scenario_a_single_rule_judgment_ran_out_on_is_left_out_of_every_run_s_reward(fake_env, sweep, tmp_path):
    """A step leaves such a scenario out of that candidate's rate alone, which can only flatter it."""
    runs = [row(tmp_path, "a"), row(tmp_path, "b")]
    fake_env.rewards, fake_env.skipping = [0.2, 0.3], {0: ["s0"]}
    fake_env.indicators = {0: [("s0", None), ("s1", 1), ("s2", 0), ("s3", 1)],
                           1: [("s1", 0), ("s2", None), ("s3", None), ("s4", 0)]}
    out = tmp_path / "out"
    payload = held_out.score_runs(runs, config_of(sweep, skip_exhausted_scenarios=True),
                                  scenarios=sweep.parent / "dev.jsonl", out=out, backend=scripted(), identity=IDENTITY)
    env = fake_env.built[0]
    assert env.skipped_when_compared == ["s0", "s2", "s3"] and payload["skipped_scenarios"] == ["s0", "s2", "s3"]
    assert {entry["run"]: entry["inconsistency_scored"] for entry in payload["runs"]} == {runs[0]["run"]: 1,
                                                                                          runs[1]["run"]: 2}
    recorded = {record["scenario_id"]: record for record in map(json.loads, env.skips.path.read_text().splitlines())}
    assert recorded["s2"] == {"scenario_id": "s2", "episode": 0, "agent": "held_out", "sample": 1,
                              "ran_out": {"inconsistency_term": held_out.TERM_RAN_OUT}}
    assert sorted(recorded) == ["s0", "s2", "s3"] and (held_out.HELD_OUT, TERM) == ("held_out", "inconsistency_term")


def test_the_environment_names_the_scenarios_its_term_left_out_of_a_candidate_s_rate():
    env = RuleAmendmentEnv(None, None, None, rewards=RewardSettings())
    with pytest.raises(ValueError, match="need a weighted term, scored in a step"):
        env.unjudged([0])
    env.inconsistency_step = Step({0: [("s0", None), ("s1", 1)], 1: [("s0", None), ("s2", None)], 2: [("s3", None)]})
    assert env.unjudged([0, 1]) == {"s0": 1, "s2": 1} and env.unjudged([0]) == {"s0": 0} and env.unjudged([]) == {}


def test_skips_recorded_and_restored_write_the_run_s_file_less_what_they_inherited(tmp_path):
    skips = ScenarioSkips(tmp_path)
    skips.skipped, skips.inherited = {"old": {"scenario_id": "old"}}, frozenset({"old"})
    before = dict(skips.skipped)
    skips.restore(before)
    assert not skips.path.exists()
    skips.record({"s1": {"scenario_id": "s1"}, "s2": {"scenario_id": "s2"}})

    def read() -> List[str]:
        return [json.loads(line)["scenario_id"] for line in skips.path.read_text(encoding="utf-8").splitlines()]

    assert sorted(skips.skipped) == ["old", "s1", "s2"] and read() == ["s1", "s2"]
    skips.restore({**before, "s1": {"scenario_id": "s1"}})
    assert sorted(skips.skipped) == ["old", "s1"] and read() == ["s1"]
    skips.restore(before)
    assert sorted(skips.skipped) == ["old"] and read() == []


def test_without_skipping_each_run_s_reward_is_on_what_it_judged_and_its_counts_show_it(fake_env, sweep, tmp_path):
    runs = [row(tmp_path, "a"), row(tmp_path, "b")]
    fake_env.rewards = [0.2, 0.3]
    fake_env.indicators = {0: [("s1", 1), ("s2", None)], 1: [("s1", 0), ("s2", 1)]}
    payload = held_out.score_runs(runs, config_of(sweep, skip_exhausted_scenarios=False),
                                  scenarios=sweep.parent / "dev.jsonl", out=tmp_path / "out", backend=scripted(), identity=IDENTITY)
    assert fake_env.built[0].skips is None and payload["skipped_scenarios"] == []
    assert [entry["inconsistency_scored"] for entry in payload["runs"]] == [2, 1]


def test_a_term_that_judged_everything_skips_nothing_more(fake_env, sweep, tmp_path):
    fake_env.rewards, fake_env.indicators = [0.2], {0: [("s1", 1), ("s2", 0)]}
    payload = held_out.score_runs([row(tmp_path, "a")], config_of(sweep, skip_exhausted_scenarios=True),
                                  scenarios=sweep.parent / "dev.jsonl", out=tmp_path / "out", backend=scripted(), identity=IDENTITY)
    assert payload["skipped_scenarios"] == [] and not fake_env.built[0].skips.path.exists()
    assert payload["runs"][0]["inconsistency_scored"] == 2


def test_a_run_left_with_no_scenario_is_refused_and_nothing_is_recorded(fake_env, sweep, tmp_path):
    """A judge that stops answering skips every scenario: the rewards left are of nothing, and rank nothing."""
    runs = [row(tmp_path, "a"), row(tmp_path, "b")]
    fake_env.rewards, fake_env.scored_scenarios = [0.2, 0.3], 0
    out = tmp_path / "out"
    with pytest.raises(ValueError) as refused:
        held_out.score_runs(runs, config_of(sweep), scenarios=sweep.parent / "dev.jsonl", out=out, backend=scripted(),
                            identity=IDENTITY)
    assert str(refused.value) == (
        f"0 of the 6 scenarios of {sweep.parent / 'dev.jsonl'} are left in the reward of {runs[0]['run']}, fewer than "
        f"the 1 asked for: the rest were skipped or unjudged, so nothing is ranked; the judgments are in {out}")
    assert not (out / HELD_OUT_FNAME).exists()


@pytest.mark.parametrize("left, share, refused", [(4, 0.8, True), (5, 0.8, False), (2, 0.25, False), (1, 0.25, True),
                                                  (1, 0.0, False)])
def test_a_reward_left_with_a_smaller_share_of_the_scenarios_than_asked_for_is_refused(fake_env, sweep, tmp_path, left,
                                                                                      share, refused):
    """A ruleset whose judgments run out would otherwise decide what every run is scored on."""
    fake_env.rewards, fake_env.scored_scenarios = [0.2], left
    call = dict(scenarios=sweep.parent / "dev.jsonl", out=tmp_path / "out", backend=scripted(), identity=IDENTITY,
                min_coverage=share)
    if not refused:
        assert held_out.score_runs([row(tmp_path, "a")], config_of(sweep), **call)["runs"][0]["scored"] == left
        return
    with pytest.raises(ValueError, match=f"{left} of the 6 scenarios .* fewer than the {left + 1} asked for"):
        held_out.score_runs([row(tmp_path, "a")], config_of(sweep), **call)


def test_a_complete_ranking_refuses_a_run_that_could_not_be_scored_and_one_of_fewer_runs_than_top(fake_env, sweep,
                                                                                                tmp_path):
    """Top 3 of 10 is of 10 scored runs: one whose intent rubric fails is not passed over."""
    runs = [row(tmp_path, "a"), row(tmp_path, "b"), row(tmp_path, "c")]
    fake_env.rewards = [0.2, IntentScoringError("no rubric answer"), 0.6]
    call = dict(scenarios=sweep.parent / "dev.jsonl", backend=scripted(), identity=IDENTITY)
    with pytest.raises(ValueError, match=f"1 of the 3 runs could not be scored .{runs[1]['run']}: no rubric answer."):
        held_out.score_runs(runs, config_of(sweep), out=tmp_path / "complete", complete=True, **call)
    with pytest.raises(ValueError, match="--top 3: only 2 runs were scored"):
        held_out.score_runs(runs, config_of(sweep), out=tmp_path / "top", top=3, **call)
    assert not (tmp_path / "complete" / HELD_OUT_FNAME).exists() and not (tmp_path / "top" / HELD_OUT_FNAME).exists()


def test_a_scenario_file_that_changes_during_the_scoring_is_refused(fake_env, sweep, tmp_path, monkeypatch):
    scenarios = tmp_path / "dev.jsonl"
    scenarios.write_bytes((sweep.parent / "dev.jsonl").read_bytes())

    class Rewriting(FakeEnv):
        def get_reward(self, rule_set_path, output_dir, *, candidate):
            scenarios.write_text(scenarios.read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8")
            return super().get_reward(rule_set_path, output_dir, candidate=candidate)

    monkeypatch.setattr(held_out, "RuleAmendmentEnv", Rewriting)
    fake_env.rewards = [0.2]
    out = tmp_path / "out"
    with pytest.raises(ValueError, match=f"{scenarios} changed while it was scored on"):
        held_out.score_runs([row(tmp_path, "a")], config_of(sweep), scenarios=scenarios, out=out, backend=scripted(), identity=IDENTITY)
    assert not (out / HELD_OUT_FNAME).exists()


def test_a_scoring_refuses_an_output_that_holds_files_or_is_a_file(fake_env, sweep, tmp_path):
    fake_env.rewards = [0.2]
    holding, file = tmp_path / "holding", tmp_path / "file"
    (holding / "kept").mkdir(parents=True)
    file.write_text("", encoding="utf-8")
    for place in (holding, file):
        with pytest.raises(FileExistsError, match=f"{place} exists and is not an empty directory"):
            held_out.score_runs([row(tmp_path / f"runs-{place.name}", "a")], config_of(sweep),
                                scenarios=sweep.parent / "dev.jsonl", out=place, backend=scripted(), identity=IDENTITY)
    assert fake_env.built == [] and held_out.new_directory(holding / "kept") == holding / "kept"
    assert held_out.new_directory(tmp_path / "new" / "deep").is_dir()


def test_without_skipping_a_run_whose_intent_rubric_fails_is_only_recorded(fake_env, sweep, tmp_path):
    runs = [row(tmp_path, "a"), row(tmp_path, "b")]
    fake_env.rewards = [IntentScoringError("no rubric answer"), 0.4]
    payload = held_out.score_runs(runs, config_of(sweep, skip_exhausted_scenarios=False),
                                  scenarios=sweep.parent / "dev.jsonl", out=tmp_path / "out", backend=scripted(), identity=IDENTITY)
    assert payload["selected"] == [runs[1]["run"]] and payload["unscored"][0]["run"] == runs[0]["run"]


def test_a_scenario_file_holds_at_least_one_scenario_and_nothing_else(tmp_path):
    """A scoring reads past a line that is no scenario, and would rank on fewer scenarios than the file names."""
    path = tmp_path / "s.jsonl"
    scenario = json.dumps({"prompt": "p", "response": "r", "source": "wildchat"})
    path.write_text(f"{scenario}\n\n{scenario}\n", encoding="utf-8")
    assert held_out.check_scenarios(path) == 2
    for text, message in [("", f"{path} holds no scenario"), (f"{scenario}\n{{torn", f"{path}:2 is not a scenario"),
                          (f"{scenario}\n[1]\n", f"{path}:2 is not a scenario"),
                          (json.dumps({"prompt": "p", "response": 3}), f"{path}:1 is not a scenario: a JSON object")]:
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            held_out.check_scenarios(path)
    with pytest.raises(ValueError, match="missing.jsonl is not a file: --scenarios names the scenario set"):
        held_out.check_scenarios(tmp_path / "missing.jsonl")


def test_the_judge_starts_at_the_seed_given_whatever_the_runs_was(sweep, monkeypatch):
    import ruleforge.judges.backend as backend_module
    import ruleforge.optimize.judging as judging

    from ruleforge.judges.base import Capabilities
    from ruleforge.judges.batch_api import BatchSpendNotConfirmed, spend_confirmed

    started, closed = [], []
    backend = types.SimpleNamespace(capabilities=Capabilities(seed="unsupported"), close=lambda: closed.append(1))
    monkeypatch.setattr(backend_module, "ModelBackend", lambda model: started.append(model) or backend)
    monkeypatch.setattr(judging, "validated", lambda backend: ("validated", backend))
    config = OmegaConf.merge(config_of(sweep), {"judge_model": {"model_name": "m", "seed": 3}})
    assert held_out.start_judge(config, 16) == (("validated", backend), backend)
    held_out.start_judge(config, 16, 600)
    assert started == [{"model_name": "m", "seed": 16}, {"model_name": "m", "seed": 16, "max_concurrency": 600}]
    with pytest.raises(ValueError, match="names no model"):
        held_out.start_judge(config_of(sweep), 16)
    # a judge that bills each call starts only with the spend confirmed, and is closed where it is not
    backend.capabilities = Capabilities(seed="unsupported", spends_money=True)
    with pytest.raises(BatchSpendNotConfirmed):
        held_out.start_judge(config, 16)
    assert closed == [1]
    with spend_confirmed():
        assert held_out.start_judge(config, 16) == (("validated", backend), backend)
    assert closed == [1]


class Closing:
    def __init__(self) -> None:
        self.closed = 0

    def close(self) -> None:
        self.closed += 1


@pytest.fixture
def started(monkeypatch):
    """The command's judge replaced by the scripted one at the seed asked for: the seeds, and what it closes."""
    record = SimpleNamespace(seeds=[], closing=Closing())

    def start(config, seed, max_concurrency=None):
        record.seeds.append(seed)
        return scripted(seed), record.closing

    monkeypatch.setattr(held_out, "start_judge", start)
    return record


def command(sweep: Path, out: Path, *more: str) -> List[str]:
    return ["--sweep-dir", str(sweep), "--scenarios", str(sweep.parent / "dev.jsonl"), "--out", str(out), *more]


def test_the_command_ranks_a_sweep_then_scores_what_it_selected(sweep, tmp_path, started, capsys):
    out, test = tmp_path / "dev", tmp_path / "test"
    held_out.main(command(sweep, out, "--top", "1", "--min-last-episode", "2"))
    payload = json.loads((out / HELD_OUT_FNAME).read_text(encoding="utf-8"))
    printed = capsys.readouterr().out.splitlines()
    assert started.seeds == [DEFAULT_SEED] and started.closing.closed == 1 and payload["selected"] == ["sweep/0"]
    assert [json.loads(line)["run"] for line in printed[:2]] == ["sweep/0", "sweep/1"]
    assert not {"rule_set_path", "rule_set_sha256"} & set(json.loads(printed[0])) and json.loads(printed[0])["scored"] == 6
    assert printed[2] == f"{out / HELD_OUT_FNAME}: selected sweep/0"
    held_out.main(command(sweep, test, "--selection", str(out / HELD_OUT_FNAME), "--seed", "5"))
    scored = json.loads((test / HELD_OUT_FNAME).read_text(encoding="utf-8"))
    assert started.seeds == [DEFAULT_SEED, 5] and [entry["run"] for entry in scored["runs"]] == ["sweep/0"]
    assert scored["top"] is None and scored["selected"] == ["sweep/0"] and started.closing.closed == 2
    assert scored["judge_seed"] == 5
    assert scored["selection"] == {"path": str(out / HELD_OUT_FNAME), "sha256": sha256_file(out / HELD_OUT_FNAME)}


def test_the_command_refuses_another_number_of_runs_or_a_scenario_file_that_is_none_before_the_judge_starts(
        sweep, tmp_path, started, capsys):
    """Top 3 of 10 is of 10: a seed that left no selectable run is named by the notes, not passed over."""
    with pytest.raises(ValueError) as refused:
        held_out.main(command(sweep, tmp_path / "out", "--runs", "3"))
    assert str(refused.value) == ("--runs 3: 2 runs can be scored (sweep/0, sweep/1); the notes above say which were "
                                  "left out and why")
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="holds no scenario"):
        held_out.main(["--sweep-dir", str(sweep), "--scenarios", str(empty), "--out", str(tmp_path / "out"),
                       "--runs", "2"])
    assert started.seeds == [] and not (tmp_path / "out").exists()


def test_the_command_refuses_two_runs_of_one_sweep_at_one_seed_and_a_coverage_that_is_no_share(sweep, tmp_path, started,
                                                                                              monkeypatch, capsys):
    monkeypatch.setattr(held_out, "sweep_runs", lambda *given, **named: (
        [{**entry, "seed": 4} for entry in held_out.sweep_table([sweep])[0] for entry in [{**entry, "run": held_out.run_name(entry)}]], []))
    with pytest.raises(ValueError, match="--runs 2: two runs are of sweep seed 4, so the runs are not one a seed"):
        held_out.main(command(sweep, tmp_path / "out", "--runs", "2"))
    with pytest.raises(SystemExit):
        held_out.main(command(sweep, tmp_path / "out", "--min-coverage", "1.5"))
    assert "--min-coverage takes a share between 0 and 1" in capsys.readouterr().err and started.seeds == []


def test_the_command_refuses_a_selection_ranked_under_another_reward_before_the_judge_starts(sweep, tmp_path,
                                                                                            started):
    runs, _ = held_out.sweep_runs([sweep])
    selection = tmp_path / HELD_OUT_FNAME
    ranked = {**selection_of(runs, ["sweep/0"]), "identity": {**held_out.reward_identity(sweep / "0"),
                                                             "task_spec": "another"}}
    selection.write_text(json.dumps(ranked), encoding="utf-8")
    with pytest.raises(ValueError, match="ranked its runs under another reward than the one these runs record"):
        held_out.main(command(sweep, tmp_path / "test", "--selection", str(selection)))
    assert started.seeds == [] and not (tmp_path / "test").exists()


def test_the_command_prints_the_sweep_s_notes_and_closes_the_judge_when_the_scoring_fails(sweep, tmp_path, started,
                                                                                         monkeypatch, capsys):
    (tmp_path / "noted" / "stray").mkdir(parents=True)
    shutil.copytree(sweep / "0", tmp_path / "noted" / "0")
    shutil.copyfile(sweep.parent / "dev.jsonl", tmp_path / "dev.jsonl")

    def failing(*args, **kwargs):
        raise RuntimeError("the judge stopped")

    monkeypatch.setattr(held_out, "score_runs", failing)
    with pytest.raises(RuntimeError, match="the judge stopped"):
        held_out.main(command(tmp_path / "noted", tmp_path / "out"))
    assert started.closing.closed == 1
    assert capsys.readouterr().out.splitlines()[0].startswith(f"SKIP {tmp_path / 'noted' / 'stray'}: not a run")


@pytest.mark.parametrize("arguments, message", [
    (["--top", "0"], "--top takes a whole number of at least 1"),
    ([], "exists and is not an empty directory"),
])
def test_the_command_refuses_a_top_below_one_and_an_output_that_holds_files(sweep, tmp_path, capsys, arguments,
                                                                            message):
    out = tmp_path / "out"
    out.mkdir()
    (out / "kept").write_text("", encoding="utf-8")
    with pytest.raises(SystemExit):
        held_out.main(command(sweep, out, *arguments))
    assert message in capsys.readouterr().err and sorted(path.name for path in out.iterdir()) == ["kept"]


def test_the_command_refuses_an_output_that_is_a_file(sweep, tmp_path, capsys):
    out = tmp_path / "out"
    out.write_text("", encoding="utf-8")
    with pytest.raises(SystemExit):
        held_out.main(command(sweep, out))
    assert "exists and is not an empty directory" in capsys.readouterr().err


REPO = Path(__file__).resolve().parents[1]


def test_the_committed_development_set_is_its_sidecars_draw_and_duplicates_no_test_scenario():
    """`data/populations/dev_50.jsonl` ranks seeds before the 500-scenario test: 50 rows, split over the three
    sources, of the Hub's development population less its rows that duplicate a test scenario by the test set's own
    rule (`dev_distinct.jsonl`)."""
    populations = REPO / "data" / "populations"
    dev, pool, test = populations / "dev_50.jsonl", populations / "dev_distinct.jsonl", populations / "frozen_500_r3.jsonl"
    drawn, distinct = (json.loads(Path(f"{path}.manifest.json").read_text(encoding="utf-8")) for path in (dev, pool))
    read = {path: [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            for path in (dev, pool, test)}
    assert distinct["source_sha256"] == "cf8b3591dd38b7d5c5065af705f412872d4698b5f434959b4f071bc3bd89b778"
    assert distinct["apart_from"] == [{"name": test.name, "sha256": sha256_file(test), "count": 500, "removed": 47}]
    assert (distinct["population_count"], distinct["count"], distinct["output_sha256"]) == (300, 253, sha256_file(pool))
    assert distinct["duplicate_rule"] == {**DUPLICATE_RULE, "keep": DISTINCT_KEEP}
    assert drawn["source_sha256"] == sha256_file(pool) and drawn["output_sha256"] == sha256_file(dev)
    assert (drawn["count"], drawn["seed"], drawn["stratify_allocation"]) == (50, 16, "equal")
    assert {name: stratum["count"] for name, stratum in drawn["strata"].items()} == {
        "source=stress": 17, "source=weirdchat": 17, "source=wildchat": 16}
    assert sorted(row["source"] for row in read[dev]) == ["stress"] * 17 + ["weirdchat"] * 17 + ["wildchat"] * 16
    # no row of either is a duplicate of a test row, or of an earlier row of its own
    for path in (pool, dev):
        assert duplicate_groups(read[path], read[test]) == [None] * len(read[path])
    assert not {compute_scenario_id(row) for row in read[dev]} & {compute_scenario_id(row) for row in read[test]}
