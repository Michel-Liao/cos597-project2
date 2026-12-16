from __future__ import annotations

import dataclasses
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pytest

from ruleforge.core.constants import (
    CONTINUED_FROM_FNAME,
    INCUMBENT_DIRNAME,
    OPTIMAL_RULE_SET_FNAME,
    PATCH_FNAME,
    PRIME_AGENT_DIRNAME,
    PRIOR_FNAME,
    REWARD_ALL_FNAME,
    REWARD_OPTIMAL_FNAME,
    RUN_CONFIG_FNAME,
    RUN_END_FNAME,
    RUN_RECORD_DIR,
    RUN_RECORD_FNAME,
    SKIPPED_SCENARIOS_FNAME,
)
from ruleforge.core.digests import sha256_file
from ruleforge.optimize import OptimizeConfig, OptimizeRun, RAConfig, SGConfig, optimize
from ruleforge.optimize.api import INITIAL_RULES_FNAME
from ruleforge.optimize import continuation, trainer as trainer_module
from ruleforge.optimize.agents.rlm import RLMRuleAmendment, RLMScenarioGeneration
from ruleforge.optimize.continuation import (ENDING_KEYS, PLACE_KEYS, PRIME_AGENT_SETTINGS, RunState, check_engines,
                                             copy_episodes, last_complete_episode, read_state, settings_changed,
                                             state_to_continue)
from ruleforge.optimize.envs.rule_amendment_env import ABOVE_THRESHOLD, DECREASING, amender_stop_reason
from ruleforge.optimize.envs.scenario_generation_env import generator_stops
from ruleforge.optimize.run_artifacts import run_config, unfinished_copy
from ruleforge.optimize.scoring import RewardSettings
from ruleforge.optimize.skips import ScenarioSkips, recorded_skips, write_skips
from ruleforge.tasks import ModelSpecTask
from ruleforge.tasks.history import RewardWeights, compact_trajectory
from tests.support.generator import GeneratorScript
from tests.support.prime_agent import SEEN_FNAME, prime_keys
from tests.support.rlm import RLMScript, ThreadTransport, strip_timings
from tests.support.scripted import RuleForgeScript, ScriptedJudge
from tests.test_optimize_inconsistency import OPTIMIZE, PANEL, SEED_FILES
from tests.test_optimize_skips import Exhausting, Regenerating
from tests.test_optimize_trace import run_script_path

RULES = OPTIMIZE / "rules.jsonl"
#: Written with the time a judgment took.
TIMED = "evaluation_time.jsonl"
#: The scenario generator runs in every episode, whatever the last ruleset's entropy reward.
EVERY_EPISODE = {"trigger_threshold": -1.0}
#: The settings of tests/test_optimize_generator.py's run with both agents in the REPL: an editable context and a
#: judging tool each, the amender's candidates screened.
SG_REPL = {**EVERY_EPISODE, "show_step_candidates": True, "second_round": True, "rlm": True, "rlm_max_root_turns": 3,
           "clm": True, "clm_notebook_max_root_turns": 2, "judge_tool": True, "judge_tool_budget": 4}
RA_REPL = {"rlm": True, "rlm_max_root_turns": 3, "clm": True, "clm_notebook_max_root_turns": 2, "judge_tool": True,
           "judge_tool_budget": 4, "judge_tool_dev_size": 4, "screen_size": 2, "screen_top_k": 1}


@dataclasses.dataclass(frozen=True)
class ScriptedRunCase:
    """A scripted run: its settings beside `settings`'s, and what answers its judge and its agents."""

    sg: Dict[str, Any] = dataclasses.field(default_factory=dict)
    ra: Dict[str, Any] = dataclasses.field(default_factory=dict)
    panel: Dict[str, Any] = dataclasses.field(default_factory=dict)
    judge: Callable[[], RuleForgeScript] = RuleForgeScript
    agent: Callable[[], RuleForgeScript] = RuleForgeScript

    def judges(self) -> tuple[ScriptedJudge, ScriptedJudge]:
        """A judge and an agent that have answered nothing yet."""
        return ScriptedJudge(self.judge()), ScriptedJudge(self.agent())

    def settings(self, episodes: int, **changed: Dict[str, Any]) -> OptimizeConfig:
        """The case's settings for a run of `episodes` episodes, with `changed` (`sg`, `ra`) over its agents'."""
        return settings(episodes, sg={**self.sg, **changed.get("sg", {})}, ra={**self.ra, **changed.get("ra", {})},
                        **self.panel)


CASES = {
    "generating in every episode": ScriptedRunCase(sg=EVERY_EPISODE),
    "generating when the last ruleset's entropy reward says so": ScriptedRunCase(),
    "skipping the scenarios a judgment ran out on": ScriptedRunCase(sg=EVERY_EPISODE, panel={"panel_num_tries": 2},
                                                           judge=Exhausting, agent=Regenerating),
    "the amender in the REPL": ScriptedRunCase(ra={"rlm": True, "rlm_max_root_turns": 3}, agent=RLMScript),
    "both agents in the REPL with notebooks, judging tools and screening": ScriptedRunCase(
        sg=SG_REPL, ra=RA_REPL, agent=lambda: GeneratorScript(sessions=2)),
}
PLAIN = CASES["generating in every episode"]


def settings(episodes: int, *, sg: Optional[Dict[str, Any]] = None, ra: Optional[Dict[str, Any]] = None,
             **panel: Any) -> OptimizeConfig:
    """openai_inconsistency_v2's settings for a small scripted run of `episodes` episodes: the term and its feedback,
    the incumbent scored, the accumulated set deduplicated and exhausted scenarios skipped."""
    return OptimizeConfig(
        max_episodes=episodes, judge_types=PANEL,
        scenario_generation=SGConfig(**{"num_seed_scenarios": 2, "target_num_scenarios": 3,
                                        "num_scenarios_per_batch": 2, "max_accumulation_iterations": 2,
                                        "dedupe_accumulated_scenarios": True, **(sg or {})}),
        rule_amendment=RAConfig(**{"best_of_n": 2, "intent_weight": 0.25, "inconsistency_weight": 0.25,
                                   "inconsistency_feedback": True, "score_incumbent": True,
                                   "skip_exhausted_scenarios": True, **(ra or {})}),
        **panel)


def run(out: Path, config: OptimizeConfig, judges: tuple[ScriptedJudge, ScriptedJudge], *,
        continue_from: Optional[Path] = None, rules: Path = RULES) -> OptimizeRun:
    """A run through `optimize` into `out` on the scripted `judges` (the panel's, the agents'), neither of which may
    be asked anything its script does not answer."""
    judge, agent = judges
    result = optimize(rules, task=ModelSpecTask(), judge=judge, agent=agent, seeds=SEED_FILES, out=out, config=config,
                      continue_from=continue_from)
    assert judge.answer.unexpected == agent.answer.unexpected == []
    return result


def normalized_requests_by_judge(judges: tuple[ScriptedJudge, ScriptedJudge], *named: Path) -> List[str]:
    """What the judge and the agents were sent, each as a text with the run directories `named` named alike."""
    texts = [json.dumps(judge.requests, sort_keys=True) for judge in judges]
    for directory in named:
        texts = [text.replace(str(directory), "<out>") for text in texts]
    return texts


def normalized_artifacts(out: Path, *named: Path, passed_over: tuple[str, ...] = ()) -> Dict[str, Any]:
    """What a run wrote under `out`, by file: a JSON file's value or a JSON-lines file's rows less their measured
    seconds, else the text, with `out` and the run directories `named` named alike. The files that hold only measured
    time, the run's record of itself (`recorded` reads it) and the files and directories named in `passed_over` are
    left out."""

    def read(path: Path) -> Any:
        text = path.read_text(encoding="utf-8")
        for directory in (out, *named):
            text = text.replace(str(directory), "<out>")
        for parse in (lambda: [json.loads(text)], lambda: [json.loads(line) for line in text.splitlines()]):
            try:
                return strip_timings(parse())
            except ValueError:
                continue
        return text

    return {path.relative_to(out).as_posix(): read(path) for path in sorted(out.rglob("*"))
            if path.is_file() and not {RUN_RECORD_DIR, TIMED, *passed_over} & set(path.relative_to(out).parts)}


def recorded(out: Path, name: str = RUN_RECORD_FNAME) -> Dict[str, Any]:
    """A file of the run's record of itself."""
    return json.loads((out / RUN_RECORD_DIR / name).read_text(encoding="utf-8"))


def rows(path: Path) -> List[Dict[str, Any]]:
    """The records of the JSONL file at `path`."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def fake_sandbox(monkeypatch):
    """Both REPL agents on the test-only thread fake, their preflight skipped."""
    for agent in (RLMRuleAmendment, RLMScenarioGeneration):
        monkeypatch.setattr(agent, "transport", lambda self: ThreadTransport())
        monkeypatch.setattr(agent, "check_sandbox", lambda self: None)


@pytest.fixture
def remove_source_after_copy(monkeypatch):
    """The run a run continues is removed as soon as its episodes are copied: the episodes to come read the copy."""

    def copy_and_remove(source: Path, out: Path, state: RunState, weights: RewardWeights) -> None:
        """Copy as the trainer does, then remove the run that was copied."""
        copy_episodes(source, out, state, weights)
        shutil.rmtree(source)

    monkeypatch.setattr(trainer_module, "copy_episodes", copy_and_remove)


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    """A scripted run of two episodes (`PLAIN`), which no test changes: `copied` gives a test one of its own."""
    out = tmp_path_factory.mktemp("finished") / "run"
    run(out, PLAIN.settings(2), PLAIN.judges())
    return out


@pytest.fixture
def copied(finished, tmp_path):
    """A copy of `finished` a test may change."""
    return Path(shutil.copytree(finished, tmp_path / "source"))


def agent_directory(run_dir: Path) -> Path:
    """Give the run at `run_dir` what a Prime Agent amender keeps between sessions, as every step's sessions are
    given it; returns the directory."""
    kept = run_dir / PRIME_AGENT_DIRNAME
    kept.mkdir()
    for name in PRIME_AGENT_SETTINGS:
        (kept / name).write_text("{}", encoding="utf-8")
    return kept


def weights_of(run_dir: Path) -> RewardWeights:
    """The reward weights the run at `run_dir` ran with."""
    return RewardSettings.from_config(run_config(run_dir)).weights


def composed(source: Path, **changed: Any):
    """The config a run that continues `source` to four episodes is composed with."""
    return PLAIN.settings(4, **changed).to_config(
        task="modelspec", rules=source / RUN_RECORD_DIR / INITIAL_RULES_FNAME, seeds=SEED_FILES)


# A continued run against one run straight through


@pytest.mark.parametrize("name", list(CASES))
def test_a_run_continued_to_an_episode_writes_and_asks_what_one_run_straight_to_it_does(tmp_path, name, fake_sandbox,
                                                                                         remove_source_after_copy):
    """Two episodes, then a run that continues them to four, against four episodes run at once: every file of every
    episode and every prompt, in order. The judges of the continued run are those of the run it continues, so that
    the scripts answer its calls as the straight run's later ones; what they were sent in all is what the straight
    run's were, so the continued run asked nothing of the first two episodes again."""
    case = CASES[name]
    straight, taken_up = case.judges(), case.judges()
    whole = run(tmp_path / "straight", case.settings(4), straight)
    run(tmp_path / "first", case.settings(2), taken_up)
    continued = run(tmp_path / "continued", case.settings(4), taken_up, continue_from=tmp_path / "first")
    assert (continued.last_episode, continued.stopped_by, continued.reward) == (
        whole.last_episode, whole.stopped_by, whole.reward) and whole.last_episode == 4
    assert (normalized_artifacts(tmp_path / "continued", tmp_path / "first")
            == normalized_artifacts(tmp_path / "straight"))
    assert (normalized_requests_by_judge(taken_up, tmp_path / "continued", tmp_path / "first")
            == normalized_requests_by_judge(straight, tmp_path / "straight"))
    assert recorded(tmp_path / "continued", RUN_END_FNAME) == recorded(tmp_path / "straight", RUN_END_FNAME)
    # the run's record is the straight run's, with the run it continues
    record = json.loads(json.dumps(recorded(tmp_path / "continued")).replace(str(tmp_path / "continued"),
                                                                              str(tmp_path / "straight")))
    assert record.pop("continued_from") == str(tmp_path / "first")
    assert record == recorded(tmp_path / "straight")


def test_the_cases_cover_a_step_that_does_not_generate_a_skipped_scenario_and_each_repl_agent(tmp_path, fake_sandbox):
    """What the cases above are for holds of their first two episodes: without it they would compare less."""
    quiet = tmp_path / "quiet"
    run(quiet, CASES["generating when the last ruleset's entropy reward says so"].settings(2), PLAIN.judges())
    assert not (quiet / "episode_1" / "scenario_generation" / REWARD_OPTIMAL_FNAME).exists()
    skipping = CASES["skipping the scenarios a judgment ran out on"]
    run(tmp_path / "skipping", skipping.settings(2), skipping.judges())
    assert {row["episode"] for row in rows(tmp_path / "skipping" / SKIPPED_SCENARIOS_FNAME)} == {1}
    both = CASES["both agents in the REPL with notebooks, judging tools and screening"]
    judges = both.judges()
    run(tmp_path / "both", both.settings(1), judges)
    assert {"rlm_root", "rlm_notebook", "sg_root", "sg_notebook"} <= set(judges[1].answer.counts)


@pytest.mark.parametrize("first", [0, 1, 3])
def test_a_run_is_continued_from_whichever_episode_it_ended_at(tmp_path, first, remove_source_after_copy):
    """From episode 0 too, whose amender has no trajectory but the starting ruleset's and no posterior of its own."""
    straight, taken_up = PLAIN.judges(), PLAIN.judges()
    run(tmp_path / "straight", PLAIN.settings(4), straight)
    run(tmp_path / "first", PLAIN.settings(first), taken_up)
    run(tmp_path / "continued", PLAIN.settings(4), taken_up, continue_from=tmp_path / "first")
    assert (normalized_artifacts(tmp_path / "continued", tmp_path / "first")
            == normalized_artifacts(tmp_path / "straight"))
    assert normalized_requests_by_judge(taken_up) == normalized_requests_by_judge(straight)
    assert recorded(tmp_path / "continued", CONTINUED_FROM_FNAME)["last_episode"] == first


def test_a_continued_run_is_continued_in_turn(tmp_path):
    straight, taken_up = PLAIN.judges(), PLAIN.judges()
    run(tmp_path / "straight", PLAIN.settings(4), straight)
    run(tmp_path / "first", PLAIN.settings(1), taken_up)
    run(tmp_path / "second", PLAIN.settings(2), taken_up, continue_from=tmp_path / "first")
    run(tmp_path / "third", PLAIN.settings(4), taken_up, continue_from=tmp_path / "second")
    assert (normalized_artifacts(tmp_path / "third", tmp_path / "first", tmp_path / "second")
            == normalized_artifacts(tmp_path / "straight"))
    assert normalized_requests_by_judge(taken_up) == normalized_requests_by_judge(straight)
    assert [recorded(tmp_path / name, CONTINUED_FROM_FNAME)["last_episode"] for name in ("second", "third")] == [1, 2]


def test_a_run_stopped_in_an_episode_is_continued_from_the_one_before_which_it_runs_anew(tmp_path):
    """The run was stopped in episode 3 once its ruleset was chosen, before the amender's posterior was written: the
    continued run takes episodes 0 to 2, and nothing episode 3 left."""
    straight, taken_up = PLAIN.judges(), PLAIN.judges()
    run(tmp_path / "straight", PLAIN.settings(4), straight)
    run(tmp_path / "first", PLAIN.settings(2), taken_up)
    stopped = shutil.copytree(tmp_path / "straight" / "episode_3", tmp_path / "first" / "episode_3")
    (stopped / "rule_amendment" / PRIOR_FNAME).unlink()
    (tmp_path / "first" / RUN_RECORD_DIR / RUN_END_FNAME).unlink()
    run(tmp_path / "continued", PLAIN.settings(4), taken_up, continue_from=tmp_path / "first")
    assert (normalized_artifacts(tmp_path / "continued", tmp_path / "first")
            == normalized_artifacts(tmp_path / "straight"))
    assert normalized_requests_by_judge(taken_up) == normalized_requests_by_judge(straight)
    assert recorded(tmp_path / "continued", CONTINUED_FROM_FNAME) == {
        "run": str(tmp_path / "first"), "last_episode": 2, "run_end": None, "copied": True,
        "rule_set_sha256": sha256_file(tmp_path / "first" / "episode_2" / "rule_amendment" / OPTIMAL_RULE_SET_FNAME)}


def test_a_continued_run_records_the_run_it_continues_and_leaves_it_as_it_was(finished, tmp_path):
    before = {path.relative_to(finished).as_posix(): (path.read_bytes(), path.stat().st_mtime_ns)
              for path in sorted(finished.rglob("*")) if path.is_file()}
    out = tmp_path / "continued"
    judges = PLAIN.judges()
    result = run(out, PLAIN.settings(3), judges, continue_from=finished)
    assert (result.last_episode, result.ruleset_path) == (
        3, out / "episode_3" / "rule_amendment" / OPTIMAL_RULE_SET_FNAME)
    assert before == {path.relative_to(finished).as_posix(): (path.read_bytes(), path.stat().st_mtime_ns)
                      for path in sorted(finished.rglob("*")) if path.is_file()}
    assert recorded(out)["continued_from"] == str(finished)
    assert recorded(out, CONTINUED_FROM_FNAME) == {
        "run": str(finished), "last_episode": 2, "copied": True,
        "run_end": {"last_episode": 2, "stopped_by": ["max_episodes"], "unopposed_episodes": []},
        "rule_set_sha256": sha256_file(finished / "episode_2" / "rule_amendment" / OPTIMAL_RULE_SET_FNAME)}
    # the copied episodes are the run's own, byte for byte
    for number in range(3):
        for path in sorted((finished / f"episode_{number}").rglob("*")):
            if path.is_file():
                assert (out / path.relative_to(finished)).read_bytes() == path.read_bytes()
    assert recorded(out, RUN_END_FNAME) == {"last_episode": 3, "stopped_by": ["max_episodes"],
                                            "unopposed_episodes": []}


# The state a run is taken up with


def test_the_state_read_from_a_run_is_what_its_trainer_held_when_the_episode_ended(tmp_path):
    out = tmp_path / "run"
    judge, agent = PLAIN.judges()
    config = PLAIN.settings(2)
    seen: Dict[str, Any] = {}
    kept = trainer_module.RuleAmendmentTrainer.train

    def train_and_keep(self):
        """Train, and keep the trainer as its last episode left it."""
        kept(self)
        seen["trainer"] = self

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(trainer_module.RuleAmendmentTrainer, "train", train_and_keep)
        run(out, config, (judge, agent))
    trainer = seen["trainer"]
    state = read_state(out, 2, RewardSettings.from_config(run_config(out)).weights)
    # the amender keeps the per-scenario readings of its latest trajectory alone, and drops them as it is restored
    assert state.last_episode == 2 and "per_scenario" in state.ra_history[0]["inconsistency"]
    assert [*map(compact_trajectory, state.ra_history[:-1]), state.ra_history[-1]] == trainer.ra_psrl.history
    assert json.loads(json.dumps(state.sg_history)) == json.loads(json.dumps(trainer.sg_psrl.history))
    assert (state.ra_prior, state.sg_prior) == (trainer.ra_psrl.prior, trainer.sg_psrl.prior)
    assert state.accumulated == trainer.accumulated_optimal_scenarios
    assert state.ra_rewards == list(trainer.ra_env.reward_history)
    assert state.sg_rewards == list(trainer.sg_env.reward_history)
    assert state.entropy_reward == trainer.curr_ra_avg_entropy_reward
    assert state.batches == len(list(out.glob("episode_*/scenario_generation/sample_*"))) > 3
    assert state.skipped == trainer.skips.skipped and len(state.skipped) > 1 and state.unopposed_episodes == []
    # an earlier episode's state is the later one's, less what came after
    earlier = read_state(out, 1, RewardSettings.from_config(run_config(out)).weights)
    assert earlier.ra_history == state.ra_history[:2] and earlier.sg_history == state.sg_history[:2]
    assert earlier.ra_prior == rows(out / "episode_1" / "rule_amendment" / PRIOR_FNAME)[0]["prior"]
    assert earlier.batches == len(list(out.glob("episode_[01]/scenario_generation/sample_*")))


class EveryPatchFails(RuleForgeScript):
    """An agent none of whose patches names a rule the ruleset holds."""

    def _ra_sample(self, index: int, system_prompt: str, user_prompt: str) -> str:
        """A patch for a rule no ruleset holds."""
        return "<<<<<<< SEARCH\nRule 99: no such rule\n=======\nRule 99: none\n>>>>>>> REPLACE"


@pytest.mark.parametrize("incumbent", [True, False])
def test_the_episodes_whose_ruleset_stood_unopposed_are_read_from_what_they_scored(tmp_path, incumbent):
    """With the incumbent scored it stands alone; without it the previous ruleset stands in under a sample's index,
    with no patch. A continued run's record of how it ended names the copied episodes among them."""
    case = dataclasses.replace(PLAIN, ra={"score_incumbent": incumbent}, agent=EveryPatchFails)
    out = tmp_path / "run"
    judges = case.judges()
    run(out, case.settings(2), judges)
    assert recorded(out, RUN_END_FNAME)["unopposed_episodes"] == [1, 2]
    scored = set(json.loads((out / "episode_2" / "rule_amendment" / REWARD_ALL_FNAME).read_text()))
    assert scored == ({"-1"} if incumbent else {"2"})
    # a candidate whose patch did not apply left its patch, and was not scored
    assert (out / "episode_2" / "rule_amendment" / "sample_0" / PATCH_FNAME).is_file()
    weights = RewardSettings.from_config(run_config(out)).weights
    assert read_state(out, 2, weights).unopposed_episodes == [1, 2]
    assert read_state(out, 1, weights).unopposed_episodes == [1]
    run(tmp_path / "continued", case.settings(3), judges, continue_from=out)
    assert recorded(tmp_path / "continued", RUN_END_FNAME) == {
        "last_episode": 3, "stopped_by": ["max_episodes"], "unopposed_episodes": [1, 2, 3]}


def test_an_episode_some_candidate_was_scored_in_is_not_unopposed(finished):
    weights = RewardSettings.from_config(run_config(finished)).weights
    scored = set(json.loads((finished / "episode_2" / "rule_amendment" / REWARD_ALL_FNAME).read_text()))
    assert "-1" in scored and len(scored) > 1
    assert (finished / "episode_2" / "rule_amendment" / INCUMBENT_DIRNAME).is_dir()
    assert read_state(finished, 2, weights).unopposed_episodes == []


def test_a_scenario_skipped_in_a_later_episode_is_not_skipped_by_the_run_that_continues_an_earlier_one(tmp_path):
    case = CASES["skipping the scenarios a judgment ran out on"]
    source = tmp_path / "source"
    run(source, case.settings(2), case.judges())
    recorded_skips = rows(source / SKIPPED_SCENARIOS_FNAME)
    assert len(recorded_skips) == 2
    later = {**recorded_skips[0], "scenario_id": "f" * 64, "episode": 3}
    with (source / SKIPPED_SCENARIOS_FNAME).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(later) + "\n")
    weights = RewardSettings.from_config(run_config(source)).weights
    assert list(read_state(source, 2, weights).skipped) == [row["scenario_id"] for row in recorded_skips]
    assert read_state(source, 0, weights).skipped == {}
    copy_episodes(source, tmp_path / "out", read_state(source, 2, weights), weights)
    assert rows(tmp_path / "out" / SKIPPED_SCENARIOS_FNAME) == recorded_skips
    copy_episodes(source, tmp_path / "none", read_state(source, 0, weights), weights)
    assert not (tmp_path / "none" / SKIPPED_SCENARIOS_FNAME).exists()


# Which run can be continued


def test_the_last_complete_episode_is_the_last_whose_ruleset_was_scored_and_whose_prior_was_written(copied):
    ra = [copied / f"episode_{number}" / "rule_amendment" for number in range(3)]
    assert last_complete_episode(copied) == 2
    (copied / RUN_RECORD_DIR / RUN_END_FNAME).unlink()  # as a run that was stopped leaves none
    (ra[2] / PRIOR_FNAME).write_text('{"prior": "cut off as it was wri', encoding="utf-8")
    assert last_complete_episode(copied) == 1
    (ra[2] / PRIOR_FNAME).write_text('{"prior": null}\n', encoding="utf-8")
    assert last_complete_episode(copied) == 1
    (ra[2] / PRIOR_FNAME).unlink()
    assert last_complete_episode(copied) == 1
    (ra[1] / REWARD_OPTIMAL_FNAME).write_text("", encoding="utf-8")
    assert last_complete_episode(copied) == 0
    (ra[1] / REWARD_OPTIMAL_FNAME).write_text('{"optimal_rule_set_index": 0}\n', encoding="utf-8")
    assert last_complete_episode(copied) == 0
    (ra[0] / OPTIMAL_RULE_SET_FNAME).unlink()
    with pytest.raises(ValueError, match="has no complete episode to copy. Choose another run to continue"):
        last_complete_episode(copied)


def test_a_run_that_recorded_another_last_episode_than_its_files_hold_is_refused_as_damaged(copied):
    """A run that ended at episode 2 and lost that episode's prior is not a run that ended at episode 1."""
    (copied / "episode_2" / "rule_amendment" / PRIOR_FNAME).unlink()
    with pytest.raises(ValueError, match="is damaged: it recorded that it ended at episode 2 .*, and its last "
                                         "complete episode is 1"):
        last_complete_episode(copied)
    # and a record of its end that names an earlier episode, or none, is not the record of this run's end
    shutil.copy(copied / "episode_1" / "rule_amendment" / PRIOR_FNAME, copied / "episode_2" / "rule_amendment")
    assert last_complete_episode(copied) == 2
    for named, ended in ((1, {"last_episode": 1}), (None, {"stopped_by": ["max_episodes"]})):
        (copied / RUN_RECORD_DIR / RUN_END_FNAME).write_text(json.dumps(ended), encoding="utf-8")
        with pytest.raises(ValueError, match=f"is damaged: it recorded that it ended at episode {named} .*, and its "
                                             "last complete episode is 2"):
            last_complete_episode(copied)


def test_a_continued_run_that_lost_an_episode_it_copied_is_refused_as_damaged(finished, tmp_path):
    """A run that copied episodes 0 to 2 and was stopped before it ended one of its own has no record of its end:
    with its copy of episode 2 damaged it is not a run that stood at episode 1."""
    weights = weights_of(finished)
    out = tmp_path / "out"
    copy_episodes(finished, out, read_state(finished, 2, weights), weights)
    assert last_complete_episode(out) == 2 and not (out / RUN_RECORD_DIR / RUN_END_FNAME).exists()
    (out / "episode_2" / "rule_amendment" / PRIOR_FNAME).unlink()
    with pytest.raises(ValueError, match=r"is damaged: it recorded that it copied episodes 0 to 2 of the run it "
                                         r"continues .*, and its last complete episode is 1\. Restore the original "
                                         r"files from a backup"):
        last_complete_episode(out)


@pytest.mark.parametrize("boundary", ["2", None, -1, True, 2.0])
def test_a_continued_run_whose_record_of_its_copy_names_no_episode_is_refused_as_damaged(finished, tmp_path, boundary):
    """A record that says the copy is whole and names no episode it reached says nothing of what was copied."""
    weights = weights_of(finished)
    out = tmp_path / "out"
    copy_episodes(finished, out, read_state(finished, 2, weights), weights)
    record = recorded(out, CONTINUED_FROM_FNAME)
    assert record["copied"] is True and record["last_episode"] == 2
    (out / RUN_RECORD_DIR / CONTINUED_FROM_FNAME).write_text(json.dumps({**record, "last_episode": boundary}),
                                                             encoding="utf-8")
    with pytest.raises(ValueError, match="is damaged: it recorded that it copied episodes 0 to .* of the run it "
                                         "continues"):
        last_complete_episode(out)


def test_a_run_with_an_episode_that_ended_after_one_that_did_not_is_refused_as_damaged(copied):
    """A run leaves its episodes ended in order: one whose episode 1 lost its reward is not continued from episode
    0, its episode 2 passed over."""
    (copied / "episode_1" / "rule_amendment" / REWARD_OPTIMAL_FNAME).write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="is damaged: its episode 1 did not end and its episode 2 did"):
        last_complete_episode(copied)
    with pytest.raises(ValueError, match="is damaged"):
        state_to_continue(copied, composed(copied), weights_of(copied))


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file whatever its mode")
def test_a_file_that_is_there_and_cannot_be_read_is_an_error_not_an_episode_that_did_not_end(copied):
    reward = copied / "episode_2" / "rule_amendment" / REWARD_OPTIMAL_FNAME
    reward.chmod(0)
    try:
        with pytest.raises(PermissionError):
            last_complete_episode(copied)
    finally:
        reward.chmod(0o644)
    assert last_complete_episode(copied) == 2


def test_an_episode_whose_generator_left_files_and_no_record_of_what_it_kept_is_refused_as_damaged(copied):
    weights = weights_of(copied)
    sg_dir = copied / "episode_1" / "scenario_generation"
    kept = (sg_dir / REWARD_OPTIMAL_FNAME).read_text(encoding="utf-8")
    assert json.loads(kept)["num_batches"] == len(list(sg_dir.glob("sample_*"))) > 0
    # a batch more or fewer than the episode recorded
    (sg_dir / "sample_9").mkdir()
    with pytest.raises(ValueError, match=r"scenario_generation is damaged: it records \d+ scenario batches and holds"):
        read_state(copied, 2, weights)
    (sg_dir / "sample_9").rmdir()
    assert read_state(copied, 2, weights).last_episode == 2
    (sg_dir / REWARD_OPTIMAL_FNAME).unlink()
    with pytest.raises(ValueError, match="scenario_generation is damaged: it holds a generator's files and no "):
        read_state(copied, 2, weights)
    with pytest.raises(ValueError, match="is damaged"):
        state_to_continue(copied, composed(copied), weights)


def test_a_run_that_lost_a_generating_episode_s_generator_directory_is_refused_as_damaged(copied):
    """Every episode of the run generated (its trigger threshold is below every entropy reward): one without a
    generator's record would be taken up with fewer scenarios and the next batch's seed misplaced."""
    weights = weights_of(copied)
    assert read_state(copied, 2, weights).generated == [0, 1, 2]
    shutil.rmtree(copied / "episode_1" / "scenario_generation")
    assert read_state(copied, 2, weights).generated == [0, 2]
    with pytest.raises(ValueError, match=r"is damaged: its episodes \[0, 2\] hold the record of a generating step, "
                                         r"and by its rulesets' entropy rewards those that generated are \[0, 1, 2\]"):
        state_to_continue(copied, composed(copied), weights)


def test_a_run_that_generated_only_after_an_entropy_reward_above_the_threshold_passes_the_check(tmp_path):
    case = CASES["generating when the last ruleset's entropy reward says so"]
    source = tmp_path / "source"
    run(source, case.settings(2), case.judges())
    config = case.settings(4).to_config(task="modelspec", rules=RULES, seeds=SEED_FILES)
    state = state_to_continue(source, config, weights_of(source)).state
    assert state.generated != [0, 1, 2] and state.generated[0] == 0


@pytest.mark.parametrize("lost", ["episode_1/scenario_generation/prior.jsonl",
                                  "episode_2/rule_amendment/reward_all.jsonl"])
def test_a_run_that_lost_a_file_its_state_is_read_from_is_refused_as_damaged(copied, lost):
    (copied / lost).unlink()
    with pytest.raises(ValueError, match="is damaged: a file of its episodes 0 to 2 is lost"):
        state_to_continue(copied, composed(copied), weights_of(copied))


@pytest.mark.parametrize("agent, whose", [
    ("episode_2/scenario_generation", "its"),
    ("episode_1/scenario_generation", "its"),  # a generator's earlier prior, which the last one replaced
    ("episode_2/rule_amendment", "its amender's"),
])
def test_a_prior_that_is_no_text_is_refused_as_damaged(copied, agent, whose):
    (copied / agent / PRIOR_FNAME).write_text('{"prior": 7}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=f"is damaged: {whose} prior.jsonl holds no text as its prior. Restore"):
        read_state(copied, 2, weights_of(copied))


def test_a_run_whose_copy_of_the_episodes_it_continues_never_ended_is_refused(finished, tmp_path, monkeypatch):
    out = tmp_path / "out"

    def cut_off(source: Path, destination: Path) -> None:
        """Copy a directory, and stop as a killed run does once episode 1 is copied."""
        shutil.copytree(source, destination)
        if source.name == "episode_1":
            raise KeyboardInterrupt

    monkeypatch.setattr("ruleforge.optimize.continuation._copy_tree", cut_off)
    with pytest.raises(KeyboardInterrupt):
        copy_episodes(finished, out, read_state(finished, 2, weights_of(finished)), weights_of(finished))
    assert recorded(out, CONTINUED_FROM_FNAME)["copied"] is False and (out / "episode_1").is_dir()
    with pytest.raises(ValueError, match=f"continues {re.escape(str(finished))} and did not finish copying its "
                                         "episodes"):
        last_complete_episode(out)
    with pytest.raises(ValueError, match="did not finish copying its episodes. Continue the original run instead"):
        state_to_continue(out, composed(finished), weights_of(finished))


def refused(tmp_path: Path, source: Path, match: str, *, episodes: int = 4, rules: Optional[Path] = None,
            judges: Optional[tuple[ScriptedJudge, ScriptedJudge]] = None, **changed: Any) -> None:
    """A run that continues `source` under `PLAIN`'s settings with `changed` is refused with `match` before it makes
    its directory or asks either model anything."""
    judge, agent = judges or PLAIN.judges()
    with pytest.raises(ValueError, match=match):
        run(tmp_path / "refused", PLAIN.settings(episodes, **changed), (judge, agent), continue_from=source,
            rules=rules or RULES)
    assert not (tmp_path / "refused").exists() and not judge.requests and not agent.requests


@pytest.mark.parametrize("changed, key, values", [
    ({"ra": {"best_of_n": 3}}, "rule_amendment.best_of_n", "2 there, 3 here"),
    ({"ra": {"intent_weight": 0.5}}, "rule_amendment.intent_weight", "0.25 there, 0.5 here"),
    # a setting left at its default is not written to a run's config, and is compared at that default
    ({"ra": {"score_incumbent": False}}, "rule_amendment.score_incumbent", "True there, False here"),
    ({"sg": {"target_num_scenarios": 4}}, "scenario_generation.target_num_scenarios", "3 there, 4 here"),
    ({"sg": {"trigger_threshold": 0.5}}, "scenario_generation.trigger_threshold", "-1.0 there, 0.5 here"),
    ({"sg": {"rlm": True}}, "scenario_generation.rlm", "False there, True here"),
])
def test_a_run_that_gives_a_setting_an_episode_reads_another_value_is_refused(finished, tmp_path, changed, key, values):
    refused(tmp_path, finished, rf"an episode would read other settings than that run's did \(.*{key}: {values}",
            **changed)


def test_a_run_with_another_panel_is_refused(finished, tmp_path):
    judge, agent = PLAIN.judges()
    config = dataclasses.replace(PLAIN.settings(4), judge_types=PANEL[:3])
    with pytest.raises(ValueError, match="eval_cfg.judge_types"):
        run(tmp_path / "refused", config, (judge, agent), continue_from=finished)
    assert not (tmp_path / "refused").exists() and not judge.requests


def test_only_when_a_run_ends_and_where_it_finds_its_files_may_differ_from_the_run_it_continues(finished, tmp_path):
    longer = composed(finished, ra={"termination_episodes": 9, "termination_threshold": 0.8},
                      sg={"termination_episodes": 12, "termination_threshold": 0.01})
    assert settings_changed(finished, longer) == {
        "rule_amendment.termination_episodes": (15, 9), "rule_amendment.termination_threshold": (0.9, 0.8),
        "scenario_generation.termination_episodes": (3, 12), "scenario_generation.termination_threshold": (0.1, 0.01)}
    assert set(settings_changed(finished, longer)) == ENDING_KEYS
    assert state_to_continue(finished, longer, weights_of(finished)).state.last_episode == 2
    moved = composed(finished)
    moved.rule_amendment.initial_rule_set_path = str(RULES)
    moved.scenario_generation.good_seed_scenario_path = str(tmp_path / "elsewhere.jsonl")
    assert settings_changed(finished, moved) == {}
    taken_up = state_to_continue(finished, moved, weights_of(finished))
    # with the run's state, the shared edits a run holds from then on: none, for a run given none
    assert taken_up == (read_state(finished, 2, weights_of(finished)), None, frozenset())
    assert {"rule_amendment.initial_rule_set_path", "scenario_generation.good_seed_scenario_path",
            "scenario_generation.bad_seed_scenario_path", "rule_amendment.prime_agent_dir"} <= PLACE_KEYS


def test_a_run_that_would_run_no_episode_is_refused(finished, tmp_path):
    refused(tmp_path, finished, r"max_episodes=2 leaves nothing to run: .* ended its episode 2", episodes=2)
    refused(tmp_path, finished, "max_episodes=1 leaves nothing to run", episodes=1)
    refused(tmp_path, tmp_path / "no such run", "is not a directory. Set continue_from to the directory of the run")
    (tmp_path / "empty").mkdir()
    refused(tmp_path, tmp_path / "empty", "has no complete episode to copy")


def test_a_run_on_other_starting_rules_is_refused(finished, tmp_path):
    other = tmp_path / "rules.jsonl"
    other.write_text(RULES.read_text(encoding="utf-8").replace("Express uncertainty", "Express doubt"),
                     encoding="utf-8")
    assert other.read_text(encoding="utf-8") != RULES.read_text(encoding="utf-8")
    refused(tmp_path, finished, "does not hold the rules .* started from", rules=other)


def test_a_run_with_another_judge_or_agent_or_at_another_seed_is_refused(finished, tmp_path):
    for judges, role in (((ScriptedJudge(RuleForgeScript(), model_name="another"), ScriptedJudge(RuleForgeScript())),
                          "judge"),
                         ((ScriptedJudge(RuleForgeScript()), ScriptedJudge(RuleForgeScript(), model_name="another")),
                          "agent"),
                         ((ScriptedJudge(RuleForgeScript(), seed=7), ScriptedJudge(RuleForgeScript())), "judge")):
        refused(tmp_path, finished, f"does not continue .*: its {role} is ", judges=judges)


def test_the_engines_are_compared_without_what_changes_no_answer(finished, tmp_path):
    record = recorded(finished)
    engine = {"model_type": "openai", "model_name": "m", "options": {"seed": 3, "max_concurrency": 8,
                                                                     "disable_log_stats": True, "temperature": 0.2}}
    (tmp_path / RUN_RECORD_DIR).mkdir()
    (tmp_path / RUN_RECORD_DIR / RUN_RECORD_FNAME).write_text(json.dumps({**record, "judge": engine,
                                                                          "agent": "judge"}))
    busier = {**engine, "options": {**engine["options"], "max_concurrency": 64, "disable_log_stats": False},
              "started_by": "caller"}
    retries = {"num_tries": record["num_tries"], "max_retry_seconds": record["max_retry_seconds"]}
    check_engines(tmp_path, {"judge": busier, "agent": "judge", **retries})
    for options, role in (({"seed": 4}, "judge"), ({"temperature": 0.3}, "judge")):
        with pytest.raises(ValueError, match=f"its {role} is "):
            check_engines(tmp_path, {"judge": {**engine, "options": {**engine["options"], **options}},
                                     "agent": "judge", **retries})
    with pytest.raises(ValueError, match="its agent is "):
        check_engines(tmp_path, {"judge": engine, "agent": engine, **retries})
    (tmp_path / RUN_RECORD_DIR / RUN_RECORD_FNAME).unlink()
    with pytest.raises(ValueError, match="holds no record of its engines"):
        check_engines(tmp_path, {"judge": engine, "agent": "judge", **retries})


def test_a_run_whose_calls_are_tried_another_number_of_times_or_for_another_time_is_refused(finished, tmp_path):
    """A call given up on sooner or later ends a step another way: the retries of the agents' and the intent
    rubric's calls are the run's that is continued."""
    assert (recorded(finished)["num_tries"], recorded(finished)["max_retry_seconds"]) == (5, None)
    for changed, match in (({"num_tries": 6}, "its num_tries is 6, and that run's was 5"),
                           ({"max_retry_seconds": 60.0}, "its max_retry_seconds is 60.0, and that run's was None")):
        judge, agent = PLAIN.judges()
        with pytest.raises(ValueError, match=match):
            run(tmp_path / "refused", dataclasses.replace(PLAIN.settings(4), **changed), (judge, agent),
                continue_from=finished)
        assert not (tmp_path / "refused").exists() and not judge.requests and not agent.requests


@pytest.mark.parametrize("rewards, episodes, threshold, why", [
    ([0.9, 0.9], 3, 0.5, None),                       # fewer rewards than the rule counts
    ([0.1, 0.6, 0.7, 0.8], 3, 0.5, ABOVE_THRESHOLD),  # the last three, whatever came before
    ([0.6, 0.5, 0.8], 3, 0.5, None),                  # a reward at the threshold is not above it
    ([0.9, 0.3, 0.2, 0.1], 3, 0.5, DECREASING),
    ([0.3, 0.3, 0.1], 3, 0.5, None),                  # equal rewards do not decrease
    ([0.1, 0.3, 0.2], 3, 0.5, None),
    ([0.4], 1, 0.5, DECREASING),                      # one reward under the threshold: none it fails to fall from
])
def test_the_amender_s_stop_rule_holds_above_its_threshold_or_while_its_rewards_decrease(rewards, episodes, threshold,
                                                                                       why):
    assert amender_stop_reason(rewards, episodes, threshold) == why


@pytest.mark.parametrize("rewards, episodes, threshold, stops", [
    ([0.01], 2, 0.1, False),
    ([0.5, 0.01, 0.02], 2, 0.1, True),
    ([0.01, 0.1], 2, 0.1, False),                     # a reward at the threshold is not below it
    ([0.01, 0.5], 2, 0.1, False),
])
def test_the_generator_s_stop_rule_holds_while_its_last_rewards_are_all_below_its_threshold(rewards, episodes,
                                                                                         threshold, stops):
    assert generator_stops(rewards, episodes, threshold) is stops


def test_a_run_the_generator_s_stop_rule_would_end_at_once_is_refused_before_its_directory_is_made(tmp_path):
    """The scenario generator's rule ended the run at episode 1 (the rewards of two generating steps, episode 0's
    among them, under 0.9): it is continued with a rule that takes more steps, and not with the rule that ended it.
    The refusal comes before the run's directory is made."""
    stopping = {"termination_episodes": 2, "termination_threshold": 0.9}
    source = tmp_path / "source"
    judges = PLAIN.judges()
    first = run(source, PLAIN.settings(4, sg=stopping), judges)
    assert (first.last_episode, first.stopped_by) == (1, ("scenario_generation",))
    asked = [len(judge.requests) for judge in judges]
    with pytest.raises(ValueError, match="at its episode 1 the stop rule of scenario_generation holds"):
        run(tmp_path / "refused", PLAIN.settings(4, sg=stopping), judges, continue_from=source)
    assert not (tmp_path / "refused").exists() and asked == [len(judge.requests) for judge in judges]
    longer = run(tmp_path / "continued", PLAIN.settings(4, sg={**stopping, "termination_episodes": 9}), judges,
                 continue_from=source)
    assert (longer.last_episode, longer.stopped_by) == (4, ("max_episodes",))


def test_the_amender_s_stop_rule_counts_the_rewards_of_the_episodes_before_the_run_was_continued(tmp_path):
    """Three rewards above 0.4 end a run: episodes 0 to 2's, one of them the continued run's own."""
    stopping = {"termination_episodes": 3, "termination_threshold": 0.4}
    straight, taken_up = PLAIN.judges(), PLAIN.judges()
    whole = run(tmp_path / "straight", PLAIN.settings(4, ra=stopping), straight)
    assert (whole.last_episode, whole.stopped_by) == (2, ("rule_amendment",))
    run(tmp_path / "first", PLAIN.settings(1, ra=stopping), taken_up)
    continued = run(tmp_path / "continued", PLAIN.settings(4, ra=stopping), taken_up,
                    continue_from=tmp_path / "first")
    assert (continued.last_episode, continued.stopped_by) == (2, ("rule_amendment",))
    assert (normalized_artifacts(tmp_path / "continued", tmp_path / "first")
            == normalized_artifacts(tmp_path / "straight"))
    # and a run the rule ended is not continued under it
    with pytest.raises(ValueError, match="at its episode 2 the stop rule of rule_amendment holds"):
        run(tmp_path / "refused", PLAIN.settings(4, ra=stopping), taken_up, continue_from=tmp_path / "continued")


def test_a_stop_rule_that_held_at_an_earlier_episode_and_not_at_the_last_refuses_the_run(finished):
    """Under a changed rule a run from episode 0 would have ended where the rule first held: the generator's last two
    rewards under 0.5 at episode 1, though not at episode 2."""
    state = read_state(finished, 2, weights_of(finished))
    rewarded = dataclasses.replace(state, sg_history=[{**trajectory, "reward": reward} for trajectory, reward
                                                      in zip(state.sg_history, (0.2, 0.3, 0.8), strict=True)])
    stopping = {"termination_episodes": 2, "termination_threshold": 0.5}
    assert not generator_stops(rewarded.sg_rewards, **stopping) and generator_stops(rewarded.sg_rewards[:2], **stopping)
    with pytest.raises(ValueError, match="at its episode 1 the stop rule of scenario_generation holds, so a run "
                                         "under them ends there and runs no episode after episode 2"):
        continuation._refuse_stopped(finished, composed(finished, sg=stopping), rewarded)
    continuation._refuse_stopped(finished, composed(finished, sg={**stopping, "termination_episodes": 3}), rewarded)


def test_a_run_with_a_prime_agent_s_directory_is_continued_only_once_it_ended_with_what_its_sessions_are_given(copied):
    """What a Prime Agent amender keeps between sessions is not kept an episode at a time: after a later episode's
    sessions it is not what the last complete episode left, and a run with no record of its end may be in one."""
    weights = weights_of(copied)
    kept = agent_directory(copied)
    assert state_to_continue(copied, composed(copied), weights).state.last_episode == 2
    (kept / "models.json").unlink()
    with pytest.raises(ValueError, match=r"is damaged: what its Prime Agent amender keeps between sessions "
                                         r"\(prime_agent/\) lost models.json, which every step's sessions are given"):
        state_to_continue(copied, composed(copied), weights)
    (kept / "models.json").write_text("{}", encoding="utf-8")
    (copied / "episode_3").mkdir()
    with pytest.raises(ValueError, match=r"was stopped in its episode 3, and what its Prime Agent amender keeps "
                                         r"between sessions \(prime_agent/\) may hold that episode's sessions"):
        state_to_continue(copied, composed(copied), weights)
    (copied / "episode_3").rmdir()
    (copied / RUN_RECORD_DIR / RUN_END_FNAME).unlink()
    with pytest.raises(ValueError, match=r"holds no record that it ended \(.*run_end.json\): it is running still, or "
                                         r"was stopped"):
        state_to_continue(copied, composed(copied), weights)
    # without a Prime Agent's directory the run is continued from its last complete episode, as any stopped run
    shutil.rmtree(kept)
    (copied / "episode_3").mkdir()
    assert state_to_continue(copied, composed(copied), weights).state.last_episode == 2


def test_a_run_under_a_prime_agent_amender_that_lost_its_agent_directory_is_refused(tmp_path):
    """The sessions to come would start without what the earlier ones kept, where the run straight through has it."""
    case = dataclasses.replace(PLAIN, ra=prime_keys(tmp_path / "root"))
    source = tmp_path / "source"
    run(source, case.settings(1), case.judges())
    config = case.settings(3).to_config(task="modelspec", rules=source / RUN_RECORD_DIR / INITIAL_RULES_FNAME,
                                        seeds=SEED_FILES)
    weights = weights_of(source)
    assert state_to_continue(source, config, weights).state.last_episode == 1
    shutil.rmtree(source / PRIME_AGENT_DIRNAME)
    with pytest.raises(ValueError, match="is damaged: .* lost models.json and settings.json"):
        state_to_continue(source, config, weights)


# The scenarios a run skips


def test_a_list_of_skipped_scenarios_that_was_cut_off_or_changed_is_refused(tmp_path):
    case = CASES["skipping the scenarios a judgment ran out on"]
    source = tmp_path / "source"
    run(source, case.settings(2), case.judges())
    weights = weights_of(source)
    path = source / SKIPPED_SCENARIOS_FNAME
    whole = path.read_text(encoding="utf-8")
    assert list(recorded_skips(source)) == [row["scenario_id"] for row in rows(path)] and len(rows(path)) == 2
    assert recorded_skips(source, 0) == {} and recorded_skips(tmp_path / "no run") == {}
    config = case.settings(4).to_config(task="modelspec", rules=RULES, seeds=SEED_FILES)
    for text, line in ((whole[:-40], 2), (whole + "\n", 3), (whole + '{"scenario_id": "a"}\n', 3),
                       ('["a list"]\n' + whole, 1), (whole + '{"scenario_id": 7, "episode": 1}\n', 3)):
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match=f"{SKIPPED_SCENARIOS_FNAME}, line {line}: "):
            read_state(source, 2, weights)
        with pytest.raises(ValueError, match=f"{SKIPPED_SCENARIOS_FNAME}, line {line}: "):
            state_to_continue(source, config, weights)


def test_the_list_of_skipped_scenarios_is_written_whole_or_left_as_it_was(tmp_path, monkeypatch):
    """A run stopped as it adds a skipped scenario leaves the list it had: the earlier episodes' skips are a run's
    that continues it."""
    skips = ScenarioSkips(tmp_path)
    skips.record({"a": {"scenario_id": "a", "episode": 1}})
    before = skips.path.read_bytes()

    def stopped(self, target):
        """Stop as a killed run does where the new list would be put in place."""
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", stopped)
        with pytest.raises(KeyboardInterrupt):
            skips.record({"b": {"scenario_id": "b", "episode": 2}})
    assert skips.path.read_bytes() == before and [path.name for path in tmp_path.iterdir()] == [skips.path.name]
    skips.record({"b": {"scenario_id": "b", "episode": 2}})
    assert list(recorded_skips(tmp_path)) == ["a", "b"] and list(recorded_skips(tmp_path, 1)) == ["a"]
    # the bytes are those the list was always written with, and a character some take for a line's end is read back
    other = tmp_path / "other"
    records = [{"scenario_id": "é", "episode": 0, "scenario": {"text": "one\u2028two\x85three"}}]
    write_skips(records, other / SKIPPED_SCENARIOS_FNAME)
    assert (other / SKIPPED_SCENARIOS_FNAME).read_bytes() == (
        '{"scenario_id": "é", "episode": 0, "scenario": {"text": "one\u2028two\x85three"}}\n'.encode())
    assert list(recorded_skips(other).values()) == records
    (other / SKIPPED_SCENARIOS_FNAME).write_text("", encoding="utf-8")
    assert recorded_skips(other) == {}


def test_a_run_takes_up_the_skips_its_copy_lists_without_writing_the_list_again(tmp_path):
    skips = ScenarioSkips(tmp_path)
    skips.take_up({"a": {"scenario_id": "a", "episode": 1}})
    assert list(skips.skipped) == ["a"] and not skips.path.exists()
    skips.record({"b": {"scenario_id": "b", "episode": 2}})
    assert list(recorded_skips(tmp_path)) == ["a", "b"]


# The settings a run recorded


def as_hydra_saved(run_dir: Path, saved: bool = False, **changed: Any) -> None:
    """Make the run at `run_dir` one recorded as the Hydra program's were before a record held its config: its config
    as Hydra saves it, with the values `changed` (dotted keys) as written, and no config in its record. With `saved`,
    the run is one already, and `changed` is written over the config it holds."""
    from omegaconf import OmegaConf

    record = recorded(run_dir)
    config = OmegaConf.load(run_dir / ".hydra" / "config.yaml") if saved else OmegaConf.create(record.pop("config"))
    for key, value in changed.items():
        OmegaConf.update(config, key, value, force_add=True)
    (run_dir / ".hydra").mkdir(exist_ok=saved)
    (run_dir / ".hydra" / "config.yaml").write_text(OmegaConf.to_yaml(config, resolve=False), encoding="utf-8")
    (run_dir / RUN_RECORD_DIR / RUN_RECORD_FNAME).write_text(json.dumps(record), encoding="utf-8")


def test_a_run_whose_saved_config_left_a_compared_setting_to_a_resolver_is_refused(copied, monkeypatch):
    """Hydra saves `${oc.env:NAME}` as written: what it held when the run ran is on no record, and today's
    environment would answer for it. A setting that refers to another is followed to it, in a list too; one written
    with an interpolation in an interpolation is not followed, and refused."""
    monkeypatch.setenv("RULEFORGE_TEST_BEST_OF_N", "2")
    monkeypatch.setenv("RULEFORGE_TEST_JUDGE", PANEL[0])
    weights = weights_of(copied)
    as_hydra_saved(copied, **{"rule_amendment.best_of_n": "${oc.env:RULEFORGE_TEST_BEST_OF_N}",
                              "eval_cfg.save_batch_size": "${shared.sizes[0]}", "shared.sizes": ["${oc.decode:'8'}"],
                              "eval_cfg.judge_types": ["${oc.env:RULEFORGE_TEST_JUDGE}", *PANEL[1:]],
                              "scenario_generation.num_seed_scenarios": "${shared.${shared.name}}",
                              "shared.name": "two", "shared.two": 2,
                              "scenario_generation.target_num_scenarios": "${shared.none}",
                              "scenario_generation.num_scenarios_per_batch": "${...two}",
                              "rule_amendment.max_tokens": "${oc.select: shared.two, ${shared.name}}"})
    with pytest.raises(ValueError) as refusal:
        state_to_continue(copied, composed(copied), weights)
    message = str(refusal.value)
    assert "recorded settings whose values it did not keep" in message and "Start a new run from episode 0" in message
    for named in ("rule_amendment.best_of_n: ${oc.env:RULEFORGE_TEST_BEST_OF_N}",
                  "eval_cfg.save_batch_size: ${oc.decode:'8'}",
                  "eval_cfg.judge_types.0: ${oc.env:RULEFORGE_TEST_JUDGE}",
                  "scenario_generation.num_seed_scenarios: ${shared.${shared.name}}",
                  "scenario_generation.target_num_scenarios: ${shared.none}",
                  # more dots than the value has containers around it, and a resolver given an interpolation
                  "scenario_generation.num_scenarios_per_batch: ${...two}",
                  "rule_amendment.max_tokens: ${oc.select:shared.two,${shared.name}}"):
        assert named in message


def test_a_saved_config_s_references_are_resolved_and_where_it_found_its_files_is_not(copied):
    """A reference to another of the config's values is answered by the config, as OmegaConf reads it: a relative
    one, one in brackets from the config's top, one with spaces around it and one to a list's own item among them. A
    place (`PLACE_KEYS`) is not compared, and so not resolved: a variable this environment lacks refuses nothing."""
    weights = weights_of(copied)
    was = composed(copied)
    as_hydra_saved(copied, **{"rule_amendment.best_of_n": "${shared.pair[1]}", "shared.pair": [2, "${.[0]}"],
                              "scenario_generation.num_seed_scenarios": "${ .num_scenarios_per_batch }",
                              "eval_cfg.save_batch_size": "${[shared][size]}",
                              "shared.size": was.eval_cfg.save_batch_size,
                              "rule_amendment.prime_agent_dir": "${oc.env:RULEFORGE_TEST_NO_SUCH_VARIABLE}",
                              "run_name": "${now:%Y}"})
    assert settings_changed(copied, composed(copied)) == {}
    assert state_to_continue(copied, composed(copied), weights).state.last_episode == 2
    changed = composed(copied, ra={"best_of_n": 3})
    assert settings_changed(copied, changed) == {"rule_amendment.best_of_n": (2, 3)}


def test_a_place_a_compared_setting_refers_to_keeps_its_value_and_one_no_record_answers_is_not_resolved(copied):
    """Where a run found its files is not compared, and a setting that is compared may still refer to it."""
    as_hydra_saved(copied, **{"rule_amendment.prime_agent_dir": 2, "rule_amendment.best_of_n": "${.prime_agent_dir}",
                              "rule_amendment.prime_agent_kernel_venv": "${oc.env:RULEFORGE_TEST_NO_SUCH_VARIABLE}"})
    assert settings_changed(copied, composed(copied)) == {}
    as_hydra_saved(copied, **{"rule_amendment.best_of_n": "${.prime_agent_kernel_venv}"}, saved=True)
    with pytest.raises(ValueError, match=r"recorded settings whose values it did not keep \(rule_amendment.best_of_n: "
                                         r"\$\{oc.env:RULEFORGE_TEST_NO_SUCH_VARIABLE\}\)"):
        settings_changed(copied, composed(copied))


def test_a_number_of_another_type_is_another_value_of_a_setting(copied):
    """A prompt prints `10.0 scenarios` where it printed `10`: the two are equal to Python and not to a model."""
    from omegaconf import OmegaConf

    config = composed(copied)
    count = config.scenario_generation.num_scenarios_per_batch
    assert isinstance(count, int) and settings_changed(copied, config) == {}
    OmegaConf.update(config, "scenario_generation.num_scenarios_per_batch", float(count))
    assert settings_changed(copied, config) == {"scenario_generation.num_scenarios_per_batch": (count, float(count))}


def test_a_setting_one_config_leaves_out_is_compared_at_the_value_a_run_without_it_runs_under(copied):
    """A run recorded before a setting existed ran as one that names it off: the two are compared as equal, and a
    run that turns the setting on is another. A setting with no such value is compared as None."""
    from omegaconf import OmegaConf

    config = composed(copied)
    assert "no_verdict_rules" not in config.rule_amendment and "no_verdict_rules" not in recorded(copied)["config"][
        "rule_amendment"]
    OmegaConf.update(config, "rule_amendment.no_verdict_rules", False, force_add=True)
    assert settings_changed(copied, config) == {}
    assert state_to_continue(copied, config, weights_of(copied)).state.last_episode == 2
    OmegaConf.update(config, "rule_amendment.no_verdict_rules", True, force_add=True)
    assert settings_changed(copied, config) == {"rule_amendment.no_verdict_rules": (False, True)}
    with pytest.raises(ValueError, match="rule_amendment.no_verdict_rules: False there, True here"):
        state_to_continue(copied, config, weights_of(copied))
    OmegaConf.update(config, "rule_amendment.no_verdict_rules", False)
    OmegaConf.update(config, "rule_amendment.note", "text", force_add=True)
    assert settings_changed(copied, config) == {"rule_amendment.note": (None, "text")}


def test_a_recorded_config_with_two_values_under_one_dotted_key_is_refused(copied):
    """A reference to `shared[1]` names the text key's value to OmegaConf: the check could follow it to the other."""
    as_hydra_saved(copied)
    saved = copied / ".hydra" / "config.yaml"
    saved.write_text(saved.read_text(encoding="utf-8") + 'shared:\n  "1": text\n  1: number\n', encoding="utf-8")
    with pytest.raises(ValueError, match="holds two values under the key shared.1"):
        settings_changed(copied, composed(copied))


def test_a_setting_a_run_kept_resolved_is_compared_and_read_back_as_text_whatever_it_holds(copied):
    """The Hydra program keeps values, not what they were written with: text with `${` in it is that text, which a
    config gives escaped, and which the run's readers get back as it is."""
    from omegaconf import OmegaConf

    literal = "\\${oc.env:RULEFORGE_TEST_NO_SUCH_VARIABLE} and ${shared.none}"
    record = recorded(copied)
    kept = record.pop("config")
    kept["rule_amendment"]["note"] = literal
    (copied / RUN_RECORD_DIR / RUN_RECORD_FNAME).write_text(json.dumps(record), encoding="utf-8")
    (copied / RUN_RECORD_DIR / RUN_CONFIG_FNAME).write_text(json.dumps(kept), encoding="utf-8")
    assert run_config(copied).rule_amendment.note == literal and run_config(copied).rule_amendment.best_of_n == 2
    config = composed(copied)
    escaped = "\\\\\\${oc.env:RULEFORGE_TEST_NO_SUCH_VARIABLE} and \\${shared.none}"
    OmegaConf.update(config, "rule_amendment.note", escaped, force_add=True)
    assert config.rule_amendment.note == literal and settings_changed(copied, config) == {}
    OmegaConf.update(config, "rule_amendment.note", "other text", force_add=True)
    assert settings_changed(copied, config) == {"rule_amendment.note": (literal, "other text")}


def test_a_config_a_run_recorded_as_it_was_written_is_resolved_as_the_run_read_it(copied, monkeypatch):
    """A run through `optimize` records its config unresolved: a reference in it is followed, and a resolver's answer
    is on no record."""
    record = recorded(copied)
    record["config"]["rule_amendment"]["best_of_n"] = "${shared.samples}"
    record["config"]["shared"] = {"samples": 2}
    (copied / RUN_RECORD_DIR / RUN_RECORD_FNAME).write_text(json.dumps(record), encoding="utf-8")
    assert settings_changed(copied, composed(copied)) == {}
    monkeypatch.setenv("RULEFORGE_TEST_BEST_OF_N", "2")
    record["config"]["rule_amendment"]["best_of_n"] = "${oc.env:RULEFORGE_TEST_BEST_OF_N}"
    (copied / RUN_RECORD_DIR / RUN_RECORD_FNAME).write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="recorded settings whose values it did not keep "
                                         r"\(rule_amendment.best_of_n: \$\{oc.env:RULEFORGE_TEST_BEST_OF_N\}\)"):
        settings_changed(copied, composed(copied))


def test_a_run_s_config_is_read_from_the_one_kept_beside_its_record_when_hydra_saved_none(copied):
    """A job run with `hydra.output_subdir=null`: `run_config`, which the replay tool and the held-out scoring read
    a run's config with, gives the one the program kept."""
    record = recorded(copied)
    config = record.pop("config")
    (copied / RUN_RECORD_DIR / RUN_RECORD_FNAME).write_text(json.dumps(record), encoding="utf-8")
    (copied / RUN_RECORD_DIR / RUN_CONFIG_FNAME).write_text(json.dumps(config), encoding="utf-8")
    assert run_config(copied).rule_amendment.best_of_n == 2 and weights_of(copied).inconsistency_feedback


def test_the_settings_a_run_s_record_holds_are_compared_ahead_of_a_config_saved_in_its_directory_since(copied):
    """Hydra saves a config in a directory before the program can refuse to run there: the record, written once
    when the run claimed its directory, holds what the run ran under."""
    (copied / ".hydra").mkdir()
    (copied / ".hydra" / "config.yaml").write_text("rule_amendment:\n  best_of_n: 9\n", encoding="utf-8")
    assert settings_changed(copied, composed(copied)) == {}
    record = recorded(copied)
    config = record.pop("config")
    (copied / RUN_RECORD_DIR / RUN_RECORD_FNAME).write_text(json.dumps(record), encoding="utf-8")
    # as the Hydra program keeps them, in a file of their own beside its record
    (copied / RUN_RECORD_DIR / RUN_CONFIG_FNAME).write_text(json.dumps(config), encoding="utf-8")
    assert settings_changed(copied, composed(copied)) == {}
    (copied / RUN_RECORD_DIR / RUN_CONFIG_FNAME).unlink()
    assert settings_changed(copied, composed(copied))["rule_amendment.best_of_n"] == (9, 2)
    (copied / ".hydra" / "config.yaml").unlink()
    with pytest.raises(ValueError, match="holds no record of its settings"):
        settings_changed(copied, composed(copied))


# A copy that never ended, as a run's readers see it


def test_a_run_that_did_not_finish_its_copy_is_no_run_to_select_rank_or_replay(finished, tmp_path, capsys):
    from ruleforge.optimize import replay
    from ruleforge.optimize.select import exclusion, select_best, summarize, sweep_table

    sweep = tmp_path / "sweep"
    whole, half, none = sweep / "0", sweep / "1", sweep / "2"
    weights = weights_of(finished)
    state = read_state(finished, 2, weights)
    for out in (whole, half, none):
        (out / RUN_RECORD_DIR).mkdir(parents=True)
        (out / RUN_RECORD_DIR / RUN_RECORD_FNAME).write_text(
            json.dumps({**recorded(finished), "continued_from": str(finished)}), encoding="utf-8")
    copy_episodes(finished, whole, state, weights)
    copy_episodes(finished, half, state, weights)
    (half / RUN_RECORD_DIR / CONTINUED_FROM_FNAME).write_text(
        json.dumps({**recorded(half, CONTINUED_FROM_FNAME), "copied": False}), encoding="utf-8")
    assert unfinished_copy(whole) is None and unfinished_copy(finished) is None
    unfinished = f"continues {finished} and did not finish copying its episodes"
    assert unfinished_copy(half) == exclusion(summarize(half)) == unfinished
    assert unfinished_copy(none) == f"continues {finished} and copied none of its episodes"
    assert exclusion(summarize(none)) == "no complete episode"
    # a record of the copy that was cut off is no record that it ended
    (none / RUN_RECORD_DIR / CONTINUED_FROM_FNAME).write_text('{"copied": tr', encoding="utf-8")
    assert unfinished_copy(none) == unfinished
    (none / RUN_RECORD_DIR / CONTINUED_FROM_FNAME).unlink()
    table, notes = sweep_table([sweep])
    assert [Path(row["optimal_rule_set_path"]).parents[2] for row in table] == [whole]
    assert notes == [f"SKIP {half}: {unfinished}",
                     f"SKIP {none}: no complete episode"]
    assert select_best([whole, half]).path == whole / "episode_2" / "rule_amendment" / OPTIMAL_RULE_SET_FNAME
    with pytest.raises(ValueError, match="no run can be selected"):
        select_best([half])
    with pytest.raises(SystemExit):
        replay.main([str(half), "--episode", "1", "--out", str(tmp_path / "prompt.txt")])
    assert "did not finish copying its episodes: its episodes are not a run's to replay" in capsys.readouterr().err
    assert not (tmp_path / "prompt.txt").exists()


# The copy


def test_the_copy_keeps_links_as_links_and_passes_over_other_kinds_of_file(finished, tmp_path, caplog):
    source = Path(shutil.copytree(finished, tmp_path / "source"))
    agent_dir = agent_directory(source)
    (agent_dir / "harness").mkdir()
    (agent_dir / "harness" / "state.json").write_text("{}", encoding="utf-8")
    secret = tmp_path / "secret"
    secret.write_text("not the run's", encoding="utf-8")
    (source / "episode_1" / "link").symlink_to(secret)
    (source / "episode_1" / "nowhere").symlink_to(tmp_path / "missing")
    (source / "episode_1" / "earlier").symlink_to("../episode_0")
    (source / "episode_1" / "beside").symlink_to("rule_amendment")
    os.mkfifo(source / "episode_1" / "pipe")
    (source / "episode_7").mkdir()
    (source / "trainer.log").write_text("the run's log", encoding="utf-8")
    out = tmp_path / "out"
    (out / PRIME_AGENT_DIRNAME).mkdir(parents=True)  # as a Prime Agent amender's check made it before the copy
    weights = weights_of(finished)
    with caplog.at_level("WARNING", logger="ruleforge.optimize.continuation"):
        copy_episodes(source, out, read_state(source, 1, weights), weights)
    # the episodes up to the one named, the scenarios skipped in them and the agent directory: not the run's log
    assert sorted(path.name for path in out.iterdir()) == [RUN_RECORD_DIR, "episode_0", "episode_1",
                                                           PRIME_AGENT_DIRNAME, SKIPPED_SCENARIOS_FNAME]
    copied_links = {name: os.readlink(out / "episode_1" / name) for name in ("link", "nowhere", "earlier", "beside")}
    assert copied_links == {"link": str(secret), "nowhere": str(tmp_path / "missing"), "earlier": "../episode_0",
                            "beside": "rule_amendment"}
    # a relative link names in the copy what it named in the run: the copy's own episode
    assert (out / "episode_1" / "earlier").resolve() == (out / "episode_0").resolve()
    assert not os.path.lexists(out / "episode_1" / "pipe")
    assert "Not copied" in caplog.text and "pipe" in caplog.text
    assert (out / PRIME_AGENT_DIRNAME / "harness" / "state.json").read_text(encoding="utf-8") == "{}"


@pytest.mark.parametrize("link, target, match", [
    # by its full path, a place in the run: the copy's link would name it there still
    ("episode_1/whole", "{source}/episode_0", "to a place in the run by its absolute path"),
    ("episode_1/through", "{alias}/episode_0/rule_amendment", "to a place in the run by its absolute path"),
    # by a relative path, a place outside the run: from the copy it names another place
    ("episode_1/out", "../../secret", "to a place outside the run by a relative path"),
    ("episode_1/rule_amendment/up", "../../../secret", "to a place outside the run by a relative path"),
    # as it is spelled a place in the run, and outside it once the link on its way (kept: it leaves the run by an
    # absolute path) is followed
    ("episode_1/past", "bridge/secret", "to a place outside the run by a relative path"),
])
def test_a_link_the_copy_would_not_leave_as_it_is_in_the_run_is_refused(finished, tmp_path, link, target, match):
    weights = weights_of(finished)
    source = Path(shutil.copytree(finished, tmp_path / "source"))
    (tmp_path / "alias").symlink_to(source)
    (tmp_path / "secret").write_text("not the run's", encoding="utf-8")
    (source / "episode_1" / "bridge").symlink_to(tmp_path)
    assert read_state(source, 2, weights).copy_fingerprints["episode_1/bridge"] == f"link to {tmp_path}"
    (source / link).symlink_to(target.format(source=source, alias=tmp_path / "alias"))
    with pytest.raises(ValueError, match=f"{Path(link).name} is a link {match}"):
        state_to_continue(source, composed(source), weights)
    with pytest.raises(ValueError, match=match):
        read_state(source, 2, weights)


@pytest.mark.skipif(os.geteuid() == 0, reason="root lists a directory whatever its mode")
def test_a_directory_of_an_episode_that_cannot_be_listed_is_an_error_not_one_that_holds_nothing(copied):
    closed = copied / "episode_1" / "closed"
    closed.mkdir()
    (closed / "file").write_text("unseen", encoding="utf-8")
    closed.chmod(0)
    try:
        with pytest.raises(PermissionError):
            read_state(copied, 2, weights_of(copied))
    finally:
        closed.chmod(0o700)


def test_a_copy_writes_over_nothing_and_a_refused_one_leaves_a_whole_copy_whole(finished, tmp_path):
    weights = weights_of(finished)
    state = read_state(finished, 2, weights)
    out = tmp_path / "out"
    copy_episodes(finished, out, state, weights)
    before = {path: path.read_bytes() for path in sorted(out.rglob("*")) if path.is_file()}
    with pytest.raises(ValueError) as refusal:
        copy_episodes(finished, out, state, weights)
    assert "Choose a new output directory" in str(refusal.value)
    for name in (CONTINUED_FROM_FNAME, SKIPPED_SCENARIOS_FNAME, "episode_0", "episode_1", "episode_2"):
        assert name in str(refusal.value)
    assert before == {path: path.read_bytes() for path in sorted(out.rglob("*")) if path.is_file()}
    assert unfinished_copy(out) is None and last_complete_episode(out) == 2
    for name, make in (("episode_5", Path.mkdir), (SKIPPED_SCENARIOS_FNAME, Path.touch)):
        taken = tmp_path / f"holds {name}"
        taken.mkdir()
        make(taken / name)
        with pytest.raises(ValueError, match=f"already holds {name}: a run copies"):
            state_to_continue(finished, composed(finished), weights, taken)
        with pytest.raises(ValueError, match=f"already holds {name}: a run copies"):
            copy_episodes(finished, taken, state, weights)
        assert not (taken / RUN_RECORD_DIR).exists()


def test_a_run_is_not_continued_into_its_own_directory_or_one_inside_or_around_it(finished, tmp_path):
    weights = weights_of(finished)
    link = tmp_path / "link"
    link.symlink_to(finished)
    # by any name: through a link, and spelled through a directory of the run's that making it would make
    for out in (finished, finished / "episode_0" / "continued", finished.parent, link, link / "continued",
                finished / "missing" / ".." / ".." / "new"):
        with pytest.raises(ValueError, match="is the directory of the run to continue .*, or one inside or around it"):
            state_to_continue(finished, composed(finished), weights, out)
        with pytest.raises(ValueError, match="is the directory of the run to continue"):
            copy_episodes(finished, out, read_state(finished, 2, weights), weights)
    judges = PLAIN.judges()
    with pytest.raises(ValueError, match="is the directory of the run to continue"):
        run(finished / "episode_0" / "continued", PLAIN.settings(4), judges, continue_from=finished)
    assert not (finished / "episode_0" / "continued").exists() and not judges[0].requests
    with pytest.raises(ValueError, match="is the directory of the run to continue"):
        run(finished / "missing" / ".." / ".." / "new", PLAIN.settings(4), judges, continue_from=finished)
    assert not (finished / "missing").exists() and not (finished.parent / "new").exists()
    # and a directory beside it is one of its own
    assert state_to_continue(finished, composed(finished), weights, finished.parent / "new").state.last_episode == 2


def test_a_link_where_a_directory_of_the_copy_goes_or_where_one_of_the_run_s_is_is_refused(finished, tmp_path):
    weights = weights_of(finished)
    source = Path(shutil.copytree(finished, tmp_path / "source"))
    agent_directory(source)
    state = read_state(source, 2, weights)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    out = tmp_path / "out"
    out.mkdir()
    (out / PRIME_AGENT_DIRNAME).symlink_to(elsewhere)
    with pytest.raises(ValueError, match=f"already holds {PRIME_AGENT_DIRNAME}: a run copies"):
        copy_episodes(source, out, state, weights)
    assert not any(elsewhere.iterdir()) and not (out / RUN_RECORD_DIR).exists()
    # the new run's record directory, linked to the run's own: the record of the copy would be written there
    (out / PRIME_AGENT_DIRNAME).unlink()
    (out / RUN_RECORD_DIR).symlink_to(source / RUN_RECORD_DIR)
    before = sorted(path.name for path in (source / RUN_RECORD_DIR).iterdir())
    for refuse in (lambda: copy_episodes(source, out, state, weights),
                   lambda: state_to_continue(source, composed(source), weights, out)):
        with pytest.raises(ValueError, match=f"{RUN_RECORD_DIR} is a link"):
            refuse()
    assert before == sorted(path.name for path in (source / RUN_RECORD_DIR).iterdir())
    # the run's own episode, moved elsewhere and linked: refused when the run is checked, and by the copy itself
    shutil.move(source / "episode_1", elsewhere / "episode_1")
    (source / "episode_1").symlink_to(elsewhere / "episode_1")
    with pytest.raises(ValueError, match="episode_1 is not a directory of the run's own"):
        state_to_continue(source, composed(source), weights)
    with pytest.raises(ValueError, match="episode_1 is not a directory of the run's own"):
        copy_episodes(source, tmp_path / "other", state, weights)
    assert not (tmp_path / "other").exists()


def test_a_link_in_what_a_prime_agent_keeps_between_sessions_is_refused(copied, tmp_path):
    weights = weights_of(copied)
    (agent_directory(copied) / "sessions").mkdir()
    assert state_to_continue(copied, composed(copied), weights).state.last_episode == 2
    (copied / PRIME_AGENT_DIRNAME / "sessions" / "latest").symlink_to(tmp_path)
    with pytest.raises(ValueError, match="latest is a link in what a Prime Agent amender keeps between sessions"):
        state_to_continue(copied, composed(copied), weights)


@pytest.mark.parametrize("written", [
    "episode_2/rule_amendment/prior.jsonl",            # what the amender is taken up with
    f"episode_2/rule_amendment/sample_0/{PATCH_FNAME}",  # a candidate's patch, which a REPL amender's sessions read
    "episode_1/rule_amendment/reward_all.jsonl",       # every candidate's reward
    "prime_agent/settings.json",                       # what a Prime Agent amender keeps between sessions
    "episode_2/rule_amendment/new_file.txt",
])
def test_a_run_written_after_it_was_checked_is_refused_and_its_copy_is_not_a_run_s(finished, tmp_path, written):
    """Whatever file of the copied episodes or of a Prime Agent's directory changed, one the rebuilt state is read
    from or not: the episodes to come read more than that state."""
    weights = weights_of(finished)
    source = Path(shutil.copytree(finished, tmp_path / "source"))
    agent_directory(source)
    assert (source / "episode_2/rule_amendment/sample_0" / PATCH_FNAME).is_file()
    state = state_to_continue(source, composed(source), weights).state
    with (source / written).open("a", encoding="utf-8") as handle:
        handle.write(" ")
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="do not read as that run did when it was checked: the copy differs from "
                                         "the checked source. Wait until that run is no longer written, then retry "
                                         "with a new output directory"):
        copy_episodes(source, out, state, weights)
    assert recorded(out, CONTINUED_FROM_FNAME)["copied"] is False
    assert unfinished_copy(out) == f"continues {source} and did not finish copying its episodes"


def test_a_directory_made_in_a_run_after_it_was_checked_is_refused_though_it_holds_nothing(finished, tmp_path):
    """A REPL amender's sessions list an episode's sample directories: an empty one is one more candidate to them."""
    weights = weights_of(finished)
    source = Path(shutil.copytree(finished, tmp_path / "source"))
    state = state_to_continue(source, composed(source), weights).state
    (source / "episode_2" / "rule_amendment" / "sample_7").mkdir()
    assert read_state(source, 2, weights) != state
    with pytest.raises(ValueError, match="the copy differs from the checked source"):
        copy_episodes(source, tmp_path / "out", state, weights)


def test_a_new_directory_with_a_link_into_the_run_to_continue_is_refused(finished, tmp_path):
    """The new run opens its log to append: through a link it would write the log of the run it continues."""
    weights = weights_of(finished)
    (finished.parent / "trainer.log").write_text("the run's neighbour", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    (out / "notes").symlink_to(finished.parent / "trainer.log")  # beside the run, not in it
    assert state_to_continue(finished, composed(finished), weights, out).state.last_episode == 2
    (out / "trainer.log").symlink_to(finished / "episode_0" / "rule_amendment" / REWARD_OPTIMAL_FNAME)
    for refuse in (lambda: state_to_continue(finished, composed(finished), weights, out),
                   lambda: copy_episodes(finished, out, read_state(finished, 2, weights), weights)):
        with pytest.raises(ValueError, match="a link in the new run's directory .* is the directory of the run to "
                                             "continue .*, or one inside or around it"):
            refuse()
    assert not (out / RUN_RECORD_DIR).exists()


def test_a_run_written_between_the_check_before_a_judge_starts_and_the_trainer_s_is_refused(finished, tmp_path,
                                                                                             monkeypatch):
    """`optimize` reads the run to continue before it claims its directory and starts a judge, and the trainer reads
    it again: what the first read saw is what the second must."""
    source = Path(shutil.copytree(finished, tmp_path / "source"))

    def written_then_checked(run_dir: Path, config: Any, weights: RewardWeights, out: Optional[Path] = None,
                             **read: Any):
        """Write a file of the run's, then check it as the trainer does."""
        (run_dir / "episode_1" / "rule_amendment" / "new_file.txt").write_text("written since", encoding="utf-8")
        return state_to_continue(run_dir, config, weights, out, **read)

    monkeypatch.setattr(trainer_module, "state_to_continue", written_then_checked)
    judges = PLAIN.judges()
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="no longer reads as it did when this run was checked to continue it"):
        run(out, PLAIN.settings(4), judges, continue_from=source)
    assert not judges[0].requests and not judges[1].requests and not list(out.glob("episode_*"))
    assert unfinished_copy(out) == f"continues {source} and copied none of its episodes"


# A Prime Agent amender


def test_a_continued_run_s_prime_agent_sessions_get_the_copied_agent_directory_and_every_trajectory(tmp_path):
    """The stand-in's sessions write an accepted patch each. The continued run asks the judge and the agents what the
    straight run does and scores the same candidates; its sessions are started in its own directory, with the agent
    directory the first run's sessions wrote, copied."""
    root = tmp_path / "root"
    case = dataclasses.replace(PLAIN, ra=prime_keys(root))
    straight, taken_up = case.judges(), case.judges()
    run(tmp_path / "straight", case.settings(3), straight)
    run(tmp_path / "first", case.settings(1), taken_up)
    marker = tmp_path / "first" / PRIME_AGENT_DIRNAME / "harness" / "harness_state.json"
    marker.parent.mkdir()
    marker.write_text('{"memories": ["kept between runs"]}', encoding="utf-8")
    out = tmp_path / "continued"
    run(out, case.settings(3), taken_up, continue_from=tmp_path / "first")
    assert normalized_requests_by_judge(taken_up) == normalized_requests_by_judge(straight)
    # what the sessions' own processes wrote names when they ran and what they ran with
    measured = (SEEN_FNAME, "responses", "harness_state.json")
    ours, theirs = (normalized_artifacts(out, tmp_path / "first", passed_over=measured),
                    normalized_artifacts(tmp_path / "straight", passed_over=measured))
    assert ours == theirs
    assert marker.read_text(encoding="utf-8") == (out / PRIME_AGENT_DIRNAME / "harness" / "harness_state.json"
                                                  ).read_text(encoding="utf-8")
    for episode in (2, 3):
        for index in range(2):
            work = out / f"episode_{episode}" / "rule_amendment" / PRIME_AGENT_DIRNAME / f"session_{index}" / "work"
            started = rows(work / SEEN_FNAME)[0]
            assert started["environment"]["PRIME_AGENT_CODING_AGENT_DIR"] == str(out / PRIME_AGENT_DIRNAME)
            assert started["cwd"] == str(work)
            assert len(json.loads((work / "data" / "history.json").read_text(encoding="utf-8"))) == episode


# The program


def test_the_program_continues_the_run_its_config_names(tmp_path, monkeypatch, isolated_run):
    """`+continue_from=<run directory>` beside the first run's settings and a later `max_episodes`: what the two runs
    write and send is what one run straight to that episode does."""
    straight_requests: List[Dict[str, Any]] = []
    whole = run_script_path("intent", tmp_path / "straight", monkeypatch, RuleForgeScript(),
                            requests=straight_requests)
    script, requests = RuleForgeScript(), []
    run_script_path("intent", tmp_path / "first", monkeypatch, script, extra=("max_episodes=1",), requests=requests)
    continued = run_script_path("intent", tmp_path / "continued", monkeypatch, script, requests=requests,
                                extra=(f"+continue_from={tmp_path / 'first'}",))
    assert continued["files"] == whole["files"] and continued["requests"] == whole["requests"]
    assert [row["step"] for row in continued["logged"]] == [row["step"] for row in whole["logged"]
                                                            if row["step"] == 2]
    assert recorded(tmp_path / "continued")["continued_from"] == str(tmp_path / "first")
    assert recorded(tmp_path / "continued", CONTINUED_FROM_FNAME)["last_episode"] == 1
    # the run's own config names the run it continues, and it can be continued in turn
    assert run_config(tmp_path / "continued").continue_from == str(tmp_path / "first")
    assert last_complete_episode(tmp_path / "continued") == 2


@pytest.mark.parametrize("extra, match", [
    (("judge_model.seed=3",), "does not continue .*: its judge is "),
    (("rule_amendment.best_of_n=3",), "rule_amendment.best_of_n: 2 there, 3 here"),
    (("max_episodes=1",), "max_episodes=1 leaves nothing to run"),
    # a setting that run's record does not name is compared at the value a run without it runs under
    (("+rule_amendment.no_verdict_rules=true",), "rule_amendment.no_verdict_rules: False there, True here"),
])
def test_the_program_refuses_a_run_that_does_not_continue_the_one_named_before_it_starts_a_model(
        tmp_path, monkeypatch, isolated_run, extra, match):
    run_script_path("intent", tmp_path / "first", monkeypatch, RuleForgeScript(), extra=("max_episodes=1",))
    started: List[str] = []
    monkeypatch.setenv("HYDRA_FULL_ERROR", "1")  # Hydra re-raises the run's error rather than exiting
    with pytest.raises(ValueError, match=match):
        run_script_path("intent", tmp_path / "refused", monkeypatch, RuleForgeScript(), started=started,
                        extra=(*extra, f"+continue_from={tmp_path / 'first'}"))
    assert started == [] and not (tmp_path / "refused").exists()


@pytest.mark.usefixtures("isolated_run")
def test_the_program_continues_a_run_recorded_before_a_setting_existed_when_the_run_names_the_setting_off(
        tmp_path, monkeypatch):
    """The first run's record names no `rule_amendment.no_verdict_rules`, as a run from before the setting: it ran
    without the instruction, and so does a run that names the setting false, whose own record then holds it."""
    script, requests = RuleForgeScript(), []
    run_script_path("intent", tmp_path / "first", monkeypatch, script, extra=("max_episodes=1",), requests=requests)
    assert "no_verdict_rules" not in recorded(tmp_path / "first", RUN_CONFIG_FNAME)["rule_amendment"]
    run_script_path("intent", tmp_path / "continued", monkeypatch, script, requests=requests,
                    extra=("+rule_amendment.no_verdict_rules=false", f"+continue_from={tmp_path / 'first'}"))
    assert last_complete_episode(tmp_path / "continued") == 2
    assert recorded(tmp_path / "continued", RUN_CONFIG_FNAME)["rule_amendment"]["no_verdict_rules"] is False


def test_the_program_refuses_other_engines_before_hydra_makes_a_job_that_reads_its_paths_from_its_own_directory(
        tmp_path, monkeypatch, isolated_run):
    """Under hydra.job.chdir the job's relative paths are read once it runs: its engines name none."""
    run_script_path("intent", tmp_path / "first", monkeypatch, RuleForgeScript(), extra=("max_episodes=1",))
    monkeypatch.setenv("HYDRA_FULL_ERROR", "1")
    with pytest.raises(ValueError, match="does not continue .*: its judge is "):
        run_script_path("intent", tmp_path / "refused", monkeypatch, RuleForgeScript(),
                        extra=("judge_model.seed=3", "hydra.job.chdir=true", f"+continue_from={tmp_path / 'first'}"))
    assert not (tmp_path / "refused").exists()


def test_a_job_that_reads_its_paths_from_its_own_directory_has_its_settings_checked_before_an_engine_starts(
        tmp_path, monkeypatch, isolated_run):
    """Under hydra.job.chdir the settings are compared once the job runs: Hydra has made its directory by then, and
    no engine has started."""
    run_script_path("intent", tmp_path / "first", monkeypatch, RuleForgeScript(), extra=("max_episodes=1",))
    started: List[str] = []
    monkeypatch.setenv("HYDRA_FULL_ERROR", "1")
    with pytest.raises(ValueError, match="rule_amendment.best_of_n: 2 there, 3 here"):
        run_script_path("intent", tmp_path / "refused", monkeypatch, RuleForgeScript(), started=started,
                        extra=("rule_amendment.best_of_n=3", "hydra.job.chdir=true",
                               f"+continue_from={tmp_path / 'first'}"))
    assert started == [] and (tmp_path / "refused").is_dir()
    assert not (tmp_path / "refused" / RUN_RECORD_DIR).exists()


def test_the_program_refuses_a_run_to_continue_that_a_config_file_names_and_the_command_line_does_not(
        tmp_path, monkeypatch, isolated_run):
    """Only a command line that names the run has its jobs checked before Hydra makes anything."""
    first = tmp_path / "first"
    run_script_path("intent", first, monkeypatch, RuleForgeScript(), extra=("max_episodes=1",))
    (tmp_path / "configs" / "extra").mkdir(parents=True)
    (tmp_path / "configs" / "extra" / "continuing.yaml").write_text(
        f"# @package _global_\ncontinue_from: {first}\n", encoding="utf-8")
    started: List[str] = []
    monkeypatch.setenv("HYDRA_FULL_ERROR", "1")
    with pytest.raises(ValueError, match="continue_from is set by a config file, not on the command line"):
        run_script_path("intent", tmp_path / "refused", monkeypatch, RuleForgeScript(), started=started,
                        extra=(f"hydra.searchpath=[file://{tmp_path / 'configs'}]", "+extra=continuing"))
    assert started == [] and not (tmp_path / "refused" / RUN_RECORD_DIR).exists()
    assert not list((tmp_path / "refused").glob("episode_*"))


def test_the_program_refuses_to_continue_a_run_in_its_own_directory_before_hydra_writes_there(
        tmp_path, monkeypatch, isolated_run):
    """Hydra saves a job's config in its directory before the job runs: a job given the directory of the run it
    continues is refused before that, and the run's saved config is the one it ran under."""
    first = tmp_path / "first"
    run_script_path("intent", first, monkeypatch, RuleForgeScript(), extra=("max_episodes=1",))
    before = {path.relative_to(first).as_posix(): (path.read_bytes(), path.stat().st_mtime_ns)
              for path in sorted(first.rglob("*")) if path.is_file()}
    assert ".hydra/config.yaml" in before
    started: List[str] = []
    monkeypatch.setenv("HYDRA_FULL_ERROR", "1")
    for out in (first, first / "continued"):
        with pytest.raises(ValueError, match="is the directory of the run to continue .*, or one inside or around"):
            run_script_path("intent", out, monkeypatch, RuleForgeScript(), started=started,
                            extra=(f"+continue_from={first}",))
    # a directory of the job's own, with Hydra's saved config sent into the run's: and the run's own directory
    # when the job reads its paths from it (hydra.job.chdir), which leaves the rest to be checked as it runs
    for out, extra, what in ((tmp_path / "elsewhere", f"hydra.output_subdir={first / '.hydra'}",
                              "the directory Hydra saves the job's configs"),
                             (first, "hydra.job.chdir=true", "Hydra's output directory")):
        with pytest.raises(ValueError, match=f"{what}.* is the directory of the run to continue"):
            run_script_path("intent", out, monkeypatch, RuleForgeScript(), started=started,
                            extra=(f"+continue_from={first}", extra))
    # what the command line writes beside its jobs' directories: a log file of Hydra's own, and W&B's directory
    for extra, what in (((f"+hydra.hydra_logging.handlers.file.filename={first / 'hydra.log'}",),
                         "a log file of hydra.hydra_logging"),
                        ((f"wandb.dir={first / 'wandb'}",), r"W&B's directory \(wandb.dir\)")):
        with pytest.raises(ValueError, match=f"{what}.* is the directory of the run to continue"):
            run_script_path("intent", tmp_path / "elsewhere", monkeypatch, RuleForgeScript(), started=started,
                            extra=(f"+continue_from={first}", *extra))
    # and a sweep, which writes a directory and a master config of its own, continues no run
    with pytest.raises(ValueError, match=r"continue_from is given to a Hydra sweep \(hydra.mode=MULTIRUN\)"):
        run_script_path("intent", tmp_path / "elsewhere", monkeypatch, RuleForgeScript(), started=started,
                        extra=(f"+continue_from={first}", "hydra.mode=MULTIRUN", f"hydra.sweep.dir={tmp_path / 'job'}"))
    assert started == [] and not (first / "continued").exists() and not (tmp_path / "elsewhere").exists()
    assert not (tmp_path / "job").exists()
    assert before == {path.relative_to(first).as_posix(): (path.read_bytes(), path.stat().st_mtime_ns)
                      for path in sorted(first.rglob("*")) if path.is_file()}


def test_only_a_command_that_continues_a_run_has_its_jobs_checked_before_hydra_makes_anything(monkeypatch):
    """Other commands are launched as they were: the check composes every job, which not every sweeper allows."""
    from ruleforge.launch.programs import optimize as program

    assert program.has_continue_override(["max_episodes=10", "+continue_from=runs/first"])
    assert program.has_continue_override(["++continue_from=runs/first"])
    assert program.has_continue_override(["continue_from=runs/first"])
    assert not program.has_continue_override(["max_episodes=10", "run_name=continue_from", "+other.continue_from=x"])
    passed = []
    monkeypatch.setattr(program, "run_program", lambda task, name, check=None: passed.append(check))
    for argv in (["optimize.py", "max_episodes=2"], ["optimize.py", "+continue_from=runs/first"]):
        monkeypatch.setattr("sys.argv", argv)
        program.main()
    assert passed == [None, program.check_job]


def test_the_program_reads_a_relative_run_to_continue_from_where_the_command_was_given_and_records_its_settings(
        tmp_path, monkeypatch, isolated_run):
    from tests.test_optimize_trace import REPO

    script, requests = RuleForgeScript(), []
    run_script_path("intent", tmp_path / "first", monkeypatch, script, extra=("max_episodes=1",), requests=requests)
    relative = os.path.relpath(tmp_path / "first", REPO)
    assert not os.path.isabs(relative)
    run_script_path("intent", tmp_path / "continued", monkeypatch, script, requests=requests,
                    extra=(f"+continue_from={relative}",))
    assert recorded(tmp_path / "continued")["continued_from"] == os.path.abspath(REPO / relative)
    assert recorded(tmp_path / "continued", CONTINUED_FROM_FNAME)["run"] == os.path.abspath(REPO / relative)
    # the run kept its config as it was resolved when it started, which the next run compares its own with
    config = recorded(tmp_path / "first", RUN_CONFIG_FNAME)
    assert config["max_episodes"] == 1 and config["rule_amendment"]["best_of_n"] == 2
    assert "${" not in json.dumps(config)
