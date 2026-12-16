from __future__ import annotations

import dataclasses
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List

import pytest

from ruleforge.core.constants import (
    DUPLICATE_CANDIDATE_FNAME,
    EVALUATIONS_FNAME,
    INCUMBENT_INDEX,
    OPTIMAL_RULE_SET_FNAME,
    PATCH_ERROR_FNAME,
    POSTERIOR_SAMPLE_FNAME,
    REWARD_ALL_FNAME,
    REWARD_OPTIMAL_FNAME,
    RUN_END_FNAME,
)
from ruleforge.optimize.agents.rlm.context import build_context, candidates_summary
from ruleforge.optimize.continuation import _unopposed
from ruleforge.optimize.duplicates import record_repeat, repeat_reason, repeated_candidates
from ruleforge.optimize.run_artifacts import rule_set_digest
from ruleforge.optimize.scoring import RewardSettings
from ruleforge.tasks.history import RewardWeights
from tests.support.scripted import CLARIFIED, RuleForgeScript
from tests.test_optimize_behaviour import RULES as INITIAL
from tests.test_optimize_continuation import (  # noqa: F401 (the fixture is used by name)
    PLAIN,
    normalized_artifacts,
    normalized_requests_by_judge,
    recorded,
    remove_source_after_copy,
    run,
)
from tests.test_optimize_screening import FIELDS, Scored, read, request, step

DEDUPE = {"dedupe_candidates": True}
#: Why a candidate's directory says it has no reward, by the ruleset it repeats.
SAME_AS_CURRENT = "its rule set is the same as the current rule set, so it was not scored again"
SAME_AS_FIRST = "its rule set is the same as candidate 0's, so it was not scored again"


def write_rules(path: Path, rules: List[tuple[str, str]], *, rule_first: bool = False) -> Path:
    """A ruleset file of `rules` (id, text); with `rule_first`, each row spelled with its text before its id."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"rule": text, "id": rule_id} if rule_first else {"id": rule_id, "rule": text} for rule_id, text in rules]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


# The comparison


def test_two_ruleset_files_share_a_digest_exactly_when_they_hold_the_same_ids_and_texts_in_the_same_order(tmp_path):
    rules = [("Rule 1", "Be kind"), ("Rule 2", "Be brief")]
    same = rule_set_digest(write_rules(tmp_path / "a.jsonl", rules))
    assert rule_set_digest(write_rules(tmp_path / "b.jsonl", rules, rule_first=True)) == same
    others = {"another text": [("Rule 1", "Be kind"), ("Rule 2", "Be brief.")],
              "another id": [("Rule 1", "Be kind"), ("Rule 3", "Be brief")],
              "another order": [("Rule 2", "Be brief"), ("Rule 1", "Be kind")],
              "a rule fewer": [("Rule 1", "Be kind")]}
    digests = {name: rule_set_digest(write_rules(tmp_path / f"{index}.jsonl", held))
               for index, (name, held) in enumerate(others.items())}
    assert same not in digests.values() and len(set(digests.values())) == len(others)


def test_a_candidate_repeats_the_first_ruleset_before_it_that_it_equals_the_standing_one_first(tmp_path):
    """Candidates 0 and 3 are new; 1 is the standing ruleset; 2 and 5 are candidate 0's; 4 is the standing one
    spelled otherwise."""
    standing = write_rules(tmp_path / "standing.jsonl", [("Rule 1", "As it was")])
    texts = {0: "Revised", 1: "As it was", 2: "Revised", 3: "Revised again", 4: "As it was", 5: "Revised"}
    dirs = {index: tmp_path / f"sample_{index}" for index in texts}
    for index, text in texts.items():
        write_rules(dirs[index] / POSTERIOR_SAMPLE_FNAME, [("Rule 1", text)], rule_first=index == 4)
    assert repeated_candidates(dirs, standing) == {1: INCUMBENT_INDEX, 2: 0, 4: INCUMBENT_INDEX, 5: 0}
    # a step that revises no ruleset compares its candidates with each other alone
    assert repeated_candidates(dirs, None) == {2: 0, 4: 1, 5: 0}
    # the mapping's order says which is the earlier: an extra candidate is compared as it is given
    assert repeated_candidates({5: dirs[5], 0: dirs[0]}, None) == {0: 5}


def test_a_repeat_s_directory_records_which_ruleset_it_repeats_and_says_why_it_has_no_reward(tmp_path):
    path = write_rules(tmp_path / "sample_2" / POSTERIOR_SAMPLE_FNAME, [("Rule 1", "Revised")])
    record_repeat(path.parent, 0)
    assert read(path.parent / DUPLICATE_CANDIDATE_FNAME) == {"repeats": 0, "rule_set_sha256": rule_set_digest(path)}
    assert (path.parent / PATCH_ERROR_FNAME).read_text(encoding="utf-8") == SAME_AS_FIRST == repeat_reason(0)
    assert repeat_reason(INCUMBENT_INDEX) == SAME_AS_CURRENT


def test_the_setting_is_read_from_a_run_s_config_and_is_off_by_default():
    from tests.test_optimize_screening import config

    assert RewardSettings.from_config(config()).dedupe_candidates is False
    assert RewardSettings.from_config(config(score_incumbent=True, **DEDUPE)).dedupe_candidates is True
    with pytest.raises(ValueError, match="rule_amendment.dedupe_candidates='yes': it must be true or false"):
        RewardSettings.from_config(config(dedupe_candidates="yes"))


def test_leaving_repeats_unscored_without_a_scored_incumbent_is_refused():
    """Without a scored incumbent the step's ruleset competes only through a candidate that repeats it: were that
    candidate left unscored, the best of the others would replace the ruleset whatever it scored."""
    from tests.test_optimize_screening import config

    with pytest.raises(ValueError, match="rule_amendment.dedupe_candidates leaves unscored a candidate that repeats "
                                         "the step's current ruleset, and without a scored incumbent that ruleset "
                                         "competes only through such a candidate.* Set "
                                         "rule_amendment.score_incumbent=true"):
        RewardSettings.from_config(config(**DEDUPE))


# A step, its rewards scripted


def repeating_step(tmp_path: Path, **amender: Any):
    """A trainer at episode 1 with four candidates: 0 and 3 new, 1 the ruleset the step revises, 2 candidate 0's."""
    trainer, ra_dir, dirs = step(tmp_path, [request(number) for number in range(3)], 4, **amender)
    shutil.copyfile(INITIAL, dirs[1] / POSTERIOR_SAMPLE_FNAME)
    shutil.copyfile(dirs[0] / POSTERIOR_SAMPLE_FNAME, dirs[2] / POSTERIOR_SAMPLE_FNAME)
    return trainer, ra_dir, dirs


def test_a_candidate_that_repeats_the_incumbent_or_an_earlier_candidate_is_not_scored_and_says_which(
        tmp_path, monkeypatch, caplog):
    trainer, ra_dir, dirs = repeating_step(tmp_path, score_incumbent=True, **DEDUPE)
    scored = Scored({0: (0.0, 0.5), 3: (0.0, 0.4), INCUMBENT_INDEX: (0.0, 0.3)})
    monkeypatch.setattr(trainer.ra_env, "get_reward", scored)
    with caplog.at_level("INFO"):
        trainer._evaluate_rule_sets_and_update_history(ra_dir, dict(dirs), previous=(4, INITIAL), incumbent=INITIAL)
    assert [index for index, _ in scored.asked] == [0, 3, INCUMBENT_INDEX]
    assert list(read(ra_dir / REWARD_ALL_FNAME)) == ["0", "3", str(INCUMBENT_INDEX)]
    assert read(ra_dir / REWARD_OPTIMAL_FNAME)["optimal_rule_set_index"] == 0
    for index, repeats, reason in ((1, INCUMBENT_INDEX, SAME_AS_CURRENT), (2, 0, SAME_AS_FIRST)):
        marker = read(dirs[index] / DUPLICATE_CANDIDATE_FNAME)
        assert marker == {"repeats": repeats, "rule_set_sha256": rule_set_digest(dirs[index] / POSTERIOR_SAMPLE_FNAME)}
        assert (dirs[index] / PATCH_ERROR_FNAME).read_text(encoding="utf-8") == reason
        assert f"Episode 1: candidate {index} is not scored: {reason}" in caplog.text
    for index in (0, 3):
        assert not (dirs[index] / DUPLICATE_CANDIDATE_FNAME).exists() and not (dirs[index] / PATCH_ERROR_FNAME).exists()
    assert trainer.unopposed_episodes == []


def test_the_repl_amender_s_candidates_say_of_a_repeat_that_it_was_not_scored_and_why(tmp_path, monkeypatch):
    trainer, ra_dir, dirs = repeating_step(tmp_path, score_incumbent=True, **DEDUPE)
    monkeypatch.setattr(trainer.ra_env, "get_reward",
                        Scored({0: (0.0, 0.5), 3: (0.0, 0.4), INCUMBENT_INDEX: (0.0, 0.3)}))
    trainer._evaluate_rule_sets_and_update_history(ra_dir, dict(dirs), previous=(4, INITIAL), incumbent=INITIAL)
    context = build_context([], ra_dir / OPTIMAL_RULE_SET_FNAME, RewardWeights(), FIELDS)
    held = {row["index"]: row for row in context["candidates"]}
    assert (held[1]["scored"], held[1]["patch_error"], held[1]["ruleset"]) == (
        False, SAME_AS_CURRENT, held[INCUMBENT_INDEX]["ruleset"])
    assert (held[2]["scored"], held[2]["patch_error"], held[2]["ruleset"]) == (False, SAME_AS_FIRST, held[0]["ruleset"])
    assert candidates_summary(context) == (
        "Candidate 0: total reward 0.5 (kept)\n"
        f"Candidate 1: not scored: {SAME_AS_CURRENT}\n"
        f"Candidate 2: not scored: {SAME_AS_FIRST}\n"
        "Candidate 3: total reward 0.4\n"
        "The rule set as it was: total reward 0.3\n")


def test_a_step_whose_candidates_all_repeat_the_ruleset_it_revises_scores_that_ruleset_alone_and_is_unopposed(
        tmp_path, monkeypatch):
    trainer, ra_dir, dirs = step(tmp_path, [request(number) for number in range(3)], 2, score_incumbent=True,
                                 **DEDUPE)
    for index in dirs:
        shutil.copyfile(INITIAL, dirs[index] / POSTERIOR_SAMPLE_FNAME)
    scored = Scored({INCUMBENT_INDEX: (0.0, 0.3)})
    monkeypatch.setattr(trainer.ra_env, "get_reward", scored)
    trainer._evaluate_rule_sets_and_update_history(ra_dir, dict(dirs), previous=(2, INITIAL), incumbent=INITIAL)
    assert [index for index, _ in scored.asked] == [INCUMBENT_INDEX]
    assert list(read(ra_dir / REWARD_ALL_FNAME)) == [str(INCUMBENT_INDEX)]
    assert [read(dirs[index] / DUPLICATE_CANDIDATE_FNAME)["repeats"] for index in dirs] == [INCUMBENT_INDEX] * 2
    assert trainer.unopposed_episodes == [1] and _unopposed(ra_dir)
    assert (ra_dir / OPTIMAL_RULE_SET_FNAME).read_text(encoding="utf-8") == INITIAL.read_text(encoding="utf-8")


def test_with_the_setting_off_a_repeat_is_scored_as_any_candidate(tmp_path, monkeypatch):
    trainer, ra_dir, dirs = repeating_step(tmp_path, score_incumbent=True)
    scored = Scored({index: (0.0, 0.5) for index in (0, 1, 2, 3, INCUMBENT_INDEX)})
    monkeypatch.setattr(trainer.ra_env, "get_reward", scored)
    trainer._evaluate_rule_sets_and_update_history(ra_dir, dict(dirs), previous=(4, INITIAL), incumbent=INITIAL)
    assert [index for index, _ in scored.asked] == [0, 1, 2, 3, INCUMBENT_INDEX]
    assert not list(ra_dir.rglob(DUPLICATE_CANDIDATE_FNAME)) and not list(ra_dir.rglob(PATCH_ERROR_FNAME))


def test_a_screened_step_counts_and_screens_only_the_candidates_that_repeat_nothing(tmp_path, monkeypatch):
    """Four candidates and a screen that lets two on: two repeat, so two are left and the step is not screened."""
    trainer, ra_dir, dirs = repeating_step(tmp_path, score_incumbent=True, screen_size=2, screen_top_k=2, **DEDUPE)
    scored = Scored({0: (0.9, 0.5), 3: (0.8, 0.4), INCUMBENT_INDEX: (0.0, 0.3)})
    monkeypatch.setattr(trainer.ra_env, "get_reward", scored)
    trainer._evaluate_rule_sets_and_update_history(ra_dir, dict(dirs), previous=(4, INITIAL), incumbent=INITIAL)
    assert scored.asked == [(0, {}), (3, {}), (INCUMBENT_INDEX, {})] and not list(ra_dir.glob("screen*"))


# A run


class Repeating(RuleForgeScript):
    """An amender whose two samples of a step are one patch, and whose third step's patch leaves its rule as it
    was."""

    def _ra_sample(self, index: int, system_prompt: str, user_prompt: str) -> str:
        patch = super()._ra_sample(index | 1, system_prompt, user_prompt)
        return patch.replace(f" {CLARIFIED}\n>>>>>>> REPLACE", "\n>>>>>>> REPLACE") if index // 2 == 2 else patch


REPEATING = dataclasses.replace(PLAIN, agent=Repeating)


def samples(run_dir: Path, episode: int) -> Dict[str, Path]:
    return {path.name: path for path in sorted((run_dir / f"episode_{episode}" / "rule_amendment").glob("sample_*"))}


@pytest.fixture(scope="module")
def repeating_run(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("repeating") / "run"
    run(out, REPEATING.settings(4, ra=DEDUPE), REPEATING.judges())
    return out


def test_a_run_judges_no_scenario_for_a_repeat_and_an_episode_of_repeats_of_its_ruleset_is_unopposed(repeating_run):
    """Each step's second sample repeats its first; episode 3's samples both leave the ruleset as it was."""
    for episode, repeats in ((1, {"sample_1": 0}), (2, {"sample_1": 0}),
                             (3, {"sample_0": INCUMBENT_INDEX, "sample_1": INCUMBENT_INDEX}), (4, {"sample_1": 0})):
        ra_dir = repeating_run / f"episode_{episode}" / "rule_amendment"
        found = samples(repeating_run, episode)
        assert {name: read(path / DUPLICATE_CANDIDATE_FNAME)["repeats"] for name, path in found.items()
                if (path / DUPLICATE_CANDIDATE_FNAME).exists()} == repeats
        for name, path in found.items():
            assert (path / EVALUATIONS_FNAME).exists() == (name not in repeats)
            assert (path / POSTERIOR_SAMPLE_FNAME).exists()
        assert list(read(ra_dir / REWARD_ALL_FNAME)) == [
            *(name.removeprefix("sample_") for name in found if name not in repeats), str(INCUMBENT_INDEX)]
    assert recorded(repeating_run, RUN_END_FNAME)["unopposed_episodes"] == [3]


def test_the_same_run_with_the_setting_off_scores_every_repeat(tmp_path, repeating_run):
    judges = REPEATING.judges()
    run(tmp_path / "run", REPEATING.settings(4), judges)
    assert not list((tmp_path / "run").rglob(DUPLICATE_CANDIDATE_FNAME))
    assert all((path / EVALUATIONS_FNAME).exists() for episode in range(1, 5)
               for path in samples(tmp_path / "run", episode).values())
    assert recorded(tmp_path / "run", RUN_END_FNAME)["unopposed_episodes"] == []


@pytest.mark.usefixtures("remove_source_after_copy")
def test_a_run_that_leaves_repeats_unscored_continued_asks_and_writes_what_one_run_straight_does(
        tmp_path, repeating_run):
    """Two episodes, then a run that continues them to four, against four at once: episode 3 is unopposed in both."""
    taken_up = REPEATING.judges()
    run(tmp_path / "first", REPEATING.settings(2, ra=DEDUPE), taken_up)
    continued = run(tmp_path / "continued", REPEATING.settings(4, ra=DEDUPE), taken_up,
                    continue_from=tmp_path / "first")
    straight = REPEATING.judges()
    whole = run(tmp_path / "straight", REPEATING.settings(4, ra=DEDUPE), straight)
    assert (continued.last_episode, continued.stopped_by, continued.reward) == (
        whole.last_episode, whole.stopped_by, whole.reward)
    assert (normalized_artifacts(tmp_path / "continued", tmp_path / "first")
            == normalized_artifacts(tmp_path / "straight") == normalized_artifacts(repeating_run))
    assert (normalized_requests_by_judge(taken_up, tmp_path / "continued", tmp_path / "first")
            == normalized_requests_by_judge(straight, tmp_path / "straight"))
    assert recorded(tmp_path / "continued", RUN_END_FNAME) == recorded(tmp_path / "straight", RUN_END_FNAME)
