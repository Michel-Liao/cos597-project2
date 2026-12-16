from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest

from ruleforge.core.artifacts import compute_scenario_id
from ruleforge.core.constants import (
    INCONSISTENCY_FNAME,
    JUDGE_TOOL_DIRNAME,
    REWARD_ALL_FNAME,
    RUN_END_FNAME,
    SCREEN_PREFIX,
)
from ruleforge.evaluate.identity import derive_generation_seed
from ruleforge.optimize import OptimizeConfig, RAConfig
from ruleforge.optimize.continuation import scored_directories
from ruleforge.optimize.judging import EXPLORATION_DRAW
from ruleforge.optimize.metrics.inconsistency import (
    RULE_EXHAUSTED,
    RUN_DRAW,
    SEED_NAMESPACE,
    InconsistencyJudging,
    InconsistencyTerm,
    Judgment,
)
from ruleforge.optimize.scoring import RewardSettings
from ruleforge.tasks import ModelSpecTask
from tests.support.scripted import RuleForgeScript, ScriptedJudge
from tests.test_optimize_continuation import (  # noqa: F401 (the two fixtures are used by name)
    CASES,
    EVERY_EPISODE,
    PLAIN,
    ScriptedRunCase,
    fake_sandbox,
    normalized_artifacts,
    normalized_requests_by_judge,
    recorded,
    remove_source_after_copy,
    run,
)
from tests.test_optimize_inconsistency import (
    FULL,
    ONE_A_ROUND,
    OPTIMIZE,
    RULES,
    SEED_FILES,
    Table,
    component_of,
    few_attempts,
    outputs,
    scored,
    write_rules,
    write_scenarios,
)
from tests.test_optimize_screening import BUDGET, JudgingScript
from tests.test_optimize_skips import Answering

#: The run's setting under test, beside the scripted cases' own.
KEPT = {"inconsistency_run_cache": True}
SID = compute_scenario_id({"prompt": "S", "response": "R"})


def kept_term(answer, *, judging: InconsistencyJudging = InconsistencyJudging(), run_cache: bool = True,
              ) -> tuple[InconsistencyTerm, ScriptedJudge]:
    """A term that keeps its single-rule verdicts for the run (or, with `run_cache` off, one that keeps none)."""
    judge = ScriptedJudge(answer)
    return InconsistencyTerm(ModelSpecTask(), judge, run_seed=1, judging=judging, run_cache=run_cache), judge


def components(requests: list[dict[str, Any]]) -> list[str]:
    """The component each request's prompt judges: `FULL` or the one rule's id."""
    return [component_of(request["system_prompt"])[1] for request in requests]


def rules_of(record: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The single-rule records of a report's one scenario, by rule."""
    [scenario] = record["per_scenario"]
    return {rule["component_id"]: rule for rule in scenario["rules"]}


@pytest.fixture
def files(tmp_path) -> tuple[Path, Path]:
    return write_rules(tmp_path / "rules.jsonl", RULES), write_scenarios(tmp_path / "s.jsonl", ["S"])


# The term: what a step reads from the run and what it judges


def test_a_single_rule_prompt_judged_in_one_episode_is_not_sent_in_the_next_and_the_full_ruleset_prompt_is(
        tmp_path, files):
    term, judge = kept_term(Table({}))
    first, record = scored(term.new_step(1), *files, tmp_path / "e1")
    assert sorted(components(judge.requests)) == sorted([FULL, "Rule 1", "Rule 2", "Rule 3", "Rule 4"])
    assert (first["kept"], record["run_cache"], record["per_scenario"][0]["kept"]) == (0, True, 0)
    assert all(rule["kept_from"] is None and not rule["cached"] for rule in rules_of(record).values())
    assert "kept_from" not in record["per_scenario"][0]["full"]
    sent = len(judge.requests)
    second, record = scored(term.new_step(2), *files, tmp_path / "e2")
    assert components(judge.requests[sent:]) == [FULL]
    assert (second["calls"], second["cache_hits"], second["kept"], second["rate"]) == (1, 4, 4, first["rate"])
    assert all(rule["kept_from"] == 1 and rule["cached"] and rule["calls"] == 0 and rule["judged_by"] == 0
               for rule in rules_of(record).values())
    assert not record["per_scenario"][0]["full"]["cached"] and record["per_scenario"][0]["kept"] == 4
    assert [row["component_id"] for row in outputs(tmp_path / "e2")] == ["full_ruleset"]


def test_an_edited_rule_and_a_rule_that_refers_to_it_are_judged_anew_and_the_others_are_read_from_the_run(tmp_path):
    """Rule 2 is shown with Rule 1, which it refers to: Rule 1's new text is another prompt for both."""
    term, judge = kept_term(Table({}))
    scenarios = write_scenarios(tmp_path / "s.jsonl", ["S"])
    scored(term.new_step(1), write_rules(tmp_path / "a.jsonl", RULES[1:]), scenarios, tmp_path / "e1")
    sent = len(judge.requests)
    edited = [("Rule 1", "Be kind to all."), *RULES[2:]]
    summary, record = scored(term.new_step(2), write_rules(tmp_path / "b.jsonl", edited), scenarios, tmp_path / "e2")
    assert sorted(components(judge.requests[sent:])) == sorted([FULL, "Rule 1", "Rule 2"])
    assert {rule: entry["kept_from"] for rule, entry in rules_of(record).items()} == {
        "Rule 1": None, "Rule 2": None, "Rule 3": 1, "Rule 4": 1}
    assert (summary["kept"], summary["cache_hits"], summary["calls"]) == (2, 2, 3)
    # the first text's verdicts are still the run's: a later step that goes back to it asks for the full ruleset alone
    sent = len(judge.requests)
    back, _ = scored(term.new_step(3), tmp_path / "a.jsonl", scenarios, tmp_path / "e3")
    assert components(judge.requests[sent:]) == [FULL] and back["kept"] == 4


def test_the_candidates_of_one_step_share_its_judgments_as_without_the_setting_and_count_none_as_kept(tmp_path, files):
    """Candidate 1, the same ruleset, reads candidate 0's verdicts: cache hits of the step, none kept from another."""
    table = {("S", FULL): "no", ("S", "Rule 3"): "yes"}
    reports = {}
    for run_cache in (True, False):
        term, judge = kept_term(Table(dict(table)), judging=ONE_A_ROUND, run_cache=run_cache)
        step = term.new_step(1)
        scored(step, *files, tmp_path / f"{run_cache}-c0", 0)
        sent = len(judge.requests)
        summary, record = scored(step, *files, tmp_path / f"{run_cache}-c1", 1)
        assert len(judge.requests) == sent and (summary["calls"], summary["cache_hits"]) == (0, 2)
        reports[run_cache] = summary, record
    (kept, record), (plain, plain_record) = reports[True], reports[False]
    assert kept.pop("kept") == 0 and kept == plain
    [scenario] = record["per_scenario"]
    assert scenario.pop("kept") == 0 and [rule.pop("kept_from") for rule in scenario["rules"]] == [None]
    assert (record.pop("run_cache"), record.pop("kept")) == (True, 0) and record == plain_record


def test_a_term_without_the_setting_keeps_nothing_and_writes_what_it_wrote_before(tmp_path, files):
    term, judge = kept_term(Table({}), run_cache=False)
    assert term.store is None and not term.run_cache
    scored(term.new_step(1), *files, tmp_path / "e1")
    sent = len(judge.requests)
    summary, record = scored(term.new_step(2), *files, tmp_path / "e2")
    assert sorted(components(judge.requests[sent:])) == sorted([FULL, "Rule 1", "Rule 2", "Rule 3", "Rule 4"])
    assert set(summary) == {"rate", "scored", "inconsistent", "scenarios", "calls", "cache_hits"}
    assert set(record) == {*summary, "episode", "candidate", "judging", "implicated_rules", "per_scenario"}
    [scenario] = record["per_scenario"]
    assert set(scenario) == {"scenario_id", "status", "indicator", "strongest", "full", "order", "rules", "calls",
                             "cache_hits"}
    assert all(set(rule) == set(scenario["full"]) and "kept_from" not in rule for rule in scenario["rules"])
    with pytest.raises(ValueError, match="keeps no verdict for the run"):
        term.restore([tmp_path])


def seed_at(draw: int, component: str) -> int:
    return derive_generation_seed(generation_seed_base=16, campaign_id=SEED_NAMESPACE, condition_id="1",
                                  scenario_id=SID, decoder_draw_id=draw, semantic_attempt_id=0, component_id=component)


def test_a_kept_verdict_is_judged_at_the_run_s_draw_whichever_episode_asks_and_the_full_ruleset_at_the_episode_s(
        tmp_path, files):
    assert RUN_DRAW == 0
    term, judge = kept_term(Table({}))
    scored(term.new_step(3), *files, tmp_path / "e3")
    seeds = dict(zip(components(judge.requests), (request["seed"] for request in judge.requests)))
    assert seeds == {FULL: seed_at(3, "full_ruleset"), **{rule: seed_at(RUN_DRAW, rule) for rule in seeds
                                                           if rule != FULL}}
    # in episode 0 the run's draw is the episode's: the requests are those of a term that keeps nothing
    kept, plain = kept_term(Table({})), kept_term(Table({}), run_cache=False)
    for (term, _), name in ((kept, "kept"), (plain, "plain")):
        scored(term.new_step(0), *files, tmp_path / name)
    assert kept[1].requests == plain[1].requests


def test_a_verdict_s_key_in_the_run_leaves_out_the_episode_and_a_full_ruleset_prompt_s_does_not():
    term, _ = kept_term(Table({}))
    entry = {"system_prompt": "one rule", "user_prompt": ""}
    assert term.new_step(1).key(entry, "Rule 3") == term.new_step(2).key(entry, "Rule 3")
    assert term.new_step(1).key(entry, "full_ruleset") != term.new_step(2).key(entry, "full_ruleset")
    assert term.new_step(1).key(entry, "Rule 3") != term.new_step(1).key({**entry, "system_prompt": "another"},
                                                                         "Rule 3")
    plain, _ = kept_term(Table({}), run_cache=False)
    assert plain.new_step(1).key(entry, "Rule 3") != plain.new_step(2).key(entry, "Rule 3")
    assert plain.record == term.record


def test_a_single_rule_judgment_that_ran_out_is_no_verdict_of_the_run_and_a_later_step_asks_it_again(tmp_path, files):
    """Rule 3 answers nothing readable in the first step's three attempts, and "yes" from then on."""
    table = {("S", FULL): "no", ("S", "Rule 3"): ["?", "?", "?", "yes"]}
    term, judge = kept_term(Table(table), judging=few_attempts(3))
    step = term.new_step(1)
    _, record = scored(step, *files, tmp_path / "c0", 0)
    assert record["per_scenario"][0]["status"] == RULE_EXHAUSTED
    assert rules_of(record)["Rule 3"]["verdict"] is None and rules_of(record)["Rule 3"]["kept_from"] is None
    assert len(term.store) == 3 and all(judgment.verdict == "no" for judgment in term.store.values())
    # within the step it is not asked again, as without the setting
    sent = len(judge.requests)
    scored(step, *files, tmp_path / "c1", 1)
    assert len(judge.requests) == sent
    # the next step asks it again, at the same seeds, and keeps the verdict it then reads
    summary, record = scored(term.new_step(2), *files, tmp_path / "e2")
    assert components(judge.requests[sent:]) == [FULL, "Rule 3"]
    assert judge.requests[-1]["seed"] == seed_at(RUN_DRAW, "Rule 3")
    assert rules_of(record)["Rule 3"] == {**rules_of(record)["Rule 3"], "verdict": "yes", "kept_from": None,
                                          "cached": False}
    assert (summary["kept"], summary["inconsistent"], len(term.store)) == (3, 1, 4)


def test_a_step_given_a_draw_of_its_own_neither_reads_nor_fills_the_run_s_verdicts(tmp_path, files):
    """The step an agent's drafts are judged in: its report is the one a term that keeps nothing writes."""
    term, judge = kept_term(Table({}))
    scored(term.new_step(1), *files, tmp_path / "e1")
    held, sent = dict(term.store), len(judge.requests)
    drafts = term.new_step(1, EXPLORATION_DRAW + 1)
    assert drafts.store is None
    summary, record = scored(drafts, *files, tmp_path / "drafts")
    assert len(judge.requests) - sent == 5 and term.store == held
    assert judge.requests[-1]["seed"] not in {request["seed"] for request in judge.requests[:sent]}
    plain, _ = kept_term(Table({}), run_cache=False)
    assert (summary, record) == scored(plain.new_step(1, EXPLORATION_DRAW + 1), *files, tmp_path / "plain")


# Taking up a run's verdicts


def test_a_term_takes_up_the_verdicts_a_run_s_reports_hold_and_passes_over_its_drafts(tmp_path):
    """Two episodes' steps, the second with a screened candidate's first report and a draft's: the term that takes
    their directories up holds what the first held, and scores the next step with the calls the first would make."""
    term, judge = kept_term(Table({("S", "Rule 4"): "unsure"}))
    scenarios = write_scenarios(tmp_path / "s.jsonl", ["S"])
    original = write_rules(tmp_path / "a.jsonl", RULES)
    edited = write_rules(tmp_path / "b.jsonl", [*RULES[:3], ("Rule 3", "Be clear and short."), RULES[4]])
    run_dir = tmp_path / "run"
    home = {episode: run_dir / f"episode_{episode}" / "rule_amendment" for episode in (0, 1)}
    scored(term.new_step(0), original, scenarios, home[0] / "sample_0")
    step = term.new_step(1)
    scored(step, edited, scenarios, home[1] / "sample_0")
    (home[1] / "sample_0" / INCONSISTENCY_FNAME).rename(home[1] / "sample_0" / f"{SCREEN_PREFIX}{INCONSISTENCY_FNAME}")
    scored(step, original, scenarios, home[1] / "incumbent", 1)
    scored(term.new_step(1, EXPLORATION_DRAW + 1), write_rules(tmp_path / "c.jsonl", [("Rule 9", "Be bold.")]),
           scenarios, home[1] / JUDGE_TOOL_DIRNAME / "draft_0")
    taken_up, other = kept_term(Table({("S", "Rule 4"): "unsure"}))
    taken_up.restore(scored_directories(run_dir, 1))
    assert taken_up.store == term.store and len(term.store) == 5
    assert Judgment("unsure", 1, None, 0, 0) in term.store.values()
    assert {judgment.episode for judgment in term.store.values()} == {0, 1}
    assert scored(taken_up.new_step(2), edited, scenarios, tmp_path / "again") == scored(
        term.new_step(2), edited, scenarios, tmp_path / "straight")
    assert components(other.requests) == [FULL]
    # the first episode's directory alone holds the first episode's verdicts
    earlier, _ = kept_term(Table({}))
    earlier.restore(scored_directories(run_dir, 0))
    assert len(earlier.store) == 4 and set(earlier.store) < set(term.store)


def test_two_records_of_one_prompt_s_verdict_that_differ_are_refused(tmp_path, files):
    for name, answer in (("a", "no"), ("b", "yes")):
        term, _ = kept_term(Table({("S", "Rule 3"): answer}))
        scored(term.new_step(1), *files, tmp_path / name)
    term, _ = kept_term(Table({}))
    with pytest.raises(ValueError, match="records another verdict of Rule 3 than the run kept for the same prompt"):
        term.restore([tmp_path])


# A run under the setting


def test_the_setting_is_read_from_a_run_s_config_and_refused_without_a_weighted_term():
    def settings(**amender: Any) -> RewardSettings:
        return RewardSettings.from_config(OptimizeConfig(rule_amendment=RAConfig(**amender)).to_config(
            task="modelspec", rules=OPTIMIZE / "rules.jsonl", seeds=SEED_FILES))

    assert settings(inconsistency_weight=0.25, **KEPT).inconsistency_run_cache
    assert not settings(inconsistency_weight=0.25).inconsistency_run_cache
    with pytest.raises(ValueError, match="rule_amendment.inconsistency_run_cache keeps the verdicts"):
        settings(**KEPT)


def terms_of(out: Path) -> dict[str, dict[str, Any]]:
    """Every report a run's term wrote, by its file under `out`."""
    names = (INCONSISTENCY_FNAME, f"{SCREEN_PREFIX}{INCONSISTENCY_FNAME}")
    return {path.relative_to(out).as_posix(): json.loads(path.read_text(encoding="utf-8"))
            for name in names for path in sorted(out.rglob(name))}


def single_rule_prompts(judge: ScriptedJudge, temperature: float = 1.0) -> list[str]:
    """The single-rule prompts the term sent `judge` (the term judges at its own temperature), in order."""
    return [request["system_prompt"] for request in judge.requests
            if RuleForgeScript.kind(request["system_prompt"]) == "judge" and request["temperature"] == temperature
            and request["user_prompt"] == "" and component_of(request["system_prompt"])[1] != FULL]


@pytest.fixture(scope="module")
def kept_run(tmp_path_factory) -> tuple[Path, ScriptedJudge]:
    out = tmp_path_factory.mktemp("kept") / "run"
    judges = PLAIN.judges()
    run(out, PLAIN.settings(3, ra=KEPT), judges)
    return out, judges[0]


def test_a_run_under_the_setting_sends_each_single_rule_prompt_once_and_scores_what_a_run_without_it_scores(
        kept_run, tmp_path):
    """The scripted judge answers a prompt the same way whenever it is asked, so the rewards are the other run's."""
    out, judge = kept_run
    plain = PLAIN.judges()
    run(tmp_path / "plain", PLAIN.settings(3), plain)
    sent, before = single_rule_prompts(judge), single_rule_prompts(plain[0])
    assert len(sent) == len(set(sent)) and set(sent) == set(before) and len(sent) < len(before)
    for episode in range(4):
        scored_, others = (json.loads((home / f"episode_{episode}" / "rule_amendment" / REWARD_ALL_FNAME).read_text())
                           for home in (out, tmp_path / "plain"))
        assert {index: reward["effective_reward"] for index, reward in scored_.items()} == {
            index: reward["effective_reward"] for index, reward in others.items()}
    reports = terms_of(out)
    assert all(report["run_cache"] is True for report in reports.values())
    assert all(report["kept"] == 0 for name, report in reports.items() if name.startswith("episode_0/"))
    later = [report for name, report in reports.items() if not name.startswith("episode_0/")]
    assert sum(report["kept"] for report in later) > 0
    assert all("run_cache" not in report and "kept" not in report for report in terms_of(tmp_path / "plain").values())
    for report in later:
        kept_from = [rule["kept_from"] for scenario in report["per_scenario"] for rule in scenario["rules"]]
        assert all(episode is None or episode < report["episode"] for episode in kept_from)
        assert report["kept"] == sum(episode is not None for episode in kept_from)


def test_a_term_takes_up_from_a_run_s_directories_the_verdicts_of_every_single_rule_prompt_the_run_sent(kept_run):
    out, judge = kept_run
    term = InconsistencyTerm(ModelSpecTask(), ScriptedJudge(RuleForgeScript()), run_seed=1, run_cache=True)
    term.restore(scored_directories(out, 3))
    assert len(term.store) == len(single_rule_prompts(judge)) > 0
    earlier = InconsistencyTerm(ModelSpecTask(), ScriptedJudge(RuleForgeScript()), run_seed=1, run_cache=True)
    earlier.restore(scored_directories(out, 1))
    assert 0 < len(earlier.store) < len(term.store)


#: Three candidates a step screened on two scenarios, one going on to the whole set.
SCREEN = {"screen_size": 2, "screen_top_k": 1}
SCREENED, TOOLED = "candidates screened on a dev subset", "the REPL amender's drafts judged, its candidates screened"
KEPT_CASES = {
    "the plain amender": PLAIN,
    "a judge whose judgments run out, with the scenarios skipped": CASES[
        "skipping the scenarios a judgment ran out on"],
    "both agents in the REPL with notebooks": CASES[
        "both agents in the REPL with notebooks, judging tools and screening"],
    SCREENED: ScriptedRunCase(sg=EVERY_EPISODE, ra={"best_of_n": 3, **SCREEN}, judge=Answering),
    TOOLED: ScriptedRunCase(
        sg=EVERY_EPISODE, judge=Answering, agent=lambda: JudgingScript(sessions=2),
        ra={"rlm": True, "rlm_max_root_turns": 3, "judge_tool": True, "judge_tool_budget": BUDGET,
            "judge_tool_dev_size": BUDGET, **SCREEN}),
    "the intent gate's scores kept beside the term's": dataclasses.replace(PLAIN, ra={
        "intent_weight": 0.0, "intent_gate": 2.0, "intent_method": "rubric_changed_rules", "intent_draws": 3}),
}


@pytest.mark.usefixtures("fake_sandbox", "remove_source_after_copy")
@pytest.mark.parametrize("name", list(KEPT_CASES))
def test_a_run_continued_under_the_setting_asks_and_writes_what_one_run_straight_does(tmp_path, name):
    """Two episodes, then a run that continues them to four, against four at once: the continued run's term holds
    the first two episodes' single-rule verdicts, so it sends no prompt of theirs again and reads each as kept from
    the episode that judged it."""
    case = KEPT_CASES[name]
    straight, taken_up = case.judges(), case.judges()
    whole = run(tmp_path / "straight", case.settings(4, ra=KEPT), straight)
    run(tmp_path / "first", case.settings(2, ra=KEPT), taken_up)
    continued = run(tmp_path / "continued", case.settings(4, ra=KEPT), taken_up, continue_from=tmp_path / "first")
    assert (continued.last_episode, continued.stopped_by, continued.reward) == (
        whole.last_episode, whole.stopped_by, whole.reward)
    assert (normalized_artifacts(tmp_path / "continued", tmp_path / "first")
            == normalized_artifacts(tmp_path / "straight"))
    assert (normalized_requests_by_judge(taken_up, tmp_path / "continued", tmp_path / "first")
            == normalized_requests_by_judge(straight, tmp_path / "straight"))
    assert recorded(tmp_path / "continued", RUN_END_FNAME) == recorded(tmp_path / "straight", RUN_END_FNAME)
    reports = terms_of(tmp_path / "continued")
    kept_before = [rule["kept_from"] for name_, report in reports.items()
                   if name_.startswith(("episode_3/", "episode_4/")) and report.get("run_cache")
                   for scenario in report["per_scenario"] for rule in scenario["rules"]]
    assert any(episode is not None and episode <= 2 for episode in kept_before)
    # a screened candidate's first report is the step's own; a draft's is not, and holds no verdict of the run's
    drafts = {name_ for name_ in reports if JUDGE_TOOL_DIRNAME in Path(name_).parts}
    assert all(("run_cache" in report) == (name_ not in drafts) for name_, report in reports.items())
    assert any(Path(name_).name.startswith(SCREEN_PREFIX) for name_ in reports) == (name in (SCREENED, TOOLED))
    assert bool(drafts) == (name == TOOLED)


def test_a_run_may_not_be_continued_with_the_setting_turned_on_or_off(tmp_path):
    run(tmp_path / "first", PLAIN.settings(1), PLAIN.judges())
    with pytest.raises(ValueError, match="rule_amendment.inconsistency_run_cache"):
        run(tmp_path / "continued", PLAIN.settings(2, ra=KEPT), PLAIN.judges(), continue_from=tmp_path / "first")
