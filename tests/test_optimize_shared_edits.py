from __future__ import annotations

import dataclasses
import json
import re
import shutil
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import pytest
from omegaconf import OmegaConf

from ruleforge.core.constants import (
    CONTINUED_FROM_FNAME,
    DUPLICATE_CANDIDATE_FNAME,
    INCUMBENT_INDEX,
    OPTIMAL_RULE_SET_FNAME,
    PATCH_ERROR_FNAME,
    POSTERIOR_SAMPLE_FNAME,
    REWARD_ALL_FNAME,
    REWARD_OPTIMAL_FNAME,
    RUN_END_FNAME,
    RUN_RECORD_DIR,
    RUN_RECORD_FNAME,
    SHARED_EDIT_FNAME,
    SHARED_EDITS_FNAME,
)
from ruleforge.optimize import held_out
from ruleforge.optimize.agents.prime import amender as prime_amender
from ruleforge.optimize.agents.prime.runner import WORK_DIRNAME, SessionResult
from ruleforge.optimize.agents.prime.workspace import DATA_DIRNAME, TASK_FNAME
from ruleforge.optimize.agents.psrl_rule_amendment import PSRLRuleAmendment
from ruleforge.optimize.agents.rlm import RLMRuleAmendment
from ruleforge.optimize.agents.rlm.context import build_context, candidates_summary, history_rows, summary
from ruleforge.optimize.continuation import PLACE_KEYS, _unopposed, settings_changed, state_to_continue
from ruleforge.optimize.replay import amender_at, run_config, sampling_prompt
from ruleforge.optimize.run_artifacts import (
    recorded_ra_trajectory,
    recorded_shared_edit,
    rule_pairs,
    rule_set_digest,
)
from ruleforge.optimize.scoring import RewardSettings
from ruleforge.optimize.select import exclusion, summarize
from ruleforge.optimize.shared_edits import (
    CONTEXT_KEY,
    REPL_HOLDS,
    SharedCandidate,
    SharedEdits,
    applied,
    collect,
    continued_shared_edits,
    files_hold,
    main,
    recorded_shared_edits,
    tried_rows,
    write_candidate,
    write_shared_edits,
)
from ruleforge.optimize.trainer import check_run_inputs
from ruleforge.tasks.history import RATrajectory, RewardWeights, format_ra_history_string, format_shared_edit_sources
from ruleforge.tasks.spec import build_task_spec
from tests.support.prime_agent import prime_keys
from tests.support.scripted import CLARIFIED, RuleForgeScript, _RULE_LINE, _between
from tests.test_optimize_behaviour import RULES as INITIAL
from tests.test_optimize_continuation import (  # noqa: F401 (the fixture is used by name)
    PLAIN,
    normalized_artifacts,
    normalized_requests_by_judge,
    recorded,
    remove_source_after_copy,
    run,
)
from tests.test_optimize_intent_gate import GATED, gated
from tests.test_optimize_inconsistency_v2 import FEEDBACK, recorded_weights, sent
from tests.test_optimize_prime_agent import amender as prime_amender_at
from tests.test_optimize_screening import FIELDS, Scored, config, read, request, step

#: The rules every run below starts from, and their text by id.
START = [json.loads(line) for line in INITIAL.read_text(encoding="utf-8").splitlines()]
TEXT = {rule["id"]: rule["rule"] for rule in START}
#: The three edits of `edits_file`: two runs' clarifications of a rule each, and a rule the first of them added.
RULE_1, RULE_3, RULE_4 = f"{TEXT['Rule 1']} {CLARIFIED}", f"{TEXT['Rule 3']} {CLARIFIED}", f"Cite sources {CLARIFIED}"
S1, S2 = {"run": "s1", "seed": 17, "episode": 2}, {"run": "s2", "seed": 18, "episode": 2}
HEADING = "# Edits Other Runs Kept"
#: What the section says before its edits, for the plain amender.
FRAMING = (
    "Each edit below is one rule's text in the rule set that another run of this experiment held at its latest "
    "episode. Those runs started from the same original rule set as yours, scored their rule sets on scenarios of "
    "their own, and each kept a revision holding this text over the rule set it had before. The edits are offered as "
    "evidence, not as instructions: they were scored on other scenarios and beside other rules than yours, so you "
    "may adopt, adapt or ignore any of them. Each is also tried once on the current rule set as an extra candidate "
    "beside your own, one an episode in the order listed, and replaces the current rule set only if it scores "
    "highest.")
#: The edits of `edits_file` as the section lists them.
LISTED = (f"Edit 0: Rule 1 (kept by run `s1` (seed 17))\n{RULE_1}\n\n"
          f"Edit 1: Rule 3 (kept by run `s2` (seed 18))\n{RULE_3}\n\n"
          f"Edit 2: Rule 4, a rule the original rule set lacks (kept by run `s1` (seed 17))\n{RULE_4}")
SECTION = f"\n\n{HEADING}\n{FRAMING}\n\n{LISTED}"


def revised(changes: Optional[Dict[str, str]] = None, added: Sequence[tuple[str, str]] = (),
            deleted: Sequence[str] = ()) -> List[Dict[str, str]]:
    """The starting rules with `changes` (id -> text), without the `deleted` ids, and then the `added` rules."""
    kept = [{"id": rule["id"], "rule": (changes or {}).get(rule["id"], rule["rule"])} for rule in START
            if rule["id"] not in deleted]
    return kept + [{"id": rule_id, "rule": text} for rule_id, text in added]


def write_rules(path: Path, rules: Sequence[Dict[str, str]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(rule) + "\n" for rule in rules), encoding="utf-8")
    return path


def source_run(directory: Path, kept: Sequence[Dict[str, str]], *, seed: Optional[int] = None, last: int = 2,
               start: Sequence[Dict[str, str]] = START) -> Path:
    """What the collection reads of a finished run: episodes 0 to `last`, each with the ruleset it kept (the last
    one `kept`, the others the `start` rules) and its reward, the starting ruleset as episode 0's candidate, and,
    with `seed`, a run record that names it as the judge's."""
    for episode in range(last + 1):
        ra_dir = directory / f"episode_{episode}" / "rule_amendment"
        write_rules(ra_dir / OPTIMAL_RULE_SET_FNAME, kept if episode == last else start)
        (ra_dir / REWARD_OPTIMAL_FNAME).write_text(json.dumps({"optimal_rule_set_index": 0, "reward": {
            "effective_reward": 0.5, "entropy_reward": 0.5, "regularization_penalty": 0.0}}) + "\n")
    write_rules(directory / "episode_0" / "rule_amendment" / "sample_0" / POSTERIOR_SAMPLE_FNAME, start)
    if seed is not None:
        (directory / RUN_RECORD_DIR).mkdir(exist_ok=True)
        (directory / RUN_RECORD_DIR / RUN_RECORD_FNAME).write_text(
            json.dumps({"judge": {"options": {"seed": seed}}, "agent": "judge"}), encoding="utf-8")
    return directory


def edits_file(root: Path) -> Path:
    """The file of the edits two runs kept: run s1 (seed 17) clarified Rule 1 and added Rule 4, run s2 (seed 18)
    clarified Rule 3. Taken in turn they are Rule 1, Rule 3 and Rule 4."""
    first = source_run(root / "s1", revised({"Rule 1": RULE_1}, [("Rule 4", RULE_4)]), seed=17)
    second = source_run(root / "s2", revised({"Rule 3": RULE_3}), seed=18)
    write_shared_edits([first, second], root / "edits.jsonl")
    return root / "edits.jsonl"


def rows_of(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def edit(row: int, rule: str, text: str, *sources: Dict[str, Any], original: Optional[str] = None,
         after: Optional[str] = None) -> Dict[str, Any]:
    return {"kind": "edit", "row": row, "rule": rule, "text": text, "original": original, "after": after,
            "sources": list(sources)}


# The file a command writes from finished runs


def test_the_file_holds_each_changed_and_added_rule_of_a_run_s_last_ruleset_and_no_deleted_one(tmp_path):
    """The run changed Rule 1, deleted Rule 2 and added Rule 4 after Rule 3; Rule 3 and the meta-rule are as they
    were."""
    run_dir = source_run(tmp_path / "a", revised({"Rule 1": RULE_1}, [("Rule 4", RULE_4)], deleted=["Rule 2"]),
                         seed=17, last=3)
    header, edits = collect([run_dir])
    source = {"run": "a", "seed": 17, "episode": 3}
    assert edits == [edit(0, "Rule 1", RULE_1, source, original=TEXT["Rule 1"], after="Meta-Rule 1"),
                     edit(1, "Rule 4", RULE_4, source, after="Rule 3")]
    assert header == {"kind": "shared_edits", "version": 1, "starting_rule_set_sha256": rule_set_digest(INITIAL),
                      "runs": [{**source, "directory": str(run_dir), "edits": 2}]}


def test_the_edits_are_taken_one_from_each_run_in_turn_so_the_first_rows_come_from_different_runs(tmp_path):
    """Run a kept three edits, run b one and run c two: a's first, b's, c's first, a's second, c's second, a's
    third."""
    kept = {"a": revised({"Rule 1": "A1", "Rule 2": "A2", "Rule 3": "A3"}), "b": revised({"Rule 2": "B1"}),
            "c": revised({"Meta-Rule 1": "C1", "Rule 3": "C2"})}
    runs = [source_run(tmp_path / name, rules) for name, rules in kept.items()]
    _, edits = collect(runs)
    assert [(row["row"], row["text"], row["sources"][0]["run"]) for row in edits] == [
        (0, "A1", "a"), (1, "B1", "b"), (2, "C1", "c"), (3, "A2", "a"), (4, "C2", "c"), (5, "A3", "a")]
    assert all(row["sources"][0]["seed"] is None for row in edits)


def test_an_edit_two_runs_kept_is_one_row_that_names_both_where_the_first_of_them_put_it(tmp_path):
    runs = [source_run(tmp_path / "a", revised({"Rule 1": RULE_1, "Rule 3": RULE_3}), seed=1),
            source_run(tmp_path / "b", revised({"Rule 3": RULE_3, "Rule 2": "Other"}), seed=2)]
    _, edits = collect(runs)
    assert [(row["rule"], row["text"], [source["run"] for source in row["sources"]]) for row in edits] == [
        ("Rule 1", RULE_1, ["a"]), ("Rule 2", "Other", ["b"]), ("Rule 3", RULE_3, ["a", "b"])]
    # the same rule with another text is another edit
    _, apart = collect([runs[0], source_run(tmp_path / "c", revised({"Rule 1": "Another text"}))])
    assert [(row["rule"], row["text"]) for row in apart] == [
        ("Rule 1", RULE_1), ("Rule 1", "Another text"), ("Rule 3", RULE_3)]


def test_a_source_run_that_continues_another_is_read_at_its_own_last_complete_episode(tmp_path):
    """A run that copied two episodes and ran two more is read at episode 4; one whose copy never ended is
    refused."""
    run_dir = source_run(tmp_path / "continued", revised({"Rule 2": "Later"}), last=4)
    (run_dir / RUN_RECORD_DIR).mkdir()
    (run_dir / RUN_RECORD_DIR / CONTINUED_FROM_FNAME).write_text(json.dumps(
        {"run": "elsewhere", "last_episode": 2, "copied": True}))
    _, edits = collect([run_dir])
    assert [(row["text"], row["sources"]) for row in edits] == [
        ("Later", [{"run": "continued", "seed": None, "episode": 4}])]
    (run_dir / RUN_RECORD_DIR / CONTINUED_FROM_FNAME).write_text(json.dumps(
        {"run": "elsewhere", "last_episode": 2, "copied": False}))
    with pytest.raises(ValueError, match="continues elsewhere and did not finish copying its episodes"):
        collect([run_dir])


def test_runs_that_cannot_share_their_edits_are_refused(tmp_path):
    first = source_run(tmp_path / "a", revised({"Rule 1": RULE_1}))
    other_start = revised({"Rule 2": "Another original"})
    second = source_run(tmp_path / "b", other_start, start=other_start)
    with pytest.raises(ValueError, match="the runs started from different rulesets"):
        collect([first, second])
    with pytest.raises(ValueError, match="no run was given"):
        collect([])
    with pytest.raises(ValueError, match="a run was given twice"):
        collect([first, tmp_path / "x" / ".." / "a"])
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="empty: no complete episode"):
        collect([tmp_path / "empty"])
    (first / "episode_0" / "rule_amendment" / "sample_0" / POSTERIOR_SAMPLE_FNAME).unlink()
    with pytest.raises(ValueError, match="is missing, so the rules the run kept cannot be told from those it started"):
        collect([first])


def kept_at(run_dir: Path, episode: int, rules: Sequence[Dict[str, str]]) -> None:
    """Make `rules` the ruleset the run at `run_dir` (a `source_run`) kept at `episode`."""
    write_rules(run_dir / f"episode_{episode}" / "rule_amendment" / OPTIMAL_RULE_SET_FNAME, rules)


def test_a_file_made_for_a_run_leaves_out_the_edits_that_run_itself_kept_at_any_episode(tmp_path, capsys):
    """Run a clarified Rule 1 at episode 1 and wrote another text for it by episode 2. Run b took a's first text,
    which it still holds, and clarified Rule 3. The file made for run a holds b's own edit alone: a's first text
    would be listed to a as another run's, and tried on it over the text it wrote since."""
    target = source_run(tmp_path / "a", revised({"Rule 1": RULE_1_AGAIN}), seed=17)
    kept_at(target, 1, revised({"Rule 1": RULE_1}))
    other = source_run(tmp_path / "b", revised({"Rule 1": RULE_1, "Rule 3": RULE_3}), seed=18)
    source = {"run": "b", "seed": 18, "episode": 2}
    header, edits = collect([other], target=target)
    assert edits == [edit(0, "Rule 3", RULE_3, source, original=TEXT["Rule 3"], after="Rule 2")]
    assert header["for"] == {"run": "a", "seed": 17, "episode": 2, "directory": str(target), "left_out": 1}
    assert header["runs"] == [{**source, "directory": str(other), "edits": 2}]
    # without the run it is made for, the file is what it was: both edits, and a header that names no such run
    plain, both = collect([other])
    assert [row["rule"] for row in both] == ["Rule 1", "Rule 3"] and "for" not in plain
    # the text a run holds now is left out too, and one it never held is not
    third = source_run(tmp_path / "c", revised({"Rule 1": RULE_1_AGAIN, "Rule 2": "Other"}), seed=19)
    assert [row["rule"] for row in collect([other, third], target=target)[1]] == ["Rule 3", "Rule 2"]
    assert collect([other, third], target=target)[0]["for"]["left_out"] == 2
    main(["--run", str(other), "--for", str(target), "--out", str(tmp_path / "for_a.jsonl")])
    written = SharedEdits.read(tmp_path / "for_a.jsonl")
    assert [row["rule"] for row in written.edits] == ["Rule 3"] and rows_of(written.path)[0] == header
    assert capsys.readouterr().out == (f"{written.path}: 1 edits kept by 1 runs, without those {target} kept itself "
                                       f"(SHA-256 {written.sha256})\n")


def test_a_file_is_not_made_for_one_of_its_own_runs_or_for_a_run_of_another_starting_ruleset(tmp_path):
    first = source_run(tmp_path / "a", revised({"Rule 1": RULE_1}))
    second = source_run(tmp_path / "b", revised({"Rule 3": RULE_3}))
    with pytest.raises(ValueError, match="is the run the file is made for and one of the runs whose edits it holds"):
        collect([first, second], target=tmp_path / "x" / ".." / "a")
    other_start = revised({"Rule 2": "Another original"})
    elsewhere = source_run(tmp_path / "c", other_start, start=other_start)
    with pytest.raises(ValueError, match="the runs started from different rulesets"):
        collect([first, second], target=elsewhere)
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="empty: no complete episode"):
        collect([first], target=tmp_path / "empty")


def test_the_edits_are_collected_at_one_episode_when_one_is_named_so_that_no_file_mixes_two_cuts(tmp_path, capsys):
    """Run b went on to episode 3: at the cut of episode 2 it is its earlier stage's directory that is read."""
    first = source_run(tmp_path / "a", revised({"Rule 1": RULE_1}))
    late = source_run(tmp_path / "b", revised({"Rule 3": RULE_3}), last=3)
    assert len(collect([first, late])[1]) == 2
    with pytest.raises(ValueError, match="b: its last complete episode is 3, and the edits are collected at episode 2"):
        collect([first, late], episode=2)
    with pytest.raises(ValueError, match="b: its last complete episode is 3, and the edits are collected at episode 2"):
        collect([first], target=late, episode=2)
    cut = source_run(tmp_path / "b2", revised({"Rule 3": RULE_3}))
    assert [row["sources"][0]["episode"] for row in collect([first, cut], episode=2)[1]] == [2, 2]
    with pytest.raises(SystemExit):
        main(["--run", str(first), "--run", str(late), "--episode", "2", "--out", str(tmp_path / "mixed.jsonl")])
    assert "the edits are collected at episode 2" in capsys.readouterr().err and not (tmp_path / "mixed.jsonl").exists()
    main(["--run", str(first), "--run", str(cut), "--episode", "2", "--out", str(tmp_path / "cut.jsonl")])
    assert len(SharedEdits.read(tmp_path / "cut.jsonl")) == 2


def test_runs_that_kept_their_starting_ruleset_give_a_file_with_no_edit_which_a_run_reads_as_nothing(tmp_path):
    written = write_shared_edits([source_run(tmp_path / "a", START)], tmp_path / "none.jsonl")
    assert len(written) == 0 and not written and written.section() == "" and written.variable() == []
    assert len(rows_of(tmp_path / "none.jsonl")) == 1
    # a session holds no variable the prompt does not name, and one with edits holds them under the key it names
    context: Dict[str, Any] = {}
    written.hold_in(context)
    assert context == {} and written.next_candidate(INITIAL, set()) is None
    SharedEdits.read(edits_file(tmp_path)).hold_in(context)
    assert list(context) == [CONTEXT_KEY] == ["shared_edits"] and len(context[CONTEXT_KEY]) == 3
    assert CONTEXT_KEY in REPL_HOLDS[0] and f"{CONTEXT_KEY}.json" in files_hold("data")[0]


def test_a_run_given_a_file_with_no_edit_says_so_and_asks_and_writes_what_a_run_given_none_does(tmp_path, caplog):
    path = write_shared_edits([source_run(tmp_path / "a", START)], tmp_path / "none.jsonl").path
    given, without = TIMID.judges(), TIMID.judges()
    with caplog.at_level("INFO"):
        run(tmp_path / "given", TIMID.settings(2, ra=sharing(path)), given)
    assert f"{path} (SHA-256 {SharedEdits.read(path).sha256}) holds no edit: the amender is shown none" in caplog.text
    assert "is shown the 0 edits" not in caplog.text and "no shared edit is left" in caplog.text
    run(tmp_path / "without", TIMID.settings(2), without)
    assert normalized_requests_by_judge(given) == normalized_requests_by_judge(without)
    assert not list((tmp_path / "given").rglob(SHARED_EDIT_FNAME))
    assert recorded(tmp_path / "given", SHARED_EDITS_FNAME)["count"] == 0


def test_the_module_writes_the_file_a_run_reads_and_never_over_one_that_exists(tmp_path, capsys):
    out = edits_file(tmp_path)
    again = tmp_path / "again.jsonl"
    main(["--run", str(tmp_path / "s1"), "--run", str(tmp_path / "s2"), "--out", str(again)])
    assert again.read_bytes() == out.read_bytes()
    shared = SharedEdits.read(again)
    assert capsys.readouterr().out == f"{again}: 3 edits kept by 2 runs (SHA-256 {shared.sha256})\n"
    assert shared.edits == tuple(rows_of(out)[1:]) and shared.starting_rule_set_sha256 == rule_set_digest(INITIAL)
    assert shared.edits == (edit(0, "Rule 1", RULE_1, S1, original=TEXT["Rule 1"], after="Meta-Rule 1"),
                            edit(1, "Rule 3", RULE_3, S2, original=TEXT["Rule 3"], after="Rule 2"),
                            edit(2, "Rule 4", RULE_4, S1, after="Rule 3"))
    with pytest.raises(SystemExit):
        main(["--run", str(tmp_path / "s1"), "--out", str(again)])
    assert "exists: a file of shared edits is written once" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["--run", str(tmp_path / "missing"), "--out", str(tmp_path / "new.jsonl")])
    assert "no complete episode" in capsys.readouterr().err and not (tmp_path / "new.jsonl").exists()


# Reading the file


HEADER = {"kind": "shared_edits", "version": 1, "starting_rule_set_sha256": "0" * 64, "runs": []}
GOOD = edit(0, "Rule 1", "Be kind", S1, original="Be nice")
REFUSED_FILES = {
    "not a JSON object": (["[1]"], "line 1: not a JSON object, which every row is"),
    "no header": ([GOOD], "does not start with the header row of a file of shared edits"),
    "another format": ([{**HEADER, "version": 2}], "does not start with the header row"),
    "a header without the digest": ([{"kind": "shared_edits", "version": 1}], "does not start with the header row"),
    "a row that is no edit": ([HEADER, {"rule": "Rule 1"}], 'edit 0: not an edit (a JSON object with "kind": "edit")'),
    "a row out of its place": ([HEADER, {**GOOD, "row": 3}], "edit 0: its row is 3, and it is the file's edit 0"),
    "an edit without a text": ([HEADER, {**GOOD, "text": ""}], "edit 0: its text is '', which is no text"),
    "an original that is no text": ([HEADER, {**GOOD, "original": 4}],
                                    "edit 0: its original is 4, which is no text or null"),
    "an edit without its original": ([HEADER, {key: value for key, value in GOOD.items() if key != "original"}],
                                     "edit 0: it holds no original"),
    "a row that is no number": ([HEADER, {**GOOD, "row": "0"}], "edit 0: its row is '0', which is no whole number"),
    "a text that holds a rule's header": ([HEADER, {**GOOD, "text": "Be kind\nRule 9: and more"}],
                                          "edit 0: the edit: the optimizer writes a ruleset as"),
    "no source": ([HEADER, {**GOOD, "sources": []}], "edit 0: it names no run that kept it"),
    "a source without an episode": ([HEADER, {**GOOD, "sources": [{"run": "a", "seed": None}]}],
                                    "edit 0: run 'a' names no episode"),
    "an edit twice": ([HEADER, GOOD, {**GOOD, "row": 1, "rule": "Rule 01"}],
                      "edit 1: the same rule and text as edit 0"),
    "a lone surrogate": (['{"kind": "edit", "text": "\\ud800"}'], "line 1: the row holds a lone surrogate"),
}


@pytest.mark.parametrize("name", list(REFUSED_FILES))
def test_a_file_that_is_not_one_of_shared_edits_is_refused_naming_the_setting_and_the_row(tmp_path, name):
    lines, refusal = REFUSED_FILES[name]
    path = tmp_path / "edits.jsonl"
    path.write_text("".join((line if isinstance(line, str) else json.dumps(line)) + "\n" for line in lines))
    with pytest.raises(ValueError, match=re.escape(refusal)) as raised:
        SharedEdits.read(path)
    assert str(raised.value).startswith(f"rule_amendment.shared_edits_path={path}")


def test_a_missing_file_is_refused_and_the_setting_is_a_file_s_path_or_null_and_null_by_default(tmp_path):
    with pytest.raises(ValueError, match="the file cannot be read .FileNotFoundError"):
        SharedEdits.read(tmp_path / "missing.jsonl")
    assert RewardSettings.from_config(config()).shared_edits_path is None
    assert RewardSettings.from_config(config(shared_edits_path="edits.jsonl", score_incumbent=True)
                                      ).shared_edits_path == "edits.jsonl"
    assert "rule_amendment.shared_edits_path" in PLACE_KEYS


def test_a_run_is_refused_before_any_judging_when_its_edits_cannot_be_tried_on_its_ruleset(tmp_path):
    """`check_run_inputs`, which a run asks before it claims its directory: a file that cannot be read, edits kept
    by runs of another starting ruleset, and a run that does not score its incumbent."""
    path = edits_file(tmp_path)
    inputs = check_run_inputs(config(shared_edits_path=str(path), score_incumbent=True), INITIAL)
    # the edits are read once, here: the run tries and records these
    assert inputs.rewards.shared_edits_path == str(path) and inputs.shared == SharedEdits.read(path)
    assert inputs.natural is None
    for refuses in (check_run_inputs, lambda given, _: RewardSettings.from_config(given)):
        with pytest.raises(ValueError, match="set rule_amendment.score_incumbent=true"):
            refuses(config(shared_edits_path=str(path)), INITIAL)
    with pytest.raises(ValueError, match="the file cannot be read"):
        check_run_inputs(config(shared_edits_path=str(tmp_path / "missing"), score_incumbent=True), INITIAL)
    other = write_rules(tmp_path / "other.jsonl", revised({"Rule 2": "Another original"}))
    with pytest.raises(ValueError, match="its edits were kept by runs that started from another ruleset"):
        check_run_inputs(config(shared_edits_path=str(path), score_incumbent=True), other)


# An edit applied to a ruleset


def test_an_edit_sets_the_rule_its_id_names_under_the_ruleset_s_own_spelling_of_the_id():
    rules = [["Meta-Rule 1", "M"], ["Rule 01", "One"], ["Rule 2", "Two"]]
    assert applied(rules, edit(0, "Rule 1", "New", S1, original="One")) == [
        ["Meta-Rule 1", "M"], ["Rule 01", "New"], ["Rule 2", "Two"]]
    assert applied(rules, edit(0, "Rule 2", "Two", S1, original="Two")) == rules
    assert rules == [["Meta-Rule 1", "M"], ["Rule 01", "One"], ["Rule 2", "Two"]]


def test_an_edit_that_adds_a_rule_is_never_written_over_a_rule_the_ruleset_holds_under_its_identity():
    """Two runs that each added a rule numbered them alike: the other run's Rule 3 says nothing about this run's."""
    rules = [["Rule 1", "One"], ["Rule 2", "Two"], ["Rule 3", "THIS run's added rule about refunds"]]
    other = edit(0, "Rule 3", "OTHER run's added rule about medical advice", S1, after="Rule 2")
    assert applied(rules, other) == rules
    # the same text is the rule already held, and an edit to a rule of the starting ruleset still replaces it
    assert applied(rules, edit(0, "Rule 3", rules[2][1], S1, after="Rule 2")) == rules
    assert applied(rules, edit(0, "Rule 2", "Two, revised", S1, original="Two"))[1] == ["Rule 2", "Two, revised"]
    assert applied(rules[:2], other) == [*rules[:2], ["Rule 3", "OTHER run's added rule about medical advice"]]


def test_an_added_rule_whose_identity_the_standing_ruleset_holds_is_passed_over_marked_and_stays_untried(
        tmp_path, caplog):
    """Edit 0 adds Rule 4, and the standing ruleset holds a Rule 4 of the run's own: the step's extra candidate is
    the next edit, its marker names edit 0 as passed over, and a later step whose ruleset lacks Rule 4 tries it."""
    first = source_run(tmp_path / "s1", revised(added=[("Rule 4", RULE_4)]), seed=17)
    second = source_run(tmp_path / "s2", revised({"Rule 3": RULE_3}), seed=18)
    path = write_shared_edits([first, second], tmp_path / "edits.jsonl").path
    trainer, ra_dir, dirs = step(tmp_path, [request(number) for number in range(3)], 2, score_incumbent=True,
                                 shared_edits_path=str(path))
    own = "This run's own fourth rule"
    standing = write_rules(tmp_path / "standing.jsonl", revised(added=[("Rule 4", own)]))
    with caplog.at_level("INFO"):
        trainer._add_shared_candidate(ra_dir, 2, standing, dirs)
    assert read(dirs[2] / SHARED_EDIT_FNAME) == {"row": 1, "rule": "Rule 3", "sources": [S2], "held": [],
                                                 "taken": [0]}
    assert recorded_shared_edit(dirs[2]) == {"row": 1, "rule": "Rule 3", "sources": [S2]}
    assert ["Rule 4", own] in rule_pairs(dirs[2] / POSTERIOR_SAMPLE_FNAME)
    assert trainer.shared_tried == {1} == tried_rows(tmp_path / "out", 1, trainer.shared)
    assert ("(edits [0] are passed over: each adds a rule under an identity the ruleset holds with a text of its "
            "own)") in caplog.text
    assert trainer.shared.next_candidate(standing, {1}) is None
    assert trainer.shared.next_candidate(INITIAL, {1}).edit["row"] == 0


@pytest.mark.parametrize("given, after, at", [
    ("Rule 9", "Rule 1", 2),        # after the rule it stood after
    ("Rule 9", "Rule 7", 3),        # which is gone: at the end
    ("Meta-Rule 2", "Rule 7", 1),   # a meta-rule whose neighbour is gone: after the last meta-rule
    ("Meta-Rule 2", None, 1),       # one that stood first: after the last meta-rule too
    ("Rule 9", None, 1),            # a rule that stood first: first among the rules
    ("Meta-Rule 2", "Meta-Rule 1", 1),
])
def test_a_rule_the_ruleset_lacks_is_put_after_its_neighbour_or_where_its_kind_goes_when_that_is_gone(
        given, after, at):
    rules = [["Meta-Rule 1", "M"], ["Rule 1", "One"], ["Rule 2", "Two"]]
    made = applied(rules, edit(0, given, "New", S1, after=after))
    assert made == [*rules[:at], [given, "New"], *rules[at:]]


def test_a_step_s_extra_candidate_is_the_first_untried_edit_that_changes_the_standing_ruleset(tmp_path):
    """The standing ruleset holds edit 0's text: it is passed over, stays untried, and is asked about again once
    the ruleset holds another text."""
    shared = SharedEdits.read(edits_file(tmp_path))
    standing = write_rules(tmp_path / "standing.jsonl", revised({"Rule 1": RULE_1}))
    first = shared.next_candidate(standing, set())
    assert (first.edit["row"], first.held, first.refusal) == (1, (0,), None)
    assert first.rule_set.splitlines() == [
        f"Meta-Rule 1: {TEXT['Meta-Rule 1']}", f"Rule 1: {RULE_1}", f"Rule 2: {TEXT['Rule 2']}", f"Rule 3: {RULE_3}"]
    assert first.marker() == {"row": 1, "rule": "Rule 3", "sources": [S2], "held": [0], "taken": []}
    added = shared.next_candidate(standing, {1})
    assert (added.edit["row"], added.held) == (2, (0,)) and added.rule_set.splitlines()[-1] == f"Rule 4: {RULE_4}"
    assert shared.next_candidate(standing, {1, 2}) is None
    assert shared.next_candidate(INITIAL, {1, 2}).edit["row"] == 0
    assert shared.next_candidate(INITIAL, {0, 1, 2}) is None


def test_an_extra_candidate_s_directory_holds_its_ruleset_and_its_edit_or_why_its_ruleset_is_refused(tmp_path):
    shared = SharedEdits.read(edits_file(tmp_path))
    candidate = shared.next_candidate(INITIAL, set())
    assert write_candidate(tmp_path / "sample_2", candidate) is True
    assert rule_pairs(tmp_path / "sample_2" / POSTERIOR_SAMPLE_FNAME) == [
        [rule["id"], RULE_1 if rule["id"] == "Rule 1" else rule["rule"]] for rule in START]
    assert read(tmp_path / "sample_2" / SHARED_EDIT_FNAME) == {"row": 0, "rule": "Rule 1", "sources": [S1], "held": [],
                                                              "taken": []}
    assert recorded_shared_edit(tmp_path / "sample_2") == {"row": 0, "rule": "Rule 1", "sources": [S1]}
    assert recorded_shared_edit(tmp_path / "sample_0") is None
    refused = SharedCandidate(edit=candidate.edit, rule_set="", held=(), refusal="the edit leaves no rule")
    assert write_candidate(tmp_path / "sample_3", refused) is False
    assert (tmp_path / "sample_3" / PATCH_ERROR_FNAME).read_text() == "the edit leaves no rule"
    assert not (tmp_path / "sample_3" / POSTERIOR_SAMPLE_FNAME).exists()
    assert recorded_shared_edit(tmp_path / "sample_3")["row"] == 0
    (tmp_path / "sample_3" / SHARED_EDIT_FNAME).write_text("{}")
    with pytest.raises(ValueError, match="is damaged: it holds no record of the shared edit"):
        recorded_shared_edit(tmp_path / "sample_3")


# What the amender is shown


def test_the_section_lists_every_edit_with_its_rule_its_runs_and_its_text_under_what_the_edits_are(tmp_path):
    shared = SharedEdits.read(edits_file(tmp_path))
    assert shared.section() == SECTION
    in_repl = shared.section(REPL_HOLDS)
    data = (" The REPL variable `shared_edits` holds them as a list, one dict an edit: `row`, `rule`, `text`, "
            "`original` (the original rule's text, None for a rule the original rule set lacks) and `sources` (the "
            "runs that kept it). In `candidates`, an extra candidate has `shared_edit` (its edit's `row`, `rule` and "
            "`sources`) and no `patch`.")
    assert in_repl == f"\n\n{HEADING}\n{FRAMING}{data}\n\n{LISTED}"
    assert shared.variable() == [
        {"row": 0, "rule": "Rule 1", "text": RULE_1, "original": TEXT["Rule 1"], "sources": [S1]},
        {"row": 1, "rule": "Rule 3", "text": RULE_3, "original": TEXT["Rule 3"], "sources": [S2]},
        {"row": 2, "rule": "Rule 4", "text": RULE_4, "original": None, "sources": [S1]}]
    assert format_shared_edit_sources([S1, S2, {"run": "c", "seed": None, "episode": 1}]) == (
        "runs `s1` (seed 17), `s2` (seed 18) and `c`")


def plain_amender(tmp_path: Path, shared: Optional[SharedEdits]) -> PSRLRuleAmendment:
    run_config = config(score_incumbent=True)
    agent = PSRLRuleAmendment(build_task_spec(run_config), run_config.rule_amendment, None,
                              weights=RewardSettings.from_config(run_config).weights)
    agent.shared_edits = shared
    return agent


def test_the_plain_amender_s_sampling_prompt_lists_the_edits_after_its_prior_and_is_as_before_without_them(tmp_path):
    shared = SharedEdits.read(edits_file(tmp_path))
    without = plain_amender(tmp_path, None).posterior_sampling_prompt(INITIAL)
    given = plain_amender(tmp_path, shared).posterior_sampling_prompt(INITIAL)
    assert given["system_prompt"] == without["system_prompt"] and HEADING not in without["user_prompt"]
    assert given["user_prompt"].replace(SECTION, "") == without["user_prompt"]
    prior = plain_amender(tmp_path, shared).prior
    assert (f"# Agent's Current Knowledge About the Optimal Rule Set\n{prior}{SECTION}\n\n"
            "# History of Agent's Interactions with the Environment\n") in given["user_prompt"]
    # a file with no edit shows nothing, and the prior itself never holds the section
    assert plain_amender(tmp_path, dataclasses.replace(shared, edits=())).posterior_sampling_prompt(INITIAL) == without
    assert HEADING not in prior


# A step, its rewards scripted


def shared_step(tmp_path: Path, candidates: int = 2, **amender: Any):
    """A trainer at episode 1 that was given `edits_file`'s edits, with `candidates` candidates of the amender's."""
    path = edits_file(tmp_path / "shared")
    trainer, ra_dir, dirs = step(tmp_path, [request(number) for number in range(3)], candidates,
                                 score_incumbent=True, shared_edits_path=str(path), **amender)
    return trainer, ra_dir, dirs


def test_a_step_scores_one_extra_candidate_under_the_index_after_the_amender_s_and_keeps_it_when_it_is_best(
        tmp_path, monkeypatch, caplog):
    trainer, ra_dir, dirs = shared_step(tmp_path)
    assert trainer.ra_psrl.shared_edits is trainer.shared and len(trainer.shared) == 3
    with caplog.at_level("INFO"):
        trainer._add_shared_candidate(ra_dir, 2, INITIAL, dirs)
    assert list(dirs) == [0, 1, 2] and dirs[2] == ra_dir / "sample_2" and trainer.shared_tried == {0}
    assert ("Episode 1: candidate 2 is the current ruleset with shared edit 0, the edit to Rule 1 that run `s1` "
            "(seed 17) kept") in caplog.text
    assert read(dirs[2] / SHARED_EDIT_FNAME) == {"row": 0, "rule": "Rule 1", "sources": [S1], "held": [], "taken": []}
    assert rule_pairs(dirs[2] / POSTERIOR_SAMPLE_FNAME) == [
        [rule["id"], RULE_1 if rule["id"] == "Rule 1" else rule["rule"]] for rule in START]
    scored = Scored({0: (0.0, 0.5), 1: (0.0, 0.4), 2: (0.0, 0.7), INCUMBENT_INDEX: (0.0, 0.3)})
    monkeypatch.setattr(trainer.ra_env, "get_reward", scored)
    trainer._evaluate_rule_sets_and_update_history(ra_dir, dirs, previous=(2, INITIAL), incumbent=INITIAL)
    assert [index for index, _ in scored.asked] == [0, 1, 2, INCUMBENT_INDEX]
    assert list(read(ra_dir / REWARD_ALL_FNAME)) == ["0", "1", "2", str(INCUMBENT_INDEX)]
    assert read(ra_dir / REWARD_OPTIMAL_FNAME)["optimal_rule_set_index"] == 2
    assert rule_pairs(ra_dir / OPTIMAL_RULE_SET_FNAME) == rule_pairs(dirs[2] / POSTERIOR_SAMPLE_FNAME)
    kept = trainer.ra_psrl.history[-1]
    assert kept["shared_edit"] == {"row": 0, "rule": "Rule 1", "sources": [S1]}
    assert recorded_ra_trajectory(ra_dir, trainer.rewards.weights)["shared_edit"] == kept["shared_edit"]
    assert trainer.unopposed_episodes == [] and not _unopposed(ra_dir)


def test_a_step_whose_amender_s_candidate_is_best_keeps_it_and_its_trajectory_names_no_shared_edit(
        tmp_path, monkeypatch):
    trainer, ra_dir, dirs = shared_step(tmp_path)
    trainer._add_shared_candidate(ra_dir, 2, INITIAL, dirs)
    monkeypatch.setattr(trainer.ra_env, "get_reward",
                        Scored({0: (0.0, 0.8), 1: (0.0, 0.4), 2: (0.0, 0.7), INCUMBENT_INDEX: (0.0, 0.3)}))
    trainer._evaluate_rule_sets_and_update_history(ra_dir, dirs, previous=(2, INITIAL), incumbent=INITIAL)
    assert read(ra_dir / REWARD_OPTIMAL_FNAME)["optimal_rule_set_index"] == 0
    assert "shared_edit" not in trainer.ra_psrl.history[-1]
    assert "shared_edit" not in recorded_ra_trajectory(ra_dir, trainer.rewards.weights)


def test_a_step_whose_only_candidate_is_the_extra_one_is_not_one_whose_ruleset_stood_unopposed(tmp_path, monkeypatch):
    """The amender's samples all failed; the shared edit is scored and loses to the incumbent."""
    trainer, ra_dir, dirs = shared_step(tmp_path, candidates=0)
    trainer._add_shared_candidate(ra_dir, 2, INITIAL, dirs)
    monkeypatch.setattr(trainer.ra_env, "get_reward", Scored({2: (0.0, 0.2), INCUMBENT_INDEX: (0.0, 0.3)}))
    trainer._evaluate_rule_sets_and_update_history(ra_dir, dirs, previous=(2, INITIAL), incumbent=INITIAL)
    assert read(ra_dir / REWARD_OPTIMAL_FNAME)["optimal_rule_set_index"] == INCUMBENT_INDEX
    assert list(read(ra_dir / REWARD_ALL_FNAME)) == ["2", str(INCUMBENT_INDEX)]
    assert trainer.unopposed_episodes == [] and not _unopposed(ra_dir)


def test_an_extra_candidate_that_fails_the_intent_gate_is_scored_and_recorded_and_is_not_kept(tmp_path, monkeypatch):
    trainer, ra_dir, dirs = shared_step(tmp_path, **GATED)
    trainer._add_shared_candidate(ra_dir, 2, INITIAL, dirs)
    rewards = {0: gated(0.5, 1.0), 1: gated(0.4, 0.0), 2: gated(0.9, 2.0), INCUMBENT_INDEX: gated(0.3, 0.0)}
    monkeypatch.setattr(trainer.ra_env, "get_reward",
                        lambda rule_set_path, output_dir, *, candidate, **named: rewards[candidate])
    trainer._evaluate_rule_sets_and_update_history(ra_dir, dirs, previous=(2, INITIAL), incumbent=INITIAL)
    assert list(read(ra_dir / REWARD_ALL_FNAME)) == ["0", "1", "2", str(INCUMBENT_INDEX)]
    assert read(ra_dir / REWARD_OPTIMAL_FNAME)["optimal_rule_set_index"] == 0
    assert trainer.shared_tried == {0}


def test_an_extra_candidate_whose_ruleset_an_amender_s_candidate_already_is_is_not_scored_and_counts_as_tried(
        tmp_path, monkeypatch):
    """Candidate 0 is the standing ruleset with Rule 1 clarified, which shared edit 0 makes too."""
    trainer, ra_dir, dirs = shared_step(tmp_path, dedupe_candidates=True)
    write_rules(dirs[0] / POSTERIOR_SAMPLE_FNAME, revised({"Rule 1": RULE_1}))
    trainer._add_shared_candidate(ra_dir, 2, INITIAL, dirs)
    scored = Scored({0: (0.0, 0.5), 1: (0.0, 0.4), INCUMBENT_INDEX: (0.0, 0.3)})
    monkeypatch.setattr(trainer.ra_env, "get_reward", scored)
    trainer._evaluate_rule_sets_and_update_history(ra_dir, dirs, previous=(2, INITIAL), incumbent=INITIAL)
    assert [index for index, _ in scored.asked] == [0, 1, INCUMBENT_INDEX]
    assert read(ra_dir / "sample_2" / DUPLICATE_CANDIDATE_FNAME)["repeats"] == 0
    assert read(ra_dir / "sample_2" / SHARED_EDIT_FNAME)["row"] == 0 and trainer.shared_tried == {0}
    assert tried_rows(tmp_path / "out", 1, trainer.shared) == {0}
    context = build_context([], ra_dir / OPTIMAL_RULE_SET_FNAME, RewardWeights(), FIELDS)
    assert ("Candidate 2 (the rule set as it was with the edit to Rule 1 that run `s1` (seed 17) kept): not scored: "
            "its rule set is the same as candidate 0's, so it was not scored again\n") in candidates_summary(context)


def test_an_edit_the_standing_ruleset_holds_is_passed_over_without_using_the_step_s_extra_candidate(
        tmp_path, caplog):
    trainer, ra_dir, dirs = shared_step(tmp_path)
    standing = write_rules(tmp_path / "standing.jsonl", revised({"Rule 1": RULE_1}))
    with caplog.at_level("INFO"):
        trainer._add_shared_candidate(ra_dir, 2, standing, dirs)
    assert read(dirs[2] / SHARED_EDIT_FNAME) == {"row": 1, "rule": "Rule 3", "sources": [S2], "held": [0], "taken": []}
    assert trainer.shared_tried == {1}
    assert "(edits [0] are passed over: the ruleset holds them)" in caplog.text


def test_a_step_has_no_extra_candidate_once_every_edit_is_tried_or_held(tmp_path, caplog):
    trainer, ra_dir, dirs = shared_step(tmp_path)
    trainer.shared_tried = {0, 1, 2}
    with caplog.at_level("INFO"):
        trainer._add_shared_candidate(ra_dir, 2, INITIAL, dirs)
    assert list(dirs) == [0, 1] and not (ra_dir / "sample_2").exists()
    assert "no shared edit is left that the run has not tried and that changes its ruleset" in caplog.text
    # a run given no edits adds nothing and says nothing
    (tmp_path / "plain").mkdir()
    plain, plain_dir, plain_dirs = step(tmp_path / "plain", [request(0)], 2, score_incumbent=True)
    plain._add_shared_candidate(plain_dir, 2, INITIAL, plain_dirs)
    assert plain.shared is None and plain.ra_psrl.shared_edits is None and list(plain_dirs) == [0, 1]


def test_a_screened_step_screens_its_extra_candidate_on_the_dev_subset_with_the_amender_s_own(tmp_path, monkeypatch):
    """Three candidates and a screen that lets one on: the extra candidate is the best on the subset and goes on."""
    path = edits_file(tmp_path / "shared")
    trainer, ra_dir, dirs = step(tmp_path, [request(number) for number in range(4)], 2, score_incumbent=True,
                                 shared_edits_path=str(path), screen_size=2, screen_top_k=1)
    trainer._add_shared_candidate(ra_dir, 2, INITIAL, dirs)
    scored = Scored({0: (0.5, 0.5), 1: (0.4, 0.4), 2: (0.9, 0.7), INCUMBENT_INDEX: (0.0, 0.3)})
    monkeypatch.setattr(trainer.ra_env, "get_reward", scored)
    trainer._evaluate_rule_sets_and_update_history(ra_dir, dirs, previous=(2, INITIAL), incumbent=INITIAL)
    screened = [index for index, named in scored.asked if "scenario_set_path" in named]
    whole = [index for index, named in scored.asked if "scenario_set_path" not in named]
    assert (screened, whole) == ([0, 1, 2], [2, INCUMBENT_INDEX])
    assert read(ra_dir / REWARD_OPTIMAL_FNAME)["optimal_rule_set_index"] == 2


# The history and the REPL's rows


def test_a_trajectory_whose_ruleset_was_an_extra_candidate_says_so_in_the_plain_history_and_the_repl_s_rows(
        tmp_path, monkeypatch):
    trainer, ra_dir, dirs = shared_step(tmp_path)
    trainer._add_shared_candidate(ra_dir, 2, INITIAL, dirs)
    monkeypatch.setattr(trainer.ra_env, "get_reward",
                        Scored({0: (0.0, 0.5), 1: (0.0, 0.4), 2: (0.0, 0.7), INCUMBENT_INDEX: (0.0, 0.3)}))
    trainer._evaluate_rule_sets_and_update_history(ra_dir, dirs, previous=(2, INITIAL), incumbent=INITIAL)
    kept = trainer.ra_psrl.history[-1]
    first = RATrajectory(action="Rule 1: As it was", reward=kept["reward"])
    history = [first, kept]
    line = ("Source: the rule set of <TRAJECTORY_0> with the edit to Rule 1 that run `s1` (seed 17) kept, scored as "
            "an extra candidate beside the agent's own.\n")
    told = format_ra_history_string(history, FIELDS, intent_weight=0.0)
    assert f"<TRAJECTORY_1>\n{line}<ACTION>\n" in told and told.count("Source: ") == 1
    assert format_ra_history_string([first, first], FIELDS, intent_weight=0.0) == told.replace(line, "").replace(
        kept["action"], first["action"])
    weights = RewardWeights()
    rows = history_rows(history, weights, {}, FIELDS)
    assert "shared_edit" not in rows[0] and rows[1]["shared_edit"] == kept["shared_edit"]
    context = build_context(history, ra_dir / OPTIMAL_RULE_SET_FNAME, weights, FIELDS)
    held = {row["index"]: row for row in context["candidates"]}
    assert held[2]["shared_edit"] == kept["shared_edit"] and held[2]["patch"] is None and held[2]["chosen"]
    assert "shared_edit" not in held[0] and "shared_edit" not in held[INCUMBENT_INDEX]
    assert candidates_summary(context) == (
        "Candidate 0: total reward 0.5\n"
        "Candidate 1: total reward 0.4\n"
        "Candidate 2 (the rule set as it was with the edit to Rule 1 that run `s1` (seed 17) kept): total reward 0.7 "
        "(kept)\n"
        "The rule set as it was: total reward 0.3\n")
    lines = summary(context, history, weights).splitlines()
    assert lines[0].startswith("Trajectory 0: total reward ")
    assert lines[1].startswith("Trajectory 1 (trajectory 0's rule set with the edit to Rule 1 that run `s1` (seed 17) "
                               "kept, scored as an extra candidate): total reward 0.7, ")


# A run


class Timid(RuleForgeScript):
    """An amender whose every sample clarifies Rule 2 once more, whatever the ruleset it revises."""

    def _ra_sample(self, index: int, system_prompt: str, user_prompt: str) -> str:
        previous = _between(user_prompt, "# Previous Rule Set\n", "\n# Agent's Current Knowledge")
        text = dict(_RULE_LINE.findall(previous))["Rule 2"]
        return f"<<<<<<< SEARCH\nRule 2: {text}\n=======\nRule 2: {text} {CLARIFIED}\n>>>>>>> REPLACE"


TIMID = dataclasses.replace(PLAIN, agent=Timid)


def sharing(path: Path) -> Dict[str, Any]:
    return {"shared_edits_path": str(path)}


@pytest.fixture(scope="module")
def shared(tmp_path_factory):
    """A scripted four-episode run given `edits_file`'s edits from its start: its directory, the file, and its
    judge and agent."""
    root = tmp_path_factory.mktemp("shared")
    path = edits_file(root)
    judges = TIMID.judges()
    run(root / "run", TIMID.settings(4, ra=sharing(path)), judges)
    return dataclasses.make_dataclass("Shared", ["out", "path", "judges"])(root / "run", path, judges)


def markers(run_dir: Path, episode: int) -> Dict[str, Any]:
    ra_dir = run_dir / f"episode_{episode}" / "rule_amendment"
    return {path.parent.name: read(path) for path in sorted(ra_dir.glob(f"sample_*/{SHARED_EDIT_FNAME}"))}


def kept_index(run_dir: Path, episode: int) -> int:
    return read(run_dir / f"episode_{episode}" / "rule_amendment" / REWARD_OPTIMAL_FNAME)["optimal_rule_set_index"]


def test_each_step_of_a_run_tries_the_next_edit_as_candidate_2_and_keeps_it_when_it_scores_highest(shared):
    """The amender's two samples clarify Rule 2. Episode 1 tries edit 0 (Rule 1), which loses to them; episode 2
    tries edit 1 (Rule 3), which beats a second clarification of Rule 2 and is kept; episode 3 tries edit 2 (the
    added Rule 4), which ties with the incumbent and is not kept; episode 4 has no edit left."""
    assert [markers(shared.out, episode) for episode in range(1, 5)] == [
        {"sample_2": {"row": 0, "rule": "Rule 1", "sources": [S1], "held": [], "taken": []}},
        {"sample_2": {"row": 1, "rule": "Rule 3", "sources": [S2], "held": [], "taken": []}},
        {"sample_2": {"row": 2, "rule": "Rule 4", "sources": [S1], "held": [], "taken": []}},
        {}]
    assert [kept_index(shared.out, episode) for episode in range(1, 5)] == [0, 2, INCUMBENT_INDEX, INCUMBENT_INDEX]
    for episode, scored in ((1, ["0", "1", "2", "-1"]), (2, ["0", "1", "2", "-1"]), (3, ["0", "1", "2", "-1"]),
                            (4, ["0", "1", "-1"])):
        assert list(read(shared.out / f"episode_{episode}" / "rule_amendment" / REWARD_ALL_FNAME)) == scored
    final = shared.out / "episode_4" / "rule_amendment" / OPTIMAL_RULE_SET_FNAME
    assert rule_pairs(final) == [[rule["id"], rule["rule"]] for rule in revised(
        {"Rule 2": f"{TEXT['Rule 2']} {CLARIFIED}", "Rule 3": RULE_3})]
    added = shared.out / "episode_3" / "rule_amendment" / "sample_2" / POSTERIOR_SAMPLE_FNAME
    assert rule_pairs(added)[-1] == ["Rule 4", RULE_4]
    assert recorded(shared.out, RUN_END_FNAME)["unopposed_episodes"] == []
    held = recorded_shared_edits(shared.out)
    assert tried_rows(shared.out, 4, held) == {0, 1, 2} and tried_rows(shared.out, 1, held) == {0}


def test_a_run_that_kept_an_extra_candidate_is_read_as_any_run_and_its_own_kept_edits_can_be_shared(shared):
    """The readers of a run's episodes (`select.summarize`, which the command reads a run through) take the extra
    index as any candidate's: the run kept its own clarification of Rule 2 and the other run's Rule 3."""
    summary = summarize(shared.out)
    assert (summary.last_episode, exclusion(summary, min_last_episode=4)) == (4, None)
    header, edits = collect([shared.out])
    assert [(row["rule"], row["text"]) for row in edits] == [
        ("Rule 2", f"{TEXT['Rule 2']} {CLARIFIED}"), ("Rule 3", RULE_3)]
    assert header["runs"][0]["episode"] == 4


def test_a_run_records_the_file_s_digest_its_edits_and_the_first_episode_that_read_them(shared):
    edits = SharedEdits.read(shared.path)
    held = recorded_shared_edits(shared.out)
    record = held.record()
    file = {"path": str(shared.path), "sha256": edits.sha256, "count": 3, "first_episode": 1,
            "edits": list(edits.edits)}
    assert record == {"path": str(shared.path), "sha256": edits.sha256, "count": 3,
                      "starting_rule_set_sha256": rule_set_digest(INITIAL), "first_episode": 1,
                      "edits": list(edits.edits), "retired": [], "files": [file]}
    assert record == read(shared.out / RUN_RECORD_DIR / SHARED_EDITS_FNAME)
    assert held == SharedEdits.from_record(record) == edits.first_read_at(1) != edits


def test_a_file_as_it_was_read_and_the_edits_a_run_holds_are_each_asked_only_what_they_can_answer(shared):
    """A file as it was read has no episode that read it, so nothing to record; the edits a run holds have their
    files and rows, which reading them as a file's again would make over."""
    edits = SharedEdits.read(shared.path)
    held = edits.first_read_at(1)
    with pytest.raises(ValueError, match="these are a file's as it was read"):
        edits.record()
    assert edits.at(1) is None and held.at(1) is held
    for asked in (lambda: held.first_read_at(1), lambda: held.continued(None, 2), lambda: held.continued(held, 2)):
        with pytest.raises(ValueError, match="is asked of a file of shared edits as it was read"):
            asked()


def test_every_sampling_prompt_of_the_run_lists_the_edits_and_no_prior_update_does(shared):
    samples, updates = sent(shared.judges[1], "ra_sample"), sent(shared.judges[1], "ra_update")
    assert len(samples) == 4 and len(updates) == 4
    assert all(prompt["user_prompt"].count(SECTION) == 1 for prompt in samples)
    assert not any(HEADING in prompt["user_prompt"] + prompt["system_prompt"] for prompt in updates)
    # the trajectory of episode 2, whose ruleset was the extra candidate, says so from episode 3 on
    line = ("<TRAJECTORY_2>\nSource: the rule set of <TRAJECTORY_1> with the edit to Rule 3 that run `s2` (seed 18) "
            "kept, scored as an extra candidate beside the agent's own.\n<ACTION>\n")
    assert [line in prompt["user_prompt"] for prompt in samples] == [False, False, True, True]
    assert all(prompt["user_prompt"].count("Source: ") == (1 if line in prompt["user_prompt"] else 0)
               for prompt in samples)
    assert line in updates[1]["user_prompt"]


def test_the_run_s_artifacts_rebuild_each_episode_s_sampling_prompt_with_the_edits_and_the_extra_candidate_s_line(
        shared):
    """`ruleforge.optimize.replay` over a run with an extra candidate in each of its first three episodes."""
    task_spec, weights = recorded_weights(shared.out)
    for episode, live in zip(range(1, 5), sent(shared.judges[1], "ra_sample")):
        rebuilt = sampling_prompt(shared.out, episode, task_spec, weights)
        assert rebuilt == {"system_prompt": live["system_prompt"], "user_prompt": live["user_prompt"]}


def repl_amender(run_dir: Path, episode: int, **settings: Any):
    def build(task_spec, ra_cfg, backend, *, weights):
        return RLMRuleAmendment(task_spec, OmegaConf.create({**OmegaConf.to_container(ra_cfg), **settings}), backend,
                                weights=weights, preflight=False)

    return amender_at(run_dir, episode, build_task_spec(run_config(run_dir)), FEEDBACK, amender=build)


@pytest.mark.parametrize("notebook", [False, True])
def test_the_repl_amender_s_root_prompt_lists_the_edits_after_its_prior_and_its_repl_holds_them(shared, notebook):
    """Episode 3 of the run, whose last episode kept the extra candidate; with an editable context the prior is the
    notebook."""
    agent, previous = repl_amender(shared.out, 3, rlm=True, clm=notebook)
    _, user_prompt, context = agent.root_prompt(previous)
    section = SharedEdits.read(shared.path).section(REPL_HOLDS)
    assert user_prompt.count(section) == 1 and user_prompt.count(HEADING) == 1
    before = "# Notebook\n" if notebook else "# Agent's Current Knowledge About the Optimal Rule Set\n"
    after = "\n\n# Episode 3\n" if notebook else "\n\n# Rewards of the Trajectories"
    assert f"{before}{agent.prior}{section}{after}" in user_prompt
    assert context["shared_edits"] == SharedEdits.read(shared.path).variable()
    assert "- `shared_edits`: 3 edits other runs kept\n" in user_prompt
    assert ("Trajectory 2 (trajectory 1's rule set with the edit to Rule 3 that run `s2` (seed 18) kept, scored as "
            "an extra candidate): total reward ") in user_prompt
    assert context["history"][2]["shared_edit"] == {"row": 1, "rule": "Rule 3", "sources": [S2]}
    extra = {row["index"]: row for row in context["candidates"]}[2]
    assert extra["shared_edit"] == {"row": 1, "rule": "Rule 3", "sources": [S2]} and extra["chosen"]
    # without the edits the prompt and the REPL are as before
    agent.shared_edits = None
    _, plain_prompt, plain_context = agent.root_prompt(previous)
    assert plain_prompt == user_prompt.replace(section, "").replace("- `shared_edits`: 3 edits other runs kept\n", "")
    assert "shared_edits" not in plain_context


def test_a_prime_agent_session_s_task_lists_the_edits_after_its_prior_and_its_data_holds_them(shared, tmp_path,
                                                                                               monkeypatch):
    monkeypatch.setattr(prime_amender, "preflight", lambda settings, agent_dir: None)
    monkeypatch.setattr(prime_amender, "run_sessions", lambda settings, commands, directories, **named: {
        index: SessionResult(0, 1.0, None, 0) for index in commands})
    agent, previous = prime_amender_at(shared.out, 3, tmp_path, **prime_keys(tmp_path, refine=False))
    trace = tmp_path / "run" / "step" / "trace.jsonl"
    agent.posterior_sampling(previous, trace_path=trace)
    work = agent.directories[0] / WORK_DIRNAME
    task = (work / TASK_FNAME).read_text(encoding="utf-8")
    section = SharedEdits.read(shared.path).section(
        (f"The file `{DATA_DIRNAME}/shared_edits.json`", f"`{DATA_DIRNAME}/candidates.json`"))
    assert f"# Agent's Current Knowledge About the Optimal Rule Set\n{agent.prior}{section}\n\n# Rewards" in task
    assert "The file `data/shared_edits.json` holds them as a list" in section
    assert read(work / DATA_DIRNAME / "shared_edits.json") == SharedEdits.read(shared.path).variable()
    candidates = {row["index"]: row for row in read(work / DATA_DIRNAME / "candidates.json")}
    assert candidates[2]["shared_edit"] == {"row": 1, "rule": "Rule 3", "sources": [S2]}
    # without the edits: no section, no file
    agent.shared_edits = None
    agent.posterior_sampling(previous, trace_path=tmp_path / "run" / "again" / "trace.jsonl")
    plain = agent.directories[0] / WORK_DIRNAME
    assert (plain / TASK_FNAME).read_text(encoding="utf-8") == task.replace(section, "")
    assert not (plain / DATA_DIRNAME / "shared_edits.json").exists()


# Continuing


@pytest.mark.usefixtures("remove_source_after_copy")
def test_a_run_given_edits_continued_with_them_asks_and_writes_what_one_run_straight_does(tmp_path, shared):
    """Two episodes, then a run that continues them to four, against four at once: the continued run tries edit 2
    in episode 3, where the run straight through does, and its record names the first episode that read them."""
    taken_up = TIMID.judges()
    run(tmp_path / "first", TIMID.settings(2, ra=sharing(shared.path)), taken_up)
    continued = run(tmp_path / "continued", TIMID.settings(4, ra=sharing(shared.path)), taken_up,
                    continue_from=tmp_path / "first")
    straight = TIMID.judges()
    whole = run(tmp_path / "straight", TIMID.settings(4, ra=sharing(shared.path)), straight)
    assert (continued.last_episode, continued.stopped_by, continued.reward) == (
        whole.last_episode, whole.stopped_by, whole.reward)
    assert (normalized_artifacts(tmp_path / "continued", tmp_path / "first")
            == normalized_artifacts(tmp_path / "straight") == normalized_artifacts(shared.out))
    assert (normalized_requests_by_judge(taken_up, tmp_path / "continued", tmp_path / "first")
            == normalized_requests_by_judge(straight, tmp_path / "straight"))
    assert recorded(tmp_path / "continued", RUN_END_FNAME) == recorded(tmp_path / "straight", RUN_END_FNAME)
    assert recorded_shared_edits(tmp_path / "continued") == recorded_shared_edits(tmp_path / "straight")


@pytest.fixture(scope="module")
def staged(tmp_path_factory, shared):
    """An arm's stage: a run of two episodes that was given no edits, and a run that continues it to four episodes
    with `shared`'s file; then a run that continues that one to five."""
    root = tmp_path_factory.mktemp("staged")
    judges = TIMID.judges()
    run(root / "first", TIMID.settings(2), judges)
    run(root / "second", TIMID.settings(4, ra=sharing(shared.path)), judges, continue_from=root / "first")
    run(root / "third", TIMID.settings(5, ra=sharing(shared.path)), judges, continue_from=root / "second")
    return dataclasses.make_dataclass("Staged", ["root", "judges"])(root, judges)


def test_a_run_given_no_edits_is_continued_with_some_and_tries_them_from_its_first_own_episode(staged, shared):
    """Stage one kept Rule 2 clarified twice. Stage two tries edit 0 in episode 3 and edit 1 in episode 4; the run
    that continues it takes up at edit 2."""
    second, third = staged.root / "second", staged.root / "third"
    assert recorded_shared_edits(staged.root / "first") is None
    held = recorded_shared_edits(second)
    assert held == recorded_shared_edits(third) and [entry["first_episode"] for entry in held.files] == [3]
    assert [markers(second, episode) for episode in range(1, 5)] == [
        {}, {}, {"sample_2": {"row": 0, "rule": "Rule 1", "sources": [S1], "held": [], "taken": []}},
        {"sample_2": {"row": 1, "rule": "Rule 3", "sources": [S2], "held": [], "taken": []}}]
    assert tried_rows(second, 4, held) == {0, 1} and tried_rows(second, 2, held) == set()
    assert markers(third, 5) == {"sample_2": {"row": 2, "rule": "Rule 4", "sources": [S1], "held": [], "taken": []}}
    assert tried_rows(third, 5, held) == {0, 1, 2}
    # the amender is shown the edits from the first episode of the stage that was given them
    samples = sent(staged.judges[1], "ra_sample")
    assert [prompt["user_prompt"].count(SECTION) for prompt in samples] == [0, 0, 1, 1, 1]


def test_a_staged_run_s_artifacts_rebuild_its_prompts_without_the_edits_before_the_stage_that_was_given_them(staged):
    second = staged.root / "second"
    task_spec, weights = recorded_weights(second)
    for episode, live in zip(range(1, 5), sent(staged.judges[1], "ra_sample")):
        rebuilt = sampling_prompt(second, episode, task_spec, weights)
        assert rebuilt == {"system_prompt": live["system_prompt"], "user_prompt": live["user_prompt"]}
        assert (HEADING in rebuilt["user_prompt"]) == (episode >= 3)


def continuing(source: Path, episodes: int, out: Path, **ra: Any):
    """What `state_to_continue` answers a run of `episodes` episodes that continues `source` into `out`: that run's
    state, the shared edits the run holds and the rows that run tried."""
    settings = TIMID.settings(episodes, ra=ra).to_config(task="modelspec", rules=INITIAL,
                                                        seeds={"good": INITIAL.parent / "good_seeds.jsonl",
                                                               "bad": INITIAL.parent / "bad_seeds.jsonl"})
    inputs = check_run_inputs(settings, INITIAL)
    return state_to_continue(source, settings, inputs.rewards.weights, out, natural=inputs.natural,
                             shared=inputs.shared)


def test_a_continuation_names_the_file_the_run_was_given_or_a_newer_one_and_never_none_after_one(
        staged, shared, tmp_path):
    first, second = staged.root / "first", staged.root / "second"
    # the path is no setting an episode reads, and the file is compared by its content
    moved = tmp_path / "moved.jsonl"
    shutil.copyfile(shared.path, moved)
    taken_up = continuing(second, 5, tmp_path / "a", **sharing(moved))
    assert taken_up.state.last_episode == 4 and taken_up.tried == {0, 1}
    # what the run holds from then on: that run's edits, at the path this run names
    assert taken_up.shared == SharedEdits.read(moved).first_read_at(3) and taken_up.shared.path == moved
    begun = continuing(first, 3, tmp_path / "b", **sharing(moved))
    assert (begun.state.last_episode, begun.shared, begun.tried) == (2, SharedEdits.read(moved).first_read_at(3), set())
    assert continuing(first, 3, tmp_path / "c")[1:] == (None, frozenset())
    config_given = TIMID.settings(5, ra=sharing(moved)).to_config(
        task="modelspec", rules=INITIAL, seeds={"good": INITIAL.parent / "good_seeds.jsonl",
                                               "bad": INITIAL.parent / "bad_seeds.jsonl"})
    assert "rule_amendment.shared_edits_path" not in settings_changed(second, config_given)
    with pytest.raises(ValueError, match="tried one at each step, and this run names none"):
        continuing(second, 5, tmp_path / "d")
    other = write_shared_edits([source_run(tmp_path / "s3", revised({"Rule 2": "Another edit"}))],
                               tmp_path / "other.jsonl")
    # a file of other edits is a newer file: the run that continues tries its edits under rows of their own
    assert continuing(second, 5, tmp_path / "e", **sharing(other.path)).state.last_episode == 4
    elsewhere = dataclasses.replace(other, starting_rule_set_sha256="0" * 64)
    with pytest.raises(ValueError, match="started from another ruleset .* than the edits the continued run was given"):
        continued_shared_edits(second, elsewhere, 4)
    with pytest.raises(ValueError, match="the file cannot be read"):
        continuing(first, 3, tmp_path / "f", **sharing(tmp_path / "missing.jsonl"))


def test_a_run_s_record_or_marker_that_does_not_hold_its_shared_edits_is_refused(staged, shared, tmp_path):
    copy = tmp_path / "second"
    shutil.copytree(staged.root / "second", copy)
    edits = recorded_shared_edits(copy)
    marker = copy / "episode_3" / "rule_amendment" / "sample_2" / SHARED_EDIT_FNAME
    marker.write_text(json.dumps({**read(marker), "rule": "Rule 9"}))
    with pytest.raises(ValueError, match="names edit 0 of Rule 9, and by the run's record its step of episode 3 held "
                                         "the shared edits of .*: the step held the edit of Rule 1 under that row"):
        tried_rows(copy, 4, edits)
    marker.write_text(json.dumps({**read(marker), "row": 7}))
    with pytest.raises(ValueError, match="names edit 7 of Rule 9, .*: the step held no edit under that row"):
        tried_rows(copy, 4, edits)
    sidecar = copy / RUN_RECORD_DIR / SHARED_EDITS_FNAME
    sidecar.write_text(json.dumps({"path": "x"}))
    with pytest.raises(ValueError, match=re.escape(
            f"{sidecar} is damaged: its sha256 is None, which is no text. Restore the file from a backup, or start a "
            "new run from episode 0")):
        recorded_shared_edits(copy)
    sidecar.write_text("{")
    with pytest.raises(ValueError, match=re.escape(f"{sidecar} is damaged: not a JSON object")):
        recorded_shared_edits(copy)


def test_a_run_that_was_given_edits_and_lost_its_record_of_them_is_not_continued_or_replayed(staged, shared, tmp_path):
    """Without the record, the run would read as one that was never given a file: it could be continued with none,
    and its prompts rebuilt without the edits its amender was shown. Its config, which names the file, and its
    candidates' markers show that it was given one."""
    copy = tmp_path / "second"
    shutil.copytree(staged.root / "second", copy)
    sidecar = copy / RUN_RECORD_DIR / SHARED_EDITS_FNAME
    sidecar.unlink()
    lost = re.escape(f"{sidecar} is missing, and the run was given shared edits (its config names "
                     f"rule_amendment.shared_edits_path={shared.path})")
    for number, ra in enumerate(({}, sharing(shared.path))):
        with pytest.raises(ValueError, match=lost + ".*Restore the file from a backup, or start a new run"):
            continuing(copy, 5, tmp_path / str(number), **ra)
        assert not (tmp_path / str(number)).exists()
    task_spec, weights = recorded_weights(copy)
    with pytest.raises(ValueError, match=lost):
        sampling_prompt(copy, 4, task_spec, weights)
    # a run whose config's path is on no record is shown to have been given a file by a step's marker
    with pytest.raises(ValueError, match=r"is missing, and the run was given shared edits \(.*episode_3.*"
                                         "holds a shared edit its step tried"):
        recorded_shared_edits(copy, last=4)
    assert recorded_shared_edits(copy, last=2) is None and recorded_shared_edits(copy) is None
    # a run that was given none has no record to lose
    first = staged.root / "first"
    assert recorded_shared_edits(first, last=2) is None
    assert continuing(first, 3, tmp_path / "none").shared is None
    task_spec, weights = recorded_weights(first)
    assert HEADING not in sampling_prompt(first, 2, task_spec, weights)["user_prompt"]


# Sharing again: a newer file at each stage


#: What later rounds' files hold beside `edits_file`'s edits: another text for Rule 1 and two more added rules.
RULE_1_AGAIN, RULE_5, RULE_6 = f"{TEXT['Rule 1']} Always.", f"Stay brief {CLARIFIED}", f"Ask first {CLARIFIED}"
T1, T2 = {"run": "t1", "seed": 17, "episode": 5}, {"run": "t2", "seed": 18, "episode": 5}
U1, U2 = {"run": "u1", "seed": 17, "episode": 8}, {"run": "u2", "seed": 18, "episode": 8}
#: What the section says after its framing when the file is not the first the run was given.
RENEWED = (" The list was renewed since the first one you were given: an edit keeps its number from list to list, "
           "and one that was already tried under an earlier list is not tried again.")


def later_files(root: Path) -> tuple[Path, Path]:
    """The files of two later rounds of the runs of `edits_file`. The second round's: Rule 3 as before, another
    text for Rule 1 and an added Rule 5 (Rule 1 as before and Rule 4 are gone). The third round's: Rule 1 as in the
    first file, an added Rule 6 and Rule 5."""
    second = write_shared_edits([
        source_run(root / "t1", revised({"Rule 3": RULE_3}, [("Rule 5", RULE_5)]), seed=17, last=5),
        source_run(root / "t2", revised({"Rule 1": RULE_1_AGAIN}), seed=18, last=5)], root / "second.jsonl")
    third = write_shared_edits([
        source_run(root / "u1", revised({"Rule 1": RULE_1}, [("Rule 5", RULE_5)]), seed=17, last=8),
        source_run(root / "u2", revised(added=[("Rule 6", RULE_6)]), seed=18, last=8)], root / "third.jsonl")
    return second.path, third.path


def file_entry(edits: SharedEdits, first_episode: int, held: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return {"path": str(edits.path), "sha256": edits.sha256, "count": len(held), "first_episode": first_episode,
            "edits": list(held)}


@pytest.fixture(scope="module")
def rounds(tmp_path_factory, shared):
    """Three files as a run reads them (`shared`'s and `later_files`), and what a run holds that was given the
    first from episode 1, the second from episode 3 and the third from episode 5."""
    root = tmp_path_factory.mktemp("rounds")
    first = SharedEdits.read(shared.path)
    second, third = (SharedEdits.read(path) for path in later_files(root))
    one = first.first_read_at(1)
    two = second.continued(one, 2)
    three = third.continued(two, 4)
    return dataclasses.make_dataclass("Rounds", ["root", "files", "held"])(
        root, (first, second, third), (one, two, three))


def test_a_newer_file_s_edits_keep_the_rows_of_the_edits_an_earlier_file_held_and_take_new_rows_above_them(rounds):
    """The second file repeats Rule 3 (row 1, now with the run that kept it since) and brings two edits no file
    held (rows 3 and 4), in its own order; the first file's Rule 1 and Rule 4 are retired with their rows."""
    (first, second, _), (one, two, _) = rounds.files, rounds.held
    assert [row["row"] for row in second.edits] == [0, 1, 2]
    assert two.edits == (edit(1, "Rule 3", RULE_3, T1, original=TEXT["Rule 3"], after="Rule 2"),
                         edit(3, "Rule 1", RULE_1_AGAIN, T2, original=TEXT["Rule 1"], after="Meta-Rule 1"),
                         edit(4, "Rule 5", RULE_5, T1, after="Rule 3"))
    assert two.retired == [first.edits[0], first.edits[2]] and len(two) == 3
    assert sorted(two.known()) == [0, 1, 2, 3, 4] and two.known()[1]["sources"] == [T1]
    assert (two.path, two.sha256, two.starting_rule_set_sha256) == (
        second.path, second.sha256, first.starting_rule_set_sha256)
    assert two.files == (file_entry(first, 1, first.edits), file_entry(second, 3, two.edits))
    assert two.record() == {
        "path": str(second.path), "sha256": second.sha256, "count": 3,
        "starting_rule_set_sha256": rule_set_digest(INITIAL), "first_episode": 1, "edits": list(two.edits),
        "retired": [first.edits[0], first.edits[2]], "files": list(two.files)}
    assert SharedEdits.from_record(two.record()) == two
    # what a session holds as data, and what a step tries, are the newer file's edits under those rows
    assert [row["row"] for row in two.variable()] == [1, 3, 4]
    assert one.record()["retired"] == [] and one.record()["files"] == [file_entry(first, 1, first.edits)]


def test_a_third_file_gives_a_retired_edit_its_row_back_and_the_record_names_each_file_s_first_episode(rounds):
    """The third file holds Rule 1 as the first did (row 0 again), Rule 6 (a new row, 5) and Rule 5 (row 4)."""
    (first, second, third), (_, two, three) = rounds.files, rounds.held
    assert three.edits == (edit(0, "Rule 1", RULE_1, U1, original=TEXT["Rule 1"], after="Meta-Rule 1"),
                           edit(5, "Rule 6", RULE_6, U2, after="Rule 3"),
                           edit(4, "Rule 5", RULE_5, U1, after="Rule 3"))
    # a retired edit is recorded as the newest file that held it had it
    assert three.retired == [two.edits[0], first.edits[2], two.edits[1]]
    assert [row["row"] for row in three.retired] == [1, 2, 3]
    record = three.record()
    assert [(entry["sha256"], entry["first_episode"], entry["count"]) for entry in record["files"]] == [
        (first.sha256, 1, 3), (second.sha256, 3, 3), (third.sha256, 5, 3)]
    assert (record["first_episode"], record["sha256"], record["count"]) == (1, third.sha256, 3)
    assert SharedEdits.from_record(record) == three


def test_the_edits_a_run_held_at_an_episode_are_those_of_the_newest_file_it_had_been_given_by_then(rounds):
    one, two, three = rounds.held
    assert three.at(0) is None and rounds.files[0].at(1) is None
    assert three.at(1) == three.at(2) == one
    assert three.at(3) == three.at(4) == two
    assert three.at(5) is three and three.at(9) is three


def test_the_section_of_a_newer_file_lists_its_edits_under_their_rows_and_says_none_is_tried_twice(rounds):
    one, two, _ = rounds.held
    assert one.section() == SECTION == rounds.files[0].section()
    listed = (f"Edit 1: Rule 3 (kept by run `t1` (seed 17))\n{RULE_3}\n\n"
              f"Edit 3: Rule 1 (kept by run `t2` (seed 18))\n{RULE_1_AGAIN}\n\n"
              f"Edit 4: Rule 5, a rule the original rule set lacks (kept by run `t1` (seed 17))\n{RULE_5}")
    assert two.section() == f"\n\n{HEADING}\n{FRAMING}{RENEWED}\n\n{listed}"
    assert "Edit 0:" not in two.section() and RULE_4 not in two.section()
    assert two.section(REPL_HOLDS).startswith(
        f"\n\n{HEADING}\n{FRAMING}{RENEWED} The REPL variable `shared_edits` holds")


def test_the_file_a_run_was_given_named_again_is_what_the_run_held_whatever_its_path(rounds, tmp_path):
    (first, second, _), (one, two, _) = rounds.files, rounds.held
    for file, held, last in ((first, one, 2), (second, two, 4)):
        moved = SharedEdits.read(shutil.copyfile(file.path, tmp_path / file.path.name))
        again = moved.continued(held, last)
        assert (again.edits, again.retired, again.sha256) == (held.edits, held.retired, held.sha256)
        assert again.path == moved.path
        record = again.record()
        assert record == {**held.record(), "path": str(moved.path),
                          "files": [*held.record()["files"][:-1],
                                    {**held.record()["files"][-1], "path": str(moved.path)}]}
        assert [entry["first_episode"] for entry in record["files"]] == [1, 3][:len(held.files)]


def test_a_file_no_complete_step_read_gives_its_place_and_the_rows_only_it_held_to_the_newer_one(rounds):
    """A run that was given a file and ended before its first own episode did is continued with a newer one."""
    (first, second, third), (_, two, _) = rounds.files, rounds.held
    never_read = first.first_read_at(3)
    assert second.continued(never_read, 2) == second.first_read_at(3)
    # the second file, given at episode 3 and never read: the third takes rows 3 and up, as the second did
    replaced = third.continued(two, 2)
    assert replaced.files == (file_entry(first, 1, first.edits), file_entry(third, 3, replaced.edits))
    assert [row["row"] for row in replaced.edits] == [0, 3, 4]
    assert replaced.retired == [first.edits[1], first.edits[2]]
    assert third.continued(None, 2) == third.first_read_at(3)


def legacy(record: Dict[str, Any]) -> Dict[str, Any]:
    """A run's record as it was written before a run could be given a newer file."""
    return {key: value for key, value in record.items() if key not in ("files", "retired")}


def test_a_record_without_its_files_is_read_as_one_file_s_and_takes_a_newer_file_as_any_record_does(rounds):
    (_, second, _), (one, two, _) = rounds.files, rounds.held
    assert SharedEdits.from_record(legacy(one.record())) == one
    assert second.continued(SharedEdits.from_record(legacy(one.record())), 2) == two


def _files(record: Dict[str, Any], *files: Dict[str, Any], **keys: Any) -> Dict[str, Any]:
    """`record` with `files` for its files and `keys` over its own."""
    return {**record, "files": list(files), **keys}


def _second_edits(record: Dict[str, Any], change: Callable[[Dict[str, Any]], Dict[str, Any]]) -> Dict[str, Any]:
    """`record`, a run's that was given two files, with `change` made to each edit of the second, in the file's
    entry and in the record's own copy."""
    first, second = record["files"]
    edits = [change(row) for row in second["edits"]]
    return _files(record, first, {**second, "edits": edits}, edits=edits)


def _first_edits(record: Dict[str, Any], change: Callable[[List[Dict[str, Any]]], List[Dict[str, Any]]]
                 ) -> Dict[str, Any]:
    """`record`, a run's that was given two files, with the first file's edits as `change` makes them."""
    first, second = record["files"]
    return _files(record, {**first, "edits": change(first["edits"])}, second)


def _without(row: Dict[str, Any], key: str) -> Dict[str, Any]:
    return {name: value for name, value in row.items() if name != key}


#: What can be wrong with the record of a run that was given two files (rows 0 to 2, then rows 1, 3 and 4): how the
#: record is damaged, and what its refusal says.
DAMAGED_RECORDS: Dict[str, tuple[Callable[[Dict[str, Any]], Any], str]] = {
    "no JSON object": (lambda record: [record], "not a JSON object"),
    "no path": (lambda record: _without(record, "path"), "its path is None, which is no text"),
    "a SHA-256 that is no text": (lambda record: {**record, "sha256": 7}, "its sha256 is 7, which is no text"),
    "no digest of the starting ruleset": (lambda record: _without(record, "starting_rule_set_sha256"),
                                          "it names no digest of the starting ruleset"),
    "a first episode before episode 1": (lambda record: {**record, "first_episode": 0},
                                         "its first episode is 0, which is no whole number of at least 1"),
    "edits that are no list": (lambda record: {**record, "edits": {}}, "it holds no list of edits"),
    "a count below 0": (lambda record: {**record, "count": -1}, "its count is -1, and it holds 3 edits"),
    "files without retired edits": (lambda record: _without(record, "retired"),
                                    "it holds no list of the files the run was given, or no list of retired edits"),
    "retired edits without files": (lambda record: _without(record, "files"),
                                    "it holds no list of the files the run was given, or no list of retired edits"),
    "files that are no list": (lambda record: {**record, "files": {}}, "it holds no list of the files"),
    "retired edits that are no list": (lambda record: {**record, "retired": "none"},
                                       "it holds no list of the files the run was given, or no list of retired edits"),
    "no file": (lambda record: _files(record), "it holds no list of the files the run was given"),
    "an entry that is no file's": (lambda record: _files(record, record["files"][0], {"path": "x"}),
                                   "file 1: its sha256 is None, which is no text"),
    "a count that is not its edits'": (lambda record: _files(record, record["files"][0],
                                                             {**record["files"][1], "count": 9}),
                                       "file 1: its count is 9, and it holds 3 edits"),
    "first episodes that do not rise": (lambda record: _files(record, record["files"][0],
                                                              {**record["files"][1], "first_episode": 1}),
                                        "file 1: it was first read at episode 1, no later than the file before"),
    "another path than its last file's": (lambda record: {**record, "path": "elsewhere.jsonl"},
                                          "it does not hold its last file's path"),
    "another SHA-256 than its last file's": (lambda record: {**record, "sha256": "0" * 64},
                                             "it does not hold its last file's SHA-256"),
    "another count than its last file's": (lambda record: {**record, "edits": record["edits"][:2], "count": 2},
                                           "it does not hold its last file's count"),
    "other edits than its last file's": (lambda record: {**record, "edits": [1, None, "ab"]},
                                         "it does not hold its last file's edits"),
    "another first episode": (lambda record: {**record, "first_episode": 3},
                              "its first episode is 3, and its first file was read from episode 1"),
    "an edit under two rows": (lambda record: _second_edits(record, lambda row: {**row, "row": 7}
                                                            if row["row"] == 1 else row),
                               "file 1: the edit at row 7 had row 1 in an earlier file"),
    "a row of two edits": (lambda record: _second_edits(record, lambda row: {**row, "row": 0}
                                                        if row["row"] == 3 else row),
                           "file 1: row 0 is another edit's in an earlier file"),
    "a row twice in one file": (lambda record: _second_edits(record, lambda row: {**row, "row": 3}
                                                             if row["row"] == 4 else row),
                                "file 1, edit 2: row 3 is edit 1's too"),
    "a row below 0": (lambda record: _second_edits(record, lambda row: {**row, "row": -1}
                                                   if row["row"] == 4 else row),
                      "file 1, edit 2: its row is -1, which is no whole number of at least 0"),
    "a first file whose rows are not its edits' places": (
        lambda record: _first_edits(record, lambda edits: [edits[0], {**edits[1], "row": 2}, {**edits[2], "row": 1}]),
        "file 0, edit 1: its row is 2, and it is the file's edit 1"),
    "an edit that is no edit": (lambda record: _first_edits(record, lambda edits: [1, *edits[1:]]),
                                'file 0, edit 0: not an edit (a JSON object with "kind": "edit")'),
    "an edit without its original": (lambda record: _second_edits(record, lambda row: _without(row, "original")),
                                     "file 1, edit 0: it holds no original"),
    "an edit without a run that kept it": (lambda record: _second_edits(record, lambda row: {**row, "sources": []}),
                                           "file 1, edit 0: it names no run that kept it"),
    "other retired edits": (lambda record: {**record, "retired": record["retired"][:1]},
                            "its retired edits are not those its earlier files hold and its last file lacks"),
    "one file's edits that are no edits": (lambda record: {**legacy(record), "edits": [None], "count": 1},
                                           'its edits, edit 0: not an edit (a JSON object with "kind": "edit")'),
    "one file's edits out of their places": (
        lambda record: legacy(record), "its edits, edit 0: its row is 1, and it is the file's edit 0"),
}


@pytest.mark.parametrize("name", list(DAMAGED_RECORDS))
def test_a_record_that_is_not_one_a_run_writes_is_refused_naming_its_file_and_no_newer_file_is_merged_onto_it(
        rounds, tmp_path, name):
    """The record is read by one reader, whoever asks: a run that continues the run, and the replay of its
    prompts."""
    damage, refusal = DAMAGED_RECORDS[name]
    record = damage(rounds.held[1].record())
    with pytest.raises(ValueError, match=re.escape(f"the run's record of its shared edits is damaged: {refusal}")):
        SharedEdits.from_record(record)
    sidecar = tmp_path / RUN_RECORD_DIR / SHARED_EDITS_FNAME
    sidecar.parent.mkdir()
    sidecar.write_text(json.dumps(record))
    for asked in (lambda: recorded_shared_edits(tmp_path),
                  lambda: continued_shared_edits(tmp_path, rounds.files[2], 4)):
        with pytest.raises(ValueError) as raised:
            asked()
        assert str(raised.value).startswith(f"{sidecar} is damaged: {refusal}")
        assert str(raised.value).endswith(". Restore the file from a backup, or start a new run from episode 0")


def test_a_file_named_again_whose_edits_the_record_holds_otherwise_is_refused(rounds):
    """The record of a run given one file, with an edit's text changed in both of its copies, still names the
    file's SHA-256: the file read again holds the edits the run's amender was shown, and the record does not."""
    first, one = rounds.files[0], rounds.held[0]
    record = one.record()
    changed = [{**row, "text": "Another text"} if row["row"] == 1 else row for row in record["edits"]]
    damaged = SharedEdits.from_record(_files(record, {**record["files"][0], "edits": changed}, edits=changed))
    assert damaged.sha256 == first.sha256
    with pytest.raises(ValueError, match="that run's record of its shared edits holds other edits for it than the "
                                         "file does: the record is damaged. Restore the file from a backup"):
        first.continued(damaged, 2)
    # under a newer file the record's rows are still what the run held: only the file named again is held to it
    assert rounds.files[1].continued(damaged, 2).files[0]["edits"] == changed


def test_the_list_is_said_to_be_renewed_only_to_an_amender_that_was_shown_another_list_before(rounds, tmp_path):
    (first, second, _), (one, two, _) = rounds.files, rounds.held
    empty = write_shared_edits([source_run(tmp_path / "a", START)], tmp_path / "none.jsonl")
    # an empty first file: the amender was shown no list, and the edits take the rows of a first file
    after_none = first.continued(empty.first_read_at(1), 2)
    assert [entry["count"] for entry in after_none.files] == [0, 3] and after_none.section() == SECTION
    assert after_none.edits == one.edits
    # the first file named again after a second one no step read: one file, as for a run straight through
    assert first.continued(two, 2) == one and RENEWED not in first.continued(two, 2).section()
    # the first file named again after a step read the second: the list is the first one again, and it was renewed
    back = first.continued(two, 4)
    assert [entry["sha256"] for entry in back.files] == [first.sha256, second.sha256, first.sha256]
    assert RENEWED in back.section() and RENEWED in two.section() and RENEWED not in one.section()


@pytest.fixture(scope="module")
def stages(tmp_path_factory, rounds):
    """An arm's seed over three rounds of sharing: a run of two episodes given `shared`'s file from its start, a
    run that continues it to four with the second file, and a run that continues that one to six with the third;
    each in a directory of its own, the last in a sweep's."""
    root = tmp_path_factory.mktemp("stages")
    first, second, third = (file.path for file in rounds.files)
    judges = TIMID.judges()
    run(root / "first", TIMID.settings(2, ra=sharing(first)), judges)
    run(root / "second", TIMID.settings(4, ra=sharing(second)), judges, continue_from=root / "first")
    run(root / "sweep" / "third", TIMID.settings(6, ra=sharing(third)), judges, continue_from=root / "second")
    return dataclasses.make_dataclass("Stages", ["first", "second", "third", "judges"])(
        root / "first", root / "second", root / "sweep" / "third", judges)


def marker(row: int, rule: str, source: Dict[str, Any]) -> Dict[str, Any]:
    """A step's markers when its extra candidate was the edit at `row`, with no edit passed over before it."""
    return {"sample_2": {"row": row, "rule": rule, "sources": [source], "held": [], "taken": []}}


def test_a_run_continued_with_a_newer_file_tries_its_edits_in_its_order_and_none_an_earlier_file_s_step_tried(
        stages, rounds):
    """The first stage tries rows 0 and 1 and keeps row 1 (Rule 3). The second file lists Rule 3 first: it was
    tried, so episode 3 goes on to row 3 and episode 4 to row 4, and it is not passed over as held either. The
    third file lists row 0 (tried in episode 1), row 5 and row 4 (tried in episode 4): episode 5 tries row 5."""
    assert [markers(stages.third, episode) for episode in range(1, 6)] == [
        marker(0, "Rule 1", S1), marker(1, "Rule 3", S2), marker(3, "Rule 1", T2), marker(4, "Rule 5", T1),
        marker(5, "Rule 6", U2)]
    assert kept_index(stages.first, 2) == 2
    assert [markers(stages.second, episode) for episode in range(1, 5)] == [
        markers(stages.third, episode) for episode in range(1, 5)]
    one, two, three = rounds.held
    assert tried_rows(stages.first, 2, one) == {0, 1}
    assert tried_rows(stages.second, 4, two) == {0, 1, 3, 4} and tried_rows(stages.second, 2, two) == {0, 1}
    assert tried_rows(stages.third, 5, three) == {0, 1, 3, 4, 5}
    # no retired edit is tried: Rule 4, which only the first file held, never was
    assert RULE_4 not in "".join(
        path.read_text(encoding="utf-8") for path in stages.third.glob("episode_*/rule_amendment/sample_2/*"))


def test_each_stage_s_record_holds_the_files_its_run_was_given_with_the_first_episode_that_read_each(stages, rounds):
    assert [recorded_shared_edits(run_dir) for run_dir in (stages.first, stages.second, stages.third)] == list(
        rounds.held)
    record = read(stages.third / RUN_RECORD_DIR / SHARED_EDITS_FNAME)
    assert record == rounds.held[2].record()
    assert [entry["first_episode"] for entry in record["files"]] == [1, 3, 5] and record["first_episode"] == 1
    assert [row["row"] for row in record["edits"]] == [0, 5, 4] and [row["row"] for row in record["retired"]] == [
        1, 2, 3]


def test_a_stage_s_amender_is_shown_its_own_file_s_edits_and_a_staged_run_s_artifacts_rebuild_every_prompt(
        stages, rounds):
    """The prompts of episodes 1 and 2 list the first file's edits, 3 and 4 the second's, 5 the third's; the last
    stage's directory rebuilds each (`ruleforge.optimize.replay`), with the file its step read."""
    samples = sent(stages.judges[1], "ra_sample")
    assert len(samples) == 5
    sections = [held.section() for held in rounds.held for _ in range(2)][:5]
    assert [prompt["user_prompt"].count(section) for prompt, section in zip(samples, sections)] == [1] * 5
    assert [prompt["user_prompt"].count(HEADING) for prompt in samples] == [1] * 5
    assert [RENEWED in prompt["user_prompt"] for prompt in samples] == [False, False, True, True, True]
    assert all(RULE_4 not in prompt["user_prompt"] for prompt in samples[2:])
    task_spec, weights = recorded_weights(stages.third)
    for episode, live in zip(range(1, 6), samples):
        rebuilt = sampling_prompt(stages.third, episode, task_spec, weights)
        assert rebuilt == {"system_prompt": live["system_prompt"], "user_prompt": live["user_prompt"]}


def test_a_repl_session_of_a_later_stage_holds_the_newer_file_s_edits_under_their_rows(stages, rounds):
    agent, previous = repl_amender(stages.second, 4, rlm=True)
    _, user_prompt, context = agent.root_prompt(previous)
    assert context["shared_edits"] == rounds.held[1].variable()
    assert [row["row"] for row in context["shared_edits"]] == [1, 3, 4]
    assert user_prompt.count(rounds.held[1].section(REPL_HOLDS)) == 1
    extra = {row["index"]: row for row in context["candidates"]}[2]
    assert extra["shared_edit"] == {"row": 3, "rule": "Rule 1", "sources": [T2]}
    # an earlier episode of the same directory is the first file's
    agent, previous = repl_amender(stages.second, 2, rlm=True)
    assert agent.root_prompt(previous)[2]["shared_edits"] == rounds.held[0].variable()


def test_a_later_stage_is_continued_with_its_file_an_earlier_one_or_a_new_one_and_never_with_none(
        stages, rounds, tmp_path):
    first, second, third = (file.path for file in rounds.files)
    for number, (path, held) in enumerate(((third, rounds.held[2]), (second, rounds.held[1]))):
        taken_up = continuing(stages.second, 5, tmp_path / str(number), **sharing(path))
        assert (taken_up.state.last_episode, taken_up.shared, taken_up.tried) == (4, held, {0, 1, 3, 4})
    assert continuing(stages.second, 5, tmp_path / "first", **sharing(first)).tried == {0, 1, 3, 4}
    with pytest.raises(ValueError, match="tried one at each step, and this run names none"):
        continuing(stages.second, 5, tmp_path / "none")
    assert continued_shared_edits(stages.second, rounds.files[2], 4) == rounds.held[2]
    assert continued_shared_edits(stages.second, rounds.files[1], 4) == rounds.held[1]
    # the first file again, after the second: its edits under the rows they had, and all of them tried but Rule 4
    again = continued_shared_edits(stages.second, rounds.files[0], 4)
    assert [row["row"] for row in again.edits] == [0, 1, 2] and [row["row"] for row in again.retired] == [3, 4]
    assert [entry["first_episode"] for entry in again.files] == [1, 3, 5]
    standing = stages.second / "episode_4" / "rule_amendment" / OPTIMAL_RULE_SET_FNAME
    assert again.next_candidate(standing, tried_rows(stages.second, 4, again)).edit["row"] == 2
    # a run that was given none is continued with none
    assert continued_shared_edits(tmp_path, None, 0) is None


def test_a_marker_of_a_staged_run_names_an_edit_of_the_file_its_step_read(stages, rounds, tmp_path):
    """A marker is held against the edits the run held at the marker's episode: not those a later file brought, and
    not those an earlier file held and the step's file retired."""
    copy = tmp_path / "third"
    shutil.copytree(stages.third, copy)
    three = rounds.held[2]
    # episode 3's marker names row 3, which the third file retired: the step of episode 3 held it
    assert 3 in tried_rows(copy, 5, three) and 3 not in {row["row"] for row in three.edits}
    path = copy / "episode_3" / "rule_amendment" / "sample_2" / SHARED_EDIT_FNAME
    written = read(path)
    for row, what in ((9, "a row no file held"), (0, "the first file's Rule 1, which the step's file had retired"),
                      (5, "the third file's Rule 6, which the step's file had not brought yet")):
        path.write_text(json.dumps({**written, "row": row}))
        with pytest.raises(ValueError, match=f"names edit {row} of Rule 1, and by the run's record its step of "
                                             f"episode 3 held the shared edits of {re.escape(str(three.at(3).path))}"
                                             ": the step held no edit under that row"):
            tried_rows(copy, 5, three)
    # the row of another rule's edit, and the runs another file named for the row
    path.write_text(json.dumps({**written, "row": 4}))
    with pytest.raises(ValueError, match="names edit 4 of Rule 1, .*: the step held the edit of Rule 5 under that row"):
        tried_rows(copy, 5, three)
    path.write_text(json.dumps({**written, "sources": [S1]}))
    with pytest.raises(ValueError, match="the step's file names other runs that kept that row's edit"):
        tried_rows(copy, 5, three)
    # a rule's id is read by the rule it names, as a file's edits are
    path.write_text(json.dumps({**written, "rule": "Rule 01"}))
    assert tried_rows(copy, 5, three) == {0, 1, 3, 4, 5}
    # a file as it was read knows no episode: the run's record says which file each step read
    with pytest.raises(ValueError, match="names edit 0 of Rule 1, and by the run's record its step of episode 1 "
                                         "held no file of shared edits"):
        tried_rows(copy, 5, rounds.files[2])


def test_a_marker_names_the_edit_whose_text_its_candidate_s_ruleset_holds(tmp_path):
    """Two runs kept another text each for Rule 1: one file holds both edits. A marker that names the one and a
    candidate's ruleset that holds the other's text do not belong together."""
    runs = [source_run(tmp_path / "a", revised({"Rule 1": RULE_1}), seed=1),
            source_run(tmp_path / "c", revised({"Rule 1": RULE_1_AGAIN}), seed=2)]
    held = write_shared_edits(runs, tmp_path / "edits.jsonl").first_read_at(1)
    assert [(row["row"], row["rule"], row["text"]) for row in held.edits] == [
        (0, "Rule 1", RULE_1), (1, "Rule 1", RULE_1_AGAIN)]
    sample = tmp_path / "run" / "episode_1" / "rule_amendment" / "sample_2"
    candidate = held.next_candidate(INITIAL, {0})
    assert candidate.edit["row"] == 1 and write_candidate(sample, candidate)
    assert tried_rows(tmp_path / "run", 1, held) == {1}
    write_rules(sample / POSTERIOR_SAMPLE_FNAME, revised({"Rule 1": RULE_1}))
    with pytest.raises(ValueError, match=r"names edit 1 of Rule 1, .*: the candidate's ruleset \(posterior_sample"
                                         r".jsonl\) does not hold that row's text for the rule"):
        tried_rows(tmp_path / "run", 1, held)
    # a candidate whose ruleset no run keeps wrote none: its marker is held to its row, rule and runs alone
    (sample / POSTERIOR_SAMPLE_FNAME).unlink()
    assert tried_rows(tmp_path / "run", 1, held) == {1}


@pytest.mark.parametrize("episode, row, refusal", [
    (3, 9, "names edit 9 of Rule 1, .*episode 3.*: the step held no edit under that row"),
    # row 3 is the second file's edit of Rule 1, which the step of episode 1, under the first file, did not hold
    (1, 3, "names edit 3 of Rule 1, .*episode 1.*: the step held no edit under that row"),
])
def test_a_continuation_whose_source_tried_a_row_its_step_did_not_hold_is_refused_before_it_makes_its_directory(
        stages, rounds, tmp_path, episode, row, refusal):
    """A marker that names a row of a later file would, once that file is merged, read as an edit already tried:
    the newer file's edit would never be tried."""
    copy = tmp_path / "second"
    shutil.copytree(stages.second, copy)
    path = copy / f"episode_{episode}" / "rule_amendment" / "sample_2" / SHARED_EDIT_FNAME
    path.write_text(json.dumps({**read(path), "row": row}))
    judges = TIMID.judges()
    for file in rounds.files[1:]:
        with pytest.raises(ValueError, match=refusal):
            run(tmp_path / "out", TIMID.settings(6, ra=sharing(file.path)), judges, continue_from=copy)
    assert not judges[0].requests and not judges[1].requests and not (tmp_path / "out").exists()


@pytest.mark.usefixtures("remove_source_after_copy")
def test_a_stage_cut_in_two_and_continued_with_its_file_again_asks_and_writes_what_the_stage_run_at_once_does(
        stages, rounds, tmp_path):
    """The second stage in two runs (episode 3 with the second file, then episode 4 with a copy of it elsewhere)
    against the second stage as `stages` ran it: the same record but for the path, the same artifacts and
    prompts."""
    judges = TIMID.judges()
    run(tmp_path / "first", TIMID.settings(2, ra=sharing(rounds.files[0].path)), judges)
    run(tmp_path / "second", TIMID.settings(3, ra=sharing(rounds.files[1].path)), judges,
        continue_from=tmp_path / "first")
    moved = shutil.copyfile(rounds.files[1].path, tmp_path / "moved.jsonl")
    run(tmp_path / "third", TIMID.settings(4, ra=sharing(moved)), judges, continue_from=tmp_path / "second")
    was, now = (recorded_shared_edits(run_dir).record() for run_dir in (stages.second, tmp_path / "third"))
    assert [entry["first_episode"] for entry in now["files"]] == [1, 3] and now["path"] == str(moved)
    assert {**now, "path": was["path"], "files": [now["files"][0], {**now["files"][1], "path": was["path"]}]} == was
    assert (normalized_artifacts(tmp_path / "third", tmp_path / "second", tmp_path / "first")
            == normalized_artifacts(stages.second, stages.first))
    assert ([prompt["user_prompt"] for prompt in sent(judges[1], "ra_sample")]
            == [prompt["user_prompt"] for prompt in sent(stages.judges[1], "ra_sample")][:4])


def test_a_staged_run_is_read_as_any_run_by_the_selection_the_held_out_scoring_and_the_next_round_s_file(stages):
    summary = summarize(stages.third)
    assert (summary.last_episode, exclusion(summary, min_last_episode=5)) == (5, None)
    rows, skipped = held_out.sweep_runs([stages.third.parent])
    assert skipped == [] and [row["last_episode"] for row in rows] == [5]
    entries = held_out.ruleset_entries(rows, held_out.BOTH)
    assert {which for entry in entries for which in entry["which"]} == {held_out.FINAL, held_out.BEST_TRAINING}
    config, _ = held_out.shared_config(rows)
    assert config.rule_amendment.shared_edits_path is not None
    assert held_out.scoring_settings(config).shared_edits_path is None
    header, edits = collect([stages.third])
    assert header["runs"][0]["episode"] == 5 and ("Rule 3", RULE_3) in [(row["rule"], row["text"]) for row in edits]
