from __future__ import annotations

import json
import logging
from pathlib import Path
from collections import Counter
from typing import Any, Dict, List, Mapping, Optional, Sequence

from ruleforge.core.artifacts import compute_scenario_id, write_text_atomically
from ruleforge.core.constants import (
    EVALUATIONS_FNAME,
    FULL_RULESET_KEY,
    JUDGED_SCENARIO_SET_FNAME,
    SKIPPED_SCENARIOS_FNAME,
)
from ruleforge.core.files import process_jsonl_file
from ruleforge.optimize.input_output import convert_numpy_to_jsonable, save_data_to_jsonl

logger = logging.getLogger(__name__)

#: What can run out on a scenario: a panel judge type's full-ruleset judgment, or the inconsistency term's.
PANEL, TERM = "panel", "inconsistency_term"
#: What the file of an exploration's own skips starts with.
EXPLORATION_PREFIX = "exploration_"
#: The agents whose panel or term judgments a skip can come from.
RULE_AMENDMENT, SCENARIO_GENERATION = "rule_amendment", "scenario_generation"


def panel_ran_out(output_dir: Path) -> Dict[str, List[str]]:
    """Return the scenarios of the panel's judgments in `output_dir` on which some judge type's full-ruleset judgment
    ran out, each with those judge types; none when the panel wrote nothing."""
    evaluations = Path(output_dir) / EVALUATIONS_FNAME
    if not evaluations.exists():
        return {}
    found: Dict[str, List[str]] = {}
    for record in process_jsonl_file(evaluations):
        for variants in record["evaluations"].values():
            unread = [judge_type for judge_type, judgment in variants[FULL_RULESET_KEY].items() if judgment is None]
            if unread:
                found[record["scenario_id"]] = unread
    return found


def write_skips(records: Sequence[Mapping[str, Any]], path: Path) -> None:
    """Write a run's skipped scenarios, a record a line, as a new file put in place: a run stopped as it writes
    leaves the file as it was, never the first of its lines."""
    write_text_atomically(path, "".join(json.dumps(record, ensure_ascii=False) + "\n"
                                        for record in convert_numpy_to_jsonable(list(records))))


def recorded_skips(run_dir: Path, last_episode: Optional[int] = None) -> Dict[str, Dict[str, Any]]:
    """Return the scenarios the run at `run_dir` skipped, each with its record, in the order it skipped them; with
    `last_episode`, those it skipped up to that episode; none for a run without the file. A line that is no record of
    a skip is refused (ValueError): a file cut off as it was written lists fewer scenarios than the run skipped."""
    path = Path(run_dir) / SKIPPED_SCENARIOS_FNAME
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    # by line feeds alone: a scenario's text may hold a character `splitlines` takes for the end of a line
    lines = text.removesuffix("\n").split("\n") if text else []
    found: Dict[str, Dict[str, Any]] = {}
    for number, line in enumerate(lines, start=1):
        try:
            record = json.loads(line)
            scenario_id, episode = record["scenario_id"], record["episode"]
        except (ValueError, KeyError, TypeError):
            raise ValueError(f"{path}, line {number}: not the record of a skipped scenario (the file was cut off as "
                             "it was written, or changed since). Restore the file from a backup, or start a new run "
                             "from episode 0") from None
        if not isinstance(scenario_id, str) or not isinstance(episode, int) or isinstance(episode, bool):
            raise ValueError(f"{path}, line {number}: a skipped scenario's record holds its id and its episode. "
                             "Restore the file from a backup, or start a new run from episode 0")
        if last_episode is None or episode <= last_episode:
            found[scenario_id] = record
    return found


class ScenarioSkips:
    """The scenarios a run stops judging, in both agents' panels and the term, once a full-ruleset judgment of theirs
    ran out in either agent's judging; the run's skipped_scenarios.jsonl lists each with when, where and why."""

    def __init__(self, run_dir: Path) -> None:
        self.path = Path(run_dir) / SKIPPED_SCENARIOS_FNAME
        self.skipped: Dict[str, Dict[str, Any]] = {}
        #: The scenarios an exploration's skips started with (`local`), which its file leaves out.
        self.inherited: frozenset[str] = frozenset()

    def local(self, directory: Path) -> "ScenarioSkips":
        """Return skips of their own that start as these: a scenario added to them is recorded under `directory`, in
        `EXPLORATION_PREFIX` and the run's file name, and never reaches these."""
        own = ScenarioSkips(directory)
        own.path = Path(directory) / f"{EXPLORATION_PREFIX}{SKIPPED_SCENARIOS_FNAME}"
        own.skipped = dict(self.skipped)
        own.inherited = frozenset(self.skipped)
        return own

    def judged_set(self, scenario_set_path: Path, output_dir: Path, judged_before: Sequence[str] = ()) -> Path:
        """Return the scenarios to judge: `scenario_set_path` when it holds no skipped scenario, else the rest of it,
        written to `output_dir` beside the records of those skipped. `judged_before` holds the ids of the set's first
        scenarios, which the sample judged before: a skipped one among them stays, once per time it was judged, and
        is compared without it as any other (`compared`); a later occurrence of it is left out."""
        rows = list(process_jsonl_file(scenario_set_path))
        ids = [compute_scenario_id(row) for row in rows]
        judged_times = Counter(judged_before)
        kept, skipped = [], []
        for row, scenario_id in zip(rows, ids):
            if scenario_id not in self.skipped:
                kept.append(row)
            elif judged_times[scenario_id] > 0:
                judged_times[scenario_id] -= 1
                kept.append(row)
            else:
                skipped.append(self.skipped[scenario_id])
        if not skipped:
            return scenario_set_path
        save_data_to_jsonl(skipped, output_dir / SKIPPED_SCENARIOS_FNAME)
        judged = output_dir / JUDGED_SCENARIO_SET_FNAME
        save_data_to_jsonl(kept, judged)
        logger.info("Skipping %d of %d scenarios: a full-ruleset judgment of theirs ran out before", len(skipped),
                    len(rows))
        return judged

    def record(self, found: Mapping[str, Dict[str, Any]]) -> None:
        """Skip from now on the scenarios of `found` (scenario id -> its record), and write the file again."""
        self.skipped.update(found)
        self._save()

    def restore(self, before: Mapping[str, Dict[str, Any]]) -> None:
        """Skip what `before` holds (a copy of `skipped` taken earlier) and nothing since; the file is written again
        when that leaves a scenario out."""
        if self.skipped.keys() == before.keys():
            return
        self.skipped = dict(before)
        self._save()

    def take_up(self, recorded: Mapping[str, Dict[str, Any]]) -> None:
        """Skip from now on the scenarios of `recorded` (scenario id -> its record) without writing the list again:
        the file holds them already. A run that continues another starts with that run's skips, copied with its
        episodes."""
        self.skipped.update(recorded)

    def _save(self) -> None:
        write_skips([record for scenario_id, record in self.skipped.items() if scenario_id not in self.inherited],
                    self.path)

    def kept(self, experiences: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Return `experiences` (each with its "scenario") less those of the scenarios the run skips."""
        return [item for item in experiences if compute_scenario_id(item["scenario"]) not in self.skipped]

    def add(self, judged_set: Path, output_dir: Path, term: Mapping[str, str], *, episode: int, agent: str,
            sample: int) -> None:
        """Skip from now on each scenario of `judged_set` on which a full-ruleset judgment ran out: a panel judge
        type's, as the panel's judgments in `output_dir` (the sample's directory: `sample_<sample>`, or `incumbent/` for
        sample -1) hold them, or the term's (`term`: scenario id -> why)."""
        panel = panel_ran_out(output_dir)
        found = {}
        for row in process_jsonl_file(judged_set):
            scenario_id = compute_scenario_id(row)
            ran_out = {name: why[scenario_id] for name, why in ((PANEL, panel), (TERM, term)) if scenario_id in why}
            if ran_out:
                found[scenario_id] = {"scenario_id": scenario_id, "episode": episode, "agent": agent,
                                      "sample": sample, "ran_out": ran_out, "scenario": row}
        if not found:
            return
        self.record(found)
        logger.warning("Episode %d, %s sample %d: %d scenarios ran out of full-ruleset judgments and are not judged "
                       "again (%s)", episode, agent, sample, len(found),
                       "; ".join(f"{scenario_id[:12]}: {', '.join(record['ran_out'])}"
                                 for scenario_id, record in found.items()))


__all__ = ["EXPLORATION_PREFIX", "PANEL", "RULE_AMENDMENT", "SCENARIO_GENERATION", "TERM", "ScenarioSkips",
           "panel_ran_out", "recorded_skips", "write_skips"]
