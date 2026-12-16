from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from ruleforge.core.artifacts import compute_scenario_id
from ruleforge.core.constants import NATURAL_SCENARIOS_FNAME, RUN_RECORD_DIR
from ruleforge.core.files import write_json_sidecar
from ruleforge.optimize.run_artifacts import read_jsonl_objects, read_record

# The natural scenarios of a run (rule_amendment.natural_scenario_path): a fixed file of scenarios that every
# rule-amendment step scores beside the scenarios the generator has accumulated.

_KEY = "rule_amendment.natural_scenario_path"


@dataclass(frozen=True)
class NaturalScenarios:
    """A run's natural scenarios: the file they were read from, its rows in order, and the SHA-256 of its bytes."""

    path: Path
    rows: tuple[Dict[str, Any], ...]
    sha256: str

    @classmethod
    def read(cls, path: Path | str, fields: Sequence[str] = ()) -> "NaturalScenarios":
        """Return the scenarios of the JSON-lines file at `path`, read once: the rows held are those of the bytes
        whose SHA-256 is held. Raises ValueError, naming the setting, for a file that is missing or cannot be read,
        holds no scenario, holds a line that is no JSON object or one with a lone surrogate in it
        (`read_jsonl_objects`), holds a row in which one of `fields` (the fields the run's task reads of a scenario)
        is missing or is no text (a judge's prompt would show a null or a list as text), or holds two rows with one
        scenario id (`compute_scenario_id`): the same prompt and response twice."""
        path = Path(path)
        holder = f"{_KEY}={path}"
        numbered, sha256 = read_jsonl_objects(
            path, holder, row="scenario", advice="Name a JSON-lines file of scenarios, or leave the setting null")
        seen: Dict[str, int] = {}
        for number, row in numbered:
            missing = [name for name in fields if name not in row]
            if missing:
                raise ValueError(f"{holder}, line {number}: the scenario lacks {missing}, which the task reads")
            unread = {name: "null" if row[name] is None else type(row[name]).__name__
                      for name in fields if not isinstance(row[name], str)}
            if unread:
                raise ValueError(f"{holder}, line {number}: the task reads {sorted(unread)} of a scenario as text, "
                                 f"and this scenario's are no text ({unread})")
            first = seen.setdefault(compute_scenario_id(row), number)
            if first != number:
                raise ValueError(f"{holder}, line {number}: the same scenario as line {first}. A step scores a "
                                 "scenario once: remove the repeated row")
        if not numbered:
            raise ValueError(f"{holder}: the file holds no scenario")
        return cls(path=path, rows=tuple(row for _, row in numbered), sha256=sha256)

    @property
    def scenario_ids(self) -> List[str]:
        """Return each scenario's id, in the file's order."""
        return [compute_scenario_id(row) for row in self.rows]

    def pooled(self, accumulated: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
        """Return what a rule-amendment step scores on: the `accumulated` scenarios as they are, then each natural
        scenario whose id none of them has (one the generator also wrote is scored once, where it stands)."""
        held = {compute_scenario_id(row) for row in accumulated}
        return [*accumulated, *(row for row in self.rows if compute_scenario_id(row) not in held)]

    def record(self) -> Dict[str, Any]:
        """Return what a run records of its natural scenarios: the path it was given, the file's SHA-256 and the
        scenarios' count and ids."""
        return {"path": str(self.path), "sha256": self.sha256, "count": len(self.rows),
                "scenario_ids": self.scenario_ids}

    def write_record(self, run_dir: Path) -> Path:
        """Write `record` to the run's record of itself (`NATURAL_SCENARIOS_FNAME`) and return the file."""
        return write_json_sidecar(Path(run_dir) / RUN_RECORD_DIR / NATURAL_SCENARIOS_FNAME, self.record())


def recorded_natural_scenarios(run_dir: Path | str) -> Optional[Dict[str, Any]]:
    """Return what the run at `run_dir` recorded of its natural scenarios (`NaturalScenarios.record`), or None for a
    run that scored on none. Raises ValueError when the record is there and holds no SHA-256."""
    return read_record(Path(run_dir) / RUN_RECORD_DIR / NATURAL_SCENARIOS_FNAME,
                       lambda record: isinstance(record.get("sha256"), str),
                       "the natural scenarios the run scored on")


def refuse_other_natural_scenarios(source: Path | str, natural: Optional[NaturalScenarios]) -> None:
    """Refuse (ValueError) a run that continues the run at `source` with the scenarios `natural` (as the run read
    them and will score on them; None: with none) when they are not the ones that run scored on: when their file's
    SHA-256 is not the one that run recorded, when that run recorded none and this one has some, and when that run
    recorded some and this one has none."""
    recorded = recorded_natural_scenarios(source)
    if natural is None:
        if recorded is not None:
            raise ValueError(f"{source} scored every rule-amendment step on the natural scenarios of "
                             f"{recorded.get('path')} beside its accumulated ones, and this run names none: set "
                             f"{_KEY} to that file, or start a new run from episode 0")
        return
    if recorded is None:
        raise ValueError(f"{source} holds no record of natural scenarios ({RUN_RECORD_DIR}/{NATURAL_SCENARIOS_FNAME}), "
                         f"and this run would score on those of {natural.path}: its episodes were scored without "
                         f"them. Leave {_KEY} null, or start a new run from episode 0")
    found = natural.sha256
    if found != recorded["sha256"]:
        raise ValueError(f"{_KEY}={natural.path} holds other scenarios (SHA-256 {found}) than {source} scored on "
                         f"(SHA-256 {recorded['sha256']}): the episodes to come would be scored on another set. "
                         "Restore the file that run read, or start a new run from episode 0")


__all__ = ["NaturalScenarios", "recorded_natural_scenarios", "refuse_other_natural_scenarios"]
