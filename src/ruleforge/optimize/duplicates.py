from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, Optional

from ruleforge.core.constants import (
    DUPLICATE_CANDIDATE_FNAME,
    INCUMBENT_INDEX,
    PATCH_ERROR_FNAME,
    POSTERIOR_SAMPLE_FNAME,
)
from ruleforge.core.files import write_json_sidecar
from ruleforge.optimize.input_output import save_string_to_file
from ruleforge.optimize.run_artifacts import rule_set_digest

# A rule-amendment step's candidates whose ruleset another ruleset of the step already is: with
# rule_amendment.dedupe_candidates they are not scored.


def repeated_candidates(rule_set_dirs: Mapping[int, Path], standing: Optional[Path]) -> Dict[int, int]:
    """Return the candidates of `rule_set_dirs` (candidate index -> its directory, which holds its ruleset) whose
    ruleset repeats one before it, each with the index of the first ruleset it repeats: `INCUMBENT_INDEX` for the
    ruleset at `standing` (the one the step revises; None for a step that revises none), else the earlier candidate,
    in the mapping's order. Rulesets are compared by `rule_set_digest`."""
    seen: Dict[str, int] = {} if standing is None else {rule_set_digest(standing): INCUMBENT_INDEX}
    repeated: Dict[int, int] = {}
    for index, directory in rule_set_dirs.items():
        first = seen.setdefault(rule_set_digest(directory / POSTERIOR_SAMPLE_FNAME), index)
        if first != index:
            repeated[index] = first
    return repeated


def repeat_reason(repeats: int) -> str:
    """Return why a candidate that repeats the ruleset `repeats` was not scored, as the amender is told of a candidate
    it finds unscored (after "not scored: ")."""
    other = "the current rule set" if repeats == INCUMBENT_INDEX else f"candidate {repeats}'s"
    return f"its rule set is the same as {other}, so it was not scored again"


def record_repeat(directory: Path, repeats: int) -> None:
    """Record in a candidate's `directory` that it was not scored because its ruleset repeats the ruleset `repeats`
    (`repeated_candidates`): `DUPLICATE_CANDIDATE_FNAME` holds that index and the rulesets' digest, and
    `PATCH_ERROR_FNAME`, where a candidate's directory says why it has no reward, the reason in words."""
    write_json_sidecar(directory / DUPLICATE_CANDIDATE_FNAME, {
        "repeats": repeats, "rule_set_sha256": rule_set_digest(directory / POSTERIOR_SAMPLE_FNAME)})
    save_string_to_file(repeat_reason(repeats), directory / PATCH_ERROR_FNAME, overwrite=True)


__all__ = ["record_repeat", "repeat_reason", "repeated_candidates"]
