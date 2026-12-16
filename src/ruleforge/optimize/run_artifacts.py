from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from omegaconf import DictConfig, OmegaConf

from ruleforge.core.constants import (
    CONTINUED_FROM_FNAME,
    INCONSISTENCY_FNAME,
    INCUMBENT_DIRNAME,
    INCUMBENT_INDEX,
    OPTIMAL_RULE_SET_FNAME,
    POSTERIOR_SAMPLE_FNAME,
    RESCORED_REWARD_FNAME,
    REWARD_ALL_FNAME,
    REWARD_OPTIMAL_FNAME,
    RUN_CONFIG_FNAME,
    RUN_RECORD_DIR,
    RUN_RECORD_FNAME,
    SHARED_EDIT_FNAME,
)
from ruleforge.core.digests import canonical_digest
from ruleforge.core.files import process_jsonl_file
from ruleforge.optimize.metrics.inconsistency import inconsistency_feedback
from ruleforge.rulesets.rules import build_rule_set_string_from_file, parse_rule_set_text
from ruleforge.rulesets.variants import build_rule_variants
from ruleforge.tasks.history import InconsistencyFeedback, RATrajectory, RewardWeights, SGTrajectory, SharedEdit

# What a run's directories hold, read back: the replay tool, the REPL amender, the ranking of finished runs and a run
# that continues another all read them. The files a run is given beside its rules and seeds (its natural scenarios,
# the edits other runs kept) are read here too, by one reader.


_INTERPOLATION_OPEN_RE = re.compile(r"(\\*)\$\{")


def read_json(path: Path) -> Any:
    """Return the JSON value in the file at `path` (every file a run writes holds an object). Raises OSError when
    the file is missing or cannot be read, and ValueError when it holds no JSON."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_record(path: Path, holds: Callable[[Dict[str, Any]], bool], what: str) -> Optional[Dict[str, Any]]:
    """Return the JSON object a run wrote at `path`, or None when there is no file there. Raises ValueError, as for
    a damaged run, when the file holds no JSON, another JSON value or an object that `holds` turns away; `what` says
    what the file records. Any other error of reading it (a file that may not be read) is raised as it is."""
    try:
        record = read_json(path)
    except (FileNotFoundError, NotADirectoryError):
        return None
    except ValueError:
        record = None
    if not isinstance(record, dict) or not holds(record):
        raise ValueError(f"{path} is damaged: it holds no record of {what}. Restore the file from a backup, or start "
                         "a new run from episode 0")
    return record


def read_jsonl_objects(path: Path | str, holder: str, *, row: str, advice: str
                       ) -> Tuple[List[Tuple[int, Dict[str, Any]]], str]:
    """Return the rows of the JSON-lines file at `path` that a run is given, each with the number of its line (a
    blank line is passed over), and the SHA-256 of the file's bytes. The file is read once, so the rows returned are
    the rows of the bytes that were hashed. Raises ValueError, starting with `holder` (the setting and its path),
    for a file that is missing or cannot be read (the message ends with `advice`), a line that is no JSON object
    (`row` names what every row is), and a row with a lone surrogate in it, which no file of a run is written with."""
    try:
        data = Path(path).read_bytes()
        text = data.decode("utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise ValueError(f"{holder}: the file cannot be read ({type(error).__name__}: {error}). {advice}") from error
    rows: List[Tuple[int, Dict[str, Any]]] = []
    for number, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        try:
            found = json.loads(line)
        except ValueError:
            found = None
        if not isinstance(found, dict):
            raise ValueError(f"{holder}, line {number}: not a JSON object, which every {row} is")
        try:
            json.dumps(found, ensure_ascii=False).encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError(f"{holder}, line {number}: the {row} holds a lone surrogate, which no file of the run "
                             "can be written with") from None
        rows.append((number, found))
    return rows, hashlib.sha256(data).hexdigest()


def _as_written(value: Any) -> Any:
    """Return resolved config data with each `${` in its text escaped (`\\${`, and the backslashes before it
    doubled), in the strings of its lists and mappings too: OmegaConf would otherwise read one as an interpolation.
    Text that is exactly `???` is not escaped, and OmegaConf reads it as a missing value."""
    if isinstance(value, str):
        return _INTERPOLATION_OPEN_RE.sub(lambda found: found.group(1) * 2 + "\\${", value)
    if isinstance(value, dict):
        return {key: _as_written(item) for key, item in value.items()}
    return [_as_written(item) for item in value] if isinstance(value, list) else value


def run_config(run_dir: Path) -> DictConfig:
    """Return the config a run was composed with, from the first of these the run holds: `.hydra/config.yaml`, as
    Hydra saves it by default; `RUN_CONFIG_FNAME` beside the run's record, which the Hydra program keeps (a run whose
    `hydra.output_subdir` is null or elsewhere has no other) and whose values are resolved and read back as they
    are; the config in `RUN_RECORD_FNAME`. An error of reading the first that is there is raised as it is, and the
    next is not tried."""
    hydra = Path(run_dir) / ".hydra" / "config.yaml"
    if hydra.is_file():
        return OmegaConf.load(hydra)
    kept = Path(run_dir) / RUN_RECORD_DIR / RUN_CONFIG_FNAME
    if kept.is_file():
        return OmegaConf.create(_as_written(read_json(kept)))
    return OmegaConf.create(read_json(Path(run_dir) / RUN_RECORD_DIR / RUN_RECORD_FNAME)["config"])


def unfinished_copy(run_dir: Path) -> Optional[str]:
    """Return why the episodes in `run_dir` cannot be read as a run's: the run there continues another
    (`ruleforge.optimize.continuation`) and did not finish copying that run's episodes, some of which may look whole
    and not be. None for a run that copied them all, and for one that continues none."""
    record_dir = Path(run_dir) / RUN_RECORD_DIR
    try:
        declared = read_json(record_dir / RUN_RECORD_FNAME).get("continued_from")
    except (FileNotFoundError, NotADirectoryError, ValueError, AttributeError):
        declared = None
    try:
        copy = read_json(record_dir / CONTINUED_FROM_FNAME)
    except (FileNotFoundError, NotADirectoryError):
        return None if declared is None else f"continues {declared} and copied none of its episodes"
    except ValueError:
        copy = None
    if isinstance(copy, dict) and copy.get("copied") is True:
        return None
    source = copy.get("run") if isinstance(copy, dict) else declared
    return f"continues {source} and did not finish copying its episodes"


def rule_pairs(path: Path | str) -> List[List[str]]:
    """Return the id and text of each rule the ruleset file at `path` holds, as a run reads it."""
    return [list(pair) for pair in parse_rule_set_text(build_rule_set_string_from_file(Path(path)))]


def rule_set_digest(path: Path | str) -> str:
    """Return the digest two ruleset files share exactly when they hold the same rules: each rule's id and text as a
    run reads them (`rule_pairs`), in the file's order. How a file spells its rows beside that is not compared.
    Every reader that asks whether two rulesets are the same asks this."""
    return canonical_digest(rule_pairs(path))


def starting_rule_set_path(run: Path | str) -> Path:
    """Return the file that holds the ruleset the run at `run` started from, as its episode 0 scored it: that
    episode's only candidate. (Episode 0's `OPTIMAL_RULE_SET_FNAME` holds the same rules, as the ruleset it kept.)"""
    return Path(run) / "episode_0" / "rule_amendment" / "sample_0" / POSTERIOR_SAMPLE_FNAME


def candidate_dir(ra_dir: Path, index: int) -> Path:
    """Return the directory a rule-amendment episode scored its candidate ``index`` in."""
    return ra_dir / (INCUMBENT_DIRNAME if index == INCUMBENT_INDEX else f"sample_{index}")


def recorded_feedback(sample_dir: Path) -> InconsistencyFeedback:
    """Return what the amender's history shows of a scored candidate's term, from its inconsistency.json, its ruleset
    and, when it was rescored, the scenarios it was compared without."""
    report = read_json(sample_dir / INCONSISTENCY_FNAME)
    context = report["judging"]["task"]["individual_rule_context"]
    variants, _ = build_rule_variants(list(process_jsonl_file(sample_dir / POSTERIOR_SAMPLE_FNAME)), context)
    rescored = sample_dir / RESCORED_REWARD_FNAME
    left_out = frozenset(read_json(rescored)["left_out"]) if rescored.exists() else frozenset()
    return inconsistency_feedback(report["per_scenario"], [rule_id for rule_id, _, _ in variants], left_out)


def recorded_shared_edit(sample_dir: Path) -> Optional[SharedEdit]:
    """Return the shared edit that made the candidate scored in `sample_dir` of its step's standing ruleset (the
    step's extra candidate under `rule_amendment.shared_edits_path`): its row in the file of shared edits, its rule
    and the runs that kept it, from the directory's `SHARED_EDIT_FNAME`. None for any other candidate. Raises
    ValueError when the file is there and holds something else."""
    marker = read_record(
        Path(sample_dir) / SHARED_EDIT_FNAME,
        lambda found: (type(found.get("row")) is int and isinstance(found.get("rule"), str)
                       and isinstance(found.get("sources"), list)),
        "the shared edit that made the candidate")
    return None if marker is None else SharedEdit(row=marker["row"], rule=marker["rule"], sources=marker["sources"])


def recorded_ra_trajectory(ra_dir: Path, weights: RewardWeights) -> RATrajectory:
    """Return the trajectory a rule-amendment episode added to its amender's history, from the episode's directory:
    the ruleset it chose and that ruleset's reward, with the term's feedback on (`weights`), that candidate's
    term, and, when the ruleset it chose was the step's extra candidate, the shared edit that made it."""
    record = read_json(ra_dir / REWARD_OPTIMAL_FNAME)
    chosen = candidate_dir(ra_dir, record["optimal_rule_set_index"])
    trajectory = RATrajectory(action=build_rule_set_string_from_file(ra_dir / OPTIMAL_RULE_SET_FNAME),
                              reward=record["reward"])
    if weights.inconsistency_feedback:
        trajectory["inconsistency"] = recorded_feedback(chosen)
    shared = recorded_shared_edit(chosen)
    if shared is not None:
        trajectory["shared_edit"] = shared
    return trajectory


def recorded_sg_trajectory(sg_dir: Path, rule_set_path: Path) -> Optional[SGTrajectory]:
    """Return the trajectory a scenario-generation episode added to its generator's history, from the episode's
    directory and the ruleset it generated under (the file at `rule_set_path`): the scenarios it kept, every one it
    generated and the kept ones' average reward. None for an episode that generated no scenarios."""
    kept = sg_dir / REWARD_OPTIMAL_FNAME
    if not kept.is_file():
        return None
    selected = read_json(kept)
    return SGTrajectory(state=build_rule_set_string_from_file(rule_set_path),
                        accumulated_scenarios=selected["scenario_list"],
                        all_generated=read_json(sg_dir / REWARD_ALL_FNAME)["scenario_list"],
                        reward=selected["average_effective_reward"])


__all__ = ["candidate_dir", "read_json", "read_jsonl_objects", "read_record", "recorded_feedback",
           "recorded_ra_trajectory", "recorded_sg_trajectory", "recorded_shared_edit", "rule_pairs",
           "rule_set_digest", "run_config", "starting_rule_set_path", "unfinished_copy"]
