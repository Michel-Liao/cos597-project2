from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ruleforge.core.constants import (
    INCONSISTENCY_FNAME,
    INCUMBENT_DIRNAME,
    INCUMBENT_INDEX,
    PATCH_ERROR_FNAME,
    PATCH_FNAME,
    POSTERIOR_SAMPLE_FNAME,
    REWARD_ALL_FNAME,
    REWARD_OPTIMAL_FNAME,
    SCREEN_FNAME,
)
from ruleforge.optimize.feedback_rows import feedback_counts, reward_row, scenario_rows
from ruleforge.optimize.run_artifacts import candidate_dir, recorded_feedback, recorded_shared_edit
from ruleforge.rulesets.rules import build_rule_set_string_from_file, parse_rule_set_text
from ruleforge.tasks.history import (
    RATrajectory,
    RewardWeights,
    format_gate_failure,
    format_inconsistency_counts,
    format_shared_edit,
    intent_rubric,
)

#: A rule-amendment episode's candidate directory.
_SAMPLE_DIR = re.compile(r"sample_(\d+)")
#: How the trainer's refusal of a candidate names its patch: by its file.
_PATCH_PATH = re.compile(rf"the ruleset patch \S*{re.escape(PATCH_FNAME)}")


def rules_of(text: str) -> Dict[str, str]:
    """Return a ruleset's text as {rule id: text}, in order."""
    return dict(parse_rule_set_text(text))


def _text(path: Path) -> Optional[str]:
    return path.read_text(encoding="utf-8") if path.is_file() else None


def _candidate_dirs(ra_dir: Path) -> List[Tuple[int, Path]]:
    found = sorted((int(match.group(1)), path) for path in ra_dir.iterdir()
                   if path.is_dir() and (match := _SAMPLE_DIR.fullmatch(path.name)))
    if (ra_dir / INCUMBENT_DIRNAME).is_dir():
        found.append((INCUMBENT_INDEX, candidate_dir(ra_dir, INCUMBENT_INDEX)))
    return found


def candidate_rows(ra_dir: Path, weights: RewardWeights, scenarios: Dict[str, Dict[str, str]],
                   fields: Sequence[str]) -> List[Dict[str, Any]]:
    """Return every candidate an episode's rule-amendment directory holds, scored or not, as the REPL holds it; one
    of a screened step also holds its reward on the step's dev subset (`screen`), a step's extra candidate the
    shared edit that made it of the ruleset the step revised (`shared_edit`), and one the intent gate kept from
    being kept, at the screen or after the whole set, why (`gate_failure`)."""
    rewards = json.loads((ra_dir / REWARD_ALL_FNAME).read_text(encoding="utf-8"))
    chosen = json.loads((ra_dir / REWARD_OPTIMAL_FNAME).read_text(encoding="utf-8"))["optimal_rule_set_index"]
    screened = (json.loads((ra_dir / SCREEN_FNAME).read_text(encoding="utf-8"))["rewards"]
                if (ra_dir / SCREEN_FNAME).is_file() else {})
    rows = []
    for index, path in _candidate_dirs(ra_dir):
        ruleset = path / POSTERIOR_SAMPLE_FNAME
        row: Dict[str, Any] = {
            "index": index, "chosen": index == chosen, "incumbent": index == INCUMBENT_INDEX,
            "patch": _text(path / PATCH_FNAME), "patch_error": _text(path / PATCH_ERROR_FNAME),
            "scored": str(index) in rewards,
            "ruleset": rules_of(build_rule_set_string_from_file(ruleset)) if ruleset.is_file() else None}
        shared = recorded_shared_edit(path)
        if shared is not None:
            row["shared_edit"] = shared
        if str(index) in screened:
            screen = screened[str(index)]
            row["screen"] = {"effective": screen["effective_reward"], "entropy": screen["entropy_reward"],
                             "scored": screen["scored"]}
            if "gate_failure" in screen:
                row["gate_failure"] = screen["gate_failure"]
        if row["scored"]:
            reward = rewards[str(index)]
            failure = format_gate_failure(reward)
            if failure is not None:
                row["gate_failure"] = failure
            feedback = (recorded_feedback(path) if weights.inconsistency_feedback
                        and (path / INCONSISTENCY_FNAME).is_file() else None)
            row.update({"reward": reward_row(reward, weights),
                        "per_scenario": scenario_rows(reward, feedback, scenarios, fields), **feedback_counts(feedback)})
        rows.append(row)
    return rows


def history_rows(history: Sequence[RATrajectory], weights: RewardWeights, scenarios: Dict[str, Dict[str, str]],
                 fields: Sequence[str]) -> List[Dict[str, Any]]:
    """Return the amender's trajectories as the REPL holds them, each with its per-scenario rows; one whose ruleset
    was its step's extra candidate holds the shared edit that made it (`shared_edit`)."""
    rows = []
    for index, trajectory in enumerate(history):
        feedback = trajectory.get("inconsistency") if weights.inconsistency_feedback else None
        rows.append({"index": index, "ruleset": rules_of(trajectory["action"]),
                     "reward": reward_row(trajectory["reward"], weights),
                     "per_scenario": scenario_rows(trajectory["reward"], feedback, scenarios, fields),
                     **feedback_counts(feedback),
                     **({"shared_edit": trajectory["shared_edit"]} if "shared_edit" in trajectory else {})})
    return rows


def build_context(history: Sequence[RATrajectory], prev_rule_set_path: Path, weights: RewardWeights,
                  fields: Sequence[str]) -> Dict[str, Any]:
    """Return the REPL's variables: the ruleset at `prev_rule_set_path`, the trajectories, the candidates of the episode
    that chose it (its directory's files), the scenarios they name and, with the intent rubric judged, the intent
    rubric's text of each score (which the plain history shows beside a flagged score). With the term's feedback off,
    no row holds an inconsistency reading or count."""
    ra_dir = Path(prev_rule_set_path).parent
    missing = [name for name in (REWARD_ALL_FNAME, REWARD_OPTIMAL_FNAME) if not (ra_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"the REPL amender reads the candidates of the episode that chose "
                                f"{prev_rule_set_path} from its directory, which holds no {missing}")
    scenarios: Dict[str, Dict[str, str]] = {}
    context = {"rules": rules_of(build_rule_set_string_from_file(prev_rule_set_path)),
               "history": history_rows(history, weights, scenarios, fields),
               "candidates": candidate_rows(ra_dir, weights, scenarios, fields),
               "scenarios": scenarios}
    if weights.intent_judged:
        context["intent_rubric"] = intent_rubric()
    return context


def summary(context: Dict[str, Any], history: Sequence[RATrajectory], weights: RewardWeights) -> str:
    """Return the root prompt's lines on each trajectory: its rewards, and with the term's feedback its inconsistent
    scenarios counted by rule. A trajectory whose ruleset was its step's extra candidate is named with the shared
    edit that made it."""
    lines = []
    for row, trajectory in zip(context["history"], history):
        reward = row["reward"]
        parts = [f"total reward {reward['effective']}", f"entropy reward {reward['entropy']}"]
        if "intent" in reward:
            parts.append(f"intent penalty {reward['intent']}")
        if "intent_gate" in reward:
            gate = reward["intent_gate"]
            parts.append(f"intent gate {'passed' if gate['passed'] else 'failed'} (worst rule score "
                         f"{round(gate['worst'], 2):g}, rejected at {gate['threshold']:g} or above)")
        if "inconsistency" in reward:
            parts.append(f"inconsistency rate {reward['inconsistency']} (over {reward['inconsistency_scored']} "
                         "scenarios)")
        parts.append(f"scenarios scored {reward['scored']}")
        made = ""
        if "shared_edit" in row:
            source = format_shared_edit(row["shared_edit"], f"trajectory {row['index'] - 1}'s rule set")
            made = f" ({source}, scored as an extra candidate)"
        lines.append(f"Trajectory {row['index']}{made}: {', '.join(parts)}\n")
        feedback = trajectory.get("inconsistency")
        if weights.inconsistency_feedback and feedback is not None:
            lines.append(format_inconsistency_counts(feedback))
    return "".join(lines)


def candidates_summary(context: Dict[str, Any]) -> str:
    """Return one line per candidate of the episode `context` holds: its total reward, or why it was not scored, and
    which one the episode kept. A candidate the intent gate kept from being kept reads as that, with the score that
    did it, whatever its reward: at a screen its reward on the dev subset is no reason it went no further. The
    step's extra candidate is named with the shared edit that made it."""
    lines = []
    for row in context["candidates"]:
        name = "The rule set as it was" if row["incumbent"] else f"Candidate {row['index']}"
        if "shared_edit" in row:
            name += f" ({format_shared_edit(row['shared_edit'], 'the rule set as it was')})"
        if row["scored"] and "gate_failure" in row:
            told = f"total reward {row['reward']['effective']}, but it {row['gate_failure']} and could not be kept"
        elif row["scored"]:
            told = f"total reward {row['reward']['effective']}"
        elif "screen" in row and row["patch_error"] is None and "gate_failure" in row:
            told = (f"{row['gate_failure']}, so it was not scored on the whole set: total reward "
                    f"{row['screen']['effective']} on the dev subset of {row['screen']['scored']} scenarios")
        elif "screen" in row and row["patch_error"] is None:
            told = (f"screened out: total reward {row['screen']['effective']} on the dev subset of "
                    f"{row['screen']['scored']} scenarios")
        else:
            # without the patch's path, which is the run's: a prompt does not depend on where the run writes
            reason = _PATCH_PATH.sub("its patch", (row["patch_error"] or "no reward recorded").splitlines()[0])
            told = f"not scored: {reason}"
        lines.append(f"{name}: {told}{' (kept)' if row['chosen'] else ''}\n")
    return "".join(lines)


__all__ = ["build_context", "candidate_rows", "candidates_summary", "feedback_counts", "history_rows", "reward_row", "rules_of",
           "scenario_rows", "summary"]
