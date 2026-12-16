from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict

from ruleforge.core.artifacts import write_text_atomically
from ruleforge.optimize.agents.psrl_rule_amendment import META_RULES, SEARCH_REPLACE_RULES, ra_sampling_additions
from ruleforge.optimize.agents.rlm.prompts import _variables
from ruleforge.tasks.history import RewardWeights

#: What a session's working directory holds: its task, the evidence as JSON files, the patch it writes and the script
#: that asks the trainer whether it accepts a patch.
TASK_FNAME, DATA_DIRNAME, PATCH_FNAME, CHECK_FNAME = "task.md", "data", "patch.txt", "check_patch.py"
#: Where a refining run finds the evidence as it stands once its episode's candidates are scored.
OUTCOME_DATA_DIRNAME = "outcome"
#: Where `CHECK_FNAME` leaves a patch for the trainer and where the trainer leaves its verdict.
REQUESTS_DIRNAME, RESPONSES_DIRNAME = "requests", "responses"
#: The gate that ends a session: the trainer accepts its patch.
GATE = f"python3 {CHECK_FNAME} {PATCH_FNAME}"


def task_text(weights: RewardWeights, environment: str, previous_rule_set: str, prior: str, summary: str,
              screened: bool = False) -> str:
    """Return a session's task: the rule amender's (its goal, the patch format, the environment, its knowledge and the
    trajectories' rewards, as the REPL amender is given them), with the evidence in files where the REPL amender has
    variables."""
    return f"""# Task
You are an expert at revising rules, trying to aid an agent in revising a rule set to be optimal. Given all of the knowledge you currently have about the optimal set of rules, you must generate a revision of the rule set that you think is optimal, i.e. one that maximizes the overall reward. The history of the agent's interactions with the environment is held in the JSON files of `{DATA_DIRNAME}/`; its details are only there: read them with code.{ra_sampling_additions(weights)}

{META_RULES}

# Files
Each of these is the JSON file `{DATA_DIRNAME}/<name>.json`:
{_variables(weights, screened)}

# Your Answer
Write your revision to `{PATCH_FNAME}` in this directory, as one or more *SEARCH/REPLACE blocks* against the previous rule set (the rules of `{DATA_DIRNAME}/rules.json`, one `<rule id>: <text>` per line, as shown below). Run `{GATE}` to ask whether the patch is accepted: it prints why a refused patch is refused. You are done when it is accepted; a session that ends without an accepted patch is discarded. Work out from the evidence which rules to change and how before you edit.

# Patch Format
{SEARCH_REPLACE_RULES}

# Environment Description Given to the Agent
{environment}

# Previous Rule Set
{previous_rule_set}
# Agent's Current Knowledge About the Optimal Rule Set
{prior}

# Rewards of the Trajectories (their details are in `{DATA_DIRNAME}/history.json` and `{DATA_DIRNAME}/candidates.json`)
{summary}"""


def write_data(directory: Path, context: Dict[str, Any]) -> None:
    """Write one JSON file per variable of `context` (the REPL amender's variables) to `directory`. A session may
    have left a link under the directory's name or a file's: the one is removed and the other replaced, so nothing is
    written through either."""
    if directory.is_symlink():
        directory.unlink()
    directory.mkdir(parents=True, exist_ok=True)
    for name, value in context.items():
        write_text_atomically(directory / f"{name}.json", json.dumps(value, ensure_ascii=False, indent=1) + "\n")


def write_workspace(directory: Path, task: str, context: Dict[str, Any]) -> None:
    """Write a session's working directory: its task, the evidence (`write_data`) and the patch check's script."""
    write_data(directory / DATA_DIRNAME, context)
    (directory / TASK_FNAME).write_text(task, encoding="utf-8")
    for name in (REQUESTS_DIRNAME, RESPONSES_DIRNAME):
        (directory / name).mkdir(exist_ok=True)
    shutil.copyfile(Path(__file__).with_name(CHECK_FNAME), directory / CHECK_FNAME)


def outcome_text(index: int, told: str, rewards: str) -> str:
    """Return what a session is told of its episode once the candidates are scored: its own candidate's line, every
    candidate's and where the scored evidence is, before it is asked to refine what it carries to later sessions."""
    return f"""# The Episode's Outcome
Your patch was candidate {index}. {told}

Every candidate of the episode:
{rewards}
The files of `{OUTCOME_DATA_DIRNAME}/` hold the evidence as it stands now, under the names `{DATA_DIRNAME}/` has: `{OUTCOME_DATA_DIRNAME}/candidates.json` is this episode's candidates, yours among them, with their rewards and per-scenario readings. `{DATA_DIRNAME}/` is as it was before your patch was scored: its candidates are the episode's before this one, not yours.

Consider what this shows about how to revise this rule set and how to work on this task: what helped, what did not, and what a later session should do differently."""


__all__ = ["CHECK_FNAME", "DATA_DIRNAME", "GATE", "OUTCOME_DATA_DIRNAME", "PATCH_FNAME", "REQUESTS_DIRNAME",
           "RESPONSES_DIRNAME", "TASK_FNAME", "outcome_text", "task_text", "write_data", "write_workspace"]
