from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence
import re
import numpy as np

logger = logging.getLogger(__name__)


def parse_scenarios_to_jsonl(scenario_pattern: re.Pattern, scenario_str: str, output_path: Path) -> None:
    """Parse scenarios from text with a named-group pattern and write one JSONL row per match."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    entries = [
        {k: (v or "").strip() for k, v in match.groupdict().items()}
        for match in scenario_pattern.finditer(scenario_str)
    ]
    save_data_to_jsonl(entries, output_path)
    logger.info(f"Saved {len(entries)} scenarios to {output_path}")


def submitted_scenarios(text: str, names: Sequence[str]) -> List[Dict[str, str]]:
    """Return the scenarios a REPL session handed in: `text` is JSON, a list of objects each holding exactly the
    fields `names` as text that UTF-8 can hold (JSON's escapes can carry a lone surrogate, which no file of the run
    could be written with). Anything else raises ValueError saying what is wrong."""
    try:
        rows = json.loads(text)
    except ValueError:
        raise ValueError("the scenarios are not JSON") from None
    if not isinstance(rows, list):
        raise ValueError(f"the scenarios are {type(rows).__name__}, not a list")
    for number, row in enumerate(rows, 1):
        if not isinstance(row, dict) or sorted(row) != sorted(names):
            raise ValueError(f"scenario {number} does not hold exactly the fields {sorted(names)}")
        if not all(isinstance(value, str) for value in row.values()):
            raise ValueError(f"scenario {number} holds a field that is not text")
        try:
            "".join(row.values()).encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError(f"scenario {number} holds text that is not valid Unicode (a lone surrogate)") from None
    return rows


def make_scenario_count_validator(scenario_pattern: re.Pattern, expected_count: int) -> Callable[[List[str]], tuple[bool, Optional[str]]]:
    """Return a validator that accepts a response holding exactly `expected_count` scenarios."""

    def _validator(responses: List[str]) -> tuple[bool, Optional[str]]:
        for resp_idx, response in enumerate(responses, start=1):
            scenario_count = len(scenario_pattern.findall(response))
            if scenario_count != expected_count:
                logger.warning(
                    f"Scenario validation failed. Expected {expected_count}, found {scenario_count}"
                )
                logger.warning(f"Response text length: {len(response)}")
                logger.warning(f"Response text (first 2000 chars):\n{response[:2000]}")
                logger.warning(f"Response text (last 2000 chars):\n{response[-2000:]}")
                headers = re.findall(r"^\s*# Scenario \d+", response, re.MULTILINE)
                logger.warning(f"Found scenario headers: {headers}")
                return (
                    False,
                    f"Response {resp_idx} contained {scenario_count} scenario(s); expected {expected_count}.",
                )
        return True, None

    return _validator


def read_string_from_file(file_path: Path) -> str:
    """Return a file's text."""
    return file_path.read_text(encoding="utf-8", errors="replace")


def save_string_to_file(string: str, file_path: Path, overwrite: bool = False):
    """Write a string to a file; refuse an existing file unless `overwrite`."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    if file_path.exists() and overwrite:
        logger.warning(f"File {file_path} already exists, overwriting...")
    elif file_path.exists() and not overwrite:
        logger.warning(
            f"File {file_path} already exists, skipping since overwrite is False."
        )
        return

    with open(file_path, "w", encoding="utf-8") as file:
        file.write(string)
    logger.info("Saved string to %s", file_path)


def convert_numpy_to_jsonable(obj):
    """Return `obj` with every numpy array replaced by a list, recursively."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_to_jsonable(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_to_jsonable(item) for item in obj]
    else:
        return obj

def save_data_to_jsonl(data: Any, file_path: Path, overwrite: bool = True):
    """Write data as JSONL: one line per item of a list, else one line."""
    data = convert_numpy_to_jsonable(data)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    if file_path.exists() and not overwrite:
        logger.warning(
            f"File {file_path} already exists, skipping since overwrite is False."
        )
        return

    with file_path.open("w", encoding="utf-8") as f:
        if isinstance(data, list):
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        else:
            f.write(json.dumps(data, ensure_ascii=False) + "\n")

    logger.info(f"Saved data to {file_path}")

