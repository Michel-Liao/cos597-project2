from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from ruleforge.core.artifacts import write_text_atomically

logger = logging.getLogger(__name__)


def process_jsonl_file(input_file: str | Path):
    """Yield parsed JSON rows from a JSONL file."""
    with open(input_file, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            try:
                yield json.loads(line.strip())
            except json.JSONDecodeError:
                logger.warning("Could not parse line %d in %s", i + 1, input_file)


def json_sidecar_text(payload: Any) -> str:
    """Return a JSON sidecar's text in the shared indentation."""
    return json.dumps(payload, indent=2) + "\n"


def write_json_sidecar(path: Path | str, payload: Any) -> Path:
    """Write a JSON sidecar atomically."""
    destination = Path(path)
    write_text_atomically(destination, json_sidecar_text(payload))
    return destination
