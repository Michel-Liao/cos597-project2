from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from ruleforge.core.artifacts import write_text_atomically


def read_json_golden(path: Path | str, where: str, *, error: type[Exception]) -> Any:
    """Return a stored golden's JSON; refused as ``error``, naming the file, when it cannot be read as JSON."""
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        json.dumps(value, ensure_ascii=False).encode("utf-8")
        return value
    except (OSError, ValueError, RecursionError) as failure:
        raise error(f"{where}: {path} cannot be read as JSON ({type(failure).__name__}: {failure})") from failure


def write_csv(rows: Iterable[Mapping[str, Any]], columns: Sequence[str], path: Path) -> None:
    """Write ``rows`` as CSV with LF line ends; a boolean is spelled ``true`` or ``false``."""
    handle = io.StringIO(newline="")
    writer = csv.DictWriter(handle, fieldnames=list(columns), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: str(value).lower() if isinstance(value, bool) else value for key, value in row.items()})
    write_text_atomically(path, handle.getvalue())


def format_interval(entry: Optional[Mapping[str, Any]], signed: bool = False) -> str:
    """Return ``estimate [low, high]`` to four places, or ``undefined`` when there is no estimate."""
    if entry is None or entry.get("estimate") is None:
        return "undefined"
    sign = "+" if signed else ""
    return f"{entry['estimate']:{sign}.4f} [{entry['ci_low']:{sign}.4f}, {entry['ci_high']:{sign}.4f}]"
