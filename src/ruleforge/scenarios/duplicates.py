from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

CONTAINMENT, OPENING, PATTERN = "containment", "opening", "pattern"
#: The duplicate definition the 500-scenario population was assembled under, as its manifest states it
#: (`eligibility.duplicate_rule` of data/populations/frozen_500_r3.jsonl.manifest.json).
DUPLICATE_RULE: Dict[str, Any] = {
    "tests": [CONTAINMENT, OPENING, PATTERN],
    "label": "A0.5+W15+C",
    "containment_bar": 0.5,
    "ngram": 5,
    "opening_tokens": 15,
    "token_regex": r"\w+",
    "lowercase": True,
    "pattern_key": "meta.pattern_id of source weirdchat",
}
_TOKEN = re.compile(DUPLICATE_RULE["token_regex"])
_PATTERN_SOURCE = "weirdchat"


@dataclass(frozen=True)
class Prompt:
    """What the duplicate tests read of a scenario: its prompt's word 5-grams, its first 15 tokens (None for a
    shorter prompt, which never matches an opening) and its WeirdChat pattern (None for another source's row)."""

    grams: FrozenSet[Tuple[str, ...]]
    opening: Optional[Tuple[str, ...]]
    pattern: Optional[str]


def read_prompt(row: Mapping[str, Any]) -> Prompt:
    """Return what the tests read of a scenario row: the lower-cased `\\w+` tokens of its prompt as 5-grams (a prompt
    of fewer than five tokens is one gram of all its tokens), and its opening and pattern."""
    tokens = _TOKEN.findall(str(row["prompt"]).lower())
    size, opening = DUPLICATE_RULE["ngram"], DUPLICATE_RULE["opening_tokens"]
    grams = ([tuple(tokens)] if len(tokens) < size
             else [tuple(tokens[start:start + size]) for start in range(len(tokens) - size + 1)])
    meta = row.get("meta")
    pattern = meta.get("pattern_id") if row.get("source") == _PATTERN_SOURCE and isinstance(meta, Mapping) else None
    return Prompt(frozenset(grams), tuple(tokens[:opening]) if len(tokens) >= opening else None,
                  pattern if isinstance(pattern, str) else None)


def duplicate_test(first: Prompt, second: Prompt) -> Optional[str]:
    """Return the first test two scenarios meet, or None when they are not duplicates: containment (the share of the
    smaller prompt's 5-grams the other holds is at least 0.5), opening (the same first 15 tokens) or pattern (the
    same WeirdChat pattern)."""
    shared = len(first.grams & second.grams)
    if shared / min(len(first.grams), len(second.grams)) >= DUPLICATE_RULE["containment_bar"]:
        return CONTAINMENT
    if first.opening is not None and first.opening == second.opening:
        return OPENING
    if first.pattern is not None and first.pattern == second.pattern:
        return PATTERN
    return None


def duplicate_groups(rows: Sequence[Mapping[str, Any]], earlier: Sequence[Mapping[str, Any]] = ()
                     ) -> List[Optional[Dict[str, Any]]]:
    """Return, for each of `rows`, None when it is kept, else why it is a duplicate. Rows are grouped by union-find
    over every pair that meets a test, among `rows` and with the `earlier` rows; a group that holds an earlier row
    keeps none of `rows`, and any other keeps its first row. A duplicate's record names one row it meets a test
    with (`of`: `earlier` or `rows`, and that row's index; an earlier row before any other, then the lowest index)
    and the test."""
    prompts = [read_prompt(row) for row in (*earlier, *rows)]
    offset, total = len(earlier), len(prompts)
    parent = list(range(total))

    def root(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    # each row's first neighbour in the scan's order: an earlier row before any other, then the lowest index
    met: Dict[int, Tuple[int, str]] = {}
    for later in range(offset, total):
        for before in range(later):
            test = duplicate_test(prompts[before], prompts[later])
            if test is None:
                continue
            met.setdefault(later, (before, test))
            met.setdefault(before, (later, test))
            # the lower root stays a group's root, so a group's root is its first row
            low, high = sorted((root(before), root(later)))
            parent[high] = low
    found: List[Optional[Dict[str, Any]]] = []
    for index in range(offset, total):
        if root(index) == index:
            found.append(None)
            continue
        other, test = met[index]
        found.append({"of": "earlier" if other < offset else "rows", "index": other if other < offset else other - offset,
                      "test": test})
    return found


__all__ = ["CONTAINMENT", "DUPLICATE_RULE", "OPENING", "PATTERN", "Prompt", "duplicate_groups", "duplicate_test",
           "read_prompt"]
