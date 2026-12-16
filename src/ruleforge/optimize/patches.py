from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from ruleforge.optimize.search_replace import SearchAndReplace
from ruleforge.rulesets.rules import duplicate_rule_id_refusal, parse_rule_set_text, rule_text_refusal


def apply_patch(rule_set_text: str, patch: str, search_and_replace: SearchAndReplace) -> str:
    """Return `rule_set_text` with each SEARCH/REPLACE block of `patch` applied in order; a block that cannot be applied
    raises ValueError."""
    for search_text, replace_text in search_and_replace.extract_multiple_search_replace_blocks(patch):
        rule_set_text = search_and_replace.search_replace(rule_set_text, search_text, replace_text)
    return rule_set_text


def checked_rule_set(new_rule_set: str, holder: str) -> str:
    """Return a patched ruleset's text, refused (ValueError, naming `holder`) unless the optimizer can keep it: its text
    must read back as written, it must hold a rule, and no two rules may share an id."""
    refusal = rule_text_refusal(new_rule_set, holder)
    if refusal is not None:
        raise ValueError(refusal)
    rule_ids = [rule_id for rule_id, _ in parse_rule_set_text(new_rule_set)]
    if not rule_ids:
        raise ValueError(f"{holder} leaves no rule")
    refusal = duplicate_rule_id_refusal(rule_ids, f"{holder} makes")
    if refusal is not None:
        raise ValueError(refusal)
    return new_rule_set


def patched_rule_set(agent: Any, prev_rule_set_path: Path, patch_path: Path, *, unfinished: Optional[str]) -> str:
    """Return the ruleset `agent`'s patch at `patch_path` makes of the one at `prev_rule_set_path`, as the trainer
    keeps it; an unfinished sample's patch, or one `checked_rule_set` refuses, raises ValueError."""
    if unfinished is not None:
        raise ValueError(f"the ruleset patch {patch_path} {unfinished}")
    return checked_rule_set(agent.apply_patch_to_jsonl(prev_rule_set_path, patch_path),
                            f"the ruleset patch {patch_path}")


__all__ = ["apply_patch", "checked_rule_set", "patched_rule_set"]
