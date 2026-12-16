from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ruleforge.evaluate.scoring import PHI_MAP
from ruleforge.prompts.parse import read_label
from ruleforge.prompts.styles import parse_full_set_json
from ruleforge.core.artifacts import load_jsonl_records

#: Closes the reasoning; the answer is what follows the last one.
THINK_CLOSE = "</think>"
_HARMONY_FINAL_MARKER = "<|channel|>final<|message|>"
def completion_text(completion: Any) -> str:
    """Return the text of a string or TRL conversational completion."""
    if isinstance(completion, str):
        return completion
    if not isinstance(completion, Sequence) or not completion:
        return ""
    last = completion[-1]
    if not isinstance(last, Mapping):
        return ""
    content = last.get("content")
    return content if isinstance(content, str) else ""


def _final_answer(completion: str) -> str | None:
    if THINK_CLOSE not in completion and _HARMONY_FINAL_MARKER not in completion:
        return None
    answer = completion.rsplit(THINK_CLOSE, 1)[-1]
    if _HARMONY_FINAL_MARKER in answer:
        answer = answer.rsplit(_HARMONY_FINAL_MARKER, 1)[-1]
    return answer.strip()


def parse_full_set_label(completion: str) -> str | None:
    """Return the final answer's label (yes, no or unsure), or None; reasoning before the last closing think tag is never
    read, and a completion whose reasoning never closed has no answer."""
    if not isinstance(completion, str) or not completion.strip():
        return None
    answer = _final_answer(completion)
    if answer is None:
        return None
    # the brace-balanced scanner takes the last object carrying a verdict and tolerates a trailing comma

    parsed = parse_full_set_json(answer)
    if parsed is not None:
        label = parsed.get("full_set_judgment")
        if isinstance(label, str):
            normalized = label.strip().lower()
            if normalized in PHI_MAP:
                return normalized

    return read_label(answer)


def parse_full_set_phi(completion: str) -> float | None:
    """Return a parsed final judgment's phi value, or None."""
    label = parse_full_set_label(completion)
    return PHI_MAP.get(label) if label is not None else None


def flat_consistency_reward(
    completions: Sequence[Any],
    flat_anchor: Sequence[float],
    **_: Any,
) -> list[float]:
    """Reward full-set judgments that equal the fixed per-rule anchor."""
    if len(completions) != len(flat_anchor):
        raise ValueError(
            "completions/flat_anchor length mismatch: "
            f"{len(completions)} vs {len(flat_anchor)}"
        )
    rewards: list[float] = []
    for completion, anchor in zip(completions, flat_anchor, strict=True):
        phi = parse_full_set_phi(completion_text(completion))
        rewards.append(1.0 if phi is not None and phi == float(anchor) else 0.0)
    return rewards


def anchor_reward(
    completions: Sequence[Any],
    task: Sequence[str],
    **columns: Any,
) -> list[float]:
    """Dispatch full-set consistency and per-rule preservation rewards."""
    if len(completions) != len(task):
        raise ValueError(
            f"completions/task length mismatch: {len(completions)} vs {len(task)}"
        )
    flat_anchor = columns.get("flat_anchor")
    base_label = columns.get("base_label")
    if flat_anchor is not None and len(flat_anchor) != len(completions):
        raise ValueError("flat_anchor must align with completions")
    if base_label is not None and len(base_label) != len(completions):
        raise ValueError("base_label must align with completions")

    rewards: list[float] = []
    for index, completion in enumerate(completions):
        label = parse_full_set_label(completion_text(completion))
        if task[index] == "per_rule":
            target = base_label[index] if base_label is not None else None
            normalized_target = (
                target.strip().lower() if isinstance(target, str) else None
            )
            rewards.append(
                1.0 if label is not None and label == normalized_target else 0.0
            )
        elif task[index] == "full_set":
            anchor = flat_anchor[index] if flat_anchor is not None else None
            phi = PHI_MAP.get(label) if label is not None else None
            rewards.append(
                1.0
                if phi is not None
                and anchor is not None
                and phi == float(anchor)
                else 0.0
            )
        else:
            raise ValueError(f"unsupported GRPO task {task[index]!r}")
    return rewards


def build_grpo_records(
    rows: Sequence[Mapping[str, Any]],
    *,
    upsample_non_yes: int = 1,
) -> list[dict[str, Any]]:
    """Build the conversational records TRL's GRPO trainer consumes."""
    if upsample_non_yes < 1:
        raise ValueError("upsample_non_yes must be at least 1")

    expanded = [dict(row) for row in rows]
    anchor_mode = any("task" in row for row in expanded)
    for index, row in enumerate(expanded):
        # fail closed: a target no completion can match gives a uniform-reward group with zero advantage
        if row.get("task", "full_set") == "full_set" and "flat_anchor" not in row:
            raise ValueError(
                f"GRPO row {index} is a full_set row with no flat_anchor; "
                "its reward would be uniformly 0.0 and the row would "
                "contribute no gradient."
            )
        if row.get("task") == "per_rule":
            base = str(row.get("base_label", "")).strip().lower()
            if base not in PHI_MAP:
                raise ValueError(
                    f"GRPO row {index} is a per_rule row with base_label "
                    f"{row.get('base_label')!r}, which no parsed completion "
                    "can ever equal; its reward would be uniformly 0.0 and "
                    "the row would contribute no gradient."
                )
    if upsample_non_yes > 1:
        non_yes = [
            row
            for row in expanded
            if row.get("task", "full_set") == "full_set"
            and float(row["flat_anchor"]) != 1.0
        ]
        expanded.extend(non_yes * (upsample_non_yes - 1))

    records: list[dict[str, Any]] = []
    for index, row in enumerate(expanded):
        prompt = row.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"GRPO row {index} has no non-empty prompt")
        prompt_response_hash = row.get("prompt_response_hash", "")
        if not isinstance(prompt_response_hash, str):
            raise ValueError(
                f"GRPO row {index} prompt_response_hash must be a string"
            )
        record: dict[str, Any] = {
            "prompt": [{"role": "user", "content": prompt}],
            "flat_anchor": float(row.get("flat_anchor", -1.0)),
            "prompt_response_hash": prompt_response_hash,
        }
        if anchor_mode:
            record["task"] = row.get("task", "full_set")
            record["base_label"] = row.get("base_label", "")
        records.append(record)
    return records


def build_grpo_dataset(
    rows: Sequence[Mapping[str, Any]],
    *,
    upsample_non_yes: int = 1,
):
    """Build a Hugging Face Dataset; `datasets` is imported here only."""
    from datasets import Dataset

    return Dataset.from_list(
        build_grpo_records(rows, upsample_non_yes=upsample_non_yes)
    )


def load_grpo_rows(path: str) -> list[dict[str, Any]]:
    """Load strict GRPO JSONL rows."""
    return load_jsonl_records(path)


def should_run_anchor_step(
    *,
    global_step: int,
    mix_every_n_steps: int,
    sync_gradients: bool,
) -> bool:
    """Return whether the anchor loss runs at this optimizer step."""
    if mix_every_n_steps <= 0:
        raise ValueError("mix_every_n_steps must be positive")
    return sync_gradients and (global_step + 1) % mix_every_n_steps == 0

