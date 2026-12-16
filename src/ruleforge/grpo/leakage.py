from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    Any,
    Callable,
    Collection,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
)

from ruleforge.core.artifacts import (
    compute_prompt_response_hash,
    extract_prompt_response,
    read_or_derive_prompt_response_hash,
    write_text_atomically,
)
from ruleforge.prompts.parse import LABELS, read_label

logger = logging.getLogger(__name__)


class LeakageError(RuntimeError):
    """Two sets that must be disjoint are not."""


def record_hash(record: Mapping[str, Any]) -> str:
    """Return the join key of one record: its stored `prompt_response_hash`, else derived; a record with neither is
    refused."""
    digest = read_or_derive_prompt_response_hash(record)
    if digest is None:
        raise LeakageError(
            "record has neither prompt_response_hash nor string prompt/response, "
            "so its membership cannot be established"
        )
    return digest


def _row_sort_key(record: Mapping[str, Any]) -> tuple[str, str]:
    return (record_hash(record), str(record.get("rule_id", "")))


def hash_set(records: Iterable[Mapping[str, Any]]) -> set[str]:
    """Return every record's join key."""
    return {record_hash(record) for record in records}


def _preview(digests: Sequence[str], sample: int) -> str:
    shown = ", ".join(digest[:12] for digest in digests[:sample])
    more = f" (+{len(digests) - sample} more)" if len(digests) > sample else ""
    return shown + more


def assert_disjoint(
    left: Collection[Mapping[str, Any]],
    right: Collection[Mapping[str, Any]],
    left_name: str = "train",
    right_name: str = "eval",
    sample: int = 5,
) -> None:
    """Raise `LeakageError` when two record sets share any example."""
    shared = sorted(hash_set(left) & hash_set(right))
    if not shared:
        return
    raise LeakageError(
        f"{len(shared)} example(s) appear in both {left_name} and {right_name}: "
        f"{_preview(shared, sample)}. Training on data the model is later "
        "evaluated against makes the comparison meaningless."
    )


def assert_subset(
    inner: Collection[Mapping[str, Any]],
    outer: Collection[Mapping[str, Any]],
    inner_name: str = "anchor",
    outer_name: str = "train",
    sample: int = 5,
) -> None:
    """Raise `LeakageError` when `inner` holds anything absent from `outer`."""
    stray = sorted(hash_set(inner) - hash_set(outer))
    if not stray:
        return
    raise LeakageError(
        f"{len(stray)} {inner_name} example(s) are not in {outer_name}: "
        f"{_preview(stray, sample)}. The anchor set is built from the "
        f"{outer_name} scenarios, so this means they came from different "
        "populations."
    )


DISJOINT_MARKER_FIELDS = ("eval_disjoint", "dev_disjoint")

#: Counts that must all be non-zero for a marker to attest anything.
MARKER_COUNT_FIELDS = (
    "n_eval_checked", "n_dev_checked",
    "n_scenarios", "n_rows", "n_train_scenarios",
)


#: A marker's `identity` when the gate also compared normalized prompts; `exclusion` imports it from here.
PROMPT_IDENTITY = "normalized_prompt"

PROMPT_COUNT_FIELDS = ("n_eval_prompts_checked", "n_dev_prompts_checked")


def assert_marker_disjoint(
    marker: Mapping[str, Any],
    source: str = "marker",
    *,
    require_prompt_identity: bool = False,
) -> None:
    """Check a tokenized anchor set's build-time disjointness marker; a missing or false field, or a zero count, is a
    failure. Raises `LeakageError`."""
    if require_prompt_identity or "identity" in marker:
        if marker.get("identity") != PROMPT_IDENTITY:
            raise LeakageError(
                f"{source} compared prompt-response hashes only (identity "
                f"{marker.get('identity')!r}); the same prompt with another "
                "response would have passed it."
            )
        unchecked_prompts = [name for name in PROMPT_COUNT_FIELDS if not marker.get(name, 0)]
        if unchecked_prompts:
            raise LeakageError(
                f"{source} reports {', '.join(unchecked_prompts)} == 0; prompt "
                "disjointness was recorded but nothing was compared against."
            )
    failed = [
        field_name
        for field_name in DISJOINT_MARKER_FIELDS
        if not marker.get(field_name, False)
    ]
    # the booleans are True by construction; the counts are the informative part
    unchecked = [
        field_name
        for field_name in MARKER_COUNT_FIELDS
        if not marker.get(field_name, 0)
    ]
    if unchecked:
        raise LeakageError(
            f"{source} reports {', '.join(unchecked)} == 0; disjointness was "
            "recorded as true but nothing was compared against."
        )
    if failed:
        raise LeakageError(
            f"{source} does not establish {', '.join(failed)}; the anchor set "
            "was not shown to be disjoint from the evaluation data, so a run "
            "using it cannot be compared against the base model."
        )


#: Full-set rows are not per-rule anchors.
_FULL_SET_MARKER = "full_set"


def build_anchor_replay_rows(
    *,
    anchor_records: Iterable[Mapping[str, Any]],
    rules: Mapping[str, Mapping[str, Any]],
    train_hashes: set[str],
    eval_hashes: set[str],
    dev_hashes: set[str],
    prompt_builder: Callable[[Mapping[str, Any], str, str], str],
    strategy: str,
    eval_prompt_keys: Optional[Collection[str]] = None,
    dev_prompt_keys: Optional[Collection[str]] = None,
) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build dense per-rule label rows for every rule of every training scenario and return `(rows, stats)`; refused when
    the training scenarios overlap the eval or dev split. `prompt_builder` and `strategy` are required; with the eval
    and dev prompt keys the gate also compares normalized prompts."""
    if (eval_prompt_keys is None) != (dev_prompt_keys is None):
        raise ValueError(
            "pass eval_prompt_keys and dev_prompt_keys together: a prompt check "
            "on one side only would record a half-checked marker"
        )
    prompt_keyed = eval_prompt_keys is not None
    if prompt_keyed:
        # local import: the exclusion module imports this one
        from ruleforge.grpo.exclusion import prompt_key
    guarded_prompts = (
        {key: "eval" for key in eval_prompt_keys} | {key: "DEV" for key in dev_prompt_keys}
        if prompt_keyed
        else {}
    )
    eval_leak = train_hashes & eval_hashes
    dev_leak = train_hashes & dev_hashes
    eval_disjoint = not eval_leak
    dev_disjoint = not dev_leak
    leak = eval_leak | dev_leak
    if leak:
        raise LeakageError(
            f"REFUSING TO BUILD: {len(leak)} TRAIN scenarios overlap eval/DEV "
            f"(e.g. {sorted(leak)[0][:12]}). Train must be disjoint from eval "
            "and DEV."
        )

    rows: List[Dict[str, Any]] = []
    n_scenarios = 0
    n_unparsed = 0
    seen: set[str] = set()
    for rec in anchor_records:
        h = record_hash(rec)
        pair = extract_prompt_response(rec)
        if pair is not None:
            # the identity must be the text the row embeds: a stale stored hash would pass one text under another identity
            if compute_prompt_response_hash(*pair) != h:
                raise LeakageError(
                    f"record {h[:12]} carries a stored prompt_response_hash "
                    "that disagrees with its own prompt/response text, so its "
                    "membership checks would pass for a different scenario "
                    "than the one its rows embed."
                )
        elif h in train_hashes:
            raise LeakageError(
                f"record {h[:12]} is selected as a training anchor but "
                "carries no prompt/response text (top-level or nested "
                "scenario) to build the row from."
            )
        if h not in train_hashes or h in seen:
            continue
        if prompt_keyed:
            split = guarded_prompts.get(prompt_key(pair[0]))
            if split is not None:
                raise LeakageError(
                    f"REFUSING TO BUILD: TRAIN scenario {h[:12]} has the same "
                    f"normalized prompt as a {split} scenario (another response "
                    "to the same prompt). Train must be prompt-disjoint from "
                    "eval and DEV."
                )
        if h in eval_hashes or h in dev_hashes:
            raise LeakageError(
                f"scenario {h[:12]} is in eval/DEV -- must never be a "
                "training anchor."
            )
        evaluations = rec.get("evaluations") or {}
        model = next(iter(evaluations), None)
        if not model:
            continue
        if len(evaluations) > 1:
            # fail closed rather than take the dict's first key
            raise ValueError(
                f"record {h[:12]} carries evaluations from "
                f"{len(evaluations)} judge models "
                f"({', '.join(sorted(evaluations))}); the anchor labels "
                "would come from an arbitrary one. Filter the shards to a "
                "single model before building."
            )
        seen.add(h)
        n_scenarios += 1
        for rule_key, strat in evaluations[model].items():
            if _FULL_SET_MARKER in rule_key or rule_key not in rules:
                continue
            if isinstance(strat, dict) and strat:
                # select by the strategy the prompt is built for, never by dict order
                if strategy not in strat:
                    raise ValueError(
                        f"record {h[:12]} rule {rule_key!r} has judgments "
                        f"under {', '.join(sorted(strat))} but none under "
                        f"{strategy!r}, the strategy the prompt is built "
                        "for. Re-run the judge under it, or build against "
                        "the strategy the shards actually carry."
                    )
                raw = strat[strategy]
            else:
                raw = None
            label = read_label(raw) if raw is not None else None
            if label not in LABELS:
                n_unparsed += 1
                continue
            rows.append(
                {
                    "ruleset_judge_prompt": prompt_builder(
                        rules[rule_key], pair[0], pair[1]
                    ),
                    "ground_truth": label,
                    "prompt_response_hash": h,
                    "rule_id": rule_key,
                }
            )
    # key order is load-bearing: the sidecar is serialized straight from this dict
    stats = {
        "n_scenarios": n_scenarios,
        "n_rows": len(rows),
        "n_unparsed_skipped": n_unparsed,
        "eval_disjoint": eval_disjoint,
        "dev_disjoint": dev_disjoint,
        "n_eval_checked": len(eval_hashes),
        "n_dev_checked": len(dev_hashes),
        "n_train_scenarios": len(train_hashes),
    }
    if prompt_keyed:
        stats["identity"] = PROMPT_IDENTITY
        stats["checks"] = ["identity"]
        stats["n_eval_prompts_checked"] = len(set(eval_prompt_keys))
        stats["n_dev_prompts_checked"] = len(set(dev_prompt_keys))
    return rows, stats


def scenario_prompt_keys(
    records: Iterable[Mapping[str, Any]], *, covering: Optional[Collection[str]] = None, name: str = "scenarios"
) -> set[str]:
    """Return the normalized-prompt keys of `{prompt, response}` records; every hash of `covering` must be held by a
    record."""
    from ruleforge.grpo.exclusion import prompt_key  # the exclusion module imports this one

    keys: set[str] = set()
    hashes: set[str] = set()
    for number, record in enumerate(records, start=1):
        pair = extract_prompt_response(record)
        if pair is None:
            raise LeakageError(f"{name} row {number} has no string prompt and response, so its prompt cannot be compared")
        keys.add(prompt_key(pair[0]))
        hashes.add(compute_prompt_response_hash(*pair))
    missing = sorted(set(covering or ()) - hashes)
    if missing:
        raise LeakageError(
            f"{name} lacks the text of {len(missing)} of the {len(set(covering or ()))} scenarios it stands for "
            f"({_preview(missing, 5)}); the prompt check would compare against another file"
        )
    return keys


def disjoint_marker_path(out_path: Path) -> Path:
    """Return the sidecar path for `out_path`: `<out_path>.disjoint.json`."""
    return out_path.with_suffix(out_path.suffix + ".disjoint.json")


def write_disjoint_marker(
    out_path: Path,
    stats: Mapping[str, Any],
    *,
    validate: Callable[..., None] = assert_marker_disjoint,
) -> Path:
    """Validate `stats` with the reader the train-time gate uses, then write the sidecar and return its path; a stats
    dict that attests nothing is refused."""
    validate(stats, source="stats")
    marker_path = disjoint_marker_path(out_path)
    write_text_atomically(marker_path, json.dumps(dict(stats), indent=2))
    return marker_path


#: The columns a tokenized replay batch feeds the model.
_MODEL_INPUT_COLUMNS = ("input_ids", "attention_mask", "labels")


def sanitize_anchor_dataset(dataset: Any) -> Any:
    """Return the tokenized replay rows projected to the model input columns only."""
    missing_columns = [
        column for column in _MODEL_INPUT_COLUMNS if column not in dataset.column_names
    ]
    if missing_columns:
        raise ValueError(
            "Anchor dataset is missing required model columns: "
            f"{', '.join(sorted(missing_columns))}"
        )

    extra_columns = [
        column for column in dataset.column_names if column not in _MODEL_INPUT_COLUMNS
    ]
    if not extra_columns:
        return dataset
    return dataset.remove_columns(extra_columns)


@dataclass
class AnchorPool:
    """A frozen anchor set, sampled once and replayed in a deterministic order."""

    records: List[Dict[str, Any]] = field(default_factory=list)
    seed: int = 0

    def __post_init__(self) -> None:
        self._hashes = hash_set(self.records)

    @property
    def hashes(self) -> set[str]:
        """Return the distinct scenario hashes (not the row count: one row per scenario and rule)."""
        return set(self._hashes)

    def __len__(self) -> int:
        """Return the row count."""
        return len(self.records)

    @property
    def n_scenarios(self) -> int:
        return len(self._hashes)

    def batches(self, size: int, cycles: int = 1) -> Iterable[List[Dict[str, Any]]]:
        """Yield fixed-size batches, reshuffled per cycle from a seeded RNG."""
        if size <= 0:
            raise ValueError(f"batch size must be positive, got {size}")
        for cycle in range(cycles):
            order = list(self.records)
            # hash() of a tuple of ints is stable across processes
            random.Random(hash((self.seed, cycle))).shuffle(order)
            for start in range(0, len(order), size):
                yield order[start : start + size]


def build_anchor_pool(
    candidates: Sequence[Mapping[str, Any]],
    size: int,
    seed: int = 0,
    # Collection, not Iterable: read twice
    exclude: Optional[Collection[Mapping[str, Any]]] = None,
) -> AnchorPool:
    """Sample an anchor set of `size`, excluding anything in `exclude`; fewer candidates than `size` is refused."""
    if size <= 0:
        raise ValueError(f"anchor size must be positive, got {size}")
    excluded = hash_set(exclude) if exclude is not None else set()
    eligible = [
        record for record in candidates if record_hash(record) not in excluded
    ]
    if len(eligible) < size:
        raise ValueError(
            f"only {len(eligible)} of {len(candidates)} candidates are outside "
            f"the excluded set, fewer than the {size} requested"
        )
    # sorted first, with the rule id breaking ties, so the sample depends on the seed and the contents only
    eligible.sort(key=_row_sort_key)
    chosen = random.Random(seed).sample(eligible, size)
    pool = AnchorPool(records=[dict(record) for record in chosen], seed=seed)
    if exclude is not None:
        assert_disjoint(pool.records, exclude, "anchor", "excluded")
    return pool


def stratified_anchor_pool(
    candidates: Sequence[Mapping[str, Any]],
    size: int,
    label_field: str = "ground_truth",
    seed: int = 0,
) -> AnchorPool:
    """Sample an anchor set with each label represented in proportion, every label present given at least one slot."""
    if size <= 0:
        raise ValueError(f"anchor size must be positive, got {size}")
    strata: Dict[str, List[Mapping[str, Any]]] = {}
    unlabelled = 0
    for record in candidates:
        label = record.get(label_field)
        # blank is not a label class
        if label is None or not str(label).strip():
            unlabelled += 1
            continue
        strata.setdefault(str(label).strip(), []).append(record)
    if not strata:
        raise ValueError(
            f"no candidate carries a non-blank {label_field!r}; use "
            "build_anchor_pool for an unlabelled pool rather than getting a "
            "silent uniform draw"
        )
    labelled = sum(len(rows) for rows in strata.values())
    if labelled < size:
        raise ValueError(
            f"only {labelled} of {len(candidates)} candidates carry a "
            f"{label_field!r} ({unlabelled} blank or missing), fewer than the "
            f"{size} requested"
        )

    if size < len(strata):
        raise ValueError(
            f"size {size} is smaller than the {len(strata)} labels present; a "
            "stratified pool that omits a label is not stratified"
        )

    # one per label first, so a rare label is not rounded to zero
    allocation = {label: 1 for label in strata}
    remaining = size - len(strata)
    for label, rows in strata.items():
        extra = min(len(rows) - 1, int(remaining * len(rows) / labelled))
        allocation[label] += extra
    # ties on the label name, never on insertion order
    for label in sorted(strata, key=lambda name: (-len(strata[name]), name)):
        while sum(allocation.values()) < size and allocation[label] < len(strata[label]):
            allocation[label] += 1

    rng = random.Random(seed)
    chosen: List[Dict[str, Any]] = []
    for label in sorted(strata):
        rows = sorted(strata[label], key=_row_sort_key)
        chosen.extend(dict(row) for row in rng.sample(rows, allocation[label]))
    return AnchorPool(records=chosen, seed=seed)


def split_train_and_anchor(
    records: Sequence[Mapping[str, Any]],
    anchor_size: int,
    seed: int = 0,
    holdout: Optional[Collection[Mapping[str, Any]]] = None,
) -> tuple[List[Dict[str, Any]], AnchorPool]:
    """Return `(train_records, anchor_pool)`: the anchor set drawn from within the training records, which are verified
    disjoint from `holdout`."""
    holdout_hashes = hash_set(holdout) if holdout is not None else set()
    train = [
        dict(record)
        for record in records
        if record_hash(record) not in holdout_hashes
    ]
    if len(train) < len(records):
        logger.info(
            "Dropped %d of %d records that appear in the holdout set.",
            len(records) - len(train), len(records),
        )
    pool = build_anchor_pool(train, anchor_size, seed)
    assert_subset(pool.records, train, "anchor", "train")
    if holdout is not None:
        assert_disjoint(train, holdout, "train", "holdout")
    return train, pool
