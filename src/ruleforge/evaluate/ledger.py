from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Sequence

from ruleforge.evaluate.identity import (
    RETRY_SCOPE_COMPONENT,
    RETRY_SCOPE_SCENARIO_BUNDLE,
    RETRY_SCOPES,
)
from ruleforge.scenarios.manifest import SAMPLING_SCHEMA_VERSION
from ruleforge.core.errors import SamplingDesignError
from ruleforge.core.artifacts import write_jsonl_records
from ruleforge.core.resume import count_complete_jsonl_records

logger = logging.getLogger(__name__)

LEDGER_FNAME = "attempts.jsonl"
RAW_OUTPUTS_FNAME = "raw_outputs.jsonl"

STATUS_ACCEPTED = "accepted"
STATUS_REJECTED = "rejected"
STATUS_TRANSPORT_FAILED = "transport_failed"
ATTEMPT_STATUSES = (STATUS_ACCEPTED, STATUS_REJECTED, STATUS_TRANSPORT_FAILED)
# The statuses that consume a semantic attempt: every component was generated and judged.
SEMANTIC_STATUSES = (STATUS_ACCEPTED, STATUS_REJECTED)


class LedgerError(SamplingDesignError):
    """Raised when a ledger violates an invariant it is meant to guarantee."""


def raw_output_sha256(text: Optional[str]) -> Optional[str]:
    """Digest of a component's raw text, or None when nothing came back."""
    if text is None:
        return None
    return hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest()


@dataclass(frozen=True)
class ComponentRecord:
    """One component of one attempted bundle, as the ledger records it."""

    component_id: str
    valid: bool
    failure_reason: Optional[str]
    judgment: Optional[str]
    finish_reason: Optional[str]
    generation_seed: Optional[int]
    seed_sent: bool
    raw_output_sha256: Optional[str]
    provider_request_ref: Optional[str] = None
    request_block_ref: Optional[str] = None
    rule_judgments: Optional[dict[str, str]] = None
    preempted_rules: tuple[str, ...] = ()
    # Lets a rebuilt trace prove it shows the prompt the judge saw.
    prompt_sha256: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["preempted_rules"] = list(self.preempted_rules)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ComponentRecord":
        data = dict(payload)
        data["preempted_rules"] = tuple(data.get("preempted_rules") or ())
        return cls(**data)


@dataclass(frozen=True)
class AttemptRecord:
    """One attempted bundle: the immutable scientific key plus its outcome. A ``component``-scope row carries only the
    components its attempt generated. ``judged_on`` is the stack digest of a local judge's run."""

    campaign_id: str
    condition_id: str
    scenario_id: str
    decoder_draw_id: int
    semantic_attempt_id: int
    request_block_id: str
    status: str
    seed_capability: str
    components: tuple[ComponentRecord, ...]
    started_at: str
    completed_at: str
    failure_reason: Optional[str] = None
    schema_version: int = SAMPLING_SCHEMA_VERSION
    retry_scope: str = RETRY_SCOPE_SCENARIO_BUNDLE
    judged_on: Optional[str] = None

    def __post_init__(self) -> None:
        if self.status not in ATTEMPT_STATUSES:
            raise LedgerError(f"unknown attempt status {self.status!r}")
        if self.retry_scope not in RETRY_SCOPES:
            raise LedgerError(f"unknown retry scope {self.retry_scope!r}")
        if self.schema_version != SAMPLING_SCHEMA_VERSION:
            raise LedgerError(
                f"attempt record schema_version {self.schema_version!r} is not "
                f"{SAMPLING_SCHEMA_VERSION}"
            )
        if self.status == STATUS_ACCEPTED and not all(c.valid for c in self.components):
            raise LedgerError("an accepted attempt cannot carry an invalid component")

    @property
    def key(self) -> tuple[str, int]:
        return (self.scenario_id, self.decoder_draw_id)

    @property
    def consumes_attempt(self) -> bool:
        return self.status in SEMANTIC_STATUSES

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["components"] = [component.to_dict() for component in self.components]
        if self.retry_scope == RETRY_SCOPE_SCENARIO_BUNDLE:
            del payload["retry_scope"]
        if self.judged_on is None:
            del payload["judged_on"]
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "AttemptRecord":
        data = dict(payload)
        try:
            data["components"] = tuple(
                ComponentRecord.from_dict(item) for item in data.get("components", [])
            )
            return cls(**data)
        except TypeError as error:
            raise LedgerError(f"malformed attempt record: {error}") from error


def raw_row_key(row: Mapping[str, Any]) -> tuple[str, int, str]:
    """Return the ledger row a raw row belongs to: (scenario, attempt, block)."""
    return (
        str(row["scenario_id"]),
        int(row["semantic_attempt_id"]),
        str(row["request_block_id"]),
    )


@dataclass
class LedgerState:
    """What a draw's ledger says, indexed for the runner and the gate."""

    records: list[AttemptRecord] = field(default_factory=list)
    accepted: dict[str, AttemptRecord] = field(default_factory=dict)
    attempts_consumed: dict[str, int] = field(default_factory=dict)
    transport_failures: dict[str, int] = field(default_factory=dict)
    block_ids: set[str] = field(default_factory=set)
    vouched: set[tuple[str, str]] = field(default_factory=set)
    retry_scope: Optional[str] = None
    # Component scope: each scenario's bundle, and the components settled so far with their rows.
    bundles: dict[str, tuple[str, ...]] = field(default_factory=dict)
    settled: dict[str, dict[str, tuple[AttemptRecord, ComponentRecord]]] = field(default_factory=dict)

    def next_attempt(self, scenario_id: str) -> int:
        return self.attempts_consumed.get(scenario_id, 0)

    def is_accepted(self, scenario_id: str) -> bool:
        return scenario_id in self.accepted

    def components_at(self, scenario_id: str, attempt: int, bundle: Sequence[str]) -> tuple[str, ...]:
        """Return the components of ``bundle`` a component-scope ``attempt`` generates: those no earlier attempt
        settled."""
        settled = self.settled.get(scenario_id, {})
        return tuple(
            cid for cid in bundle if cid not in settled or settled[cid][0].semantic_attempt_id >= attempt
        )

    def accepted_components(self, scenario_id: str) -> dict[str, tuple[AttemptRecord, ComponentRecord]]:
        """An accepted bundle's components, in bundle order, each with the row that generated it."""
        record = self.accepted[scenario_id]
        if record.retry_scope == RETRY_SCOPE_SCENARIO_BUNDLE:
            return {component.component_id: (record, component) for component in record.components}
        settled = self.settled[scenario_id]
        return {cid: settled[cid] for cid in self.bundles[scenario_id]}

    def accepted_bundle(self, scenario_id: str) -> AttemptRecord:
        """Return the accepted row with every component of the accepted bundle, under either scope."""
        record = self.accepted[scenario_id]
        if record.retry_scope == RETRY_SCOPE_SCENARIO_BUNDLE:
            return record
        components = tuple(component for _, component in self.accepted_components(scenario_id).values())
        return replace(record, components=components)

    def add(self, record: AttemptRecord, *, where: str = "") -> None:
        """Index one more row, enforcing the ledger's invariants."""
        sid = record.scenario_id
        if self.retry_scope not in (None, record.retry_scope):
            raise LedgerError(
                f"{where} was recorded under retry scope {record.retry_scope!r}; the ledger's rows are "
                f"{self.retry_scope!r}, and one draw is retried one way"
            )
        if sid in self.accepted:
            raise LedgerError(
                f"{where} attempts scenario {sid[:12]} after it was already "
                "accepted; a key is immutable once accepted"
            )
        if (sid, record.request_block_id) in self.vouched:
            raise LedgerError(
                f"{where} records block {record.request_block_id} twice for "
                f"scenario {sid[:12]}"
            )
        consumed = self.attempts_consumed.get(sid, 0)
        if record.semantic_attempt_id != consumed:
            raise LedgerError(
                f"{where} has semantic_attempt_id {record.semantic_attempt_id} for "
                f"scenario {sid[:12]}; the ledger holds {consumed} consumed "
                f"attempt(s), so {consumed} was expected"
            )
        if record.retry_scope == RETRY_SCOPE_COMPONENT:
            self._settle(record, where)
        self.retry_scope = record.retry_scope
        self.records.append(record)
        self.block_ids.add(record.request_block_id)
        self.vouched.add((sid, record.request_block_id))
        if record.consumes_attempt:
            self.attempts_consumed[sid] = consumed + 1
            self.transport_failures[sid] = 0
            if record.status == STATUS_ACCEPTED:
                self.accepted[sid] = record
        else:
            self.transport_failures[sid] = self.transport_failures.get(sid, 0) + 1

    def _settle(self, record: AttemptRecord, where: str) -> None:
        # Under component scope, which answer is accepted can depend on per-prompt transport history. The error is
        # independent of the answer that never came back, so the accepted distribution is not biased.
        sid = record.scenario_id
        carried = tuple(component.component_id for component in record.components)
        bundle = self.bundles.get(sid, carried)
        settled = self.settled.get(sid, {})
        expected = tuple(cid for cid in bundle if cid not in settled)
        if not carried or carried != expected:
            raise LedgerError(
                f"{where} carries components {list(carried)} for scenario {sid[:12]}; its unsettled "
                f"components are {list(expected)}"
            )
        if record.consumes_attempt:
            newly = {c.component_id: (record, c) for c in record.components if c.valid}
            if (len(newly) == len(carried)) != (record.status == STATUS_ACCEPTED):
                raise LedgerError(
                    f"{where} is {record.status!r} for scenario {sid[:12]} with "
                    f"{len(carried) - len(newly)} component(s) left unsettled; a component-scope row is "
                    "accepted exactly when it settles the last"
                )
            settled = {**settled, **newly}
        self.bundles[sid] = bundle
        self.settled[sid] = settled


class DrawLedger:
    """Reader and writer for one draw directory's ledger and raw outputs."""

    def __init__(
        self,
        directory: Path | str,
        *,
        campaign_id: str,
        condition_id: str,
        decoder_draw_id: int,
    ) -> None:
        self.directory = Path(directory)
        self.campaign_id = campaign_id
        self.condition_id = condition_id
        self.decoder_draw_id = int(decoder_draw_id)

    @property
    def ledger_path(self) -> Path:
        return self.directory / LEDGER_FNAME

    @property
    def raw_path(self) -> Path:
        return self.directory / RAW_OUTPUTS_FNAME


    def _check_identity(self, record: AttemptRecord, line: int) -> None:
        expected = (self.campaign_id, self.condition_id, self.decoder_draw_id)
        actual = (record.campaign_id, record.condition_id, record.decoder_draw_id)
        if actual != expected:
            raise LedgerError(
                f"{self.ledger_path}:{line} belongs to {actual}, not {expected}"
            )

    def load(self, *, repair: bool = False) -> LedgerState:
        """Read the ledger and index it, checking every invariant. ``repair`` truncates a torn trailing record and drops
        unvouched raw rows; without it a torn tail is refused."""
        state = LedgerState()
        n_rows = count_complete_jsonl_records(self.ledger_path, repair=repair)
        if self.ledger_path.exists():
            with self.ledger_path.open("rb") as handle:
                for line, raw in enumerate(handle, start=1):
                    if line > n_rows:
                        # Nothing after a torn record can be trusted.
                        raise LedgerError(
                            f"{self.ledger_path} has a torn trailing record; "
                            "load with repair=True from the runner, or fix it by hand"
                        )
                    record = AttemptRecord.from_dict(json.loads(raw))
                    self._check_identity(record, line)
                    state.add(record, where=f"{self.ledger_path}:{line}")
        if repair:
            self._drop_orphan_raw_rows(state)
        return state

    def _drop_orphan_raw_rows(self, state: LedgerState) -> None:
        count_complete_jsonl_records(self.raw_path, repair=True)
        if not self.raw_path.exists():
            return
        vouched = {
            (r.scenario_id, r.semantic_attempt_id, r.request_block_id)
            for r in state.records
        }
        kept: list[dict[str, Any]] = []
        dropped = 0
        for row in self.iter_raw():
            if raw_row_key(row) in vouched:
                kept.append(row)
            else:
                dropped += 1
        if dropped:
            logger.warning(
                "%s: dropping %d raw output row(s) no ledger row vouches for (an "
                "interrupted block; the bundle will be attempted again)",
                self.raw_path,
                dropped,
            )
            write_jsonl_records(self.raw_path, kept)

    def iter_raw(self) -> Iterator[dict[str, Any]]:
        """Stream raw-output rows, in the order they were written."""
        if not self.raw_path.exists():
            return
        with self.raw_path.open("r", encoding="utf-8") as handle:
            for raw in handle:
                if raw.strip():
                    yield json.loads(raw)


    def append(
        self,
        records: Sequence[AttemptRecord],
        raw_rows: Sequence[Mapping[str, Any]],
    ) -> None:
        """Append one block's raw rows, then its ledger rows, durably."""
        self.directory.mkdir(parents=True, exist_ok=True)
        for record in records:
            self._check_identity(record, 0)
        if raw_rows:
            self._append_lines(self.raw_path, (dict(row) for row in raw_rows))
        if records:
            self._append_lines(self.ledger_path, (record.to_dict() for record in records))

    @staticmethod
    def _append_lines(path: Path, payloads) -> None:
        with path.open("a", encoding="utf-8") as handle:
            handle.writelines(
                json.dumps(payload, ensure_ascii=False) + "\n" for payload in payloads
            )
            handle.flush()
            os.fsync(handle.fileno())
