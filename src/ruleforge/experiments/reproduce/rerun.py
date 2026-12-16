from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

from ruleforge.experiments.goldens import read_json_golden
from ruleforge.experiments.table import Golden

#: Sibling key suffixes that spell an interval's two bounds.
_BOUND_SUFFIXES = (("_low", "_high"), ("_lo", "_hi"))

#: Estimate keys tried when the bounds key carries no stem of its own.
_BARE_ESTIMATE_KEYS = ("mean", "estimate", "value", "change", "difference", "delta")

#: Booleans that only say a value lies near a threshold; a flip is noise, and the drift count still reports it.
_NOISE_FLAGS = frozenset({"holm_mc_margin"})

#: Counts by failure reason and by attempt are diagnostics, not claims: a new sample may hold other keys.
_DIAGNOSTIC_COUNTS = tuple(f"attempt_statistics.{key}" for key in ("invalid_components", "attempts_histogram"))


class RerunError(RuntimeError):
    """The rerun could not be checked at all: an unreadable file or an unknown golden name."""


@dataclass(frozen=True)
class Finding:
    """One thing the rerun did or did not preserve."""

    golden: str
    check: str
    path: str
    detail: str
    fatal: bool

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def render(self) -> str:
        return f"{self.golden}: {self.check} at {self.path or '.'}: {self.detail}"


@dataclass(frozen=True)
class Interval:
    """An estimate and the interval a golden commits it to; `key` identifies the interval inside its node."""

    key: str
    estimate_key: str | None
    estimate: float | None
    low: float
    high: float
    keys: tuple[str, ...]

    @property
    def name(self) -> str:
        return self.estimate_key or self.key

    def excludes_zero(self) -> bool:
        return self.low > 0.0 or self.high < 0.0

    def contains(self, value: float) -> bool:
        return self.low <= value <= self.high

    def overlaps(self, other: "Interval") -> bool:
        return self.low <= other.high and other.low <= self.high


def _numeric(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _bounds(value: Any) -> tuple[float, float] | None:
    if isinstance(value, list) and len(value) == 2 and all(_numeric(v) for v in value):
        return float(value[0]), float(value[1])
    return None


def _estimate_for(
    node: Mapping[str, Any], stem: str
) -> tuple[str | None, float | None]:
    """Return the sibling key holding the point estimate for a bounds key, trying the longest stem first."""
    candidates: List[str] = []
    while stem:
        candidates += [stem, f"{stem}_mean"]
        stem = stem.rpartition("_")[0]
    candidates += list(_BARE_ESTIMATE_KEYS)
    for key in candidates:
        if _numeric(node.get(key)):
            return key, float(node[key])
    return None, None


def intervals(node: Mapping[str, Any]) -> List[Interval]:
    """Return every estimate-plus-interval this node commits to: a `<stem>_ci` (or `ci`) pair, or sibling bound keys
    such as `ci_low`/`ci_high`."""
    found: List[Interval] = []
    for key in sorted(node):
        if key != "ci" and not key.endswith("_ci"):
            continue
        bounds = _bounds(node[key])
        if bounds is None:
            continue
        stem = key[: -len("_ci")] if key != "ci" else ""
        estimate_key, estimate = _estimate_for(node, stem)
        keys = (key,) if estimate_key is None else (key, estimate_key)
        found.append(
            Interval(key, estimate_key, estimate, bounds[0], bounds[1], keys)
        )

    for key in sorted(node):
        for low_suffix, high_suffix in _BOUND_SUFFIXES:
            if not key.endswith(low_suffix):
                continue
            high_key = key[: -len(low_suffix)] + high_suffix
            if not (_numeric(node.get(key)) and _numeric(node.get(high_key))):
                continue
            stem = key[: -len(low_suffix)]
            estimate_key, estimate = _estimate_for(node, stem)
            keys = (key, high_key)
            if estimate_key is not None:
                keys += (estimate_key,)
            found.append(
                Interval(
                    key,
                    estimate_key,
                    estimate,
                    float(node[key]),
                    float(node[high_key]),
                    keys,
                )
            )
    return found


def _join(path: str, key: str) -> str:
    return f"{path}.{key}" if path else key


def _interval_findings(
    golden: str,
    path: str,
    committed: Interval,
    rerun: Interval,
    counts: Dict[str, int],
) -> List[Finding]:
    """Containment, overlap and sign for one matched interval."""
    where = _join(path, committed.name)
    findings: List[Finding] = []

    if committed.estimate is not None and rerun.estimate is None:
        # A rerun without point estimates fails: containment is the strongest check.
        findings.append(
            Finding(
                golden,
                "missing",
                where,
                "the committed golden records a point estimate here and the "
                "rerun does not, so the containment check cannot run",
                fatal=True,
            )
        )

    if rerun.estimate is not None and committed.estimate is not None:
        counts["containment"] += 1
        if not committed.contains(rerun.estimate):
            findings.append(
                Finding(
                    golden,
                    "containment",
                    where,
                    f"rerun estimate {rerun.estimate:.6g} is outside the "
                    f"committed interval [{committed.low:.6g}, "
                    f"{committed.high:.6g}]",
                    fatal=True,
                )
            )
        # A direction counts only when the committed interval excludes zero.
        if committed.excludes_zero():
            counts["sign"] += 1
            if committed.estimate * rerun.estimate <= 0.0:
                findings.append(
                    Finding(
                        golden,
                        "sign",
                        where,
                        f"committed {committed.estimate:.6g} (interval "
                        f"excludes zero) but rerun {rerun.estimate:.6g}",
                        fatal=True,
                    )
                )

    counts["overlap"] += 1
    if not committed.overlaps(rerun):
        findings.append(
            Finding(
                golden,
                "overlap",
                where,
                f"committed [{committed.low:.6g}, {committed.high:.6g}] and "
                f"rerun [{rerun.low:.6g}, {rerun.high:.6g}] do not overlap",
                fatal=True,
            )
        )
    return findings


def _node_findings(
    golden: str,
    path: str,
    committed: Mapping[str, Any],
    rerun: Mapping[str, Any],
    tolerance: float,
    counts: Dict[str, int],
) -> List[Finding]:
    """Claim checks for one pair of mapping nodes."""
    findings: List[Finding] = []
    committed_intervals = intervals(committed)
    rerun_intervals = {interval.key: interval for interval in intervals(rerun)}
    consumed = {key for interval in committed_intervals for key in interval.keys}

    for interval in committed_intervals:
        counterpart = rerun_intervals.get(interval.key)
        if counterpart is None:
            findings.append(
                Finding(
                    golden,
                    "missing",
                    _join(path, interval.name),
                    "the committed golden carries an interval here and the "
                    "rerun does not, so the claim cannot be checked",
                    fatal=True,
                )
            )
            continue
        findings += _interval_findings(golden, path, interval, counterpart, counts)

    for key in sorted(set(committed) & set(rerun) - consumed - _NOISE_FLAGS):
        before, after = committed[key], rerun[key]
        if (_numeric(before) and not _numeric(after)) or (isinstance(before, bool) and not isinstance(after, bool)):
            # Null, a string or a container where a claim stood: a lost claim, not numeric drift.
            findings.append(
                Finding(
                    golden,
                    "missing",
                    _join(path, key),
                    f"committed {before!r}, rerun {after!r}: the rerun holds no "
                    f"{'boolean' if isinstance(before, bool) else 'number'} "
                    "here, so the claim cannot be checked",
                    fatal=True,
                )
            )
            continue
        if isinstance(before, bool):
            # A committed boolean is a claim: a flip is fatal.
            counts["flag"] += 1
            if before != after:
                findings.append(
                    Finding(
                        golden,
                        "flag",
                        _join(path, key),
                        f"committed {before}, rerun {after}: a boolean claim "
                        "flipped",
                        fatal=True,
                    )
                )
            continue
        if not (_numeric(before) and _numeric(after)):
            continue
        counts["bare_sign"] += 1
        # Both sides must clear the tolerance: a null contrast may wobble across zero.
        if before * after < 0.0 and min(abs(before), abs(after)) > tolerance:
            findings.append(
                Finding(
                    golden,
                    "sign",
                    _join(path, key),
                    f"committed {before:.6g}, rerun {after:.6g}: both exceed "
                    f"the tolerance {tolerance:g}, so this is a "
                    "direction change rather than noise",
                    fatal=True,
                )
            )
    return findings


def _carries_checkable(node: Any) -> bool:
    """Return whether the claim walk would check anything under this node: an interval or any numeric leaf."""
    if isinstance(node, Mapping):
        if intervals(node):
            return True
        return any(
            _numeric(value) or isinstance(value, bool)
            or _carries_checkable(value)
            for value in node.values()
        )
    if isinstance(node, list):
        return any(_carries_checkable(value) for value in node)
    return False


def _walk_pair(
    golden: str,
    path: str,
    committed: Any,
    rerun: Any,
    tolerance: float,
    counts: Dict[str, int],
    out: List[Finding],
) -> None:
    """Recurse the two structures in lockstep, checking each mapping node; a length mismatch on a list that carries
    claims is fatal."""
    if path.endswith(_DIAGNOSTIC_COUNTS):
        return
    if isinstance(committed, Mapping) and isinstance(rerun, Mapping):
        out += _node_findings(golden, path, committed, rerun, tolerance, counts)
        # A dropped key that carries claims is fatal. Keys only the rerun carries are `compare`'s business, and keys in
        # this node's own intervals are reported by `_node_findings`.
        consumed = {
            key for interval in intervals(committed) for key in interval.keys
        }
        for key in sorted(set(committed) - set(rerun) - consumed - _NOISE_FLAGS):
            if (_numeric(committed[key]) or isinstance(committed[key], bool)
                    or _carries_checkable(committed[key])):
                out.append(
                    Finding(
                        golden,
                        "missing",
                        _join(path, key),
                        "the committed golden carries checkable claims under "
                        "this key and the rerun does not carry the key at "
                        "all, so every claim check under it never ran",
                        fatal=True,
                    )
                )
        for key in sorted(set(committed) & set(rerun)):
            _walk_pair(golden, _join(path, key), committed[key], rerun[key], tolerance, counts, out)
        return
    if isinstance(committed, list) and isinstance(rerun, list):
        if len(committed) == len(rerun):
            for index, (before, after) in enumerate(zip(committed, rerun)):
                _walk_pair(golden, f"{path}[{index}]", before, after, tolerance, counts, out)
        elif _carries_checkable(committed):
            out.append(
                Finding(
                    golden,
                    "missing",
                    f"{path}[]",
                    f"the committed list has {len(committed)} entries and the "
                    f"rerun {len(rerun)}, so the claim checks under it never "
                    "ran; a curve or table that gained or lost a row is a "
                    "structural change, not numeric drift",
                    fatal=True,
                )
            )
        return
    if isinstance(committed, (Mapping, list)) and _carries_checkable(committed):
        # A claim-bearing subtree the rerun holds as null, a scalar or the
        # other container: every check under it would silently never run.
        out.append(
            Finding(
                golden,
                "missing",
                path,
                "the committed golden carries checkable claims under this "
                f"{'mapping' if isinstance(committed, Mapping) else 'list'} "
                f"and the rerun holds {type(rerun).__name__} here, so every "
                "claim check under it never ran",
                fatal=True,
            )
        )


def claim_findings(
    golden: str,
    committed: Any,
    rerun: Any,
    tolerance: float,
) -> tuple[List[Finding], Dict[str, int]]:
    """Every containment, overlap and sign check the two structures support."""
    counts = {"containment": 0, "overlap": 0, "sign": 0, "bare_sign": 0,
              "flag": 0}
    findings: List[Finding] = []
    _walk_pair(golden, "", committed, rerun, tolerance, counts, findings)
    return findings, counts


def _leaves_equal(before: Any, after: Any, tolerance: float) -> bool:
    if isinstance(before, bool) or isinstance(after, bool):
        return before is after
    if isinstance(before, (int, float)) and isinstance(after, (int, float)):
        if isinstance(before, int) and isinstance(after, int):
            return before == after
        if before == after:
            return True
        # Two NaNs are equal; a NaN against a number is not.
        if before != before or after != after:
            return before != before and after != after
        return abs(float(before) - float(after)) <= tolerance
    return before == after


def _walk(before: Any, after: Any, tolerance: float, path: str, out: Dict[str, Any]) -> None:
    def key(suffix: Any) -> str:
        return f"{path}{suffix}" if path else str(suffix)

    if isinstance(before, Mapping) and isinstance(after, Mapping):
        for name in sorted(set(before) | set(after)):
            child = key(f".{name}" if path else name)
            if name not in before:
                out[child] = {"was": None, "now": after[name], "kind": "added"}
            elif name not in after:
                out[child] = {"was": before[name], "now": None, "kind": "removed"}
            else:
                _walk(before[name], after[name], tolerance, child, out)
        return
    if isinstance(before, list) and isinstance(after, list):
        if len(before) != len(after):
            out[path or "."] = {"was": len(before), "now": len(after), "kind": "length"}
            return
        for index, (b, a) in enumerate(zip(before, after)):
            _walk(b, a, tolerance, key(f"[{index}]"), out)
        return
    if not _leaves_equal(before, after, tolerance):
        out[path or "."] = {"was": before, "now": after, "kind": "changed"}


def differences(before: Any, after: Any, tolerance: float = 0.0) -> Dict[str, Any]:
    """Return what moved between two goldens, keyed by path; numbers within ``tolerance`` match."""
    found: Dict[str, Any] = {}
    _walk(before, after, tolerance, "", found)
    return found


def read_golden(path: Path) -> Any:
    """Read a golden from disk."""
    return read_json_golden(Path(path), "golden", error=RerunError)


def verify_golden(golden: Golden, committed: Any, rerun: Any) -> Dict[str, Any]:
    """Check one golden's claims against one rerun of it."""
    tolerance = golden.rerun_tolerance
    findings: List[Finding] = []
    moved = differences(committed, rerun, tolerance)
    if moved:
        paths = sorted(moved)
        findings.append(
            Finding(
                golden.name, "drift", "",
                f"{len(paths)} value(s) differ beyond tolerance {tolerance:g} (e.g. {', '.join(paths[:3])})",
                # A tolerance of 0.0 is a claim of exactness; elsewhere drift is advisory and the claim checks decide.
                fatal=tolerance == 0.0,
            )
        )
    claims, counts = claim_findings(golden.name, committed, rerun, tolerance)
    findings += claims
    return {
        "name": golden.name,
        "path": golden.path,
        "status": "checked",
        "tolerance": tolerance,
        "differences": len(moved),
        "difference_paths": sorted(moved)[:5],
        "checks_run": counts,
        "findings": [finding.as_dict() for finding in findings],
    }


def select(goldens: Sequence[Golden], only: Sequence[str] = ()) -> List[Golden]:
    """Return the goldens to check, in the given order; an unknown ``only`` name raises."""
    if not only:
        return list(goldens)
    known = {golden.name for golden in goldens}
    unknown = sorted(set(only) - known)
    if unknown:
        raise RerunError(f"no golden named {', '.join(unknown)}; known names are {', '.join(sorted(known))}")
    return [golden for golden in goldens if golden.name in set(only)]


def verify_rerun(goldens: Sequence[Golden], repo_root: Path, rerun_root: Path) -> Dict[str, Any]:
    """Judge a rerun tree against every golden in ``goldens``."""
    reports: List[Dict[str, Any]] = []
    for golden in goldens:
        committed_path, rerun_path = Path(repo_root) / golden.path, Path(rerun_root) / golden.path
        if not committed_path.is_file():
            raise RerunError(f"{golden.path} is in the experiment table but not committed at {committed_path}")
        if not rerun_path.is_file():
            missing = Finding(golden.name, "missing", golden.path,
                              f"the rerun tree has no {golden.path}, so its claims were not checked", fatal=True)
            reports.append({"name": golden.name, "path": golden.path, "status": "skipped",
                            "reason": f"no rerun artifact at {rerun_path}", "findings": [missing.as_dict()]})
            continue
        reports.append(verify_golden(golden, read_golden(committed_path), read_golden(rerun_path)))

    findings = [finding for report in reports for finding in report["findings"]]
    fatal = [finding for finding in findings if finding["fatal"]]
    return {
        "tool": "verify_rerun",
        "goldens": reports,
        "fatal": fatal,
        "advisory": [finding for finding in findings if not finding["fatal"]],
        "ok": not fatal,
    }
