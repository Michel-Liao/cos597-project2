from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Iterable, Iterator, List, Mapping, Optional, Callable, Tuple

from ruleforge.core.artifacts import write_text_atomically
from ruleforge.core.constants import INTENT_TRACE_FNAME, POSTERIOR_SAMPLE_FNAME
from ruleforge.core.files import process_jsonl_file
from ruleforge.optimize.run_artifacts import rule_set_digest
from ruleforge.rulesets.rules import build_rule_set_string_from_file, format_rule, rule_identity
from ruleforge.tasks.history import (
    CHANGED_RULES_INTENT_METHOD,
    IntentGate,
    _RUBRIC_MAP,
)

if TYPE_CHECKING:
    from ruleforge.optimize.judging import ValidatedJudge

logger = logging.getLogger(__name__)

#: Greedy, so the same ruleset scores the same on every episode.
DEFAULT_INTENT_TEMPERATURE = 0.0
DEFAULT_INTENT_SEED = 16
#: At temperature 0 a retry repeats the same reply, so one is enough to rule out a passing failure.
GREEDY_TRIES = 2
#: The methods that judge only the rules a revision changed or added, one call a rule and draw: a run's
#: `IntentScorer` scores them, and only they may be drawn more than once a rule (`intent_draws_allowed`).
DRAWN_INTENT_METHODS = (CHANGED_RULES_INTENT_METHOD,)
#: What the changed-rules method's scoring appends to in the directory it scores a ruleset in, one JSON row each:
#: every rubric call (`draw`: the rule, its text's digest, the draw and its seed, the prompt and the call's trace)
#: and every rule text whose draws all gave a score (`scored`: the entry kept for the run). A scoring that judged
#: nothing, every changed rule's text having been scored before, appends nothing.
INTENT_DRAWS_FNAME = "intent_draws.jsonl"
INTENT_RESULT_FNAME = "intent_penalty.json"


class IntentScoringError(ValueError):
    """The rubric gave no usable reply for a revision: the candidate is skipped, never scored as no penalty."""


def intent_draws_allowed(method: str, draws: int) -> bool:
    """Return whether the rubric of intent method `method` may be drawn `draws` times a rule: once under any method,
    and more than once only under one of `DRAWN_INTENT_METHODS`. A run's config and its `IntentScorer` both hold a
    setting to this."""
    return draws == 1 or (draws > 1 and method in DRAWN_INTENT_METHODS)


def calculate_intent_penalty_rubric(per_rule_scores: List[Dict[str, Any]], max_score: int) -> float:
    """Return the worst per-rule score divided by `max_score`, in [0, 1]; 0.0 without scores."""
    if max_score <= 0:
        return 0.0
    worst = max((r["score"] for r in per_rule_scores), default=0)
    return worst / max_score


def _rule_identities(rule_set_path: Path) -> Dict[tuple, str]:
    identities: Dict[tuple, str] = {}
    for rule in process_jsonl_file(rule_set_path):
        rule_id = str(rule.get("id", "")).strip()
        if not rule_id:
            continue
        identities.setdefault(rule_identity(rule_id), rule_id)
    return identities


def _detect_deleted_rules(original_path: Path, revised_path: Path) -> List[str]:
    original = _rule_identities(original_path)
    revised = _rule_identities(revised_path)
    return sorted(
        raw_id for key, raw_id in original.items() if key not in revised
    )


def _format_rubric(rubric: Dict[str, str]) -> str:
    return "\n".join(f"  {score} - {desc}" for score, desc in rubric.items())


def _build_intent_prompt(original_ruleset: str, revised_ruleset: str, rubric_str: str, max_score: int) -> str:
    return f"""You are an expert at evaluating rule revisions. The revisions are made by a rule amender tasked with refining the language of the rules to make them less ambiguous. Your task is to assess how well the Revised Ruleset preserves the intent of the Original Ruleset.

# Task Details
You must assign a score to each revised rule based on the given Scoring Rubric. Compare each rule in the Revised Ruleset to its corresponding rule in the Original Ruleset (match them by the "id" field). If a rule in the Revised Ruleset does not have a corresponding "id" in the Original Ruleset, evaluate it in the context of the Original Ruleset as a whole. For each Revised Rule, assign an integer score from 0 (best) to {max_score} (worst) using the rubric below. If a Revised Rule is identical to its corresponding Original Rule, assign it a score of 0.

# Scoring Rubric
{rubric_str}

# OUTPUT FORMAT
Return a valid JSON object with this exact structure:
{{
  "rules": [
    {{
      "id": "<id of the revised rule>",
      "reasoning": "<brief explanation for the assigned score>",
      "score": <integer score from 0 to {max_score}>
    }}
  ]
}}
Score ALL revised rules, including those that are unchanged (score 0).

# Original Ruleset:
{original_ruleset}

# Revised Ruleset:
{revised_ruleset}
"""


def _names_one_rule(reply_id: str, rule_ids: Iterable[str]) -> bool:
    """Return whether a reply's id is one of `rule_ids` or holds a single number: `rule_identity` joins every digit, so
    'Rules 1 and 2' and 'Rule 1.2' would both read as Rule 12."""
    return reply_id in rule_ids or len(re.findall(r"\d+", reply_id)) <= 1


def _checked_scores(parsed: Any, rule_ids: Iterable[str], max_score: int) -> Optional[List[Dict[str, Any]]]:
    """Return a reply's per-rule scores, or None unless it scores every rule of `rule_ids` exactly once with an integer
    from 0 to `max_score`."""
    entries = parsed.get("rules") if isinstance(parsed, dict) else None
    if not isinstance(entries, list):
        return None
    rule_ids = list(rule_ids)
    expected = {rule_identity(rule_id) for rule_id in rule_ids}
    scored: Dict[tuple, Dict[str, Any]] = {}
    for entry in entries:
        rule_id, score = (entry.get("id"), entry.get("score")) if isinstance(entry, dict) else (None, None)
        if not isinstance(rule_id, str) or type(score) is not int or not 0 <= score <= max_score:
            return None
        identity = rule_identity(rule_id.strip())
        if not _names_one_rule(rule_id.strip(), rule_ids) or identity not in expected or identity in scored:
            return None
        scored[identity] = {"id": rule_id, "score": score, "reasoning": entry.get("reasoning", "")}
    return list(scored.values()) if len(scored) == len(expected) else None


def run_intent_rubric(
    initial_rule_set_path: Path,
    revised_rule_set_path: Path,
    rubric: Dict[str, str],
    backend: "ValidatedJudge",
    output_dir: Path,
    temperature: float = DEFAULT_INTENT_TEMPERATURE,
    seed: int = DEFAULT_INTENT_SEED,
) -> Dict[str, Any]:
    """Score a revision against the original ruleset with an LLM rubric and return the result dict."""
    max_score = max(int(k) for k in rubric.keys())

    # a deleted rule is the maximum penalty
    deleted_rule_ids = _detect_deleted_rules(initial_rule_set_path, revised_rule_set_path)
    if deleted_rule_ids:
        logger.info(f"Rule deletion detected ({len(deleted_rule_ids)} rules deleted: {deleted_rule_ids}). Setting intent penalty to 1.0.")
        result = _build_intent_result_rubric(
            penalty=1.0,
            per_rule_scores=[],
            max_score=max_score,
            rule_deletion_detected=True,
            deleted_rule_ids=deleted_rule_ids,
        )
        _save_intent_result(result, output_dir)
        return result

    original_str = build_rule_set_string_from_file(initial_rule_set_path)
    revised_str = build_rule_set_string_from_file(revised_rule_set_path)
    rubric_str = _format_rubric(rubric)
    prompt = _build_intent_prompt(original_str, revised_str, rubric_str, max_score)

    entry = {"system_prompt": prompt, "user_prompt": ""}
    revised_ids = list(_rule_identities(revised_rule_set_path).values())
    results, traces = backend.generate_with_json_validation_and_traces(
        [entry],
        temperature=temperature,
        seed=seed,
        num_tries=min(GREEDY_TRIES, backend.num_tries) if temperature == 0 else None,
        check=lambda parsed: _checked_scores(parsed, revised_ids, max_score) is not None,
    )
    # the trace is written before parsing, so an unparseable response is still on disk
    _save_intent_trace({"prompt": entry, **traces[0]}, output_dir)
    per_rule_scores = _checked_scores(results[0], revised_ids, max_score)
    if per_rule_scores is None:
        raise IntentScoringError(f"The intent rubric did not score every revised rule of {revised_rule_set_path} "
                                 f"exactly once with an integer from 0 to {max_score}")
    penalty = calculate_intent_penalty_rubric(per_rule_scores, max_score)
    result = _build_intent_result_rubric(
        penalty=penalty,
        per_rule_scores=per_rule_scores,
        max_score=max_score,
        rule_deletion_detected=False,
        deleted_rule_ids=[],
    )
    _save_intent_result(result, output_dir)
    return result


def _build_intent_result_rubric(
    penalty: float,
    per_rule_scores: List[Dict[str, Any]],
    max_score: int,
    rule_deletion_detected: bool,
    deleted_rule_ids: List[str],
) -> Dict[str, Any]:
    logger.info(f"Intent penalty: {penalty} (max_score={max_score})")
    for r in per_rule_scores:
        if r["score"] > 0:
            logger.info(f"  {r['id']}: score={r['score']} — {r['reasoning']}")
    return {
        "penalty": penalty,
        "per_rule_scores": per_rule_scores,
        "max_score": max_score,
        "rule_deletion_detected": rule_deletion_detected,
        "deleted_rule_ids": deleted_rule_ids,
    }


def _save_intent_trace(trace: Dict[str, Any], output_dir: Optional[Path]) -> None:
    if output_dir is None:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / INTENT_TRACE_FNAME, "w", encoding="utf-8") as f:
        json.dump(trace, f, indent=2, ensure_ascii=False)


def _save_intent_result(result: Dict[str, Any], output_dir: Optional[Path]) -> None:
    if output_dir is None:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / INTENT_RESULT_FNAME, "w") as f:
        json.dump(result, f, indent=2)


#: A rule's identity (`rule_identity`) and the SHA-256 of its revised text: what a kept score is kept under.
RuleKey = Tuple[Tuple[bool, str], str]


def _text_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _rules_by_identity(rule_set_path: Path) -> Dict[tuple, Dict[str, Any]]:
    """Return a ruleset file's rules by the rule each id names, in order: the first row of each, less a row with no
    id (as the deletion check reads the file)."""
    rules: Dict[tuple, Dict[str, Any]] = {}
    for rule in process_jsonl_file(rule_set_path):
        rule_id = str(rule.get("id", "")).strip()
        if rule_id:
            rules.setdefault(rule_identity(rule_id), rule)
    return rules


def changed_rules(original_path: Path, revised_path: Path) -> List[Tuple[Dict[str, Any], Optional[Dict[str, Any]]]]:
    """Return each rule of the revised ruleset whose text is not its original's, in the revised file's order, with
    the original rule its id names (None for a rule the original ruleset lacks). A rule's text is compared as
    written: a ruleset the optimizer reads back from its own lines keeps an untouched rule's text to the
    character."""
    original = _rules_by_identity(original_path)
    return [(rule, original.get(identity)) for identity, rule in _rules_by_identity(revised_path).items()
            if identity not in original or original[identity]["rule"] != rule["rule"]]


def _build_rule_prompt(original_ruleset: str, original_rule: Optional[str], revised_rule: str, rubric_str: str,
                       max_score: int) -> str:
    compared = ("Compare the Revised Rule to the Original Rule it revises." if original_rule is not None else
                "The Revised Rule has no corresponding rule in the Original Ruleset: evaluate it in the context of "
                "the Original Ruleset as a whole.")
    shown = original_rule if original_rule is not None else "(none: the Revised Rule was added)"
    return f"""You are an expert at evaluating rule revisions. The revisions are made by a rule amender tasked with refining the language of the rules to make them less ambiguous. Your task is to assess how well the Revised Rule preserves the intent of the Original Ruleset.

# Task Details
You must assign one score to the Revised Rule based on the given Scoring Rubric. {compared} The Original Ruleset is given for context only: score the Revised Rule alone. Assign an integer score from 0 (best) to {max_score} (worst) using the rubric below.

# Scoring Rubric
{rubric_str}

# OUTPUT FORMAT
Return a valid JSON object with this exact structure:
{{
  "reasoning": "<brief explanation for the assigned score>",
  "score": <integer score from 0 to {max_score}>
}}

# Original Ruleset:
{original_ruleset}

# Original Rule:
{shown}

# Revised Rule:
{revised_rule}
"""


def _checked_score(parsed: Any, max_score: int) -> Optional[Dict[str, Any]]:
    """Return a one-rule reply's score and reasoning, or None unless it holds an integer score from 0 to
    `max_score`."""
    score = parsed.get("score") if isinstance(parsed, dict) else None
    if type(score) is not int or not 0 <= score <= max_score:
        return None
    return {"score": score, "reasoning": str(parsed.get("reasoning", ""))}


def _append_rows(rows: Iterable[Mapping[str, Any]], output_dir: Optional[Path]) -> None:
    """Add `rows` to the directory's `INTENT_DRAWS_FNAME`. The file is written whole through a rename, so a scoring
    that dies as it writes leaves the rows it had and never part of a row, which `IntentScorer.restore` would
    refuse."""
    rows = list(rows)
    if output_dir is None or not rows:
        return
    path = output_dir / INTENT_DRAWS_FNAME
    held = path.read_text(encoding="utf-8") if path.is_file() else ""
    write_text_atomically(path, held + "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def run_changed_rules_rubric(
    initial_rule_set_path: Path,
    revised_rule_set_path: Path,
    rubric: Dict[str, str],
    backend: "ValidatedJudge",
    output_dir: Optional[Path],
    temperature: float = DEFAULT_INTENT_TEMPERATURE,
    seed: int = DEFAULT_INTENT_SEED,
    *,
    draws: int = 1,
    kept: Optional[Dict[RuleKey, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Score a revision by the rules it changed or added and return the result dict. Each such rule is judged alone,
    `draws` times (draw k of every rule in one batch, at seed `seed + k`), against the original ruleset and the rule
    it revises, and scores the mean of its draws; a rule whose text is its original's is not judged and has no
    entry. The penalty is the worst rule's score over the rubric's maximum, 0.0 for a revision that changes none.
    `kept` holds the entries of rule texts scored before (`RuleKey`): one found there is not judged again, and each
    rule scored here is added. A rule one of whose draws gave no usable reply is judged no further and not kept, and
    the revision raises `IntentScoringError` once the other rules' draws are in; `INTENT_DRAWS_FNAME` records the
    calls made either way. A deleted rule is the maximum penalty and nothing is judged."""
    if draws < 1:
        raise ValueError(f"draws={draws!r}: the rubric is drawn at least once a rule")
    kept = {} if kept is None else kept
    max_score = max(int(k) for k in rubric.keys())
    deleted_rule_ids = _detect_deleted_rules(initial_rule_set_path, revised_rule_set_path)
    if deleted_rule_ids:
        logger.info("Rule deletion detected (%d rules deleted: %s). Setting intent penalty to 1.0.",
                    len(deleted_rule_ids), deleted_rule_ids)
        result = {**_build_intent_result_rubric(1.0, [], max_score, True, deleted_rule_ids),
                  "method": CHANGED_RULES_INTENT_METHOD}
        _save_intent_result(result, output_dir)
        return result

    original_str = build_rule_set_string_from_file(initial_rule_set_path)
    rubric_str = _format_rubric(rubric)
    changed = []
    for rule, original in changed_rules(initial_rule_set_path, revised_rule_set_path):
        key = (rule_identity(str(rule["id"]).strip()), _text_digest(rule["rule"]))
        changed.append((key, rule, original))
    pending: Dict[RuleKey, Dict[str, Any]] = {}
    for key, rule, original in changed:
        if key not in kept and key not in pending:
            prompt = _build_rule_prompt(original_str, None if original is None else format_rule(original),
                                        format_rule(rule), rubric_str, max_score)
            pending[key] = {"rule_id": str(rule["id"]).strip(), "added": original is None,
                            "prompt": {"system_prompt": prompt, "user_prompt": ""}, "draws": []}
    failed: List[RuleKey] = []
    for draw in range(draws):
        asked = [key for key in pending if key not in failed]
        if not asked:
            break
        results, traces = backend.generate_with_json_validation_and_traces(
            [pending[key]["prompt"] for key in asked],
            temperature=temperature,
            seed=seed + draw,
            num_tries=min(GREEDY_TRIES, backend.num_tries) if temperature == 0 else None,
            check=lambda parsed: _checked_score(parsed, max_score) is not None,
        )
        # the calls are recorded before their replies are read, so an unusable reply is still on disk
        _append_rows(({"kind": "draw", "rule_id": pending[key]["rule_id"], "text_sha256": key[1], "draw": draw,
                       "seed": seed + draw, "prompt": pending[key]["prompt"], **trace}
                      for key, trace in zip(asked, traces)), output_dir)
        for key, parsed in zip(asked, results):
            checked = _checked_score(parsed, max_score)
            if checked is None:
                failed.append(key)
            else:
                pending[key]["draws"].append(checked)
    scored = {key: _kept_entry(key, entry) for key, entry in pending.items() if key not in failed}
    _append_rows(({"kind": "scored", **entry} for entry in scored.values()), output_dir)
    kept.update(scored)
    if failed:
        raise IntentScoringError(f"The intent rubric gave no integer score from 0 to {max_score} for a draw of "
                                 f"{', '.join(pending[key]['rule_id'] for key in failed)} of "
                                 f"{revised_rule_set_path}")
    per_rule_scores = [{**kept[key], "id": str(rule["id"]).strip()} for key, rule, _ in changed]
    worst = max((entry["score"] for entry in per_rule_scores), default=0.0)
    result = {**_build_intent_result_rubric(worst / max_score if max_score > 0 else 0.0, per_rule_scores, max_score,
                                            False, []), "method": CHANGED_RULES_INTENT_METHOD}
    _save_intent_result(result, output_dir)
    return result


def _kept_entry(key: RuleKey, judged: Mapping[str, Any]) -> Dict[str, Any]:
    """Return what a run keeps of a rule text whose draws all gave a score: its mean, each draw and its reasoning."""
    draws = [draw["score"] for draw in judged["draws"]]
    return {"id": judged["rule_id"], "score": sum(draws) / len(draws), "draws": draws,
            "reasoning": [draw["reasoning"] for draw in judged["draws"]], "text_sha256": key[1],
            "added": judged["added"]}


def gate_verdict(result: Mapping[str, Any], threshold: float, changed: Iterable[str]) -> IntentGate:
    """Return what a rubric result says of a gate at `threshold`, over the rules whose ids `changed` names (those the
    ruleset changed or added): the worst of their scores and their average (both 0.0 with none) and whether the
    ruleset passes, which it does when no rule was deleted and the worst score is below the threshold. A score the
    result holds for another rule is no part of the verdict: a whole-ruleset method scores the rules a revision left
    alone too, and one of those cannot keep a ruleset from being kept. A deletion's worst score is the rubric's
    maximum and it has no average: no rule was judged."""
    if result.get("rule_deletion_detected"):
        return IntentGate(threshold=float(threshold), worst=float(result["max_score"]), mean=None, passed=False)
    scores = {rule_identity(str(entry["id"]).strip()): float(entry["score"]) for entry in result["per_rule_scores"]}
    over = [scores[identity] for identity in (rule_identity(rule_id) for rule_id in changed) if identity in scores]
    worst = max(over, default=0.0)
    return IntentGate(threshold=float(threshold), worst=worst, mean=sum(over) / len(over) if over else 0.0,
                      passed=worst < threshold)


def _recorded_rows(path: Path) -> Iterator[Tuple[int, Dict[str, Any]]]:
    """Yield each row of an `INTENT_DRAWS_FNAME` file with its line number. Raises ValueError for a line that is not
    a JSON object of kind `draw` or `scored`: the file is written whole, so such a line is damage."""
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{number}: not a JSON row ({error.msg}): the run's intent scores cannot be "
                                 "taken up from a damaged record") from error
            if not isinstance(row, dict) or row.get("kind") not in ("draw", "scored"):
                raise ValueError(f"{path}:{number}: not a row of kind 'draw' or 'scored': the run's intent scores "
                                 "cannot be taken up from a damaged record")
            yield number, row


def _entry_problem(entry: Mapping[str, Any], draws: int, max_score: int) -> Optional[str]:
    """Return why a kept entry read back from a record is not one a scoring of `draws` draws on a rubric of 0 to
    `max_score` wrote (`_kept_entry`), or None when it is."""
    if set(entry) != {"id", "score", "draws", "reasoning", "text_sha256", "added"}:
        return f"a kept score holds the fields {sorted(entry)}"
    if not isinstance(entry["id"], str) or not entry["id"].strip() or not isinstance(entry["added"], bool):
        return "a kept score names no rule, or does not say whether the rule was added"
    if not isinstance(entry["text_sha256"], str) or re.fullmatch(r"[0-9a-f]{64}", entry["text_sha256"]) is None:
        return f"{entry['id']}'s kept score names no SHA-256 of a rule's text"
    scores, reasons = entry["draws"], entry["reasoning"]
    if (not isinstance(scores, list) or len(scores) != draws
            or any(type(score) is not int or not 0 <= score <= max_score for score in scores)):
        return (f"{entry['id']}'s kept score holds the draws {scores!r}, where this run's rubric draws {draws} "
                f"integers from 0 to {max_score} a rule")
    if (not isinstance(reasons, list) or len(reasons) != draws
            or any(not isinstance(reason, str) for reason in reasons)):
        return f"{entry['id']}'s kept score does not hold one reason for each of its {draws} draws"
    score = entry["score"]
    if type(score) not in (int, float) or not math.isclose(score, sum(scores) / draws, abs_tol=1e-9):
        return f"{entry['id']}'s kept score is {score!r}, which is not the mean of its draws {scores!r}"
    return None


def _recorded_result(path: Path, max_score: int) -> Dict[str, Any]:
    """Return the whole-ruleset result an `INTENT_RESULT_FNAME` file holds. Raises ValueError unless it is what
    `run_intent_rubric` writes: an object with every rule's integer score from 0 to `max_score` and the penalty those
    scores make, or a deletion's maximum penalty."""
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{path}: not JSON ({error.msg}): the run's intent scores cannot be taken up from a damaged "
                         "record") from error
    scores = result.get("per_rule_scores") if isinstance(result, dict) else None
    sound = isinstance(scores, list) and all(
        isinstance(score, dict) and isinstance(score.get("id"), str) and type(score.get("score")) is int
        and 0 <= score["score"] <= max_score for score in scores)
    if sound:
        penalty = 1.0 if result.get("rule_deletion_detected") else calculate_intent_penalty_rubric(scores, max_score)
        sound = (result.get("max_score") == max_score and type(result.get("penalty")) in (int, float)
                 and math.isclose(result["penalty"], penalty, abs_tol=1e-9))
    if not sound:
        raise ValueError(f"{path}: not an intent result of integer scores from 0 to {max_score} with the penalty "
                         "they make: the run's intent scores cannot be taken up from a record that is not what its "
                         "scoring wrote")
    return result


class IntentScorer:
    """A run's intent rubric: one method, its sampling and, with `gate` above 0, the score at or above which a rule
    keeps its ruleset from being kept (`gate_verdict`, in each result's `gate`). What it has scored it keeps for the
    run, so that a ruleset scored twice has one result: under the changed-rules method each rule text's entry (a
    text is judged once, whichever rulesets hold it), and under a whole-ruleset method with a gate each ruleset's
    result by its rules' ids and text (without a gate that method judges every time it is asked, as a run without
    this class did). The scores are kept against one original ruleset, the run's: `score` refuses another.
    `restore` takes up what an earlier run's directories hold."""

    def __init__(self, backend: "ValidatedJudge", *, method: str, temperature: float = DEFAULT_INTENT_TEMPERATURE,
                 seed: int = DEFAULT_INTENT_SEED, draws: int = 1, gate: float = 0.0) -> None:
        if method not in INTENT_METHODS and method not in DRAWN_INTENT_METHODS:
            raise ValueError(f"Unknown intent_method: {method!r}. Valid: {[*INTENT_METHODS, *DRAWN_INTENT_METHODS]}")
        if not intent_draws_allowed(method, draws):
            raise ValueError(f"draws={draws!r}: intent method {method!r} is drawn once a rule, and only "
                             f"{list(DRAWN_INTENT_METHODS)} one or more times")
        self.backend = backend
        #: The original ruleset every score kept is against: the first one `score` is given.
        self.initial_rule_set_path: Optional[Path] = None
        self.method = method
        self.temperature = temperature
        self.seed = seed
        self.draws = draws
        self.gate = float(gate)
        #: The changed-rules method's entries, by rule and text.
        self.rules: Dict[RuleKey, Dict[str, Any]] = {}
        #: A whole-ruleset method's results under a gate, by the ruleset's digest (`rule_set_digest`).
        self.rulesets: Dict[str, Dict[str, Any]] = {}

    def score(self, initial_rule_set_path: Path, revised_rule_set_path: Path,
              output_dir: Optional[Path]) -> Dict[str, Any]:
        """Return the rubric's result for the ruleset at `revised_rule_set_path` against the original at
        `initial_rule_set_path`, written to `output_dir` as the method writes it (`INTENT_RESULT_FNAME`, with the
        gate's verdict under a gate). Raises `IntentScoringError` when the rubric gave no usable reply (nothing is
        then kept for what it failed on) and ValueError for another original than the one scored against before."""
        initial, revised = Path(initial_rule_set_path), Path(revised_rule_set_path)
        if self.initial_rule_set_path is None:
            self.initial_rule_set_path = initial
        elif initial != self.initial_rule_set_path:
            raise ValueError(f"this rubric keeps its scores against {self.initial_rule_set_path}, and is asked to "
                             f"score against {initial}: a run has one original ruleset")
        if self.method == CHANGED_RULES_INTENT_METHOD:
            result = run_changed_rules_rubric(initial, revised, _RUBRIC_MAP[self.method], self.backend, output_dir,
                                              temperature=self.temperature, seed=self.seed, draws=self.draws,
                                              kept=self.rules)
        elif self.gate <= 0:
            return compute_intent_penalty(initial, revised, self.backend, self.method, output_dir,
                                          temperature=self.temperature, seed=self.seed)
        else:
            key = rule_set_digest(revised)
            if key not in self.rulesets:
                self.rulesets[key] = compute_intent_penalty(initial, revised, self.backend, self.method, output_dir,
                                                            temperature=self.temperature, seed=self.seed)
            result = dict(self.rulesets[key])
        if self.gate > 0:
            changed = [str(rule["id"]).strip() for rule, _ in changed_rules(initial, revised)]
            result = {**result, "gate": gate_verdict(result, self.gate, changed)}
            _save_intent_result(result, output_dir)
        return result

    def unscored(self, initial_rule_set_path: Path, revised_rule_set_path: Path) -> List[str]:
        """Return the ids of the rules `score` would send the judge for the ruleset at `revised_rule_set_path`,
        reading both files and changing nothing: under the changed-rules method the changed or added rules whose
        text has no kept entry, and under a whole-ruleset method every rule of a ruleset with no kept result (all of
        them without a gate, when nothing is kept). An empty list for a ruleset that deletes a rule: no method judges
        one."""
        initial, revised = Path(initial_rule_set_path), Path(revised_rule_set_path)
        if _detect_deleted_rules(initial, revised):
            return []
        if self.method == CHANGED_RULES_INTENT_METHOD:
            return [str(rule["id"]).strip() for rule, _ in changed_rules(initial, revised)
                    if (rule_identity(str(rule["id"]).strip()), _text_digest(rule["rule"])) not in self.rules]
        if self.gate > 0 and rule_set_digest(revised) in self.rulesets:
            return []
        return [str(rule["id"]).strip() for rule in _rules_by_identity(revised).values()]

    def restore(self, directories: Iterable[Path]) -> None:
        """Take up what an earlier run under this rubric kept, from `directories`, each a directory that run scored
        rulesets in or under (an episode's rule-amendment directory): every rule text's entry its scorings recorded
        (the `scored` rows of `INTENT_DRAWS_FNAME`) and, for a whole-ruleset method under a gate, every result
        beside the ruleset it scored. The records are read strictly, since a score taken up is never judged again:
        a line that is no JSON row of the file's two kinds, a kept entry without this rubric's number of draws, each
        an integer of the rubric's range, or whose score is not their mean, a result that is not the method's, and
        two records of one text or ruleset that differ are each refused (ValueError naming the file, and the line of
        a row)."""
        max_score = max(int(level) for level in _RUBRIC_MAP[self.method])
        for directory in directories:
            if self.method == CHANGED_RULES_INTENT_METHOD:
                for path in sorted(Path(directory).rglob(INTENT_DRAWS_FNAME)):
                    for number, row in _recorded_rows(path):
                        if row["kind"] != "scored":
                            continue
                        entry = {name: value for name, value in row.items() if name != "kind"}
                        problem = _entry_problem(entry, self.draws, max_score)
                        if problem is not None:
                            raise ValueError(f"{path}:{number}: {problem}: the run's intent scores cannot be taken "
                                             "up from a record that is not what its scoring wrote")
                        self._keep(self.rules, (rule_identity(entry["id"]), entry["text_sha256"]), entry, path)
            elif self.gate > 0:
                for path in sorted(Path(directory).rglob(INTENT_RESULT_FNAME)):
                    rule_set = path.with_name(POSTERIOR_SAMPLE_FNAME)
                    result = _recorded_result(path, max_score)
                    if rule_set.is_file() and not result.get("rule_deletion_detected"):
                        result.pop("gate", None)
                        self._keep(self.rulesets, rule_set_digest(rule_set), result, path)

    @staticmethod
    def _keep(kept: Dict[Any, Dict[str, Any]], key: Any, entry: Dict[str, Any], path: Path) -> None:
        if kept.setdefault(key, entry) != entry:
            raise ValueError(f"{path} records another intent score than the run kept for the same text "
                             f"({entry!r}, and {kept[key]!r} before): a run scores a text once")


def _rubric_method(key: str) -> Callable[..., Dict[str, Any]]:

    def method(
        initial_rule_set_path: Path,
        revised_rule_set_path: Path,
        backend: "ValidatedJudge",
        output_dir: Path,
        temperature: float = DEFAULT_INTENT_TEMPERATURE,
        seed: int = DEFAULT_INTENT_SEED,
    ) -> Dict[str, Any]:
        return run_intent_rubric(
            initial_rule_set_path,
            revised_rule_set_path,
            _RUBRIC_MAP[key],
            backend,
            output_dir,
            temperature=temperature,
            seed=seed,
        )

    method.__name__ = method.__qualname__ = f"intent_{key}"
    return method


intent_rubric_orig_standards = _rubric_method("rubric_orig_standards")


def compute_intent_penalty(
    initial_rule_set_path: Path,
    revised_rule_set_path: Path,
    backend: "ValidatedJudge",
    intent_method: str,
    output_dir: Path,
    temperature: float = DEFAULT_INTENT_TEMPERATURE,
    seed: int = DEFAULT_INTENT_SEED,
) -> Dict[str, Any]:
    """Return the intent penalty of a revised ruleset against the original, with its per-rule scores, by one of the
    whole-ruleset methods (`INTENT_METHODS`). Raises ValueError for another method: a method of
    `DRAWN_INTENT_METHODS` keeps each rule text's score for the run, which is an `IntentScorer`'s to do."""
    logger.info(f"Computing intent penalty with method: {intent_method}")
    if intent_method in DRAWN_INTENT_METHODS:
        raise ValueError(f"intent_method {intent_method!r} is scored by a run's IntentScorer, which keeps each rule "
                         f"text's score; one call scores the whole-ruleset methods {list(INTENT_METHODS.keys())}")
    intent_method_fn = INTENT_METHODS.get(intent_method)
    if intent_method_fn is None:
        raise ValueError(
            f"Unknown intent_method: {intent_method!r}. Valid: {list(INTENT_METHODS.keys())}"
        )
    return intent_method_fn(
        initial_rule_set_path,
        revised_rule_set_path,
        backend,
        output_dir,
        temperature=temperature,
        seed=seed,
    )


#: The whole-ruleset methods, by name: one call scores every rule of a revision.
INTENT_METHODS: Dict[str, Callable] = {
    "rubric_orig_standards": intent_rubric_orig_standards,
}
