from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Collection, Dict, Iterable, List, Optional, Sequence
import logging

from ruleforge.core.artifacts import compute_scenario_id
from ruleforge.core.files import process_jsonl_file
from ruleforge.tasks.spec import BaseTaskSpec
from ruleforge.tasks.history import (
    PenaltyBreakdownEntry,
    RASingleExperience,
    RewardDict,
    RewardWeights,
    SGSingleExperience,
)

from ruleforge.optimize.judging import run_judgments
from ruleforge.optimize.metrics.entropy import compute_entropy_from_evals, get_scenario_full_ruleset_entropy
from ruleforge.optimize.metrics.intent import DEFAULT_INTENT_SEED, DEFAULT_INTENT_TEMPERATURE, IntentScorer

from ruleforge.core.constants import (
    EVALUATIONS_FNAME,
    ENTROPY_FNAME,
    JUDGE_OUTPUTS_FNAME,
)

if TYPE_CHECKING:
    from ruleforge.optimize.judging import ValidatedJudge
    from ruleforge.optimize.metrics.inconsistency import InconsistencyStep

logger = logging.getLogger(__name__)

def aggregate_reward(
    entropy_reward: float,
    penalty_breakdown: Dict[str, PenaltyBreakdownEntry],
    per_scenario_rewards: List[RASingleExperience] | List[SGSingleExperience],
) -> RewardDict:
    """Return the reward dict: `effective_reward = entropy_reward - sum(penalty * weight)`, with the per-scenario rewards
    and the penalty breakdown."""
    weighted_sum = sum(p["value"] * p["weight"] for p in penalty_breakdown.values())
    effective_reward = entropy_reward - weighted_sum

    result: RewardDict = {
        "entropy_reward": entropy_reward,
        "regularization_penalty": weighted_sum,
        "effective_reward": effective_reward,
        "per_scenario_rewards": per_scenario_rewards,
        "penalty_breakdown": penalty_breakdown,
    }

    return result

def _full_ruleset_entropies(entropy_records: Iterable[Dict[str, Any]]) -> list[tuple[Dict[str, Any], float]]:
    """Return each entropy record with its full-ruleset entropy, in order, leaving out a record with none."""
    return [(r, value) for r in entropy_records if (value := get_scenario_full_ruleset_entropy(r)) is not None]


def _scored_entropy(
    task_spec: BaseTaskSpec,
    scenario_set_path: Path,
    rule_set_path: Path,
    output_dir: Path,
    backend: "ValidatedJudge",
    *,
    mode: str,
    rule_context: str,
    entropy_method: str,
    label: str,
    num_tries: int,
    max_retry_seconds: float | None,
    max_new_tokens: int | None,
    resume: bool = False,
    seed: int | None = None,
) -> tuple[list, list]:
    evaluation_path = output_dir / EVALUATIONS_FNAME
    run_judgments(
        scenario_set_path=scenario_set_path,
        rule_set_path=rule_set_path,
        backend=backend,
        task_spec=task_spec,
        judge_types=task_spec.judge_types,
        evaluation_mode=mode,
        output_path=evaluation_path,
        save_batch_size=task_spec.save_batch_size,
        evaluation_temperature=task_spec.evaluation_temperature,
        individual_rule_context=rule_context,
        raw_output_path=output_dir / JUDGE_OUTPUTS_FNAME,
        num_tries=num_tries,
        max_retry_seconds=max_retry_seconds,
        max_new_tokens=max_new_tokens,
        resume=resume,
        **({} if seed is None else {"seed": seed}),
    )
    entropy_records = compute_entropy_from_evals(
        evaluations_path=evaluation_path,
        output_path=output_dir / ENTROPY_FNAME,
        parse_fn=task_spec.parse_judgment,
        entropy_method=entropy_method,
    )
    scored = _full_ruleset_entropies(entropy_records)
    if len(scored) < len(entropy_records):
        logger.warning(
            "%s: %d of %d scenarios had no parseable full-ruleset "
            "judgment and were excluded from the entropy mean.",
            label,
            len(entropy_records) - len(scored),
            len(entropy_records),
        )
    return entropy_records, scored


def _ra_entropy_terms(scored: Sequence[tuple[Dict[str, Any], float]]) -> tuple[float, List[RASingleExperience]]:
    """Return the rule amender's entropy reward and per-scenario rewards from its scenarios' full-ruleset entropies, in
    the order scored: 1 - their mean (0.0 for none: an empty set must not score as perfect consensus), and 1 - each.
    Scoring and rescoring both take them from here, so a rescored reward is to the last bit what scoring the scenarios
    it keeps gives."""
    entropies = [value for _, value in scored]
    entropy_reward = 1.0 - sum(entropies) / len(entropies) if entropies else 0.0
    return entropy_reward, [RASingleExperience(scenario=record["scenario"], entropy_reward=1.0 - value)
                            for record, value in scored]


def compute_ra_reward_standard(
    task_spec: BaseTaskSpec,
    scenario_set_path: Path,
    rule_set_path: Path,
    output_dir: Path,
    backend: "ValidatedJudge",
    *,
    weights: RewardWeights,
    intent_temperature: float = DEFAULT_INTENT_TEMPERATURE,
    intent_seed: int = DEFAULT_INTENT_SEED,
    panel_num_tries: int = 1,
    panel_max_retry_seconds: float | None = None,
    panel_max_new_tokens: int | None = None,
    inconsistency: Optional["InconsistencyStep"] = None,
    candidate: int = 0,
    resume: bool = False,
    panel_seed: int | None = None,
    intent: Optional[IntentScorer] = None,
    intent_draws: int = 1,
) -> RewardDict:
    """Return the rule amender's reward: judge the scenarios, score entropy, score the intent penalty and the
    inconsistency rate (in the step `inconsistency`, as its candidate `candidate`), aggregate. A run's config sets the
    panel's attempts per judgment, its retry budget per flush and its output ceiling (`RewardSettings`). With `resume`,
    the panel's judgments `output_dir` already holds stand for the first scenarios of the set, in its order, and only
    the rest are judged: a candidate scored on the start of a set is then scored on all of it. `panel_seed` replaces
    the panel's seed.

    The intent rubric is judged when its penalty is weighted or an intent gate is set (`weights.intent_judged`), by
    the run's scorer `intent` (without one, by a scorer of this call's own under `weights`, drawing `intent_draws`
    times a rule, which keeps nothing for another call). Its result is then the breakdown's `intent` entry at the
    penalty's weight, so a weight of 0 leaves the reward what the other terms make it and the entry's details hold
    the gate's verdict."""

    evaluation_path = output_dir / EVALUATIONS_FNAME
    entropy_records, scored = _scored_entropy(
        task_spec, scenario_set_path, rule_set_path, output_dir, backend,
        mode="full", rule_context=task_spec.individual_rule_context,
        entropy_method=weights.entropy_method, label="RA reward", num_tries=panel_num_tries,
        max_retry_seconds=panel_max_retry_seconds, max_new_tokens=panel_max_new_tokens, resume=resume,
        seed=panel_seed,
    )
    if not entropy_records:
        # an empty scenario set must not score as perfect consensus
        logger.warning(f"No entropy records for {evaluation_path}; RA entropy reward set to 0.0")
    entropy_reward, per_scenario_rewards = _ra_entropy_terms(scored)

    penalty_breakdown = {}
    if weights.intent_judged:
        scorer = intent if intent is not None else IntentScorer(
            backend, method=weights.intent_method, temperature=intent_temperature, seed=intent_seed,
            draws=intent_draws, gate=weights.intent_gate)
        intent_result = scorer.score(task_spec.initial_rule_set_path, rule_set_path, output_dir)
        penalty_breakdown["intent"] = PenaltyBreakdownEntry(value=intent_result["penalty"], weight=weights.intent,
                                                            details=intent_result)
    if weights.inconsistency > 0:
        if inconsistency is None:
            raise ValueError("an inconsistency weight above 0 is scored in its step's term (RuleAmendmentEnv.reset)")
        result = inconsistency.score(rule_set_path, scenario_set_path, output_dir, candidate=candidate)
        penalty_breakdown["inconsistency"] = PenaltyBreakdownEntry(
            value=result["rate"], weight=weights.inconsistency, details=result)
    reward_dict = aggregate_reward(
        entropy_reward=entropy_reward,
        penalty_breakdown=penalty_breakdown,
        per_scenario_rewards=per_scenario_rewards,
    )

    logger.info(f"Rule Amendment Reward: {reward_dict}")
    return reward_dict


def rescore_ra_reward_standard(
    reward: RewardDict,
    output_dir: Path,
    left_out: Collection[str],
    rate: Optional[Dict[str, Any]] = None,
) -> RewardDict:
    """Return `reward`, scored in `output_dir`, without the scenarios `left_out`, its inconsistency penalty set to `rate`
    when given; refuse when that directory's entropies do not give the reward as judged."""
    path = output_dir / ENTROPY_FNAME
    scored = _full_ruleset_entropies(process_jsonl_file(path))
    if _ra_entropy_terms(scored) != (reward["entropy_reward"], reward["per_scenario_rewards"]):
        raise ValueError(f"{path} does not hold the entropies its reward was scored from, so it cannot be rescored")
    return _ra_reward_over(
        reward, [(record, value) for record, value in scored
                 if compute_scenario_id(record["scenario"]) not in left_out], rate)


def _ra_reward_over(reward: RewardDict, scored: Sequence[tuple[Dict[str, Any], float]],
                    rate: Optional[Dict[str, Any]]) -> RewardDict:
    """Return `reward` over the scenarios `scored` alone (entropy records with their full-ruleset entropies): its
    entropy terms from them, its penalties as they were but the inconsistency penalty set to `rate` when given."""
    entropy_reward, kept = _ra_entropy_terms(scored)
    penalties = dict(reward["penalty_breakdown"])
    if rate is not None:
        term = penalties["inconsistency"]
        penalties["inconsistency"] = PenaltyBreakdownEntry(value=rate["rate"], weight=term["weight"],
                                                           details={**term["details"], **rate})
    return aggregate_reward(entropy_reward=entropy_reward, penalty_breakdown=penalties, per_scenario_rewards=kept)


def restrict_ra_reward_standard(
    reward: RewardDict,
    output_dir: Path,
    scenario_ids: Collection[str],
    rate: Optional[Dict[str, Any]] = None,
) -> RewardDict:
    """Return `reward`, scored in `output_dir`, over the scenarios `scenario_ids` alone, its inconsistency penalty
    set to `rate` when given: what scoring those scenarios alone gives, by the terms a rescoring uses
    (`rescore_ra_reward_standard`). `reward` may be one already rescored, so it is not checked against the
    directory's entropies; a scenario of `scenario_ids` that directory holds no full-ruleset entropy for is refused
    (ValueError), since the reward would be over fewer scenarios than were named. A scenario the directory scored
    twice (a scenario set that held it twice) counts once, by its first entropy."""
    path = output_dir / ENTROPY_FNAME
    first: Dict[str, tuple[Dict[str, Any], float]] = {}
    for record, value in _full_ruleset_entropies(process_jsonl_file(path)):
        scenario_id = compute_scenario_id(record["scenario"])
        if scenario_id in scenario_ids:
            first.setdefault(scenario_id, (record, value))
    scored = list(first.values())
    if len(scored) != len(set(scenario_ids)):
        raise ValueError(f"{path} holds a full-ruleset entropy for {len(scored)} of the {len(set(scenario_ids))} "
                         "scenarios its reward is asked over, so that reward cannot be scored from it")
    return _ra_reward_over(reward, scored, rate)


def compute_sg_reward_standard(
    task_spec: BaseTaskSpec,
    scenario_set_path: Path,
    rule_set_path: Path,
    output_dir: Path,
    backend: "ValidatedJudge",
    *,
    weights: RewardWeights,
    panel_num_tries: int = 1,
    panel_max_retry_seconds: float | None = None,
    panel_max_new_tokens: int | None = None,
    panel_seed: int | None = None,
) -> RewardDict:
    """Return the scenario generator's reward: the mean full-ruleset entropy. A run's config sets the panel's attempts per
    judgment, its retry budget per flush and its output ceiling (`RewardSettings`). `panel_seed` replaces the panel's
    seed."""
    _, scored = _scored_entropy(
        task_spec, scenario_set_path, rule_set_path, output_dir, backend,
        mode="full", rule_context="isolated", entropy_method=weights.entropy_method, label="SG reward",
        num_tries=panel_num_tries, max_retry_seconds=panel_max_retry_seconds, max_new_tokens=panel_max_new_tokens,
        seed=panel_seed,
    )
    entropy_reward = (
        sum(value for _, value in scored) / len(scored) if scored else 0.0
    )

    per_scenario_rewards = [
        SGSingleExperience(
            scenario=record["scenario"],
            entropy_reward=value,
            penalty=0.0,
            effective_reward=value,
        )
        for record, value in scored
    ]

    reward_dict = aggregate_reward(entropy_reward=entropy_reward, penalty_breakdown={}, per_scenario_rewards=per_scenario_rewards)

    logger.info(f"Scenario Generation Reward: {reward_dict}")
    return reward_dict


def compute_ra_reward(
    ra_reward_method: str,
    task_spec: BaseTaskSpec,
    scenario_set_path: Path,
    rule_set_path: Path,
    output_dir: Path,
    backend: "ValidatedJudge",
    **settings: Any,
) -> RewardDict:
    """Return the rule amender's reward by the method `settings` names."""
    reward_fn = RA_REWARD_METHODS.get(ra_reward_method)
    if reward_fn is None:
        raise ValueError(f"Unknown RA reward method: {ra_reward_method!r}. Valid: {list(RA_REWARD_METHODS.keys())}")
    return reward_fn(task_spec, scenario_set_path, rule_set_path, output_dir, backend, **settings)


def compute_sg_reward(
    sg_reward_method: str,
    task_spec: BaseTaskSpec,
    scenario_set_path: Path,
    rule_set_path: Path,
    output_dir: Path,
    backend: "ValidatedJudge",
    **settings: Any,
) -> RewardDict:
    """Return the scenario generator's reward by the method `settings` names."""
    reward_fn = SG_REWARD_METHODS.get(sg_reward_method)
    if reward_fn is None:
        raise ValueError(f"Unknown SG reward method: {sg_reward_method!r}. Valid: {list(SG_REWARD_METHODS.keys())}")
    return reward_fn(task_spec, scenario_set_path, rule_set_path, output_dir, backend, **settings)


RA_REWARD_METHODS: Dict[str, Callable] = {
    "standard": compute_ra_reward_standard,
}

#: Each RA reward method's rescoring of its reward without some scenarios, by the method's name: a run that skips
#: scenarios compares a step's candidates with it.
RA_REWARD_RESCORING: Dict[str, Callable] = {
    "standard": rescore_ra_reward_standard,
}

SG_REWARD_METHODS: Dict[str, Callable] = {
    "standard": compute_sg_reward_standard,
}