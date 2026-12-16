from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from ruleforge.optimize.metrics.inconsistency import InconsistencyJudging, InconsistencyStep
from ruleforge.optimize.metrics.intent import DRAWN_INTENT_METHODS, IntentScorer, intent_draws_allowed
from ruleforge.optimize.metrics.reward import compute_ra_reward, compute_sg_reward
from ruleforge.optimize.agents.rlm.sandbox import MAX_JUDGED_SCENARIOS
from ruleforge.optimize.config import OptimizeConfig
from ruleforge.optimize.screening import Screening
from ruleforge.tasks.history import RewardDict, RewardWeights

if TYPE_CHECKING:
    from ruleforge.optimize.judging import ValidatedJudge

_DEFAULTS = OptimizeConfig()
#: The `rule_amendment` keys a config must set.
WEIGHT_KEYS = {"intent": "intent_weight", "entropy_method": "entropy_method", "intent_method": "intent_method"}
#: The rule-vs-ruleset penalty, which is not computed: a config may name it at these values and no others.
RETIRED_PENALTY = {"smrc_weight": 0.0, "smrc_method": "hierarchical_all_rules"}
_ABSENT = object()


def _given(config: Any, key: str, default: Any) -> Any:
    section, name = key.split(".")
    return getattr(getattr(config, section), name, default)


def _finite(config: Any, key: str, default: float, *, positive: bool = False) -> float:
    given = _given(config, key, default)
    if (isinstance(given, bool) or not isinstance(given, (int, float)) or not 0 <= given < math.inf
            or (positive and given == 0)):
        raise ValueError(f"{key}={given!r}: it must be a finite number {'above' if positive else 'of at least'} 0")
    return float(given)


def _count(config: Any, key: str, default: Optional[int], *, optional: bool = False) -> Optional[int]:
    given = _given(config, key, default)
    if optional and given is None:
        return None
    if isinstance(given, bool) or not isinstance(given, int) or given < 1:
        tail = ", or null" if optional else ""
        raise ValueError(f"{key}={given!r}: it must be a whole number of at least 1{tail}")
    return given


def _flag(config: Any, key: str, default: bool) -> bool:
    given = _given(config, key, default)
    if not isinstance(given, bool):
        raise ValueError(f"{key}={given!r}: it must be true or false")
    return given


def _path(config: Any, key: str) -> Optional[str]:
    given = _given(config, key, None)
    if given is not None and (not isinstance(given, str) or not given.strip()):
        raise ValueError(f"{key}={given!r}: it must be a file's path, or null")
    return given


def _dev_size(config: Any, default: int) -> int:
    """Return the judging tool's dev subset's size: no more scenarios than one `judge` message may name."""
    key = "rule_amendment.judge_tool_dev_size"
    given = _count(config, key, default)
    if given > MAX_JUDGED_SCENARIOS:
        raise ValueError(f"{key}={given}: a draft is judged on at most {MAX_JUDGED_SCENARIOS} scenarios")
    return given


def _fits(tool: bool, budget: Optional[int], dev_size: int) -> Optional[int]:
    """Return the judging tool's `budget`, refusing one of a tool that is on which a dev subset of `dev_size` is over:
    a session's `judge(patch)` on the dev subset would be refused every time."""
    if tool and budget is not None and budget < dev_size:
        raise ValueError(f"rule_amendment.judge_tool_budget={budget} is below rule_amendment.judge_tool_dev_size="
                         f"{dev_size}: a draft's judging on the dev subset would be over the session's budget")
    return budget


def _judge_tool(config: Any, section: str) -> bool:
    given = _flag(config, f"{section}.judge_tool", False)
    if given and not getattr(getattr(config, section), "rlm", False):
        raise ValueError(f"{section}.judge_tool=true gives a REPL agent's sessions a judging tool: set "
                         f"{section}.rlm=true too")
    return given


def _panel_budget(eval_cfg: Any) -> Optional[float]:
    budget = getattr(eval_cfg, "panel_max_retry_seconds", _DEFAULTS.panel_max_retry_seconds)
    if budget is None:
        return None
    if float(budget) <= 0:
        raise ValueError(f"eval_cfg.panel_max_retry_seconds={budget}: it must be positive, or null for no limit")
    return float(budget)


@dataclass(frozen=True)
class RewardSettings:
    """How a run scores both rewards and selects what they score: the rule amender's weights and methods, each reward's
    method, the intent rubric's sampling, the inconsistency term's temperature and rules per round, the panel's attempts
    per judgment, retry budget per flush and output ceiling (the last two the term's too), whether the run stops judging a scenario once a
    full-ruleset judgment of it ran out, whether each episode scores the current ruleset beside its candidates,
    whether the scenario generator adds only scenarios the accumulated set does not hold, whether its prompt lists
    every scenario its step generated, whether a step short of the target generates a second round, how a
    rule-amendment step screens its candidates (None: every one is scored on the whole set), and whether the REPL
    amender's sessions have the judging tool, with the scenarios a session may have judged (None: the step's set).
    Also the intent rubric's draws per changed rule, whether the term keeps its single-rule verdicts for the whole
    run, whether a step scores a ruleset it holds twice only once, the scenarios every rule-amendment step scores
    beside the accumulated ones, and the edits other runs kept that this one tries (None: none of either)."""

    weights: RewardWeights = field(default_factory=RewardWeights)
    ra_reward_method: str = "standard"
    sg_reward_method: str = "standard"
    intent_temperature: float = _DEFAULTS.intent_temperature
    intent_seed: int = _DEFAULTS.intent_seed
    inconsistency_temperature: float = _DEFAULTS.rule_amendment.inconsistency_temperature
    inconsistency_rules_per_round: int = _DEFAULTS.rule_amendment.inconsistency_rules_per_round
    panel_num_tries: int = _DEFAULTS.panel_num_tries
    panel_max_retry_seconds: Optional[float] = _DEFAULTS.panel_max_retry_seconds
    panel_max_new_tokens: Optional[int] = _DEFAULTS.panel_max_new_tokens
    skip_exhausted_scenarios: bool = _DEFAULTS.rule_amendment.skip_exhausted_scenarios
    score_incumbent: bool = _DEFAULTS.rule_amendment.score_incumbent
    intent_draws: int = _DEFAULTS.rule_amendment.intent_draws
    inconsistency_run_cache: bool = _DEFAULTS.rule_amendment.inconsistency_run_cache
    dedupe_candidates: bool = _DEFAULTS.rule_amendment.dedupe_candidates
    natural_scenario_path: Optional[str] = _DEFAULTS.rule_amendment.natural_scenario_path
    shared_edits_path: Optional[str] = _DEFAULTS.rule_amendment.shared_edits_path
    dedupe_accumulated_scenarios: bool = _DEFAULTS.scenario_generation.dedupe_accumulated_scenarios
    show_step_candidates: bool = _DEFAULTS.scenario_generation.show_step_candidates
    second_round: bool = _DEFAULTS.scenario_generation.second_round
    screening: Optional[Screening] = None
    judge_tool: bool = _DEFAULTS.rule_amendment.judge_tool
    judge_tool_budget: Optional[int] = _DEFAULTS.rule_amendment.judge_tool_budget
    judge_tool_dev_size: int = _DEFAULTS.rule_amendment.judge_tool_dev_size
    #: Whether the REPL generator's sessions have the judging tool, and the scenarios a batch's may have judged.
    sg_judge_tool: bool = _DEFAULTS.scenario_generation.judge_tool
    sg_judge_tool_budget: int = _DEFAULTS.scenario_generation.judge_tool_budget

    def inconsistency_judging(self) -> InconsistencyJudging:
        """Return how the inconsistency term judges: at its temperature and rules per round, within the panel's output
        ceiling and retry budget."""
        return InconsistencyJudging(temperature=self.inconsistency_temperature, max_new_tokens=self.panel_max_new_tokens,
                                    max_retry_seconds=self.panel_max_retry_seconds,
                                    rules_per_round=self.inconsistency_rules_per_round)

    def panel(self) -> dict[str, Any]:
        """Return the panel's settings as a reward method takes them; its output ceiling only when one is set."""
        ceiling = {} if self.panel_max_new_tokens is None else {"panel_max_new_tokens": self.panel_max_new_tokens}
        return {"panel_num_tries": self.panel_num_tries, "panel_max_retry_seconds": self.panel_max_retry_seconds,
                **ceiling}

    @classmethod
    def from_config(cls, config: Any) -> "RewardSettings":
        """Return the settings a run's config holds; a config lacking a reward weight or method, asking for the
        rule-vs-ruleset penalty or holding a setting out of its range is refused (a term temperature of 0, say: a retry
        at 0 would repeat the answer it retries), and so is an intent gate without a scored incumbent (a step whose
        every candidate the gate turns away has nothing else to keep), several rubric draws under a method that takes
        one, and a run-long cache of a term that is not weighted."""
        ra, sg, eval_cfg = config.rule_amendment, config.scenario_generation, config.eval_cfg
        term, generation = _DEFAULTS.rule_amendment, _DEFAULTS.scenario_generation
        given = {field: getattr(ra, key, _ABSENT) for field, key in WEIGHT_KEYS.items()}
        missing = [WEIGHT_KEYS[field] for field, value in given.items() if value is _ABSENT]
        if missing:
            raise ValueError(
                f"the run's config sets no rule_amendment.{', rule_amendment.'.join(missing)}: set each of the "
                f"reward's weights and methods ({', '.join(WEIGHT_KEYS.values())}; RAConfig's defaults are the "
                "paper's, and a task spec's own default does not apply)")
        for key, recorded in RETIRED_PENALTY.items():
            value = getattr(ra, key, _ABSENT)
            if value is not _ABSENT and value != recorded:
                raise ValueError(
                    f"the run's config sets rule_amendment.{key}={value!r}, but this version computes no "
                    f"rule-vs-ruleset penalty: remove the key (or set it to {recorded!r})")
        weights = RewardWeights(
            intent=float(given["intent"]),
            entropy_method=str(given["entropy_method"]),
            intent_method=str(given["intent_method"]),
            inconsistency=_finite(config, "rule_amendment.inconsistency_weight", term.inconsistency_weight),
            inconsistency_feedback=_flag(config, "rule_amendment.inconsistency_feedback", term.inconsistency_feedback),
            intent_gate=_finite(config, "rule_amendment.intent_gate", term.intent_gate),
            no_verdict_rules=_flag(config, "rule_amendment.no_verdict_rules", term.no_verdict_rules),
        )
        score_incumbent = _flag(config, "rule_amendment.score_incumbent", term.score_incumbent)
        if weights.intent_gate > 0 and not score_incumbent:
            raise ValueError(f"rule_amendment.intent_gate={weights.intent_gate:g} keeps a candidate over the gate from "
                             "being kept, so a step needs its current ruleset scored to keep in its place: set "
                             "rule_amendment.score_incumbent=true")
        dedupe_candidates = _flag(config, "rule_amendment.dedupe_candidates", term.dedupe_candidates)
        if dedupe_candidates and not score_incumbent:
            raise ValueError("rule_amendment.dedupe_candidates leaves unscored a candidate that repeats the step's "
                             "current ruleset, and without a scored incumbent that ruleset competes only through "
                             "such a candidate: the best of the others would replace it whatever it scored. Set "
                             "rule_amendment.score_incumbent=true")
        shared_edits_path = _path(config, "rule_amendment.shared_edits_path")
        if shared_edits_path is not None and not score_incumbent:
            raise ValueError(f"rule_amendment.shared_edits_path={shared_edits_path} has each step try one shared "
                             "edit on its current ruleset as an extra candidate, which is compared with that "
                             "ruleset scored on the same scenarios: set rule_amendment.score_incumbent=true")
        intent_draws = _count(config, "rule_amendment.intent_draws", term.intent_draws)
        if not intent_draws_allowed(weights.intent_method, intent_draws):
            raise ValueError(f"rule_amendment.intent_draws={intent_draws} draws the rubric more than once a rule, "
                             f"which rule_amendment.intent_method={weights.intent_method!r} does not: set one of "
                             f"{list(DRAWN_INTENT_METHODS)}, or leave the draws at 1")
        run_cache = _flag(config, "rule_amendment.inconsistency_run_cache", term.inconsistency_run_cache)
        if run_cache and weights.inconsistency <= 0:
            raise ValueError("rule_amendment.inconsistency_run_cache keeps the verdicts of the inconsistency term, "
                             "which an inconsistency weight of 0 never judges: weigh the term or leave the cache off")
        return cls(
            weights=weights,
            ra_reward_method=str(getattr(ra, "ra_reward_method", "standard")),
            sg_reward_method=str(getattr(sg, "sg_reward_method", "standard")),
            intent_temperature=float(getattr(eval_cfg, "intent_temperature", _DEFAULTS.intent_temperature)),
            intent_seed=int(getattr(eval_cfg, "intent_seed", _DEFAULTS.intent_seed)),
            inconsistency_temperature=_finite(config, "rule_amendment.inconsistency_temperature",
                                              term.inconsistency_temperature, positive=True),
            inconsistency_rules_per_round=_count(config, "rule_amendment.inconsistency_rules_per_round",
                                                 term.inconsistency_rules_per_round),
            panel_num_tries=int(getattr(eval_cfg, "panel_num_tries", _DEFAULTS.panel_num_tries)),
            panel_max_retry_seconds=_panel_budget(eval_cfg),
            panel_max_new_tokens=_count(config, "eval_cfg.panel_max_new_tokens", _DEFAULTS.panel_max_new_tokens,
                                        optional=True),
            skip_exhausted_scenarios=_flag(config, "rule_amendment.skip_exhausted_scenarios",
                                           term.skip_exhausted_scenarios),
            score_incumbent=score_incumbent,
            intent_draws=intent_draws,
            inconsistency_run_cache=run_cache,
            dedupe_candidates=dedupe_candidates,
            natural_scenario_path=_path(config, "rule_amendment.natural_scenario_path"),
            shared_edits_path=shared_edits_path,
            dedupe_accumulated_scenarios=_flag(config, "scenario_generation.dedupe_accumulated_scenarios",
                                               generation.dedupe_accumulated_scenarios),
            show_step_candidates=_flag(config, "scenario_generation.show_step_candidates",
                                       generation.show_step_candidates),
            second_round=_flag(config, "scenario_generation.second_round", generation.second_round),
            screening=Screening.from_config(ra),
            judge_tool=(tool := _judge_tool(config, "rule_amendment")),
            judge_tool_dev_size=(dev_size := _dev_size(config, term.judge_tool_dev_size)),
            judge_tool_budget=_fits(tool, _count(config, "rule_amendment.judge_tool_budget", term.judge_tool_budget,
                                                 optional=True), dev_size),
            sg_judge_tool=_judge_tool(config, "scenario_generation"),
            sg_judge_tool_budget=_count(config, "scenario_generation.judge_tool_budget",
                                        generation.judge_tool_budget),
        )


def intent_scorer(settings: RewardSettings, backend: "ValidatedJudge") -> Optional[IntentScorer]:
    """Return the intent rubric a run under `settings` scores every ruleset with, which keeps its scores for the run,
    or None for a run that judges no intent (no weighted penalty and no gate)."""
    if not settings.weights.intent_judged:
        return None
    return IntentScorer(backend, method=settings.weights.intent_method, temperature=settings.intent_temperature,
                        seed=settings.intent_seed, draws=settings.intent_draws, gate=settings.weights.intent_gate)


def ra_reward(task_spec: Any, settings: RewardSettings, *, scenario_set_path: Path, rule_set_path: Path,
              output_dir: Path, backend: "ValidatedJudge", inconsistency: Optional[InconsistencyStep] = None,
              candidate: int = 0, resume: bool = False, panel_seed: Optional[int] = None,
              intent: Optional[IntentScorer] = None) -> RewardDict:
    """Return the rule amender's reward for the ruleset on the scenarios, judgments written under `output_dir`; a
    weighted inconsistency rate is scored in the step `inconsistency` as its candidate `candidate`. With `resume`, the
    panel's judgments `output_dir` holds stand for the set's first scenarios; `panel_seed` replaces the panel's seed.
    `intent` is the run's intent rubric (`intent_scorer`); without it a rubric that is judged is judged by a scorer
    of this call's own, which keeps no score for the next."""
    term = {} if inconsistency is None else {"inconsistency": inconsistency, "candidate": candidate}
    # named only when set, so a reward method that takes neither scores a whole set as before
    resumed = {**({"resume": True} if resume else {}), **({} if panel_seed is None else {"panel_seed": panel_seed})}
    rubric = {**({} if intent is None else {"intent": intent}),
              **({} if settings.intent_draws == 1 else {"intent_draws": settings.intent_draws})}
    return compute_ra_reward(
        ra_reward_method=settings.ra_reward_method,
        task_spec=task_spec,
        scenario_set_path=scenario_set_path,
        rule_set_path=rule_set_path,
        output_dir=output_dir,
        backend=backend,
        weights=settings.weights,
        intent_temperature=settings.intent_temperature,
        intent_seed=settings.intent_seed,
        **settings.panel(),
        **term,
        **resumed,
        **rubric,
    )


def sg_reward(task_spec: Any, settings: RewardSettings, *, scenario_set_path: Path, rule_set_path: Path,
              output_dir: Path, backend: "ValidatedJudge", panel_seed: Optional[int] = None) -> RewardDict:
    """Return the scenario generator's reward for the scenarios under the ruleset, judgments written under
    `output_dir`; `panel_seed` replaces the panel's seed."""
    return compute_sg_reward(
        sg_reward_method=settings.sg_reward_method,
        task_spec=task_spec,
        scenario_set_path=scenario_set_path,
        rule_set_path=rule_set_path,
        output_dir=output_dir,
        backend=backend,
        weights=settings.weights,
        **settings.panel(),
        **({} if panel_seed is None else {"panel_seed": panel_seed}),
    )


__all__ = ["WEIGHT_KEYS", "RewardSettings", "RewardWeights", "intent_scorer", "ra_reward", "sg_reward"]
