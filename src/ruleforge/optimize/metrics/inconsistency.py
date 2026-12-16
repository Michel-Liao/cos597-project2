from __future__ import annotations

import json
import logging
import random
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Collection, Dict, Iterable, List, Optional, Sequence, Tuple

from ruleforge.core.artifacts import compute_scenario_id, prompt_sha256
from ruleforge.core.constants import (FULL_RULESET_KEY, INCONSISTENCY_FNAME, INCONSISTENCY_OUTPUTS_FNAME,
                                      SCREEN_PREFIX)
from ruleforge.core.digests import canonical_digest
from ruleforge.core.files import process_jsonl_file, write_json_sidecar
from ruleforge.evaluate.campaign import resolve_sampling_truncation
from ruleforge.evaluate.identity import SamplingConfig, component_kind, derive_generation_seed
from ruleforge.evaluate.runner import DEFAULT_MAX_TRANSPORT_RETRIES
from ruleforge.evaluate.scoring import PHI_MAP, calculate_inconsistency
from ruleforge.evaluate.validation import ComponentSchema
from ruleforge.judges.backend import SEED_UNSUPPORTED, raw_output_row
from ruleforge.judges.base import Capabilities, Judge
from ruleforge.judges.batch_api import PROMPT_REFUSED_REASON, is_refused, refused_asks
from ruleforge.optimize.config import INCONSISTENCY_RULES_PER_ROUND, INCONSISTENCY_TEMPERATURE, OptimizeConfig
from ruleforge.optimize.input_output import save_data_to_jsonl
from ruleforge.optimize.judging import transport_wait
from ruleforge.prompts.styles import NAIVE, NO_INTERPRETATION
from ruleforge.rulesets.variants import build_rule_variants, rule_set_text
from ruleforge.tasks.base import LABEL, Task, TaskSettings
from ruleforge.tasks.history import InconsistencyFeedback, ScenarioInconsistency

logger = logging.getLogger(__name__)

#: The paper's evaluation of its 500-scenario population: a judge with no interpretation strategy under the naive
#: prompt, each single rule shown with the rules it references.
EVALUATION_SETTINGS = TaskSettings(NAIVE, "implicated", NO_INTERPRETATION)
#: That evaluation's sampling: 30 attempts per judgment, seeds from base 16, the model's shipped truncation and the
#: label reader. Its temperature (1) is the term's default; the term sends `InconsistencyJudging.temperature`.
EVALUATION_SAMPLING = SamplingConfig(max_semantic_attempts=30)
#: Keeps the term's seeds apart from every campaign's.
SEED_NAMESPACE = "ruleforge-optimize-inconsistency"

# How a scenario ends. Scored: a rule said yes, or every rule was judged. Left out of the rate: the full-ruleset
# judgment ran out of attempts, no rule said yes while some rule ran out, or the ruleset has no rule to judge alone.
SETTLED = "settled"
ALL_RULES = "all_rules"
FULL_EXHAUSTED = "full_exhausted"
RULE_EXHAUSTED = "rule_exhausted"
NO_RULES = "no_rules"
EXCLUDED = (FULL_EXHAUSTED, RULE_EXHAUSTED, NO_RULES)
#: The failure of a judgment still unanswered when its batch's retry budget ran out.
BUDGET_EXHAUSTED = "retry_budget_exhausted"
#: The rate of a candidate with no scenario scored: the worst, so that judgments that fail never lower a penalty.
UNSCORED_RATE = 1.0
#: The draw every single-rule judgment is made at when its verdict is kept for the run (`InconsistencyTerm` with
#: `run_cache`): episode 0's, in whichever step the prompt is first judged, so the verdict a run keeps for a prompt
#: does not depend on the episode that asked for it.
RUN_DRAW = 0


class InconsistencyJudgingError(RuntimeError):
    """A judgment kept failing in transport; the run stops, as the evaluation stops a draw."""


@dataclass(frozen=True)
class InconsistencyJudging:
    """How the inconsistency term judges: by default as the paper's evaluation did, at its temperature (1); with at most
    ``max_new_tokens`` per answer, the panel's ceiling (None: the model config's); retrying a batch for at most
    ``max_retry_seconds`` from the end of its first attempt, the panel's budget (None: no limit); and with
    ``rules_per_round`` single rules per open scenario in a round (at least 1: ``InconsistencyTerm`` refuses fewer). A
    run's are ``RewardSettings.inconsistency_judging``, which ``RewardSettings.from_config`` checks."""

    settings: TaskSettings = EVALUATION_SETTINGS
    sampling: SamplingConfig = EVALUATION_SAMPLING
    temperature: float = INCONSISTENCY_TEMPERATURE
    max_transport_retries: int = DEFAULT_MAX_TRANSPORT_RETRIES
    max_new_tokens: Optional[int] = OptimizeConfig.panel_max_new_tokens
    max_retry_seconds: Optional[float] = OptimizeConfig.panel_max_retry_seconds
    rules_per_round: int = INCONSISTENCY_RULES_PER_ROUND


@dataclass(frozen=True)
class Judgment:
    """One prompt's verdict in a step (None when its attempts or its batch's retry budget ran out), its attempts and
    the candidate and the episode's step that judged it."""

    verdict: Optional[str]
    attempts: int
    failure_reason: Optional[str]
    judged_by: int
    episode: Optional[int] = None


@dataclass
class _Call:
    """A prompt being judged: its semantic attempt, its transport failures, the times the provider declined it and
    every attempt's outputs."""

    key: str
    entry: Dict[str, str]
    scenario_id: str
    component_id: str
    attempt: int = 0
    transport_failures: int = 0
    refusals: int = 0
    attempts: List[Dict[str, Any]] = field(default_factory=list)
    verdict: Optional[str] = None
    failure_reason: Optional[str] = None

    def output(self) -> Dict[str, Any]:
        return {"scenario_id": self.scenario_id, "component_id": self.component_id,
                "prompt_sha256": prompt_sha256(self.entry), "prompt": self.entry, "verdict": self.verdict,
                "attempts": self.attempts}


@dataclass
class _Scenario:
    """One scenario of a candidate: its rule order, the rules not yet read and what was judged."""

    row: Dict[str, Any]
    scenario_id: str
    order: List[str]
    remaining: List[str]
    full: Optional[Dict[str, Any]] = None
    rules: List[Dict[str, Any]] = field(default_factory=list)
    status: Optional[str] = None
    # component id -> (prompt entry, cache key), rendered once
    prompts: Dict[str, Tuple[Dict[str, str], str]] = field(default_factory=dict)

    def take(self, rule_id: str, record: Dict[str, Any]) -> None:
        """Read one rule's judgment; a yes settles the scenario, and so does the last rule. A rule judged after the yes
        in the same round is read too, and leaves the scenario settled."""
        self.rules.append(record)
        self.remaining.remove(rule_id)
        if self.status == SETTLED:
            return
        if record["verdict"] == "yes":
            self.status = SETTLED
        elif not self.remaining:
            self.status = RULE_EXHAUSTED if any(rule["verdict"] is None for rule in self.rules) else ALL_RULES

    def _verdicts(self) -> List[str]:
        """Return the single-rule verdicts read, leaving out the judgments that ran out."""
        return [rule["verdict"] for rule in self.rules if rule["verdict"] is not None]

    def indicator(self) -> Optional[int]:
        """Return 1 when the full verdict differs from the strongest single-rule verdict, 0 when not, None unscored."""
        if self.status in EXCLUDED:
            return None
        return int(calculate_inconsistency(self.full["verdict"], self._verdicts())["contradiction"])

    def report(self) -> Dict[str, Any]:
        judged = [record for record in (self.full, *self.rules) if record is not None]
        strongest = None if self.status in EXCLUDED else max(PHI_MAP[verdict] for verdict in self._verdicts())
        return {"scenario_id": self.scenario_id, "status": self.status, "indicator": self.indicator(),
                "strongest": strongest, "full": self.full,
                "order": self.order, "rules": self.rules, "calls": sum(record["calls"] for record in judged),
                "cache_hits": sum(record["cached"] for record in judged)}


#: A verdict's label by its value on the no < unsure < yes scale.
_LABEL_OF = {value: label for label, value in PHI_MAP.items()}


def _reading(report: Dict[str, Any], left_out: bool) -> ScenarioInconsistency:
    """Return a scenario report as the amender's history shows it; a scenario left out of the rate is not scored."""
    read = [rule for rule in report["rules"] if rule["verdict"] is not None]
    scored = report["indicator"] is not None and not left_out
    return ScenarioInconsistency(
        scenario_id=report["scenario_id"], indicator=report["indicator"] if scored else None,
        full=None if report["full"] is None else report["full"]["verdict"],
        strongest=_LABEL_OF[report["strongest"]] if scored else None,
        yes=[rule["component_id"] for rule in read if rule["verdict"] == "yes"],
        unsure=[rule["component_id"] for rule in read if rule["verdict"] == "unsure"], read=len(read))


def indicator_rate(indicators: Iterable[Optional[int]]) -> Dict[str, Any]:
    """Return the term's rate over a ruleset's scenario indicators (1 inconsistent, 0 not; None, a scenario left out
    of the rate, is passed over): the share that are inconsistent, with how many were scored and how many of them
    were inconsistent; with none scored the rate is the worst (``UNSCORED_RATE``)."""
    scored = [indicator for indicator in indicators if indicator is not None]
    return {"rate": sum(scored) / len(scored) if scored else UNSCORED_RATE, "scored": len(scored),
            "inconsistent": sum(scored)}


def inconsistency_feedback(reports: Sequence[Dict[str, Any]], rule_ids: Sequence[str],
                           left_out: Collection[str] = frozenset()) -> InconsistencyFeedback:
    """Return what the amender's history shows of a candidate's term from its scenario reports (its inconsistency.json
    ``per_scenario``) and its rules in ruleset order: each scenario's reading (one in ``left_out`` not scored), and its
    inconsistent scenarios counted by each single rule read with a yes verdict, most first, then in ruleset order, and
    those with no single-rule yes."""
    readings = [_reading(report, report["scenario_id"] in left_out) for report in reports]
    counts: Counter[str] = Counter()
    no_yes = 0
    for reading in readings:
        if reading["indicator"] == 1:
            counts.update(reading["yes"])
            no_yes += not reading["yes"]
    position = {rule_id: index for index, rule_id in enumerate(rule_ids)}
    ranked = sorted(counts.items(), key=lambda item: (-item[1], position[item[0]]))
    return InconsistencyFeedback(yes_rules=ranked, no_yes=no_yes, per_scenario=readings)


def _judge_refusal(capabilities: Capabilities, temperature: float) -> Optional[str]:
    """Return why a judge cannot judge the term as the evaluation does, or None."""
    if capabilities.batch:
        return "a batch judge cannot judge the inconsistency term: it calls its judge one round at a time"
    if not capabilities.per_request_errors:
        return ("the judge does not report a transport failure as one, so it would be charged to an attempt as an "
                "empty answer")
    if capabilities.fixed_temperature is not None and capabilities.fixed_temperature != temperature:
        return (f"the judge samples at temperature {capabilities.fixed_temperature}, not the term's {temperature} "
                "(rule_amendment.inconsistency_temperature)")
    return None


def _sampler_truncation(judge: Judge, sampling: SamplingConfig) -> Optional[Dict[str, Any]]:
    """Return the truncation a local judge samples with, as the evaluation resolves it; None for a provider."""
    options = judge.spec.options
    resolved = resolve_sampling_truncation(sampling, judge.spec.model_type,
                                           (str(options.model_path), options.default_truncation))
    return resolved if isinstance(resolved, dict) else None


class InconsistencyTerm:
    """The rule amender's inconsistency term over one run: its task, its judge and the run's seed. Each rule-amendment
    step starts with ``new_step``. With ``run_cache`` the term keeps every single-rule verdict its steps read for the
    run (``store``): a prompt of one rule on one scenario is judged at most once in the run, at ``RUN_DRAW``, and the
    full-ruleset prompts are judged in every step as without it."""

    def __init__(self, task: Task, judge: Judge, *, run_seed: int,
                 judging: InconsistencyJudging = InconsistencyJudging(), run_cache: bool = False) -> None:
        settings, sampling = judging.settings, judging.sampling
        task.check(settings)
        if task.contract(settings.prompt_style) != LABEL:
            raise ValueError(f"the inconsistency term reads a label answer; task {task.identifier!r} answers "
                             f"{settings.prompt_style!r} with {task.contract(settings.prompt_style)!r}")
        if judging.rules_per_round < 1:
            raise ValueError(f"the inconsistency term judges at least one rule a round, not {judging.rules_per_round}: "
                             "a round of none would leave its scenarios open for ever")
        refusal = _judge_refusal(judge.capabilities, judging.temperature)
        if refusal is not None:
            raise ValueError(f"{judge.spec.model_name}: {refusal}")
        self.task, self.judge, self.judging = task, judge, judging
        self.run_seed = int(run_seed)
        self.schema = ComponentSchema(prompt_style=settings.prompt_style, response_contract=LABEL,
                                      forced_json_requirement=sampling.forced_json_requirement, expected_rule_ids=(),
                                      strict_think=sampling.strict_think)
        self.truncation = _sampler_truncation(judge, sampling)
        self.send_seeds = judge.capabilities.seed != SEED_UNSUPPORTED
        spec = judge.spec
        #: How many times a prompt the provider declines is asked in all, by the judge's model config; None: no cap.
        self.refused_asks = refused_asks(spec.options)
        self.record = {
            "task": task.identity(settings),
            "judge": {"model_type": spec.model_type, "model_name": spec.model_name, "options": spec.options.written()},
            "temperature": judging.temperature, "truncation": self.truncation, "seeds_sent": self.send_seeds,
            "generation_seed_base": sampling.generation_seed_base, "label_rule": sampling.label_rule,
            "strict_think": sampling.strict_think, "max_semantic_attempts": sampling.max_semantic_attempts,
            "max_transport_retries": judging.max_transport_retries, "max_new_tokens": judging.max_new_tokens,
            "max_retry_seconds": judging.max_retry_seconds, "rules_per_round": judging.rules_per_round,
            "run_seed": self.run_seed,
        }
        self.run_cache = bool(run_cache)
        #: The single-rule verdicts kept for the run, by `run_key`; None for a term that keeps none.
        self.store: Optional[Dict[str, Judgment]] = {} if self.run_cache else None
        self._run_salt = canonical_digest({"judging": self.record, "run_cache": True})

    def new_step(self, episode: int, draw: Optional[int] = None) -> "InconsistencyStep":
        """Return a step with an empty cache: the candidates of one rule-amendment step on one scenario set. With
        `draw`, its calls take their seeds at that draw in place of the episode's, apart from every other step's,
        and the step neither reads nor fills the verdicts the term keeps for the run."""
        return InconsistencyStep(self, episode, draw)

    def run_key(self, prompt_digest: str, component_id: str) -> str:
        """Return the key the run keeps a single-rule prompt's verdict under, from the prompt's digest
        (``prompt_sha256``): as a step's key but for the episode, which it leaves out."""
        return canonical_digest([self._run_salt, component_kind(component_id), prompt_digest])

    def restore(self, directories: Iterable[Path]) -> None:
        """Take up the single-rule verdicts an earlier run under this term kept, from `directories`, each a
        directory that run scored rulesets in or under (an episode's rule-amendment directory): every verdict in the
        reports its steps wrote for the candidates they scored (``INCONSISTENCY_FNAME``, and a screened candidate's
        first under ``SCREEN_PREFIX``). A report of drafts an agent judged holds none of them and is passed over. For
        a term with ``run_cache``; two records of one prompt that differ are refused (ValueError): a run keeps one."""
        if self.store is None:
            raise ValueError("a term that keeps no verdict for the run (run_cache) has none to take up")
        for directory in directories:
            for name in (INCONSISTENCY_FNAME, f"{SCREEN_PREFIX}{INCONSISTENCY_FNAME}"):
                for path in sorted(Path(directory).rglob(name)):
                    report = json.loads(path.read_text(encoding="utf-8"))
                    if not report.get("run_cache"):
                        continue
                    for scenario in report["per_scenario"]:
                        for rule in scenario["rules"]:
                            if rule["verdict"] is not None:
                                self._take_up(rule, report["episode"], path)

    def _take_up(self, rule: Dict[str, Any], episode: int, path: Path) -> None:
        judged_in = episode if rule["kept_from"] is None else rule["kept_from"]
        judgment = Judgment(rule["verdict"], rule["attempts"], None, rule["judged_by"], judged_in)
        key = self.run_key(rule["prompt_sha256"], rule["component_id"])
        if self.store.setdefault(key, judgment) != judgment:
            raise ValueError(f"{path} records another verdict of {rule['component_id']} than the run kept for the "
                             f"same prompt ({judgment!r}, and {self.store[key]!r} before): a run judges it once")


class InconsistencyStep:
    """One rule-amendment step's scoring. A prompt is judged at most once a step, and every candidate rendering it reads
    that verdict; cached verdicts are read before any new call. A step of a term with ``run_cache``, unless it was
    given a draw of its own, also reads the single-rule verdicts the run kept before it (``store``) and keeps those
    it judges: a single-rule judgment that ran out is no verdict and is kept for the step alone, so a later step
    asks it again."""

    def __init__(self, term: InconsistencyTerm, episode: int, draw: Optional[int] = None) -> None:
        self.term = term
        self.episode = int(episode)
        self.draw = self.episode if draw is None else int(draw)
        self.cache: Dict[str, Judgment] = {}
        #: The run's kept single-rule verdicts, which this step reads and fills; None: it keeps to its own cache.
        self.store: Optional[Dict[str, Judgment]] = term.store if draw is None else None
        #: Each scored candidate's scenarios whose full-ruleset judgment ran out: scenario id -> why.
        self.full_exhausted: Dict[int, Dict[str, str]] = {}
        #: Each scored candidate's indicator on each scenario, in its set's order (None: left out of the rate).
        self.indicators: Dict[int, List[Tuple[str, Optional[int]]]] = {}
        #: Each scored candidate's scenario reports, in its set's order, and its rules in ruleset order.
        self.reports: Dict[int, List[Dict[str, Any]]] = {}
        self.rule_ids: Dict[int, List[str]] = {}
        self._salt = canonical_digest({"judging": term.record, "episode": self.episode,
                                       **({} if draw is None else {"draw": self.draw})})

    def key(self, entry: Dict[str, str], component_id: str) -> str:
        """Return a prompt's cache key: its digest beside the judge's identity, the sampling settings and whether it
        judges the full ruleset or one rule (a one-rule ruleset's two prompts are drawn apart, as the evaluation draws
        them). A single-rule prompt whose verdict the run keeps has the run's key, the same in every episode."""
        if self._keeps(component_id):
            return self.term.run_key(prompt_sha256(entry), component_id)
        return canonical_digest([self._salt, component_kind(component_id), prompt_sha256(entry)])

    def _keeps(self, component_id: str) -> bool:
        """Return whether the run keeps the verdict of this step's prompt for `component_id`: a single rule's."""
        return self.store is not None and component_id != FULL_RULESET_KEY

    def _held(self, key: str) -> Optional[Judgment]:
        """Return the judgment of a prompt the step holds: its own, else the verdict the run kept before it."""
        held = self.cache.get(key)
        return held if held is not None or self.store is None else self.store.get(key)

    def order(self, candidate: int, scenario_id: str, rule_ids: Sequence[str]) -> List[str]:
        """Return the order a candidate judges the rules in on a scenario: a shuffle seeded by the run's seed, the
        episode, the candidate and the scenario."""
        digest = canonical_digest([SEED_NAMESPACE, "order", self.term.run_seed, self.episode, candidate, scenario_id])
        order = list(rule_ids)
        random.Random(int(digest[:16], 16)).shuffle(order)
        return order

    def seed(self, call: _Call) -> int:
        """Return the seed of a call's attempt: the evaluation's derivation, the run as its condition and the episode as
        its draw (``RUN_DRAW`` for a single-rule prompt whose verdict the run keeps)."""
        draw = RUN_DRAW if self._keeps(call.component_id) else self.draw
        return derive_generation_seed(
            generation_seed_base=self.term.judging.sampling.generation_seed_base, campaign_id=SEED_NAMESPACE,
            condition_id=str(self.term.run_seed), scenario_id=call.scenario_id, decoder_draw_id=draw,
            semantic_attempt_id=call.attempt, component_id=call.component_id)

    def score(self, rule_set_path: Path, scenario_set_path: Path, output_dir: Path, *,
              candidate: int) -> Dict[str, Any]:
        """Score candidate ``candidate``'s ruleset on the step's scenarios and return its rate, its scenarios scored
        and its calls; ``output_dir`` receives each scenario's judgments and every call's outputs. A step that reads
        the run's kept verdicts also counts the single-rule verdicts it read from an earlier step (``kept``), names
        that step on each (``kept_from``; None for one judged in this step) and marks its report ``run_cache``."""
        rules = list(process_jsonl_file(rule_set_path))
        context = self.term.judging.settings.rule_context
        full_text = rule_set_text(rules, context)
        found, implication_map = build_rule_variants(rules, context)
        variants = {rule_id: (text, rule_context) for rule_id, text, rule_context in found}
        scenarios = []
        for row in process_jsonl_file(scenario_set_path):
            scenario_id = compute_scenario_id(row)
            order = self.order(candidate, scenario_id, list(variants))
            scenarios.append(_Scenario(row=row, scenario_id=scenario_id, order=order, remaining=list(order)))
        calls: List[_Call] = []
        try:
            self._judge_scenarios(scenarios, full_text, variants, candidate, calls)
        finally:
            save_data_to_jsonl([call.output() for call in calls], Path(output_dir) / INCONSISTENCY_OUTPUTS_FNAME)
        reports = [scenario.report() for scenario in scenarios]
        if self.store is not None:
            for report in reports:
                report["kept"] = sum(rule["kept_from"] is not None for rule in report["rules"])
        self.full_exhausted[candidate] = {report["scenario_id"]: report["full"]["failure_reason"] for report in reports
                                          if report["status"] == FULL_EXHAUSTED}
        self.indicators[candidate] = [(report["scenario_id"], report["indicator"]) for report in reports]
        self.reports[candidate], self.rule_ids[candidate] = reports, list(variants)
        summary = {
            **self.rate(candidate), "scenarios": len(reports),
            "calls": sum(report["calls"] for report in reports),
            "cache_hits": sum(report["cache_hits"] for report in reports),
            **({} if self.store is None else {"kept": sum(report["kept"] for report in reports)}),
        }
        if not summary["scored"]:
            logger.warning("Candidate %d: no scenario of %d scored; inconsistency rate set to %.1f", candidate,
                           len(reports), UNSCORED_RATE)
        logger.info("Candidate %d: inconsistency rate %.4f over %d of %d scenarios (%d calls, %d cache hits)",
                    candidate, summary["rate"], summary["scored"], summary["scenarios"], summary["calls"],
                    summary["cache_hits"])
        if self.store is not None:
            logger.info("Candidate %d: %d of its cache hits are single-rule verdicts kept from an earlier step",
                        candidate, summary["kept"])
        write_json_sidecar(Path(output_dir) / INCONSISTENCY_FNAME, {
            **summary, "episode": self.episode, "candidate": candidate, "judging": self.term.record,
            **({} if self.store is None else {"run_cache": True}),
            "implicated_rules": implication_map, "per_scenario": reports})
        return summary

    def rate(self, candidate: int, left_out: Collection[str] = frozenset()) -> Dict[str, Any]:
        """Return a scored candidate's rate over the scenarios it scored, those in ``left_out`` (ids) left out, with how
        many it scored and how many were inconsistent; with none scored the rate is the worst."""
        return indicator_rate(indicator for scenario_id, indicator in self.indicators[candidate]
                              if scenario_id not in left_out)

    def feedback(self, candidate: int, left_out: Collection[str] = frozenset()) -> InconsistencyFeedback:
        """Return what the amender's history shows of a scored candidate's term (``inconsistency_feedback``)."""
        return inconsistency_feedback(self.reports[candidate], self.rule_ids[candidate], left_out)

    def _judge_scenarios(self, scenarios: List[_Scenario], full_text: str,
                         variants: Dict[str, Tuple[str, Optional[List[str]]]], candidate: int,
                         calls: List[_Call]) -> None:
        if not variants:
            for scenario in scenarios:
                scenario.status = NO_RULES
            return
        self._judge([(scenario, FULL_RULESET_KEY, full_text, None) for scenario in scenarios], candidate, calls)
        open_ = []
        for scenario in scenarios:
            if scenario.full["verdict"] is None:
                scenario.status = FULL_EXHAUSTED
            else:
                open_.append(scenario)
        per_round = self.term.judging.rules_per_round
        while open_:
            for scenario in open_:
                self._read_cached(scenario, variants)
            open_ = [scenario for scenario in open_ if scenario.status is None]
            if open_:
                self._judge([(scenario, rule_id, *variants[rule_id]) for scenario in open_
                             for rule_id in scenario.remaining[:per_round]], candidate, calls)
                open_ = [scenario for scenario in open_ if scenario.status is None]

    def _prompt(self, scenario: _Scenario, component_id: str, rule_text: str,
                context: Optional[List[str]]) -> Tuple[Dict[str, str], str]:
        if component_id not in scenario.prompts:
            system_prompt = self.term.task.render(rule_text, scenario.row, self.term.judging.settings,
                                                  context_rules=context)
            entry = {"system_prompt": system_prompt, "user_prompt": ""}
            scenario.prompts[component_id] = entry, self.key(entry, component_id)
        return scenario.prompts[component_id]

    def _read_cached(self, scenario: _Scenario, variants: Dict[str, Tuple[str, Optional[List[str]]]]) -> None:
        for rule_id in list(scenario.remaining):
            entry, key = self._prompt(scenario, rule_id, *variants[rule_id])
            if self._held(key) is not None:
                scenario.take(rule_id, self._record(rule_id, entry, key, None))
                if scenario.status is not None:
                    return

    def _record(self, component_id: str, entry: Dict[str, str], key: str, call: Optional[_Call]) -> Dict[str, Any]:
        judgment = self._held(key)
        record = {"component_id": component_id, "prompt_sha256": prompt_sha256(entry), "verdict": judgment.verdict,
                  "failure_reason": judgment.failure_reason, "attempts": judgment.attempts,
                  "judged_by": judgment.judged_by, "cached": call is None,
                  "calls": 0 if call is None else len(call.attempts)}
        if self._keeps(component_id):
            # the episode whose step judged a verdict this step read from the run's; None: judged in this step
            record["kept_from"] = None if key in self.cache else judgment.episode
        return record

    def _judge(self, requests: List[Tuple[_Scenario, str, str, Optional[List[str]]]], candidate: int,
               calls: List[_Call]) -> None:
        """Judge each request's prompt: from the cache when it holds it, else in one batch of distinct prompts."""
        keyed, fresh = [], {}
        for scenario, component_id, rule_text, context in requests:
            entry, key = self._prompt(scenario, component_id, rule_text, context)
            keyed.append((scenario, component_id, entry, key))
            if self._held(key) is None and key not in fresh:
                fresh[key] = _Call(key, entry, scenario.scenario_id, component_id)
        calls.extend(fresh.values())
        self._call(list(fresh.values()), candidate)
        for scenario, component_id, entry, key in keyed:
            record = self._record(component_id, entry, key, fresh.pop(key, None))
            if component_id == FULL_RULESET_KEY:
                scenario.full = record
            else:
                scenario.take(component_id, record)

    def _call(self, calls: List[_Call], candidate: int) -> None:
        """Send each call until its answer reads as a label or its attempts run out, as the evaluation does: a transport
        failure is resent at the same seed and counts no attempt, until it has failed ``max_transport_retries``
        times, which stops the run. As the panel does, no attempt starts once ``max_retry_seconds`` have passed since
        the batch's first attempt returned: a call still unanswered then runs out. A provider billed per call fails in
        transport as a matter of course (a rate limit, a stream cut short), so under a retry budget its failures stop
        no run: they are sent again after a wait that doubles (``judging.transport_wait``) and never outlasts the
        budget, until the budget is spent. A prompt the provider declines (``batch_api.is_refused``) uses an attempt
        each time; under a judge whose model config sets ``refused_asks`` it runs out at that many, with
        ``PROMPT_REFUSED_REASON`` as why, whatever is left of its attempts and the budget."""
        sampling, judging, asks = self.term.judging.sampling, self.term.judging, self.term.refused_asks
        until_deadline = self.term.judge.capabilities.billed_per_call and judging.max_retry_seconds is not None
        pending, deadline, waits = list(calls), None, 0
        while pending:
            if deadline is not None and time.monotonic() >= deadline:
                logger.warning("Inconsistency term: retry budget of %.0fs spent; %d of %d prompts left without a "
                               "verdict", judging.max_retry_seconds, len(pending), len(calls))
                for call in pending:
                    call.failure_reason = BUDGET_EXHAUSTED
                break
            seeds = [self.seed(call) for call in pending] if self.term.send_seeds else None
            outcomes = self.term.judge.generate_once([call.entry for call in pending], temperature=judging.temperature,
                                                     max_new_tokens=judging.max_new_tokens, seeds=seeds,
                                                     truncation=self.term.truncation)
            if deadline is None and judging.max_retry_seconds is not None:
                deadline = time.monotonic() + judging.max_retry_seconds
            if len(outcomes) != len(pending):
                raise RuntimeError(f"{self.term.judge.spec.model_name} returned {len(outcomes)} outcomes for "
                                   f"{len(pending)} prompts")
            still, stopped, failed = [], None, 0
            for index, (call, outcome) in enumerate(zip(pending, outcomes)):
                verdict = self.term.schema.classify(call.component_id, outcome)
                call.attempts.append({"attempt": call.attempt, "seed": None if seeds is None else seeds[index],
                                      **raw_output_row(outcome, valid=verdict.valid,
                                                       failure_reason=verdict.failure_reason)})
                if verdict.is_transport_failure:
                    call.transport_failures += 1
                    failed += 1
                    spent = call.transport_failures >= judging.max_transport_retries
                    if spent and not until_deadline and stopped is None:
                        stopped = call, outcome
                    still.append(call)
                elif verdict.valid:
                    call.verdict = verdict.judgment
                else:
                    call.failure_reason = verdict.failure_reason
                    call.attempt += 1
                    if is_refused(outcome.finish_reason):
                        call.refusals += 1
                    if asks is not None and call.refusals >= asks:
                        call.failure_reason = PROMPT_REFUSED_REASON
                    elif call.attempt < sampling.max_semantic_attempts:
                        still.append(call)
            if stopped is not None:
                # raised once every outcome of the batch is recorded, so the outputs file keeps them all
                call, outcome = stopped
                raise InconsistencyJudgingError(
                    f"{self.term.judge.spec.model_name} failed in transport {call.transport_failures} times on the "
                    f"{call.component_id} prompt of scenario {call.scenario_id[:12]} ({outcome.error}); fix the judge "
                    "and rerun")
            if failed and until_deadline:
                waits += 1
                # no longer than what is left of the budget, which the next look then finds spent
                wait = max(min(transport_wait(waits), deadline - time.monotonic()), 0.0)
                logger.warning("Inconsistency term: %d of %d prompts failed in transport; they are sent again in %.0fs",
                               failed, len(pending), wait)
                time.sleep(wait)
            pending = still
        for call in calls:
            valid = call.verdict is not None
            judgment = Judgment(call.verdict, call.attempt + valid, None if valid else call.failure_reason, candidate,
                                self.episode)
            self.cache[call.key] = judgment
            if valid and self._keeps(call.component_id):
                self.store[call.key] = judgment


__all__ = ["ALL_RULES", "BUDGET_EXHAUSTED", "EVALUATION_SAMPLING", "EVALUATION_SETTINGS", "EXCLUDED", "FULL_EXHAUSTED",
           "NO_RULES", "RULE_EXHAUSTED", "RUN_DRAW", "SETTLED", "UNSCORED_RATE", "InconsistencyJudging",
           "InconsistencyJudgingError", "InconsistencyStep", "InconsistencyTerm", "Judgment", "inconsistency_feedback",
           "indicator_rate"]
