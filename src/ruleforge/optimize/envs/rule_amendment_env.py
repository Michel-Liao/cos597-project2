from __future__ import annotations

import logging
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence

from omegaconf import DictConfig

from ruleforge.core.artifacts import compute_scenario_id
from ruleforge.core.constants import (EVALUATIONS_FNAME, INCONSISTENCY_FNAME, INCONSISTENCY_OUTPUTS_FNAME,
                                      RESCORED_REWARD_FNAME, SCREEN_PREFIX)
from ruleforge.core.files import process_jsonl_file, write_json_sidecar
from ruleforge.optimize.judging import EXPLORATION_DRAW, EXPLORATION_SEED
from ruleforge.optimize.metrics.inconsistency import InconsistencyStep, InconsistencyTerm
from ruleforge.optimize.metrics.intent import IntentScorer
from ruleforge.optimize.metrics.reward import RA_REWARD_RESCORING
from ruleforge.optimize.scoring import RewardSettings, intent_scorer, ra_reward
from ruleforge.optimize.skips import RULE_AMENDMENT, ScenarioSkips
from ruleforge.tasks.spec import BaseTaskSpec
from ruleforge.tasks.history import InconsistencyFeedback, RewardDict

if TYPE_CHECKING:
    from ruleforge.optimize.judging import ValidatedJudge

logger = logging.getLogger(__name__)


#: Why the amender's stop rule holds (`amender_stop_reason`).
ABOVE_THRESHOLD, DECREASING = "above_threshold", "decreasing"


def amender_stop_reason(rewards: Sequence[float], termination_episodes: int,
                        termination_threshold: float) -> Optional[str]:
    """Return why the amender's stop rule holds after episodes whose rulesets earned `rewards`, the first to the last
    (`ABOVE_THRESHOLD`: the last `termination_episodes` all exceed the threshold; `DECREASING`: each of them is below
    the one before), or None when it does not hold."""
    if len(rewards) < termination_episodes:
        return None
    recent = list(rewards[-termination_episodes:])
    if all(reward > termination_threshold for reward in recent):
        return ABOVE_THRESHOLD
    if all(recent[i] > recent[i + 1] for i in range(len(recent) - 1)):
        return DECREASING
    return None


class RuleAmendmentEnv:
    """Rule-amendment environment: holds the scenario set and scores a ruleset's reward on it, less the scenarios
    ``skips`` holds (and adds to). Each ``reset`` starts a step: a weighted inconsistency rate judges a prompt once a
    step for all of its candidates (under ``rule_amendment.inconsistency_run_cache`` a single-rule prompt once a run,
    an agent's drafts apart), and ``compared`` puts the step's candidates on the same scenarios. The intent
    rubric (``intent``; None for a run that judges none) is the run's: what it scored in one step it holds in the
    next, and for an agent's drafts (``exploring``) as for the step's candidates."""

    def __init__(
        self,
        task_spec: BaseTaskSpec,
        ra_cfg: DictConfig,
        backend: "ValidatedJudge",
        *,
        rewards: RewardSettings,
        skips: ScenarioSkips | None = None,
    ):
        self.task_spec = task_spec
        self.ra_cfg = ra_cfg
        self.backend = backend
        self.rewards = rewards
        self.skips = skips
        if skips is not None and rewards.ra_reward_method not in RA_REWARD_RESCORING:
            raise ValueError(f"skipping scenarios compares a step's candidates by rescoring their rewards, and RA reward "
                             f"method {rewards.ra_reward_method!r} has no rescoring in RA_REWARD_RESCORING")

        self.episode_count = -1  # episode 0 evaluates the initial ruleset
        self.current_effective_reward = 0.0
        self.reward_history: List[float] = []
        self.scenario_set_path: Path | None = None
        self.inconsistency: InconsistencyTerm | None = None
        if rewards.weights.inconsistency > 0:
            self.inconsistency = InconsistencyTerm(task_spec.task, backend.judge, run_seed=backend.seed,
                                                   judging=rewards.inconsistency_judging(),
                                                   run_cache=rewards.inconsistency_run_cache)
        self.intent: IntentScorer | None = intent_scorer(rewards, backend)
        self.inconsistency_step: InconsistencyStep | None = None
        #: The step's term for the drafts an agent has judged: other draws and another cache than its candidates'.
        self.exploration_step: InconsistencyStep | None = None
        #: The panel's seed while an agent's draft is judged (`exploring`); None: the panel's own.
        self.panel_seed: int | None = None

    @contextmanager
    def exploring(self, directory: Path) -> Iterator[None]:
        """Score an agent's drafts apart from the step's scoring while the block runs: the panel judges at
        `EXPLORATION_SEED` and the term at a draw and with a cache of its own (the step's drafts share them), so a
        patch picked by its judgments here is scored by other draws as a candidate; and a scenario whose judgment
        runs out is skipped for the block only, recorded under `directory`."""
        skips, step = self.skips, self.inconsistency_step
        self.panel_seed, self.skips = EXPLORATION_SEED, None if skips is None else skips.local(directory)
        self.inconsistency_step = self.exploration_step
        try:
            yield
        finally:
            self.panel_seed, self.skips, self.inconsistency_step = None, skips, step

    def get_reward(self, rule_set_path: Path, output_dir: Path, *, candidate: int,
                   scenario_set_path: Path | None = None, resume: bool = False) -> RewardDict:
        """Return the reward of the ruleset at `rule_set_path`, the step's candidate `candidate`, on the current
        scenario set, or on `scenario_set_path` (a part of it). With `resume`, the candidate was scored in `output_dir`
        on the set's first scenarios before, and its panel judgments of them stand: only the rest are judged, and a
        scenario skipped since stays in what it is scored on (`compared` leaves it out as for any candidate). The
        term's report and call outputs of that first scoring are kept under `SCREEN_PREFIX`."""
        if self.scenario_set_path is None:
            raise ValueError("scenario_set_path must be set before calling get_reward(). Call reset() first.")
        scenario_set_path = self.scenario_set_path if scenario_set_path is None else scenario_set_path
        before = ([record["scenario_id"] for record in process_jsonl_file(output_dir / EVALUATIONS_FNAME)]
                  if resume else [])
        judged = scenario_set_path if self.skips is None else self.skips.judged_set(scenario_set_path, output_dir,
                                                                                   before)
        if resume:
            first = [compute_scenario_id(row) for row in process_jsonl_file(judged)][:len(before)]
            if first != before:
                raise ValueError(f"{output_dir / EVALUATIONS_FNAME} holds the panel's judgments of {len(before)} "
                                 f"scenarios that are not the first of {judged}, in its order: they cannot stand "
                                 "for them")
            # the term writes its report and every call's outputs anew: the first pass's are kept beside them
            for name in (INCONSISTENCY_FNAME, INCONSISTENCY_OUTPUTS_FNAME):
                if (output_dir / name).exists():
                    (output_dir / name).replace(output_dir / f"{SCREEN_PREFIX}{name}")
        if self.skips is None:
            return self._reward(rule_set_path, judged, output_dir, candidate, resume)
        try:
            return self._reward(rule_set_path, judged, output_dir, candidate, resume)
        finally:
            # also when the intent rubric fails after the panel: what ran out is not judged again
            term = {} if self.inconsistency_step is None else self.inconsistency_step.full_exhausted.get(candidate, {})
            self.skips.add(judged, output_dir, term, episode=self.episode_count, agent=RULE_AMENDMENT,
                           sample=candidate)

    def compared(self, rewards: Dict[int, RewardDict], output_dirs: Mapping[int, Path]) -> Dict[int, RewardDict]:
        """Return the step's rewards on the same scenarios: a candidate that scored a scenario skipped after it judged it
        is rescored without it by its reward method (`RA_REWARD_RESCORING`), from what its scoring wrote in its
        directory (`output_dirs`), whose rescored_reward.json records its reward as judged and as compared."""
        if self.skips is None:
            return rewards
        return {candidate: self._without_skipped(reward, candidate, output_dirs[candidate])
                for candidate, reward in rewards.items()}

    def _without_skipped(self, reward: RewardDict, candidate: int, output_dir: Path) -> RewardDict:
        weighted = "inconsistency" in reward["penalty_breakdown"]
        scored = {compute_scenario_id(item["scenario"]) for item in reward["per_scenario_rewards"]}
        if weighted:
            scored.update(scenario_id for scenario_id, indicator in self.inconsistency_step.indicators[candidate]
                          if indicator is not None)
        left_out = scored & self.skips.skipped.keys()
        if not left_out:
            return reward
        rate = self.inconsistency_step.rate(candidate, left_out) if weighted else None
        rescored = RA_REWARD_RESCORING[self.rewards.ra_reward_method](reward, output_dir, left_out, rate)
        totals = ("entropy_reward", "regularization_penalty", "effective_reward")
        write_json_sidecar(output_dir / RESCORED_REWARD_FNAME, {
            "left_out": sorted(left_out), "judged": {key: reward[key] for key in totals},
            "compared": {key: rescored[key] for key in totals}})
        logger.info("Candidate %d: rescored without %d scenarios skipped after it judged them; effective reward "
                    "%.4f -> %.4f", candidate, len(left_out), reward["effective_reward"], rescored["effective_reward"])
        return rescored

    def unjudged(self, candidates: Iterable[int]) -> Dict[str, int]:
        """Return the scenarios the step's term left out of the rate of one of `candidates` (scored this step): each
        has no indicator there, as a judgment of it the indicator needed ran out. Each is given with the last of the
        candidates it was left out for."""
        if self.inconsistency_step is None:
            raise ValueError("the scenarios a term left unjudged need a weighted term, scored in a step (reset)")
        return {scenario_id: candidate for candidate in candidates
                for scenario_id, indicator in self.inconsistency_step.indicators[candidate] if indicator is None}

    def inconsistency_feedback(self, candidate: int) -> InconsistencyFeedback:
        """Return what the amender's history shows of a scored candidate's term this step, leaving out the scenarios
        skipped since, as ``compared`` does."""
        if self.inconsistency_step is None:
            raise ValueError("the inconsistency term's feedback needs a weighted term, scored in a step (reset)")
        left_out = frozenset() if self.skips is None else self.skips.skipped.keys()
        return self.inconsistency_step.feedback(candidate, left_out)

    def _reward(self, rule_set_path: Path, scenario_set_path: Path, output_dir: Path, candidate: int,
                resume: bool = False) -> RewardDict:
        return ra_reward(
            self.task_spec,
            self.rewards,
            rule_set_path=rule_set_path,
            scenario_set_path=scenario_set_path,
            output_dir=output_dir,
            backend=self.backend,
            inconsistency=self.inconsistency_step,
            candidate=candidate,
            resume=resume,
            panel_seed=self.panel_seed,
            intent=self.intent,
        )

    def reset(self, scenario_set_path: Path, episode_num: int):
        self.episode_count = episode_num
        self.scenario_set_path = scenario_set_path
        if self.inconsistency is not None:
            self.inconsistency_step = self.inconsistency.new_step(episode_num)
            self.exploration_step = self.inconsistency.new_step(episode_num, EXPLORATION_DRAW + episode_num)

    def update_optimal_reward(self, optimal_effective_reward: float) -> None:
        self.current_effective_reward = optimal_effective_reward
        self.reward_history.append(optimal_effective_reward)

    def restore(self, rewards: Sequence[float]) -> None:
        """Take up a run where an earlier one left it: `rewards` holds the effective reward of each episode's ruleset,
        the first to the last. For an environment that has scored no episode."""
        for reward in rewards:
            self.update_optimal_reward(reward)

    def check_termination(self) -> bool:
        """Return True when the last `termination_episodes` rewards all exceed the threshold or strictly decrease."""
        termination_episodes = self.ra_cfg.termination_episodes
        termination_threshold = self.ra_cfg.termination_threshold
        why = amender_stop_reason(self.reward_history, termination_episodes, termination_threshold)
        if why == ABOVE_THRESHOLD:
            logger.info(f"Termination condition met: RA is consistently getting high rewards. "
                        f"All {termination_episodes} recent rewards above threshold {termination_threshold}")
        elif why == DECREASING:
            logger.info(f"Termination condition met: RA agent is consistently getting worse. "
                        f"Rewards strictly decreasing for last{termination_episodes} episodes")
        return why is not None
