from __future__ import annotations

import logging
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Iterator, List, Sequence

from omegaconf import DictConfig

from ruleforge.optimize.judging import EXPLORATION_SEED
from ruleforge.optimize.scoring import RewardSettings, sg_reward
from ruleforge.optimize.skips import SCENARIO_GENERATION, ScenarioSkips
from ruleforge.tasks.spec import BaseTaskSpec
from ruleforge.rulesets.rules import build_rule_set_string_from_file
from ruleforge.tasks.history import RewardDict

if TYPE_CHECKING:
    from ruleforge.optimize.judging import ValidatedJudge

logger = logging.getLogger(__name__)


def generator_stops(rewards: Sequence[float], termination_episodes: int, termination_threshold: float) -> bool:
    """Return whether the generator's stop rule holds after generating episodes whose kept scenarios earned `rewards`
    on average, the first to the last: the last `termination_episodes` of them are all below the threshold."""
    if len(rewards) < termination_episodes:
        return False
    return all(reward < termination_threshold for reward in rewards[-termination_episodes:])


class ScenarioGenerationEnv:
    """Scenario-generation environment: holds the ruleset and scores a scenario set's reward under it, less the
    scenarios ``skips`` holds (both agents add to it)."""

    def __init__(
        self,
        task_spec: BaseTaskSpec,
        sg_cfg: DictConfig,
        backend: "ValidatedJudge",
        *,
        rewards: RewardSettings,
        skips: ScenarioSkips | None = None,
    ):
        self.task_spec = task_spec
        self.sg_cfg = sg_cfg
        self.backend = backend
        self.rewards = rewards
        self.skips = skips

        self.episode_count = 0
        self.current_effective_reward = 0.0
        self.reward_history: List[float] = []
        self.rule_set_path: Path | None = None
        #: The panel's seed while an agent's draft is judged (`exploring`); None: the panel's own.
        self.panel_seed: int | None = None

    def get_obs(self) -> str:
        """Return the current ruleset as text."""
        if self.rule_set_path is None:
            raise ValueError(
                "rule_set_path must be set before calling get_obs(). Call reset() first."
            )
        return build_rule_set_string_from_file(self.rule_set_path)

    def get_reward(self, scenario_set_path: Path, output_dir: Path, *, batch: int) -> RewardDict:
        """Return the reward of the scenarios at `scenario_set_path`, the step's batch `batch`, under the current
        ruleset; a scenario a full-ruleset judgment of the panel ran out on is added to ``skips``."""
        if self.rule_set_path is None:
            raise ValueError("rule_set_path must be set before calling get_reward(). Call reset() first.")
        if self.skips is None:
            return self._reward(scenario_set_path, output_dir)
        judged = self.skips.judged_set(scenario_set_path, output_dir)
        reward = self._reward(judged, output_dir)
        self.skips.add(judged, output_dir, {}, episode=self.episode_count, agent=SCENARIO_GENERATION, sample=batch)
        return reward

    @contextmanager
    def exploring(self, directory: Path) -> Iterator[None]:
        """Score an agent's drafts apart from the run's scoring while the block runs: the panel judges at
        `EXPLORATION_SEED`, so a scenario picked by its judgment here is scored by another draw when it is handed in,
        and a scenario whose judgment runs out is skipped for the block only, recorded under `directory`."""
        skips = self.skips
        self.panel_seed, self.skips = EXPLORATION_SEED, None if skips is None else skips.local(directory)
        try:
            yield
        finally:
            self.panel_seed, self.skips = None, skips

    def _reward(self, scenario_set_path: Path, output_dir: Path) -> RewardDict:
        return sg_reward(
            self.task_spec,
            self.rewards,
            scenario_set_path=scenario_set_path,
            rule_set_path=self.rule_set_path,
            output_dir=output_dir,
            backend=self.backend,
            **({} if self.panel_seed is None else {"panel_seed": self.panel_seed}),
        )

    def reset(self, rule_set_path: Path, episode_num: int):
        self.episode_count = episode_num
        self.rule_set_path = rule_set_path

    def update_optimal_reward(self, optimal_effective_reward: float) -> None:
        self.current_effective_reward = optimal_effective_reward
        self.reward_history.append(optimal_effective_reward)
        logger.info(f"Updated optimal reward: {optimal_effective_reward}")
        logger.info(f"Reward history: {list(self.reward_history)}")

    def restore(self, rewards: Sequence[float]) -> None:
        """Take up a run where an earlier one left it: `rewards` holds the average effective reward of the scenarios
        each generating episode kept, the first to the last. For an environment that has scored no episode."""
        for reward in rewards:
            self.update_optimal_reward(reward)

    def check_termination(self) -> bool:
        """Return True when the last `termination_episodes` rewards are all below the threshold."""
        stops = generator_stops(self.reward_history, self.sg_cfg.termination_episodes,
                                self.sg_cfg.termination_threshold)
        if stops:
            logger.info(
                f"SG termination condition met: scenario generator is failing to generate good scenarios. "
                f"All {self.sg_cfg.termination_episodes} recent rewards below threshold {self.sg_cfg.termination_threshold}"
            )
        return stops
