from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence, Union

import yaml

from ruleforge.core.artifacts import compute_scenario_id
from ruleforge.core.constants import (ENTROPY_FNAME, INCONSISTENCY_FNAME, NATURAL_SCENARIOS_FNAME,
                                      OPTIMAL_RULE_SET_FNAME, POOLED_SCENARIO_SET_FNAME, REWARD_OPTIMAL_FNAME)
from ruleforge.optimize.api import RUN_RECORD_DIR, RUN_RECORD_FNAME, OptimizeRun
from ruleforge.optimize.metrics.inconsistency import indicator_rate
from ruleforge.optimize.metrics.reward import restrict_ra_reward_standard
from ruleforge.optimize.natural import recorded_natural_scenarios
from ruleforge.optimize.run_artifacts import candidate_dir, rule_set_digest, run_config, unfinished_copy
from ruleforge.rulesets import Ruleset

logger = logging.getLogger(__name__)

_EPISODE_DIR_RE = re.compile(r"episode_(\d+)")
#: A seed-axis member's default name under `optimize --sweep`.
_SEED_MEMBER_RE = re.compile(r"(judge|agent)\.seed\.(\d+(?:_\d+)*)")
_HYDRA_MODEL_KEYS = {"judge": "judge_model", "agent": "agent_model"}
#: Directories a command writes beside a sweep's runs; passed over.
_RECORDS_SUFFIX = ".runs"
_WANDB_DIRNAME = "wandb"
RUN_NAMING = ("a sweep's run is a directory in it named by its job number (a `ruleforge jobs launch` sweep, a "
              "Hydra multirun), holding its run record (an `optimize --sweep` member: <key>.<value>, or as its "
              "--out template names it) or named as a seed axis's member is (judge.seed.<seed>, "
              "agent.seed.<seed>) and holding its episodes; an `optimize --sweep` over several keys nests one "
              "directory per key, in the order of its --sweep options, so give the directory that holds the seed's "
              "members (the seed's --sweep given last)")
NOT_A_RUN = "not a run"
_NO_SEED = 1 << 30


def reward_metrics(reward: Mapping) -> dict:
    """Return a reward flattened: its three totals and each penalty's value as `<name>_penalty`."""
    metrics = {
        "effective_reward": reward["effective_reward"],
        "entropy_reward": reward["entropy_reward"],
        "regularization_penalty": reward["regularization_penalty"],
    }
    for name, entry in reward.get("penalty_breakdown", {}).items():
        metrics[f"{name}_penalty"] = entry["value"]
    return metrics


def extract_metrics(reward_path: Path) -> dict | None:
    """Return a flattened reward_optimal.jsonl record, or None when the file is truncated or corrupt."""
    try:
        with open(reward_path) as f:
            record = json.loads(f.readline())
        return reward_metrics(record["reward"])
    except (OSError, json.JSONDecodeError, KeyError, TypeError):
        return None


def contiguous_episode_rewards(job_dir: Path) -> list[tuple[int, Path]]:
    """Return [(episode, reward path)] for the run's episodes in order, up to the first without a reward file."""
    episode_nums = sorted(
        int(match.group(1))
        for d in job_dir.glob("episode_*")
        if d.is_dir() and (match := _EPISODE_DIR_RE.fullmatch(d.name))
    )
    episodes = []
    for n in episode_nums:
        reward_path = job_dir / f"episode_{n}" / "rule_amendment" / REWARD_OPTIMAL_FNAME
        if not reward_path.is_file():
            break
        episodes.append((n, reward_path))
    return episodes


def _model_seed(models: Iterable[object]) -> Optional[int]:
    for entry in models:
        seed = entry.get("seed") if isinstance(entry, Mapping) else None
        if isinstance(seed, int):
            return seed
    return None


def _record_paths(run: Path) -> tuple[Path, Path]:
    return run / ".hydra" / "config.yaml", run / RUN_RECORD_DIR / RUN_RECORD_FNAME


def _recorded_seeds(run: Path) -> dict[str, Optional[int]]:
    """Return each role's seed: the run record's, written once when the run claims its directory, over Hydra's config,
    which a later start in that directory overwrites. A record and a config that disagree are refused."""
    config_path, record_path = _record_paths(run)
    seeds: dict[str, Optional[int]] = dict.fromkeys(_HYDRA_MODEL_KEYS)
    if config_path.is_file():
        config = yaml.safe_load(config_path.read_text()) or {}
        seeds = {role: _model_seed([config.get(key)]) for role, key in _HYDRA_MODEL_KEYS.items()}
    if not record_path.is_file():
        return seeds
    record = json.loads(record_path.read_text(encoding="utf-8"))
    for role in _HYDRA_MODEL_KEYS:
        # agents on the judge's engine run at the judge's seed, whatever their own config says
        shares_engine = record.get(role) == "judge"
        entry = record.get("judge" if shares_engine else role)
        kept = _model_seed([entry.get("options") if isinstance(entry, Mapping) else None])
        if kept is None:
            continue
        if not shares_engine and seeds[role] is not None and seeds[role] != kept:
            raise ValueError(f"{run}: its run record holds {role} seed {kept} and {config_path} holds {seeds[role]}: "
                             "another start overwrote the config in this directory, so its episodes cannot be told "
                             "apart; give each run a directory of its own")
        seeds[role] = kept
    return seeds


def run_seed(run: Path) -> Optional[int]:
    """Return the run's seed: its judge's, else its agent's, from its records, else from a seed-axis member name; None
    when none."""
    seeds = _recorded_seeds(run)
    member = _SEED_MEMBER_RE.fullmatch(run.name)
    if member is not None:
        seed = seeds[member.group(1)]
        return int(member.group(2)) if seed is None else seed
    return seeds["judge"] if seeds["judge"] is not None else seeds["agent"]


def _beside_runs(directory: Path) -> bool:
    if directory.name.startswith("."):
        return True
    written = directory.name.endswith(_RECORDS_SUFFIX) or directory.name == _WANDB_DIRNAME
    return written and not any(path.is_file() for path in _record_paths(directory))


def _no_run(job_dir: Path) -> Optional[str]:
    if job_dir.name.isdigit() or any(path.is_file() for path in _record_paths(job_dir)):
        return None
    if _SEED_MEMBER_RE.fullmatch(job_dir.name) is None:
        return f"{NOT_A_RUN}: no job number for its name, no run record in it"
    if any(path.is_dir() and _EPISODE_DIR_RE.fullmatch(path.name) for path in job_dir.iterdir()):
        return None
    return (f"{NOT_A_RUN}: named as a seed axis's member, with no run record or episode in it (a sweep over several "
            "keys holds its runs a directory further down)")


@dataclass(frozen=True)
class RunSummary:
    """One run as the selection reads it: its last complete episode, that episode's metrics, its peak episode and its
    seed."""

    run: Path
    last_episode: Optional[int] = None
    reward_path: Optional[Path] = None
    metrics: Mapping[str, float] = field(default_factory=dict, hash=False)
    peak_episode: Optional[int] = None
    peak_effective_reward: Optional[float] = None
    unreadable: Optional[Path] = None

    @property
    def ruleset_path(self) -> Optional[Path]:
        """Return the last complete episode's optimal ruleset path, or None."""
        return None if self.reward_path is None else self.reward_path.parent / OPTIMAL_RULE_SET_FNAME

    @cached_property
    def seed(self) -> Optional[int]:
        """Return the run's seed, read from its records on first access."""
        return run_seed(self.run)


def summarize(run: Union[Path, str, OptimizeRun]) -> RunSummary:
    """Return the run at `run` (a directory or an `OptimizeRun`'s output) as the selection reads it."""
    run = run.out if isinstance(run, OptimizeRun) else Path(run)
    complete = []
    unreadable = None
    for n, path in contiguous_episode_rewards(run):
        metrics = extract_metrics(path)
        if metrics is None:
            unreadable = path
            break
        complete.append((n, metrics, path))
    if not complete:
        return RunSummary(run=run, unreadable=unreadable)
    last_n, last_metrics, last_path = complete[-1]
    peak_n, peak_metrics, _ = max(complete, key=lambda e: e[1]["effective_reward"])
    return RunSummary(run=run, last_episode=last_n, reward_path=last_path, metrics=last_metrics,
                      peak_episode=peak_n, peak_effective_reward=peak_metrics["effective_reward"],
                      unreadable=unreadable)


def same_rules(first: Union[Path, str], second: Union[Path, str]) -> bool:
    """Return whether two ruleset files hold the same rules: the same ids and text, in the same order, as a run
    reads them (`rule_set_digest`), whatever else their lines hold."""
    return rule_set_digest(first) == rule_set_digest(second)


def _kept_episodes(run: Path) -> list[tuple[int, Path, dict]]:
    """Return the run's episodes whose kept ruleset may be its best in training, in order, each with its reward file
    and that file's flattened reward: its complete episodes, as `summarize` reads them, whose kept ruleset is not the
    one it started from (its episode 0's, by `same_rules`). A run without its episode 0's ruleset, or a complete
    episode without its own, is refused (ValueError): what it kept there cannot be compared."""
    start = run / "episode_0" / "rule_amendment" / OPTIMAL_RULE_SET_FNAME
    kept_episodes = []
    for number, reward_path in contiguous_episode_rewards(run):
        metrics = extract_metrics(reward_path)
        if metrics is None:
            break
        kept = reward_path.parent / OPTIMAL_RULE_SET_FNAME
        for path in (start, kept):
            if not path.is_file():
                raise ValueError(f"{run}: {path.relative_to(run)} is missing, so the ruleset the run kept at episode "
                                 f"{number} cannot be told from the one it started from")
        if not same_rules(start, kept):
            kept_episodes.append((number, reward_path, metrics))
    return kept_episodes


def best_training_episode(run: Union[Path, str]) -> Optional[tuple[int, float]]:
    """Return the episode at which the run's own reward for the ruleset it kept was highest, with that effective
    reward (`REWARD_OPTIMAL_FNAME`'s): among its complete episodes, as `summarize` reads them, whose kept ruleset is
    not the one it started from (its episode 0's, by `same_rules`), a tie going to the later episode. None for a run
    that kept no other ruleset than it started from. The episodes' rewards are on the scenarios each episode had, and
    the generator makes that set harder from one episode to the next, so the choice leans to a run's early episodes:
    it is the run's own noisy one, not a ranking on one scenario set (`best_training` ranks on one where the run has
    one). A run without its episode 0's ruleset, or a complete episode without its own, is refused (ValueError):
    what it kept there cannot be compared."""
    return _highest_kept_reward(_kept_episodes(Path(run)))


def _highest_kept_reward(kept: Sequence[tuple[int, Path, dict]]) -> Optional[tuple[int, float]]:
    """Return, of `_kept_episodes`' episodes, the one with the highest kept reward and that reward, a tie going to
    the later episode; None of no episode."""
    if not kept:
        return None
    reward, episode = max((metrics["effective_reward"], number) for number, _, metrics in kept)
    return episode, reward


#: The rule that picked a run's best ruleset in training (`best_training`), as a scoring records it: the ruleset's
#: reward over the run's natural scenarios alone, or, for a run that scored on none, the run's own reward for it at
#: the episode that kept it.
PICKED_ON_NATURAL, PICKED_ON_KEPT_REWARD = "natural_scenarios", "kept_reward"


@dataclass(frozen=True)
class BestTraining:
    """A run's best ruleset in training (`best_training`): the `episode` that kept it, the run's own effective reward
    for it there (`reward`, on that episode's scenarios), the `rule` that picked it (`PICKED_ON_NATURAL` or
    `PICKED_ON_KEPT_REWARD`), the `score` it was picked by, and how many scenarios every compared episode's score is
    over (`scenarios`; None under `PICKED_ON_KEPT_REWARD`, each episode's reward being on its own scenarios)."""

    episode: int
    reward: float
    rule: str
    score: float
    scenarios: Optional[int] = None

    def pick(self) -> dict:
        """Return how the ruleset was picked, as a scoring records it: the rule, the score and the scenarios."""
        return {"rule": self.rule, "score": self.score, "scenarios": self.scenarios}


def _natural_readings(run: Path, number: int, reward_path: Path, natural: frozenset[str]
                      ) -> tuple[dict, Path, list[tuple[str, int]], set[str]]:
    """Return what episode `number` of the run at `run` recorded of its kept ruleset on the scenarios `natural`: the
    kept reward as the step compared it, the directory the ruleset was scored in, each scenario's indicator there in
    the report's order (none without a weighted inconsistency term), and the natural scenarios the reward can be
    scored over: those the compared reward holds an entropy reward for and, under a weighted term, an indicator.
    A scenario the step scored twice (an accumulated set that holds a natural scenario twice, its deduplication
    off) has here its first indicator alone, as its reward over them takes its first entropy.
    An episode whose record, kept directory or reports are missing or name none of them is refused (ValueError)."""
    def missing(what: str) -> ValueError:
        return ValueError(f"{run}: episode {number} {what}, so its kept ruleset cannot be scored on the run's "
                          "natural scenarios and the run's best ruleset in training cannot be picked on them")

    try:
        with open(reward_path, encoding="utf-8") as lines:
            record = json.loads(lines.readline())
        reward, index = record["reward"], record["optimal_rule_set_index"]
        scored = {compute_scenario_id(item["scenario"]) for item in reward["per_scenario_rewards"]} & natural
        weighted = "inconsistency" in reward["penalty_breakdown"]
    except (OSError, ValueError, KeyError, TypeError):
        raise missing(f"records no kept candidate with its per-scenario rewards ({REWARD_OPTIMAL_FNAME})") from None
    directory = candidate_dir(reward_path.parent, index)
    if not (directory / ENTROPY_FNAME).is_file():
        raise missing(f"holds no {directory.relative_to(run) / ENTROPY_FNAME}")
    indicators: list[tuple[str, int]] = []
    if weighted:
        try:
            report = json.loads((directory / INCONSISTENCY_FNAME).read_text(encoding="utf-8"))
            first: dict[str, Optional[int]] = {}
            for scenario in report["per_scenario"]:
                first.setdefault(scenario["scenario_id"], scenario["indicator"])
            indicators = list(first.items())
        except (OSError, ValueError, KeyError, TypeError):
            raise missing(f"holds no readable {directory.relative_to(run) / INCONSISTENCY_FNAME}") from None
        scored &= {scenario_id for scenario_id, indicator in indicators if indicator is not None}
    if not scored:
        raise missing("holds no reading of any natural scenario for the ruleset it kept")
    return reward, directory, indicators, scored


def _scored_on_natural(run: Path) -> Optional[str]:
    """Return what says the run at `run` scored its rule-amendment steps on natural scenarios, apart from its
    record of them: an episode that holds the pooled set such a step writes, or the run's config naming a file of
    them. None when neither does (a run whose config cannot be found is read by its episodes alone)."""
    pooled = sorted(run.glob(f"episode_*/{POOLED_SCENARIO_SET_FNAME}"))
    if pooled:
        return f"{pooled[0].relative_to(run)} is the set a step pools them into"
    try:
        named = run_config(run).get("rule_amendment", {}).get("natural_scenario_path")
    except (FileNotFoundError, NotADirectoryError, KeyError):
        return None
    return None if named is None else f"its config names them (rule_amendment.natural_scenario_path={named})"


def natural_scenario_ids(run: Union[Path, str]) -> Optional[frozenset[str]]:
    """Return the ids of the natural scenarios the run at `run` scored its rule-amendment steps on, as it recorded
    them (`NATURAL_SCENARIOS_FNAME`); None for a run that scored on none. A run that scored on natural scenarios, by
    its config or by the pooled sets its episodes hold, and has no record of them is refused (ValueError), as one
    whose record is damaged or names no scenario is: read as a run without any, it would be picked from by another
    rule, and scored on scenarios it trained on, and nothing would say so."""
    run = Path(run)
    recorded = recorded_natural_scenarios(run)
    if recorded is None:
        evidence = _scored_on_natural(run)
        if evidence is not None:
            raise ValueError(f"{run} scored on natural scenarios ({evidence}) and holds no record of them "
                             f"({RUN_RECORD_DIR}/{NATURAL_SCENARIOS_FNAME}), so the scenarios it trained on are not "
                             "known. Restore the record from a backup")
        return None
    ids = recorded.get("scenario_ids")
    if not isinstance(ids, list) or not ids or not all(isinstance(scenario_id, str) for scenario_id in ids):
        raise ValueError(f"{run / RUN_RECORD_DIR / NATURAL_SCENARIOS_FNAME} names no scenario the run scored on, so "
                         "the scenarios it trained on are not known. Restore the record from a backup")
    return frozenset(ids)


def natural_training_rewards(run: Union[Path, str], kept: Optional[Sequence[tuple[int, Path, dict]]] = None
                             ) -> Optional[tuple[dict[int, float], int]]:
    """Return, for a run that scored its rule-amendment steps on natural scenarios (`NATURAL_SCENARIOS_FNAME`), the
    effective reward of each ruleset it kept over those scenarios alone, by episode, and how many scenarios that is;
    None for a run that scored on none. The episodes are `best_training_episode`'s: complete, and keeping another
    ruleset than the run started from (none of them: no reward, over 0 scenarios); `kept` gives them when the caller
    has read them. The scenarios are `natural_scenario_ids`', which refuses a run that scored on some and has no
    sound record of them.

    Every step of such a run scores its rulesets on the same natural scenarios, so these rewards are of one set
    where the episodes' own are each of the scenarios that episode had. A reward here is the run's reward
    (`restrict_ra_reward_standard`, the standard method's) from what the episode's kept candidate wrote where it was
    scored: its full-ruleset entropies and, under a weighted inconsistency term, its scenario indicators, each over
    the compared scenarios alone, with the episode's intent penalty as it was. The scenarios compared are the
    natural ones every one of the episodes scored: one the run skipped part-way, or that some episode's term left out
    of its rate, is left out for all of them. An episode whose artifacts do not hold these readings is refused
    (ValueError, naming the episode), as is a run whose episodes share no natural scenario."""
    run = Path(run)
    natural = natural_scenario_ids(run)
    if natural is None:
        return None
    episodes = {number: _natural_readings(run, number, reward_path, natural)
                for number, reward_path, _ in (_kept_episodes(run) if kept is None else kept)}
    if not episodes:
        return {}, 0
    compared = frozenset.intersection(*(frozenset(scored) for *_, scored in episodes.values()))
    if not compared:
        raise ValueError(f"{run}: no natural scenario was scored at every one of episodes {sorted(episodes)}, so "
                         "their kept rulesets cannot be compared on one set")
    rewards = {}
    for number, (reward, directory, indicators, _) in episodes.items():
        rate = (indicator_rate(indicator for scenario_id, indicator in indicators if scenario_id in compared)
                if indicators else None)
        try:
            rewards[number] = restrict_ra_reward_standard(reward, directory, compared, rate)["effective_reward"]
        except ValueError as error:
            raise ValueError(f"{run}: episode {number}'s kept ruleset cannot be scored on the run's natural "
                             f"scenarios: {error}") from error
    return rewards, len(compared)


def best_training(run: Union[Path, str]) -> Optional[BestTraining]:
    """Return the run's best ruleset in training, or None for a run that kept no other ruleset than it started from.

    A run that scored on natural scenarios is ranked on them: the episode whose kept ruleset has the highest reward
    over those scenarios alone (`natural_training_rewards`), a tie going to the later episode. Any other run has no
    scenarios every episode scored, and takes `best_training_episode`: its own reward at each episode, which leans
    to its early episodes."""
    run = Path(run)
    kept = _kept_episodes(run)
    highest = _highest_kept_reward(kept)
    if highest is None:
        return None
    natural = natural_training_rewards(run, kept)
    if natural is None:
        episode, reward = highest
        return BestTraining(episode=episode, reward=reward, rule=PICKED_ON_KEPT_REWARD, score=reward)
    rewards, scenarios = natural
    score, episode = max((score, number) for number, score in rewards.items())
    own = {number: metrics["effective_reward"] for number, _, metrics in kept}
    return BestTraining(episode=episode, reward=own[episode], rule=PICKED_ON_NATURAL, score=score,
                        scenarios=scenarios)


def exclusion(summary: RunSummary, *, min_last_episode: int = 1) -> Optional[str]:
    """Return why the run cannot be selected, or None when it can."""
    if summary.last_episode is None:
        return "no complete episode"
    unfinished = unfinished_copy(summary.run)
    if unfinished is not None:
        return unfinished
    if summary.last_episode < min_last_episode:
        return f"last complete episode is {summary.last_episode} (< min_last_episode {min_last_episode})"
    if not summary.ruleset_path.is_file():
        return f"episode_{summary.last_episode} missing {OPTIMAL_RULE_SET_FNAME}"
    return None


def rank(summaries: Iterable[RunSummary]) -> list[RunSummary]:
    """Return the selectable runs best first; a tie goes to the lower seed, then to the order given."""
    return sorted(summaries, key=lambda s: (-s.metrics["effective_reward"],
                                            s.seed if s.seed is not None else _NO_SEED))


def select_best(runs: Iterable[Union[Path, str, OptimizeRun]], *, min_last_episode: int = 1) -> Ruleset:
    """Return the last optimal ruleset of the best of `runs`; refused when no run can be selected."""
    summaries = [summarize(run) for run in runs]
    selectable, excluded = [], []
    for summary in summaries:
        if summary.unreadable is not None:
            logger.warning("%s: unreadable (killed mid-write?); the run's complete episodes end before it",
                           summary.unreadable)
        reason = exclusion(summary, min_last_episode=min_last_episode)
        if reason is None:
            selectable.append(summary)
        else:
            logger.warning("skipping %s: %s", summary.run, reason)
            excluded.append(f"{summary.run}: {reason}")
    if not selectable:
        raise ValueError("no run can be selected" + (f" ({'; '.join(excluded)})" if excluded else ": none given"))
    return Ruleset.load(rank(selectable)[0].ruleset_path)


def sweep_table(sweep_dirs: Sequence[Union[Path, str]], *, min_last_episode: int = 1) -> tuple[list[dict], list[str]]:
    """Return the selection table of the sweeps' runs (best first) and the notes on every directory read."""
    selectable, notes = [], []
    for sweep_dir in map(Path, sweep_dirs):
        if not sweep_dir.is_dir():
            raise FileNotFoundError(f"sweep dir not found: {sweep_dir}")
        for job_dir in sorted(sweep_dir.iterdir()):
            # a directory this user may not read is noted, not fatal; a selectable run's torn record still refuses
            try:
                if not job_dir.is_dir() or _beside_runs(job_dir):
                    continue
                no_run = _no_run(job_dir)
                if no_run is not None:
                    notes.append(f"SKIP {job_dir}: {no_run}")
                    continue
                summary = summarize(job_dir)
                if summary.unreadable is not None:
                    notes.append(f"WARN {summary.unreadable}: unparseable (killed mid-write?), truncating here")
                reason = exclusion(summary, min_last_episode=min_last_episode)
                if reason is not None:
                    notes.append(f"SKIP {job_dir}: {reason}")
                    continue
                _ = summary.seed  # read here so rank() reads no file
            except OSError as error:
                notes.append(f"SKIP {job_dir}: cannot be read ({error.strerror})")
                continue
            selectable.append(summary)
    rows = [{
        "sweep_dir": str(summary.run.parent),
        "job_num": int(summary.run.name) if summary.run.name.isdigit() else None,
        "seed": summary.seed,
        "optimal_rule_set_path": str(summary.ruleset_path.resolve()),
        "last_episode": summary.last_episode,
        "peak_episode": summary.peak_episode,
        "peak_effective_reward": summary.peak_effective_reward,
        **summary.metrics,
    } for summary in rank(selectable)]
    return rows, notes


__all__ = ["NOT_A_RUN", "PICKED_ON_KEPT_REWARD", "PICKED_ON_NATURAL", "RUN_NAMING", "BestTraining", "RunSummary",
           "best_training", "best_training_episode", "contiguous_episode_rewards", "exclusion", "extract_metrics",
           "natural_scenario_ids", "natural_training_rewards", "rank", "reward_metrics", "run_seed", "same_rules",
           "select_best", "summarize", "sweep_table"]
