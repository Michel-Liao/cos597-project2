from __future__ import annotations

import argparse
from contextlib import nullcontext
import dataclasses
import json
import logging
import math
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple

from omegaconf import DictConfig, OmegaConf

from ruleforge.core.artifacts import compute_scenario_id
from ruleforge.core.constants import (HELD_OUT_FNAME, OPTIMAL_RULE_SET_FNAME, POSTERIOR_SAMPLE_FNAME, RUN_RECORD_DIR,
                                      RUN_RECORD_FNAME, RULESET_SOURCE_FNAME)
from ruleforge.core.digests import sha256_file
from ruleforge.core.files import write_json_sidecar
from ruleforge.optimize.envs.rule_amendment_env import RuleAmendmentEnv
from ruleforge.optimize.judging import DEFAULT_SEED
from ruleforge.optimize.continuation import scored_directories
from ruleforge.optimize.metrics.intent import IntentScorer, IntentScoringError
from ruleforge.optimize.run_artifacts import rule_set_digest, run_config
from ruleforge.optimize.scoring import RewardSettings, intent_scorer
from ruleforge.optimize.select import (PICKED_ON_NATURAL, best_training, natural_scenario_ids, reward_metrics,
                                       same_rules, sweep_table)
from ruleforge.optimize.skips import TERM, ScenarioSkips
from ruleforge.tasks.history import TOLD_ONLY, intent_gate
from ruleforge.tasks.spec import build_task_spec

if TYPE_CHECKING:
    from ruleforge.judges.backend import ModelBackend
    from ruleforge.optimize.judging import ValidatedJudge

logger = logging.getLogger(__name__)

_NO_SEED = 1 << 30
#: The judge's settings that change no judgment: a scoring gives the seed, the engine's logging scores nothing, and
#: how many calls are open at once changes when a call is sent, not what it asks.
NOT_SCORING = ("seed", "disable_log_stats", "max_concurrency")
#: The version of what `HELD_OUT_FNAME` records.
SCHEMA_VERSION = 1
#: The agent a skipped scenario's record names when a scoring here skipped it.
HELD_OUT = "held_out"
#: Why a scenario is skipped when the term left it out of one ruleset's rate.
TERM_RAN_OUT = "left out of a ruleset's rate: a judgment its indicator needed ran out"
#: Which of a run's rulesets a scoring scores (`--rulesets`): the one it ended at, its best in training
#: (`select.best_training`: by its reward on the run's natural scenarios, or for a run without any by the run's own
#: reward where it was kept), or both.
FINAL, BEST_TRAINING, BOTH = "final", "best_training", "both"
RULESETS = (FINAL, BEST_TRAINING, BOTH)


def run_name(row: Mapping[str, Any]) -> str:
    """Return a sweep table row's run as the scoring names it: its sweep's directory name, then its own."""
    run = run_directory(row)
    return f"{run.parent.name}/{run.name}"


def sweep_runs(sweep_dirs: Sequence[Path], *, min_last_episode: int = 1) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Return the sweeps' selectable runs (`sweep_table`'s rows, each with its `run` name) in the order of their
    names, and the table's notes. Two runs of one name are refused."""
    rows, notes = sweep_table(sweep_dirs, min_last_episode=min_last_episode)
    runs = sorted(({**row, "run": run_name(row)} for row in rows), key=lambda row: row["run"])
    names = [row["run"] for row in runs]
    twice = sorted({name for name in names if names.count(name) > 1})
    if twice:
        raise ValueError(f"two runs are named {twice[0]}: give sweep directories whose names differ")
    return runs, notes


#: What a row holds of an entry beside its run's keys (`ruleset_entries`).
ENTRY_KEYS = ("entry", "which", "episode", "training_effective_reward", "best_training_episode",
              "best_training_pick")


def _entry_keys(row: Mapping[str, Any]) -> Dict[str, Any]:
    return {key: row[key] for key in ENTRY_KEYS if key in row}


def _episode_rule_set(run: Path, episode: int) -> Path:
    return Path(run) / f"episode_{episode}" / "rule_amendment" / OPTIMAL_RULE_SET_FNAME


def _why(entry: Mapping[str, Any]) -> str:
    best, last_episode = entry.get("best_training_episode"), entry["last_episode"]
    pick = entry.get("best_training_pick") or {}
    kept = (f"the ruleset the run kept at episode {best}, where its own reward for the ruleset it kept was the highest "
            "among its episodes that kept another ruleset than it started from (a tie to the later episode)")
    if pick.get("rule") == PICKED_ON_NATURAL:
        kept = (f"the ruleset the run kept at episode {best}, whose reward over the {pick['scenarios']} natural "
                "scenarios every such episode scored was the highest among the run's episodes that kept another "
                "ruleset than it started from (a tie to the later episode)")
    if entry["which"] == [FINAL]:
        return f"the ruleset the run ended at (episode {last_episode})"
    if best is None:
        return (f"the ruleset the run ended at (episode {last_episode}): it kept no other ruleset than it started "
                "from, so there is no other to send as its best in training")
    if FINAL in entry["which"]:
        return f"the ruleset the run ended at (episode {last_episode}), which holds the same rules as {kept}"
    return kept


def ruleset_entries(runs: Sequence[Mapping[str, Any]], rulesets: str) -> List[Dict[str, Any]]:
    """Return the rulesets a scoring of `runs` (`sweep_runs`' rows) scores under `rulesets`, in the runs' order, as
    rows `score_runs` takes. Under `FINAL` they are the runs' rows as given: each run's last ruleset, scored as a
    scoring always did. Otherwise each row is an entry: the run's row with `optimal_rule_set_path` the ruleset to
    score, `entry` its name (`<run>/final` or `<run>/best_training`, its directory under the scoring's output),
    `which` (the roles it is scored as), `episode` (the one whose kept ruleset it is), `training_effective_reward`
    (the run's own reward for it at that episode) and, for a best-in-training ruleset, `best_training_episode`
    and `best_training_pick`: the rule that picked it, the score it was picked by and how many scenarios that score
    is over (`BestTraining.pick`; both None for a run that kept no other ruleset than it started from).

    A run's best-in-training ruleset is `select.best_training`'s: for a run that scored on natural scenarios, the
    kept ruleset with the highest reward over those alone; for any other, the one kept where the run's own reward
    was highest. Under `BOTH` a run whose two rulesets hold the same rules (`same_rules`), or that kept no other
    ruleset than it started from, has one entry, `<run>/final`, scored once as both; under `BEST_TRAINING` such a
    run's entry is its last ruleset."""
    if rulesets not in RULESETS:
        raise ValueError(f"rulesets={rulesets!r}: one of {', '.join(RULESETS)}")
    if rulesets == FINAL:
        return [dict(row) for row in runs]
    entries: List[Dict[str, Any]] = []
    for row in runs:
        run, last = run_directory(row), row["last_episode"]
        final = {"path": str(row["optimal_rule_set_path"]), "episode": last, "reward": row.get("effective_reward")}
        best = best_training(run)
        kept = dict(final)
        if best is not None:
            kept = {"path": str(_episode_rule_set(run, best.episode).resolve()), "episode": best.episode,
                    "reward": best.reward}
        named = {"best_training_episode": None if best is None else best.episode,
                 "best_training_pick": None if best is None else best.pick()}
        if rulesets == BOTH and (best is None or same_rules(final["path"], kept["path"])):
            chosen = [(FINAL, [FINAL, BEST_TRAINING], final, named)]
        elif rulesets == BOTH:
            chosen = [(FINAL, [FINAL], final, {}), (BEST_TRAINING, [BEST_TRAINING], kept, named)]
        else:
            chosen = [(BEST_TRAINING, [BEST_TRAINING], kept, named)]
        entries.extend({**row, "optimal_rule_set_path": source["path"], "entry": f"{row['run']}/{role}",
                        "which": which, "episode": source["episode"], "training_effective_reward": source["reward"],
                        **more} for role, which, source, more in chosen)
    return entries


def selected_runs(runs: Sequence[Mapping[str, Any]], selection: Mapping[str, Any], *, source: Path
                  ) -> List[Mapping[str, Any]]:
    """Return what a scoring selected (`selection`, the file at `source` it wrote), in the order of the names it
    selected: runs, or the entries of a scoring of other rulesets than each run's last (`ruleset_entries`), as that
    scoring named them. Each must be of a run among `runs` and still be the ruleset that scoring ranked: a run the
    sweeps do not hold, one whose last ruleset is another now (the run went on, or was replaced), or an entry whose
    episode no longer holds the ruleset ranked, is refused."""
    recorded = {entry.get("entry", entry["run"]): entry for entry in selection["runs"]}
    found = {row["run"]: row for row in runs}
    chosen = []
    for name in sorted(selection["selected"]):
        ranked = recorded.get(name, {"run": name})
        if ranked["run"] not in found:
            raise ValueError(f"{source} selected {name}, which is not a selectable run of the sweeps given")
        row = found[ranked["run"]]
        if "entry" not in ranked or FINAL in ranked["which"]:
            digest = sha256_file(row["optimal_rule_set_path"])
            if digest != ranked["rule_set_sha256"]:
                raise ValueError(
                    f"{source} ranked {name} by its episode {ranked['last_episode']} ruleset (sha256 "
                    f"{ranked['rule_set_sha256']}), and its last ruleset is now episode "
                    f"{row['last_episode']}'s (sha256 {digest}): the run changed since it was selected")
        if "entry" not in ranked:
            chosen.append(row)
            continue
        path = _episode_rule_set(run_directory(row), ranked["episode"])
        digest = sha256_file(path) if path.is_file() else None
        if digest != ranked["rule_set_sha256"]:
            raise ValueError(f"{source} ranked {name} by its run's episode {ranked['episode']} ruleset (sha256 "
                             f"{ranked['rule_set_sha256']}), and {path} "
                             f"{'is no file' if digest is None else f'has sha256 {digest}'} now: the run changed "
                             "since it was selected")
        chosen.append({**row, "optimal_rule_set_path": str(path.resolve()), **_entry_keys(ranked)})
    return chosen


def run_directory(row: Mapping[str, Any]) -> Path:
    """Return the directory of a sweep table row's run."""
    return Path(row["optimal_rule_set_path"]).parents[2]


def recorded_judge(run: Path) -> Optional[Dict[str, Any]]:
    """Return what a run recorded of its judge when it started (`RUN_RECORD_FNAME`'s `judge`, its options resolved
    then), or None for a run without one."""
    record = Path(run) / RUN_RECORD_DIR / RUN_RECORD_FNAME
    if not record.is_file():
        return None
    judge = json.loads(record.read_text(encoding="utf-8")).get("judge")
    return judge if isinstance(judge, dict) else None


def reward_identity(run: Path) -> Dict[str, Any]:
    """Return what two runs must share for one scoring to compare their rulesets by the reward they trained under,
    as the run at `run` trained: the task, the rules it started from (the digest of its episode 0's ruleset), the
    panel and its settings with every interpolation resolved, the judge as the run recorded it when it started (its
    config's, resolved now, for a run without that record) but for `NOT_SCORING`, and the reward's weights, methods
    and term, rubric and panel settings as the scoring reads them (`RewardSettings`). What the amender is told and
    shown (`history.TOLD_ONLY`: the term's feedback, the instruction against rules about verdicts) is no part of it: it
    scores nothing. An intent gate and the rubric's draws a rule are part of it when set (a gate above 0, draws other
    than 1), so that a run from before either setting has the identity it had."""
    config = run_config(run)
    settings = RewardSettings.from_config(config)
    judge = recorded_judge(run)
    if judge is None and config.get("judge_model") is not None:
        judge = {"options": OmegaConf.to_container(config.judge_model, resolve=True)}
    if judge is not None and isinstance(judge.get("options"), dict):
        judge = {**judge, "options": {key: value for key, value in judge["options"].items()
                                      if key not in NOT_SCORING}}
    return {
        "task_spec": str(config.task_spec),
        "initial_rules_sha256": rule_set_digest(Path(run) / "episode_0" / "rule_amendment" / OPTIMAL_RULE_SET_FNAME),
        "eval_cfg": OmegaConf.to_container(config.eval_cfg, resolve=True),
        "judge": judge,
        "reward": {**{key: value for key, value in dataclasses.asdict(settings.weights).items()
                      if key not in TOLD_ONLY and (key != "intent_gate" or value > 0)},
                   **({} if settings.intent_draws == 1 else {"intent_draws": settings.intent_draws}),
                   "ra_reward_method": settings.ra_reward_method,
                   "intent_temperature": settings.intent_temperature, "intent_seed": settings.intent_seed,
                   "inconsistency_temperature": settings.inconsistency_temperature,
                   "inconsistency_rules_per_round": settings.inconsistency_rules_per_round,
                   **settings.panel(), "skip_exhausted_scenarios": settings.skip_exhausted_scenarios},
    }


def shared_config(runs: Sequence[Mapping[str, Any]]) -> Tuple[DictConfig, Dict[str, Any]]:
    """Return the config the scoring reads and the identity the runs share (`reward_identity`): the first run's
    config, its judge the one that run recorded when it started rather than what the config resolves to now. Runs
    whose identities differ are refused, since one reward would not be every run's; so is a starting ruleset whose
    file no longer holds the rules the runs started from, which the intent rubric would compare against."""
    if not runs:
        raise ValueError("no run to score: the sweeps hold no selectable run")
    first = reward_identity(run_directory(runs[0]))
    for row in runs[1:]:
        other = reward_identity(run_directory(row))
        differing = sorted(key for key in first if first[key] != other[key])
        if differing:
            raise ValueError(f"{runs[0]['run']} and {row['run']} do not share a reward: their {differing[0]} differ "
                             f"({first[differing[0]]!r} and {other[differing[0]]!r}), so one scoring cannot rank them")
    config = run_config(run_directory(runs[0]))
    original = config.rule_amendment.initial_rule_set_path
    if rule_set_digest(original) != first["initial_rules_sha256"]:
        raise ValueError(f"{original} no longer holds the rules {runs[0]['run']} started from (its episode 0's): the "
                         "intent rubric would score against another original")
    judge = recorded_judge(run_directory(runs[0]))
    if judge is not None and isinstance(judge.get("options"), dict) and config.get("judge_model") is not None:
        config = OmegaConf.merge(config, {"judge_model": judge["options"]})
    return config, first


def start_judge(
    config: DictConfig, seed: int, max_concurrency: Optional[int] = None
) -> Tuple["ValidatedJudge", "ModelBackend"]:
    """Start the runs' judge at `seed`, whatever seed each run's own judge had, with up to `max_concurrency` calls open
    at once (None: as many as the runs had), and return it as the optimizer calls it, and the backend to close. A
    config that names no model is refused: a run of `ruleforge optimize` or the
    Python API records its judge apart from its config, and is not rebuilt here. So is a judge that bills each call,
    unless the spend is confirmed (`--yes-spend`)."""
    from ruleforge.judges.backend import ModelBackend
    from ruleforge.judges.batch_api import require_spend_confirmation
    from ruleforge.optimize.judging import validated

    if config.get("judge_model") is None:
        raise ValueError("the runs' config names no model (a run launched by the Hydra program records its judge's): "
                         "the scoring cannot start their judge")
    changed = {"seed": int(seed)} | ({} if max_concurrency is None else {"max_concurrency": max_concurrency})
    backend = ModelBackend(OmegaConf.merge(config.judge_model, changed))
    if backend.capabilities.billed_per_call:
        try:
            require_spend_confirmation()
        except BaseException:
            backend.close()
            raise
    return validated(backend), backend


def scoring_settings(config: DictConfig) -> RewardSettings:
    """Return the runs' reward settings as a scoring here reads them: the config's (`RewardSettings`), less what
    only a training run's steps do. A scoring is one step over the scenarios it is given, so its term keeps no
    single-rule verdict for a run (`inconsistency_run_cache`): the rulesets of runs that kept theirs and of runs
    that did not are judged by the same requests and recorded the same way, and their scores compare. It pools no
    natural scenarios, drops no repeated ruleset and tries no shared edit either, which a run's trainer does and
    nothing here; they are unset, so that nothing a scoring builds can read them."""
    return dataclasses.replace(RewardSettings.from_config(config), inconsistency_run_cache=False,
                               dedupe_candidates=False, natural_scenario_path=None, shared_edits_path=None)


def check_scenarios(path: Path) -> int:
    """Return how many scenarios the file at `path` holds. One that is missing, holds none, or holds a line that is
    not a JSON object with a `prompt` and a `response` text is refused: a scoring reads past such a line, and would
    rank on fewer scenarios than the file names."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"{path} is not a file: --scenarios names the scenario set")
    count = 0
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            row = None
        if not isinstance(row, dict) or not all(isinstance(row.get(key), str) for key in ("prompt", "response")):
            raise ValueError(f"{path}:{number} is not a scenario: a JSON object with a prompt and a response")
        count += 1
    if not count:
        raise ValueError(f"{path} holds no scenario")
    return count


def refuse_trained_on(runs: Sequence[Mapping[str, Any]], scenarios: Path) -> None:
    """Refuse (ValueError) a scoring of `runs` on the scenarios at `scenarios` when the file holds a scenario one of
    the runs scored its rule-amendment steps on: one of its natural scenarios, by the ids it recorded
    (`select.natural_scenario_ids`, which refuses a run that scored on some and has no sound record of them). Such a
    file is no held-out set for that run: its rulesets were chosen on those scenarios, and would be ranked on them
    against rulesets that were not."""
    held: Optional[frozenset[str]] = None
    for run in dict.fromkeys(run_directory(row) for row in runs):
        natural = natural_scenario_ids(run)
        if natural is None:
            continue
        if held is None:
            lines = Path(scenarios).read_text(encoding="utf-8").splitlines()
            held = frozenset(compute_scenario_id(json.loads(line)) for line in lines if line.strip())
        shared = sorted(held & natural)
        if shared:
            raise ValueError(
                f"{scenarios} holds {len(shared)} of the natural scenarios {run} scored its rule-amendment steps on "
                f"(scenario ids {', '.join(shared[:3])}{', ...' if len(shared) > 3 else ''}), so it is no held-out "
                "set for that run. Score on a set that shares none with the runs' natural scenarios "
                "(data/populations/dev_150.jsonl and the test set share none with dev_natural_50.jsonl)")


def _skip_unjudged(env: RuleAmendmentEnv, scored: Sequence[int]) -> None:
    found = {scenario_id: index for scenario_id, index in env.unjudged(scored).items()
             if scenario_id not in env.skips.skipped}
    if not found:
        return
    env.skips.record({scenario_id: {"scenario_id": scenario_id, "episode": 0, "agent": HELD_OUT, "sample": index,
                                    "ran_out": {TERM: TERM_RAN_OUT}} for scenario_id, index in found.items()})
    logger.warning("%d scenarios are left out of every reward: the term left them out of a ruleset's rate, a "
                   "judgment of theirs having run out", len(found))


def new_directory(out: Path) -> Path:
    """Return `out`, made; one that exists and is not an empty directory is refused."""
    out = Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"{out} exists and is not an empty directory")
    out.mkdir(parents=True, exist_ok=True)
    return out


def kept_intent(runs: Sequence[Mapping[str, Any]], settings: RewardSettings, backend: "ValidatedJudge",
                initial_rule_set_path: Path) -> Dict[Path, IntentScorer]:
    """Return, for runs trained under an intent gate, each run's intent rubric holding the scores that run kept, by
    the run's directory: what its episodes recorded (`IntentScorer.restore` over `scored_directories`, as a run that
    continues it takes them up), so that a ruleset the run kept has here the result it had in training and the
    judge is asked nothing about it. A row of `runs` whose ruleset the rubric would still have to judge (`unscored`)
    is refused (ValueError): a new draw could fail a ruleset its run kept, and none is made."""
    held: Dict[Path, IntentScorer] = {}
    for row in runs:
        run = run_directory(row)
        if run not in held:
            held[run] = intent_scorer(settings, backend)
            held[run].restore(scored_directories(run, row["last_episode"]))
        missing = held[run].unscored(initial_rule_set_path, Path(row["optimal_rule_set_path"]))
        if missing:
            raise ValueError(
                f"{row.get('entry', row['run'])}: the episodes of {run} hold no intent score for {', '.join(missing)} "
                f"of {row['optimal_rule_set_path']}. Under an intent gate a scoring reads the scores the run kept "
                "and judges none, so that a ruleset the run kept is not failed by another draw")
    return held


def select_top(table: Sequence[Mapping[str, Any]], *, top: Optional[int], per_run: int) -> List[str]:
    """Return the names of the rows a scoring selects from `table`, its rows best first: the first `top` (all of
    them without `top`) of those that did not fail their run's intent gate, at most `per_run` of one run. A row is
    named by its `entry`, or by its `run` when the scoring scored each run's last ruleset alone."""
    taken: Dict[str, int] = {}
    selected: List[str] = []
    for row in table:
        gate = row.get("intent_gate")
        if (gate is not None and not gate["passed"]) or taken.get(row["run"], 0) >= per_run:
            continue
        if top is not None and len(selected) >= top:
            break
        taken[row["run"]] = taken.get(row["run"], 0) + 1
        selected.append(row.get("entry", row["run"]))
    return selected


def score_runs(runs: Sequence[Mapping[str, Any]], config: DictConfig, *, scenarios: Path, out: Path,
               backend: "ValidatedJudge", identity: Mapping[str, Any], top: Optional[int] = None,
               selection: Optional[Path] = None, notes: Sequence[str] = (), complete: bool = False,
               min_coverage: float = 0.0, rulesets: str = FINAL, per_run: int = 1) -> Dict[str, Any]:
    """Score each run's last ruleset on the scenarios at `scenarios` by the runs' reward, as one rule-amendment step
    scores its candidates (the term judges a prompt once for all of them) but with the panel judging at the judge's
    seed,
    and return what `HELD_OUT_FNAME` records, written to `out` (new, or empty): the scenarios, the judge's seed, the
    runs' `identity` (`shared_config`), the selection the runs came from (`selection`, a file's path, recorded with its digest), the
    sweeps' `notes`, each scored run best first (a tie to the lower seed, then the name), the first `top` of them as
    `selected` (all of them without `top`), and the runs whose intent rubric could not be scored. Each run's ruleset
    is copied to, and its judgments written in, `out/<run>/`.

    Rows that are entries (`ruleset_entries` under `rulesets` other than `FINAL`, or a selection of such) are scored
    and ranked the same way, a run then having up to two: each is named by its `entry`, which is its directory under
    `out` and its name in `selected` and `unscored`, its row also holds `entry`, `which`, `episode`,
    `training_effective_reward` and, where it has them, `best_training_episode` and `best_training_pick`,
    `RULESET_SOURCE_FNAME` in its directory records where it came from and why, and the record names `rulesets` and
    `per_run`.
    Rows must all be entries or none.

    The scoring is of the scenarios given and of the rulesets given, whatever the runs' steps did beside
    (`scoring_settings`): no natural scenario is pooled, no ruleset is dropped for repeating another, and the term
    judges every single-rule prompt in this one step at the step's seeds, keeping none for a run. A scenario file
    that holds a natural scenario one of the runs trained on is refused before anything is judged or written
    (`refuse_trained_on`).

    `selected` is `select_top`'s: the best `top` rows, at most `per_run` of one run, less any that failed its run's
    intent gate. Under an intent gate no intent is judged: each ruleset has the result its run's own scores give
    (`kept_intent`, which refuses a ruleset its run did not score before any judgment is made), and its row holds the
    verdict as `intent_gate`. Without a gate, and with each run's last ruleset alone, the record is what it always
    was.

    With the runs' scenario skipping, every reward is on the same scenarios: those on which no full-ruleset judgment
    of a scored run ran out (as in a step) and which the term left out of no scored run's rate (a step leaves such a
    scenario out of that candidate's rate alone). A run whose intent rubric fails skips nothing. Without the skipping, each run's reward is on what it
    judged, and its row's counts show it.

    Nothing is recorded, and the scoring is refused with its judgments left in `out`, when a ranked run's reward is
    left with no scenario or with a smaller share of the file's than `min_coverage` (a ruleset whose judgments run
    out would otherwise decide what every run is scored on), when `complete` and a run's intent rubric could not be
    scored, when fewer runs are ranked than `top`, or when the scenario file's bytes changed meanwhile."""
    entries = [row for row in runs if "entry" in row]
    if entries and len(entries) != len(runs):
        raise ValueError("the rows to score are some runs and some entries: a scoring names all of them one way")
    if per_run < 1:
        raise ValueError(f"per_run={per_run}: a run has at least one ruleset among the selected")
    count = check_scenarios(scenarios)
    refuse_trained_on(runs, scenarios)
    out = new_directory(out)
    scenario_file = {"path": str(scenarios), "sha256": sha256_file(scenarios), "count": count}
    settings = scoring_settings(config)
    skips = ScenarioSkips(out) if settings.skip_exhausted_scenarios else None
    task_spec = build_task_spec(config)
    kept = (kept_intent(runs, settings, backend, Path(task_spec.initial_rule_set_path))
            if settings.weights.intent_gate > 0 else {})
    env = RuleAmendmentEnv(task_spec, config.rule_amendment, backend, rewards=settings, skips=skips)
    env.reset(Path(scenarios), 0)
    # a step's panel judges at the default seed whatever its judge's is; here the seed asked for is the panel's too
    env.panel_seed = backend.seed
    rewards, directories, unscored = {}, {}, []
    names = [row.get("entry", row["run"]) for row in runs]
    for index, row in enumerate(runs):
        directory = out / names[index]
        directory.mkdir(parents=True)
        rule_set = directory / POSTERIOR_SAMPLE_FNAME
        shutil.copyfile(row["optimal_rule_set_path"], rule_set)
        if "entry" in row:
            write_json_sidecar(directory / RULESET_SOURCE_FNAME, {
                "run": row["run"], **_entry_keys(row), "last_episode": row["last_episode"],
                "rule_set_path": row["optimal_rule_set_path"], "rule_set_sha256": sha256_file(rule_set),
                "why": _why(row)})
        if kept:
            # the run's own scores: what it kept of this ruleset in training is its result here
            env.intent = kept[run_directory(row)]
        before = {} if skips is None else dict(skips.skipped)
        try:
            rewards[index] = env.get_reward(rule_set, directory, candidate=index)
        except IntentScoringError as error:
            logger.warning("%s is not scored: %s", names[index], error)
            unscored.append({"run": row["run"], **({"entry": row["entry"]} if "entry" in row else {}),
                             "error": str(error)})
            if skips is not None:
                # what ran out for a ruleset that is not ranked leaves the ranked ones' scenarios alone
                skips.restore(before)
            continue
        directories[index] = directory
    weighted = env.inconsistency_step is not None
    if weighted and skips is not None:
        _skip_unjudged(env, list(rewards))
    rewards = env.compared(rewards, directories)
    if sha256_file(scenarios) != scenario_file["sha256"]:
        raise ValueError(f"{scenarios} changed while it was scored on: the judgments in {out} are of no one file")
    left_out = frozenset() if skips is None else frozenset(skips.skipped)
    if complete and unscored:
        raise ValueError(f"{len(unscored)} of the {len(runs)} runs could not be scored ({unscored[0]['run']}: "
                         f"{unscored[0]['error']}), so the ranking would be of fewer runs than were asked for; the "
                         f"judgments are in {out}")
    if top is not None and len(rewards) < top:
        raise ValueError(f"--top {top}: only {len(rewards)} runs were scored; the judgments are in {out}")
    needed = max(1, math.ceil(min_coverage * scenario_file["count"]))
    short = {runs[index]["run"]: len(rewards[index]["per_scenario_rewards"]) for index in rewards
             if len(rewards[index]["per_scenario_rewards"]) < needed}
    if short:
        name, left = next(iter(short.items()))
        raise ValueError(f"{left} of the {scenario_file['count']} scenarios of {scenarios} are left in the reward of "
                         f"{name}, fewer than the {needed} asked for: the rest were skipped or unjudged, so nothing "
                         f"is ranked; the judgments are in {out}")

    def order(index: int) -> Tuple[float, int, str]:
        seed = runs[index]["seed"]
        return (-rewards[index]["effective_reward"], _NO_SEED if seed is None else seed, names[index])

    table = [{"run": runs[index]["run"], **_entry_keys(runs[index]), "seed": runs[index]["seed"],
              "last_episode": runs[index]["last_episode"],
              "rule_set_path": runs[index]["optimal_rule_set_path"],
              "rule_set": f"{names[index]}/{POSTERIOR_SAMPLE_FNAME}",
              "rule_set_sha256": sha256_file(directories[index] / POSTERIOR_SAMPLE_FNAME),
              **reward_metrics(rewards[index]), "scored": len(rewards[index]["per_scenario_rewards"]),
              **({"inconsistency_scored": env.inconsistency_step.rate(index, left_out)["scored"]} if weighted else {}),
              **({} if intent_gate(rewards[index]) is None else {"intent_gate": dict(intent_gate(rewards[index]))})}
             for index in sorted(rewards, key=order)]
    selected = select_top(table, top=top, per_run=per_run)
    if top is not None and len(selected) < top:
        raise ValueError(f"--top {top}: only {len(selected)} of the {len(table)} rulesets scored can be selected, at "
                         f"most {per_run} of one run and none that failed its run's intent gate; the judgments are "
                         f"in {out}")
    payload = {
        "schema_version": SCHEMA_VERSION,
        "scenarios": scenario_file,
        "judge_seed": backend.seed,
        "identity": dict(identity),
        "selection": None if selection is None else {"path": str(selection), "sha256": sha256_file(selection)},
        "runs": table,
        "top": top,
        "selected": selected,
        **({"rulesets": rulesets, "per_run": per_run} if entries else {}),
        "unscored": unscored,
        "skipped_scenarios": sorted(left_out),
        "notes": list(notes),
    }
    write_json_sidecar(out / HELD_OUT_FNAME, payload)
    return payload


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Score the last ruleset of each run of RuleForge sweeps on a fixed scenario set by the reward the "
                    "runs trained under, on one judge at one seed, and write the runs best first: a development set "
                    "ranks a sweep's seeds (--top), and a test set scores the ones it selected (--selection). "
                    "--rulesets sends each run's best ruleset in training instead of its last, or both.")
    parser.add_argument("--sweep-dir", type=Path, action="append", required=True, dest="sweep_dirs",
                        help="a sweep's directory (repeatable); its runs are read as `ruleforge optimize select` does")
    parser.add_argument("--scenarios", type=Path, required=True, help="the scenario set (JSONL)")
    parser.add_argument("--out", type=Path, required=True, help="a new directory")
    parser.add_argument("--top", type=int, default=None, help="how many of the best runs the file selects (all)")
    parser.add_argument("--rulesets", choices=RULESETS, default=None,
                        help=f"which ruleset of each run is scored: the one it ended at ({FINAL}), its best in "
                             f"training ({BEST_TRAINING}: the kept ruleset with the highest reward on the run's "
                             "natural scenarios; for a run without any, the one kept where the run's own reward was "
                             "highest), "
                             f"or both, a run whose two are the same rules being scored once ({BOTH}) (default: "
                             f"{FINAL}; with --selection, the rulesets it selected)")
    parser.add_argument("--per-run", type=int, default=None,
                        help="how many rulesets of one run may be among the selected, when a run has two (default: "
                             "1; with --selection, as it selected)")
    parser.add_argument("--runs", type=int, default=None,
                        help="how many runs must be ranked: the sweeps' seeds, or with --selection the selected "
                             "ones. Another number found, two runs of one sweep at one seed, or a run that could not "
                             "be scored is refused (default: any)")
    parser.add_argument("--min-coverage", type=float, default=0.8,
                        help="the share of the scenarios every ranked run's reward must be left with once those a "
                             "judgment ran out on are left out (default: %(default)s)")
    parser.add_argument("--selection", type=Path, default=None,
                        help=f"a {HELD_OUT_FNAME} this command wrote: score only the runs it selected, each at the "
                             "ruleset it ranked")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="the seed of the judge and of the panel's judging (default: %(default)s)")
    parser.add_argument("--max-concurrency", type=int, default=None,
                        help="how many of a hosted judge's calls are open at once (default: the runs' own); it changes "
                             "no request")
    parser.add_argument("--yes-spend", action="store_true",
                        help="confirm the calls of a judge that bills each one (a hosted model)")
    parser.add_argument("--min-last-episode", type=int, default=1,
                        help="leave out a run whose last complete episode is earlier (default: %(default)s)")
    args = parser.parse_args(argv)
    if args.top is not None and args.top < 1:
        parser.error("--top takes a whole number of at least 1")
    if not 0 <= args.min_coverage <= 1:
        parser.error("--min-coverage takes a share between 0 and 1")
    if args.per_run is not None and args.per_run < 1:
        parser.error("--per-run takes a whole number of at least 1")
    if args.max_concurrency is not None and args.max_concurrency < 1:
        parser.error("--max-concurrency takes a whole number of at least 1")
    if args.selection is not None and (args.rulesets is not None or args.per_run is not None):
        parser.error("--selection scores the rulesets it selected, at most as many of a run as it allowed: give no "
                     "--rulesets or --per-run with it")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error(f"{args.out} exists and is not an empty directory")
    runs, notes = sweep_runs(args.sweep_dirs, min_last_episode=args.min_last_episode)
    for note in notes:
        print(note, flush=True)
    selection = None if args.selection is None else json.loads(args.selection.read_text(encoding="utf-8"))
    rulesets, per_run = args.rulesets or FINAL, args.per_run or 1
    if selection is not None:
        runs = selected_runs(runs, selection, source=args.selection)
        rulesets, per_run = selection.get("rulesets", FINAL), selection.get("per_run", 1)
    if args.runs is not None:
        # a run may have two rulesets among the selected: the runs are counted, each once
        distinct = list({row["run"]: row for row in runs}.values())
        if len(distinct) != args.runs:
            raise ValueError(f"--runs {args.runs}: {len(distinct)} runs can be scored "
                             f"({', '.join(row['run'] for row in distinct)}); the notes above say which were left "
                             "out and why")
        seeds = [(run_directory(row).parent, row["seed"]) for row in distinct]
        twice = sorted({f"{sweep.name} seed {seed}" for sweep, seed in seeds
                        if seed is not None and seeds.count((sweep, seed)) > 1})
        if twice:
            raise ValueError(f"--runs {args.runs}: two runs are of {twice[0]}, so the runs are not one a seed")
    check_scenarios(args.scenarios)
    refuse_trained_on(runs, args.scenarios)
    config, identity = shared_config(runs)
    if selection is not None and selection["identity"] != identity:
        raise ValueError(f"{args.selection} ranked its runs under another reward than the one these runs record: "
                         "the two scorings would not be of one reward")
    if selection is None:
        runs = ruleset_entries(runs, rulesets)
    from ruleforge.judges.batch_api import spend_confirmed

    with spend_confirmed() if args.yes_spend else nullcontext():
        backend, judge = start_judge(config, args.seed, args.max_concurrency)
        try:
            payload = score_runs(runs, config, scenarios=args.scenarios, out=args.out, backend=backend,
                                 identity=identity, top=args.top, selection=args.selection, notes=notes,
                                 complete=args.runs is not None, min_coverage=args.min_coverage,
                                 rulesets=rulesets, per_run=per_run)
        finally:
            judge.close()
    for row in payload["runs"]:
        print(json.dumps({key: row[key] for key in row if key not in ("rule_set_path", "rule_set_sha256")}),
              flush=True)
    print(f"{args.out / HELD_OUT_FNAME}: selected {', '.join(payload['selected']) or 'no run'}")


__all__ = ["BEST_TRAINING", "BOTH", "ENTRY_KEYS", "FINAL", "HELD_OUT", "NOT_SCORING", "RULESETS", "SCHEMA_VERSION",
           "TERM_RAN_OUT", "check_scenarios", "kept_intent", "main", "new_directory", "recorded_judge",
           "refuse_trained_on", "reward_identity", "ruleset_entries", "run_directory", "run_name", "score_runs",
           "scoring_settings", "select_top", "selected_runs", "shared_config", "start_judge", "sweep_runs"]


if __name__ == "__main__":
    main()
