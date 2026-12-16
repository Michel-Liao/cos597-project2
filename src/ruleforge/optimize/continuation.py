from __future__ import annotations

import logging
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, NamedTuple, Optional, Tuple

from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import GrammarParseError
from omegaconf.grammar_parser import parse as parse_interpolations
from omegaconf.grammar_visitor import GrammarVisitor

from ruleforge.core.constants import (
    CONTINUED_FROM_FNAME,
    OPTIMAL_RULE_SET_FNAME,
    PATCH_FNAME,
    PRIME_AGENT_DIRNAME,
    PRIOR_FNAME,
    REWARD_ALL_FNAME,
    REWARD_OPTIMAL_FNAME,
    RUN_CONFIG_FNAME,
    RUN_END_FNAME,
    RUN_RECORD_DIR,
    RUN_RECORD_FNAME,
    SCREEN_FNAME,
    SHARED_EDIT_FNAME,
    SKIPPED_SCENARIOS_FNAME,
)
from ruleforge.core.digests import sha256_file
from ruleforge.core.files import write_json_sidecar
from ruleforge.optimize.config import SEED_PATH_KEYS, UNSET_KEYS
from ruleforge.optimize.envs.rule_amendment_env import amender_stop_reason
from ruleforge.optimize.envs.scenario_generation_env import generator_stops
from ruleforge.optimize.natural import NaturalScenarios, refuse_other_natural_scenarios
from ruleforge.optimize.run_artifacts import (candidate_dir, read_json, recorded_ra_trajectory,
                                              recorded_sg_trajectory, rule_pairs, starting_rule_set_path,
                                              unfinished_copy)
from ruleforge.optimize.shared_edits import SharedEdits, continued_shared_edits, tried_rows
from ruleforge.optimize.skips import recorded_skips, write_skips
from ruleforge.tasks.history import RATrajectory, RewardWeights, SGSingleExperience, SGTrajectory
from ruleforge.tasks.spec import CONFIG_SECTIONS, config_snapshot

logger = logging.getLogger(__name__)

# A run that continues another: it copies that run's complete episodes into its own directory, takes up the agents and
# the environments where the last of them left them, and runs the episodes after it.

#: The config key that names the run to continue, for the Hydra program: `+continue_from=<run directory>`.
CONFIG_KEY = "continue_from"
#: The settings a run may change from the run it continues, beside `max_episodes`: they say when a run ends, and no
#: episode before its end reads them.
ENDING_KEYS = frozenset(f"{section}.{key}" for section in ("rule_amendment", "scenario_generation")
                        for key in ("termination_episodes", "termination_threshold"))
#: The settings that say where a run finds what it reads, which another machine or another run's record holds
#: elsewhere, and which are not compared. The starting ruleset is compared by the rules it holds (`check`), and the
#: seed files are read by episode 0 alone; the Prime Agent release, its REPL's environment and the endpoint its
#: sessions call are taken on trust. The file of natural scenarios is compared by its content
#: (`refuse_other_natural_scenarios`: its SHA-256, and a run that scored on none is continued with none). The file
#: of shared edits is not held to one content: a run given none may be continued with one and a run given one with
#: a newer one, which is how an arm's runs share their edits in stages (`continued_shared_edits` says which run is
#: refused: one given a file that is continued with none, among others).
PLACE_KEYS = frozenset({"rule_amendment.initial_rule_set_path", "rule_amendment.prime_agent_dir",
                        "rule_amendment.prime_agent_kernel_venv", "rule_amendment.prime_agent_base_url",
                        "rule_amendment.natural_scenario_path", "rule_amendment.shared_edits_path"}
                       | {f"scenario_generation.{key}" for key in SEED_PATH_KEYS.values()})
#: The engine options that change no answer: its logging, and how many calls are open at once.
IGNORED_ENGINE_OPTIONS = ("disable_log_stats", "max_concurrency")
#: What a run's record holds of its calls' retries beside its engines (a run through `optimize`; the Hydra program's
#: are among each engine's options).
RETRY_KEYS = ("num_tries", "max_retry_seconds")
_SAMPLE_DIR_RE = re.compile(r"sample_\d+")
_EPISODE_DIR_RE = re.compile(r"episode_(\d+)")
#: What a Prime Agent amender gives every step's sessions, in the directory it keeps between them.
PRIME_AGENT_SETTINGS = ("models.json", "settings.json")
#: What a refusal of a damaged run says to do about it.
_RESTORE = "Restore the original files from a backup, or start a new run from episode 0"
_BRACKET_RE = re.compile(r"\[([^\]]*)\]")


def _read_optional_object(path: Path) -> Optional[Dict[str, Any]]:
    """Return the JSON object in the file at `path`, or None when the file is missing, holds no JSON (cut off as it
    was written) or holds another JSON value. Any other error of reading it (a file that may not be read) is
    raised."""
    try:
        row = read_json(path)
    except (FileNotFoundError, NotADirectoryError, ValueError):
        return None
    return row if isinstance(row, dict) else None


def _episode(run: Path, number: int, agent: str = "rule_amendment") -> Path:
    """Return the directory of `agent` in the run's episode `number`."""
    return Path(run) / f"episode_{number}" / agent


def _ended(run: Path, number: int) -> bool:
    """Return whether the run's episode `number` ended: its ruleset was chosen and scored and, from episode 1, the
    amender's prior was written, which an episode does last."""
    directory = _episode(run, number)
    chosen = _read_optional_object(directory / REWARD_OPTIMAL_FNAME)
    if chosen is None or "reward" not in chosen or not (directory / OPTIMAL_RULE_SET_FNAME).is_file():
        return False
    prior = _read_optional_object(directory / PRIOR_FNAME)
    return number == 0 or (prior is not None and isinstance(prior.get("prior"), str))


def last_complete_episode(run: Path) -> int:
    """Return the last episode of the run at `run` that ended (`_ended`), every episode before it having ended too. An
    episode the run was stopped in is not one of them: a run that continues this one runs it anew. Raises ValueError
    when no episode is complete, when the run continues another and did not finish copying that run's episodes, when
    an episode that ended follows one that did not, when the run's record of how it ended (`RUN_END_FNAME`) names
    another last episode, and when its record of the episodes it copied (`CONTINUED_FROM_FNAME`) names no episode
    or one after the last complete one. An error of reading a file that is there (OSError) is raised as it is."""
    run = Path(run)
    unfinished = unfinished_copy(run)
    if unfinished is not None:
        raise ValueError(f"{run} {unfinished}. Continue the original run instead")
    last = -1
    while _ended(run, last + 1):
        last += 1
    if last < 0:
        raise ValueError(f"{run} has no complete episode to copy. Choose another run to continue, or start a new "
                         "run from episode 0")
    numbers = sorted(int(match.group(1)) for match in map(_EPISODE_DIR_RE.fullmatch, os.listdir(run)) if match)
    later = [number for number in numbers if number > last + 1 and _ended(run, number)]
    if later:
        raise ValueError(f"{run} is damaged: its episode {last + 1} did not end and its episode {later[0]} did, "
                         f"which no run leaves. {_RESTORE}")
    ended = _read_optional_object(run / RUN_RECORD_DIR / RUN_END_FNAME)
    if ended is not None and ended.get("last_episode") != last:
        raise ValueError(f"{run} is damaged: it recorded that it ended at episode {ended.get('last_episode')!r} "
                         f"({RUN_RECORD_DIR}/{RUN_END_FNAME}), and its last complete episode is {last}. {_RESTORE}")
    copy = _read_optional_object(run / RUN_RECORD_DIR / CONTINUED_FROM_FNAME)
    if copy is not None:
        taken = copy.get("last_episode")
        if type(taken) is not int or not 0 <= taken <= last:
            raise ValueError(f"{run} is damaged: it recorded that it copied episodes 0 to {taken!r} of the run it "
                             f"continues ({RUN_RECORD_DIR}/{CONTINUED_FROM_FNAME}), and its last complete episode "
                             f"is {last}. {_RESTORE}")
    return last


def _flat(value: Any, prefix: str = "") -> Dict[str, Any]:
    """Return a nested mapping's values by their dotted keys; a list, or an empty mapping, is a value."""
    if not isinstance(value, Mapping) or not value:
        return {prefix[:-1]: value}
    return {key: found for name, item in value.items() for key, found in _flat(item, f"{prefix}{name}.").items()}


def _leaf_pairs(value: Any, prefix: str = "") -> Iterator[Tuple[str, Any]]:
    """Yield a config's values, each with its dotted key, an item of a list under its index; an empty mapping or
    list is a value."""
    items = value.items() if isinstance(value, Mapping) else enumerate(value) if isinstance(value, list) else None
    if items is None or not value:
        yield prefix[:-1], value
        return
    for name, item in items:
        yield from _leaf_pairs(item, f"{prefix}{name}.")


def _leaves(value: Any) -> Dict[str, Any]:
    """Return a config's values by their dotted keys (`_leaf_pairs`). Raises ValueError for a config two of whose
    values have one dotted key (the keys `1` and `"1"` of one mapping, or a key with a dot in it): a reference could
    not be followed to the value it names."""
    found: Dict[str, Any] = {}
    for key, item in _leaf_pairs(value):
        if key in found:
            raise ValueError(f"the recorded config holds two values under the key {key} (a number and its text as "
                             "keys of one mapping, or a key with a dot in it), so its references cannot be followed. "
                             "Start a new run from episode 0")
        found[key] = item
    return found


def _referred(reference: str, holder: str) -> Optional[str]:
    """Return the dotted key a parsed interpolation's `reference` names, read from the value at the key `holder`:
    one without leading dots is read from the config's top (`a.b`, `a[b]`, `[a][b]`), one dot reads from the
    container that holds the value (`.sibling`, `.[0]`), and each further dot from the container around that
    (`..above`). None for a reference with more dots than `holder` has containers around it. Whether the config
    holds the key is not checked."""
    dots = len(reference) - len(reference.lstrip("."))
    around = holder.split(".")
    if dots > len(around):
        return None
    below = [part for part in _BRACKET_RE.sub(r".\1", reference[dots:]).split(".") if part]
    return ".".join([*(around[:-dots] if dots else []), *below])


def _interpolations(value: str) -> Tuple[List[str], List[str]]:
    """Return two lists for the config text `value`, parsed with OmegaConf's grammar: the keys its interpolations
    refer to (`a.b` for `${a.b}`), and the expressions this check cannot verify. The second holds each resolver call
    (`${oc.env:NAME}`, `${now:...}`), rebuilt from its parsed name and arguments, each reference with an
    interpolation inside it (`${a.${b}}`), and the whole text when the grammar cannot parse it. A key that an
    expression of the second list refers to inside itself (`b` above) is in the first list too. An escaped `\\${` is
    text and in neither."""
    references: List[str] = []
    unverifiable: List[str] = []

    def refer(key: str, memo: Any) -> str:
        """Record the reference to `key`; return its text, which an interpolation around it then holds as `${`."""
        written = "${" + key + "}"
        if "${" in key:
            unverifiable.append(written)
        else:
            references.append(key)
        return written

    def resolve(name: str, args: Tuple[Any, ...], args_str: Tuple[str, ...]) -> str:
        """Record the call of the resolver `name`; return its text, as `refer` does."""
        written = "${" + name + ":" + ",".join(args_str) + "}"
        unverifiable.append(written)
        return written

    try:
        GrammarVisitor(node_interpolation_callback=refer, resolver_interpolation_callback=resolve,
                       memo=None).visit(parse_interpolations(value))
    except GrammarParseError:
        return [], [value]
    return references, unverifiable


def _unverifiable(holder: str, whole: Mapping[str, Any], seen: frozenset[str] = frozenset()) -> Iterator[str]:
    """Yield what makes the config value at the key `holder` one whose recorded value cannot be verified: each
    resolver call and each reference with an interpolation inside it (`_interpolations`), in the value or in a value
    it refers to, and each reference to a key the config does not hold. `whole` holds the config's unresolved values
    by their dotted keys (`_leaves`); `seen` holds the keys already followed, so that the walk ends on values that
    refer to each other (resolving those raises OmegaConf's own error). The walk is stricter than OmegaConf: a
    reference through a value that is itself a reference to a container (`${alias.size}` with `alias: ${shared}`)
    and a list index not written as OmegaConf prints it (`[01]`) are yielded as references to a missing key."""
    value = whole[holder]
    if not isinstance(value, str) or "${" not in value:
        return
    references, unverifiable = _interpolations(value)
    yield from unverifiable
    for reference in references:
        referred = _referred(reference, holder)
        named = [] if referred is None else [key for key in whole if key == referred or key.startswith(f"{referred}.")]
        if not named:
            yield "${" + reference + "}"
        elif referred not in seen:
            yield from (found for key in named for found in _unverifiable(key, whole, seen | {referred}))


def _recorded_settings(source: Path) -> Dict[str, Any]:
    """Return the settings the run at `source` ran under, by their dotted keys (`config_snapshot`'s). They are read
    from the config in `RUN_RECORD_FNAME` (a run through `optimize`, which records it as it was written), else from
    `RUN_CONFIG_FNAME` (the Hydra program's, resolved when the run started and read as plain data), else from
    `.hydra/config.yaml` (a run of the program from before it kept one, unresolved too). Raises ValueError when the
    run holds none of the three, and when an unresolved config wrote a setting to compare with something whose value
    then is on no record (`_unverifiable`). A setting that is not compared (`PLACE_KEYS`) is resolved only when
    its value can be verified, and is None otherwise."""
    record = _read_optional_object(source / RUN_RECORD_DIR / RUN_RECORD_FNAME)
    written = record.get("config") if record is not None else None
    saved = source / ".hydra" / "config.yaml"
    if isinstance(written, Mapping):
        config = OmegaConf.create(dict(written))
    else:
        resolved = _read_optional_object(source / RUN_RECORD_DIR / RUN_CONFIG_FNAME)
        if resolved is not None:
            # as plain data: the values are resolved, and a `${` in one is text
            return _flat({section: resolved.get(section) for section in CONFIG_SECTIONS})
        if not saved.is_file():
            raise ValueError(f"{source} holds no record of its settings ({RUN_RECORD_DIR}/{RUN_RECORD_FNAME}, "
                             f"{RUN_RECORD_DIR}/{RUN_CONFIG_FNAME} or .hydra/{saved.name}), so this run's settings "
                             f"cannot be checked against them. {_RESTORE}")
        config = OmegaConf.load(saved)
    whole = _leaves(OmegaConf.to_container(config, resolve=False))
    found = {key: sorted(set(_unverifiable(key, whole))) for key in whole if key.split(".")[0] in CONFIG_SECTIONS}
    unverifiable = {key: parts for key, parts in found.items() if parts and key not in PLACE_KEYS}
    if unverifiable:
        raise ValueError(f"{source} recorded settings whose values it did not keep ("
                         + "; ".join(f"{key}: {', '.join(parts)}" for key, parts in unverifiable.items())
                         + "): what they held when it ran is on no record, so this run's settings cannot be checked "
                         "against them. Start a new run from episode 0")
    # a place that cannot be verified is not resolved: no compared setting refers to one, or it was refused above
    for key in (key for key, parts in found.items() if parts and key in PLACE_KEYS):
        OmegaConf.update(config, key, None)
    return _flat(config_snapshot(config))


def _typed(value: Any) -> Any:
    """Return `value` with the type of each number and truth value beside it, so that `10`, `10.0` and `True` (which
    a prompt prints differently) compare unequal."""
    if isinstance(value, list):
        return [_typed(item) for item in value]
    if isinstance(value, Mapping):
        return {key: _typed(item) for key, item in value.items()}
    return (type(value).__name__, value) if isinstance(value, (bool, int, float)) else value


#: What a run that leaves a setting unset runs under, by the setting's dotted key (`UNSET_KEYS`): a run recorded
#: before a setting existed ran under this value, as a run that names it does.
_UNSET = {f"{section}.{key}": value for section, keys in UNSET_KEYS.items() for key, value in keys.items()}


def _differing(was: Mapping[str, Any], config: DictConfig) -> Dict[str, Tuple[Any, Any]]:
    """Return each setting the task, the panel or an agent reads (`config_snapshot`) that `config` gives another value
    than `was`, a run's recorded settings by their dotted keys (`_recorded_settings`), with both values; a number of
    another type is another value (`_typed`), and where a run finds its files (`PLACE_KEYS`) is not compared. A
    setting one of the two leaves out is compared at the value a run that leaves it unset runs under (`_UNSET`), so
    that a run recorded before a setting existed is continued by one that names the setting off, and as None when
    it has no such value. One that neither names, which each then reads at the default of the code it ran, is not
    compared."""
    now = _flat(config_snapshot(config))
    pairs = {key: (was.get(key, _UNSET.get(key)), now.get(key, _UNSET.get(key)))
             for key in sorted(set(was) | set(now)) if key not in PLACE_KEYS}
    return {key: pair for key, pair in pairs.items() if _typed(pair[0]) != _typed(pair[1])}


def settings_changed(source: Path, config: DictConfig) -> Dict[str, Tuple[Any, Any]]:
    """Return each setting an episode reads that `config` gives another value than the run at `source` recorded
    (`_recorded_settings`), with both values (`_differing` says what is compared and how)."""
    return _differing(_recorded_settings(Path(source)), config)


def _empty_directory(path: Path) -> bool:
    """Return whether `path` is a directory, not a link to one, that holds nothing."""
    return not path.is_symlink() and path.is_dir() and not any(path.iterdir())


def refuse_overlap(source: Path, place: Path | str, what: str = "the run's directory") -> None:
    """Refuse (ValueError) `place`, somewhere a run that continues the run at `source` writes (`what` says what it
    is), when it is that run's directory, in it or around it, by any name: through a link, or spelled through a
    directory of that run's (`<source>/x/../../new`, which making the place would make there)."""
    there = os.path.realpath(source)
    spelled = Path(os.getcwd(), place)
    within = any(os.path.commonpath([os.path.realpath(path), there]) == there for path in (spelled, *spelled.parents))
    if within or os.path.commonpath([os.path.realpath(spelled), there]) == os.path.realpath(spelled):
        raise ValueError(f"{what} ({place}) is the directory of the run to continue ({source}), or one inside or "
                         "around it: a run that continues another writes into a directory of its own, and that "
                         "run's is left as it is. Choose a directory elsewhere")


def _check_destination(source: Path, out: Path) -> None:
    """Refuse (ValueError) the directory `out` for a run that continues the run at `source`: one that overlaps that
    run's (`refuse_overlap`), one whose record directory is a link, and one that holds episodes, a copy begun
    before, a list of skipped scenarios or a Prime Agent's directory with anything in it (its amender's check makes
    an empty one), none of which a copy writes over, and one with a link in it to a place in that run, which the
    new run would write through (its log, opened to append)."""
    refuse_overlap(source, out)
    if (out / RUN_RECORD_DIR).is_symlink():
        raise ValueError(f"{out / RUN_RECORD_DIR} is a link: a run's record of itself is written in a directory of "
                         "the run's own. Choose a new output directory")
    for path in sorted(out.iterdir()) if out.is_dir() else []:
        if path.is_symlink():
            refuse_overlap(source, path, "a link in the new run's directory")
    held = [path for path in (out / RUN_RECORD_DIR / CONTINUED_FROM_FNAME, out / SKIPPED_SCENARIOS_FNAME)
            if os.path.lexists(path)]
    held += [path for path in (out / PRIME_AGENT_DIRNAME,) if os.path.lexists(path) and not _empty_directory(path)]
    held += sorted(out.glob("episode_*")) if out.is_dir() else []
    if held:
        raise ValueError(f"{out} already holds {', '.join(path.name for path in held)}: a run copies the episodes it "
                         "continues into a directory that holds none of a run's. Choose a new output directory")


def _refuse_stopped(source: Path, config: DictConfig, state: "RunState") -> None:
    """Refuse (ValueError) a run under `config` that would not have reached the episode after `state`'s last: one
    of whose agents' stop rules holds at that episode or, under a `termination_episodes` or `termination_threshold`
    changed from the run's own, held at an episode before it, where a run under `config` from episode 0 would have
    ended."""
    amender, generator = config.rule_amendment, config.scenario_generation
    ended = [(number, "rule_amendment") for number in range(state.last_episode + 1)
             if amender_stop_reason(state.ra_rewards[:number + 1], amender.termination_episodes,
                                    amender.termination_threshold) is not None]
    ended += [(number, "scenario_generation") for count, number in enumerate(state.generated, start=1)
              if generator_stops(state.sg_rewards[:count], generator.termination_episodes,
                                 generator.termination_threshold)]
    if ended:
        first = min(number for number, _ in ended)
        names = " and ".join(name for number, name in ended if number == first)
        raise ValueError(f"{source} cannot be continued under these settings: at its episode {first} the stop rule "
                         f"of {names} holds, so a run under them ends there and runs no episode after episode "
                         f"{state.last_episode}. Adjust that agent's termination_episodes or termination_threshold "
                         "so that it does not")


def _refuse_missing_generation(source: Path, config: DictConfig, state: "RunState") -> None:
    """Refuse (ValueError) a run whose generating episodes, as `state` read them, are not those that generated:
    episode 0, and each episode after a ruleset whose entropy reward exceeded `trigger_threshold`. An episode whose
    generator's directory is lost would be read as one that did not generate, and the run taken up with fewer
    scenarios and the next batch's seed misplaced."""
    threshold = float(config.scenario_generation.trigger_threshold)
    expected = [0, *(number for number in range(1, state.last_episode + 1)
                     if state.ra_history[number - 1]["reward"]["entropy_reward"] > threshold)]
    if state.generated != expected:
        raise ValueError(f"{source} is damaged: its episodes {state.generated} hold the record of a generating "
                         f"step, and by its rulesets' entropy rewards those that generated are {expected}. "
                         f"{_RESTORE}")


def _refuse_unsettled_prime_agent(source: Path, last: int) -> None:
    """Refuse to continue, after its episode `last`, a run under a Prime Agent amender. Raises ValueError when the
    run holds anything named `episode_{last + 1}`, when its end record (`RUN_END_FNAME`) is missing or holds no JSON
    object, and when `last >= 1` and a file every step's sessions are given (`PRIME_AGENT_SETTINGS`) is missing.
    What the amender keeps between sessions (`PRIME_AGENT_DIRNAME`) is not kept an episode at a time: a run that is
    running still, or was stopped, may hold a later episode's sessions there. An error of reading the end record
    (OSError) is raised as it is."""
    kept = f"what its Prime Agent amender keeps between sessions ({PRIME_AGENT_DIRNAME}/)"
    if os.path.lexists(source / f"episode_{last + 1}"):
        raise ValueError(f"{source} was stopped in its episode {last + 1}, and {kept} may hold that episode's "
                         f"sessions, which a run that continues after episode {last} must not have seen: such a run "
                         "cannot be continued. Start a run from episode 0 instead")
    if _read_optional_object(source / RUN_RECORD_DIR / RUN_END_FNAME) is None:
        raise ValueError(f"{source} holds no record that it ended ({RUN_RECORD_DIR}/{RUN_END_FNAME}): it is running "
                         f"still, or was stopped, and {kept} may hold sessions of an episode after its episode "
                         f"{last}. Continue it once it has ended, or start a run from episode 0 instead")
    lost = [name for name in PRIME_AGENT_SETTINGS if not (source / PRIME_AGENT_DIRNAME / name).is_file()]
    if last >= 1 and lost:
        raise ValueError(f"{source} is damaged: {kept} lost {' and '.join(lost)}, which every step's sessions are "
                         f"given. {_RESTORE}")


class Continued(NamedTuple):
    """What `state_to_continue` read of a run to continue: the run's `state` when its last complete episode ended;
    `shared`, the shared edits the run that continues it holds (the file it read under that run's rows, with the
    files that run was given: `continued_shared_edits`; None for none); and `tried`, the rows of them that run's
    steps tried as extra candidates (`tried_rows`), which the steps to come pass over. Two readings of one run for
    one config are equal."""

    state: "RunState"
    shared: Optional[SharedEdits]
    tried: frozenset[int]


def state_to_continue(source: Path, config: DictConfig, weights: RewardWeights, out: Optional[Path] = None, *,
                      natural: Optional[NaturalScenarios] = None, shared: Optional[SharedEdits] = None) -> Continued:
    """Return what a run under `config` takes up of the run at `source` (`Continued`): that run as it stood when its
    last complete episode ended, which the run continues after, and the shared edits it holds from then on; refuse
    (ValueError) a run that cannot continue it. `config` must run past that episode, give every setting an episode
    reads the value that run recorded (`ENDING_KEYS` apart), name a starting ruleset that holds the rules that run's
    episode 0 scored, which the intent rubric compares every revision with, and leave both agents' stop rules not
    holding at that episode: there would be no episode to run.

    `natural` and `shared` are the natural scenarios and the shared edits the run read for itself (what
    `trainer.check_run_inputs` returned for `config`; None for a file `config` does not name), so the file a run
    goes on to use is the one checked, and a `config` that names a file not handed in here is refused. The natural
    scenarios must be those that run scored on, by their file's SHA-256 (`refuse_other_natural_scenarios`). The
    shared edits are not compared but merged: `shared` is put under the rows of the files that run was given
    (`continued_shared_edits`: the file it was given or a newer one, and not none after one), and each extra
    candidate that run recorded must be an edit of the file its step read (`tried_rows`). A run whose record of its
    shared edits is lost or damaged is refused there.

    A run that is damaged, or whose Prime Agent amender's sessions cannot be taken up
    (`_refuse_unsettled_prime_agent`), is refused too. `weights` are the reward weights `config` gives; with `out`,
    the directory the run writes, it is refused when it cannot take the copy (`_check_destination`). No model is
    called and nothing is written."""
    source = Path(source)
    if not source.is_dir():
        raise ValueError(f"{source} is not a directory. Set {CONFIG_KEY} to the directory of the run to continue")
    if out is not None:
        _check_destination(source, Path(out))
    last = last_complete_episode(source)
    if int(config.max_episodes) <= last:
        raise ValueError(f"max_episodes={config.max_episodes} leaves nothing to run: {source} ended its episode "
                         f"{last}. Set max_episodes to {last + 1} or more")
    recorded = _recorded_settings(source)
    differing = {key: values for key, values in _differing(recorded, config).items() if key not in ENDING_KEYS}
    if differing:
        raise ValueError(
            f"this run does not continue {source}: an episode would read other settings than that run's did ("
            + "; ".join(f"{key}: {was!r} there, {now!r} here" for key, (was, now) in differing.items())
            + f"). A run that continues another may change max_episodes, {', '.join(sorted(ENDING_KEYS))} and where "
            "it finds its files, and nothing else. Give each setting that run's value (for one that run's record "
            "does not name, the value a run without it runs under), or start a new run from episode 0")
    rules = Path(config.rule_amendment.initial_rule_set_path)
    if rule_pairs(rules) != rule_pairs(starting_rule_set_path(source)):
        raise ValueError(f"{rules} does not hold the rules {source} started from (its episode 0's): the intent "
                         "rubric would compare the episodes to come with another original. Set "
                         "rule_amendment.initial_rule_set_path to a file with those rules' ids and text")
    for key, read in (("natural_scenario_path", natural), ("shared_edits_path", shared)):
        if config.rule_amendment.get(key) is not None and read is None:
            raise ValueError(f"rule_amendment.{key}={config.rule_amendment.get(key)} was not read for this check: "
                             "hand in what trainer.check_run_inputs returned for the run's config")
    refuse_other_natural_scenarios(source, natural)
    named = recorded.get("rule_amendment.shared_edits_path")
    held = continued_shared_edits(source, shared, last, named=None if named is None else str(named))
    tried = frozenset() if held is None else frozenset(tried_rows(source, last, held))
    if config.rule_amendment.get("prime_agent", False) or os.path.lexists(source / PRIME_AGENT_DIRNAME):
        _refuse_unsettled_prime_agent(source, last)
    state = read_state(source, last, weights)
    _refuse_missing_generation(source, config, state)
    _refuse_stopped(source, config, state)
    return Continued(state, held, tried)


def _engine(recorded: Any) -> Any:
    """Return what a run's record holds of an engine, less what changes no answer (`IGNORED_ENGINE_OPTIONS`) and who
    started it."""
    if not isinstance(recorded, Mapping):
        return recorded
    options = recorded.get("options")
    kept = ({key: value for key, value in options.items() if key not in IGNORED_ENGINE_OPTIONS}
            if isinstance(options, Mapping) else options)
    return {"model_type": recorded.get("model_type"), "model_name": recorded.get("model_name"), "options": kept}


def check_engines(source: Path, record: Mapping[str, Any]) -> None:
    """Refuse (ValueError) a run whose record of its engines (`record`: what it is about to write as
    `RUN_RECORD_FNAME`) names another judge or other agents than the run at `source` recorded, seeds included, or
    another number of tries or time for a call (`RETRY_KEYS`): its episodes would be judged and written by another
    model than that run's were, or one that gives up on a call sooner or later. A run at `source` with no record of
    its engines is refused too."""
    recorded = _read_optional_object(Path(source) / RUN_RECORD_DIR / RUN_RECORD_FNAME)
    if recorded is None:
        raise ValueError(f"{source} holds no record of its engines ({RUN_RECORD_DIR}/{RUN_RECORD_FNAME}), so a run "
                         f"cannot be checked to continue it with the same ones. {_RESTORE}")
    compared = {**{role: (_engine(recorded.get(role)), _engine(record.get(role))) for role in ("judge", "agent")},
                **{key: (recorded.get(key), record.get(key)) for key in RETRY_KEYS}}
    for name, (was, now) in compared.items():
        if _typed(was) != _typed(now):
            raise ValueError(f"this run does not continue {source}: its {name} is {now!r}, and that run's was "
                             f"{was!r}. Give it that run's, or start a new run from episode 0")


def _copy_tree(source: Path, destination: Path) -> None:
    """Copy the directory at `source` to `destination`, which must not exist or be an empty directory of its own
    (FileExistsError; a link to a directory is not written through): its directories, its regular files and its
    links, as links (none is followed; `_link_target` says which a run to continue may hold). A file of another
    kind (a pipe, a socket, a device), which a session's code may have left, is passed over."""
    try:
        os.mkdir(destination)
    except FileExistsError:
        if not _empty_directory(destination):
            raise FileExistsError(f"{destination} exists: a run copies the episodes it continues into a directory "
                                  "that holds none of them. Choose a new output directory") from None
    with os.scandir(source) as entries:
        for entry in sorted(entries, key=lambda item: item.name):
            target = destination / entry.name
            if entry.is_dir(follow_symlinks=False):
                _copy_tree(Path(entry.path), target)
            elif entry.is_symlink():
                os.symlink(os.readlink(entry.path), target)
            elif entry.is_file(follow_symlinks=False):
                shutil.copy2(entry.path, target, follow_symlinks=False)
            else:
                logger.warning("Not copied: %s is no directory, regular file or link", entry.path)


def copy_episodes(source: Path, out: Path, state: "RunState", weights: RewardWeights) -> None:
    """Copy the episodes of the run at `source` that `state` was read from (0 to its last) into the run directory
    `out`, with the scenarios it skipped in them and what a Prime Agent amender keeps between its sessions. `out`
    must hold none of them (`_check_destination`). The record of the copy (`CONTINUED_FROM_FNAME`) is written before
    it, and again once the copy is whole and reads as `state` does under `weights`, every file's content among it
    (`RunState.copy_fingerprints`): a run that was written between its check and the end of its copy is refused
    (ValueError), and a run whose copy never ended is one no reader takes for a run
    (`run_artifacts.unfinished_copy`)."""
    source, out, last = Path(source).absolute(), Path(out), state.last_episode
    _check_destination(source, out)
    names = _copy_directory_names(source, last)
    record = {"run": str(source), "last_episode": last, "copied": False,
              "run_end": _read_optional_object(source / RUN_RECORD_DIR / RUN_END_FNAME),
              "rule_set_sha256": sha256_file(_episode(source, last) / OPTIMAL_RULE_SET_FNAME)}
    write_json_sidecar(out / RUN_RECORD_DIR / CONTINUED_FROM_FNAME, record)
    for name in names:
        _copy_tree(source / name, out / name)
    if state.skipped:
        write_skips(list(state.skipped.values()), out / SKIPPED_SCENARIOS_FNAME)
    if read_state(out, last, weights) != state:
        raise ValueError(f"the episodes copied from {source} into {out} do not read as that run did when it was "
                         "checked: the copy differs from the checked source. Wait until that run is no longer "
                         "written, then retry with a new output directory")
    write_json_sidecar(out / RUN_RECORD_DIR / CONTINUED_FROM_FNAME, {**record, "copied": True})
    logger.info("Copied episodes 0 to %d of %s into %s", last, source, out)


@dataclass(frozen=True)
class RunState:
    """A run as it stood when its episode `last_episode` ended, read from what its episodes wrote: each agent's
    history and prior, how many scenario batches the generator sampled, the scenarios the run skips, each with its
    record, the episodes that generated scenarios and those whose amender scored no candidate. `copy_fingerprints`
    holds what the episodes to come read beside (`_copy_fingerprints`): every regular file of those episodes and of
    a Prime Agent's directory by its path in the run, with its SHA-256, every link, with its text, and every
    directory."""

    last_episode: int
    ra_history: List[RATrajectory]
    ra_prior: str
    sg_history: List[SGTrajectory]
    sg_prior: str
    batches: int
    skipped: Dict[str, Dict[str, Any]]
    generated: List[int]
    unopposed_episodes: List[int]
    copy_fingerprints: Dict[str, str]

    @property
    def accumulated(self) -> List[SGSingleExperience]:
        """Return the accumulated scenario set: the scenarios each generating episode kept, in order."""
        return [experience for trajectory in self.sg_history for experience in trajectory["accumulated_scenarios"]]

    @property
    def ra_rewards(self) -> List[float]:
        """Return the effective reward of each episode's ruleset."""
        return [trajectory["reward"]["effective_reward"] for trajectory in self.ra_history]

    @property
    def sg_rewards(self) -> List[float]:
        """Return the average effective reward of the scenarios each generating episode kept."""
        return [trajectory["reward"] for trajectory in self.sg_history]

    @property
    def entropy_reward(self) -> float:
        """Return the entropy reward of the last episode's ruleset, which decides whether the next one generates."""
        return self.ra_history[-1]["reward"]["entropy_reward"]


def _unopposed(ra_dir: Path) -> bool:
    """Return whether a rule-amendment episode after episode 0 compared no candidate: none of the rulesets it scored
    is one a sample's patch or a shared edit made (the incumbent, and a previous ruleset that stood in for the
    samples, have neither), and its screen, if it had one, turned no candidate away at the intent gate (such a
    candidate was scored on the dev subset, and is in the screen's record alone)."""
    screen = _read_optional_object(ra_dir / SCREEN_FNAME)
    if screen is not None and screen.get("gate_rejected"):
        return False
    return not any((candidate_dir(ra_dir, int(index)) / name).is_file()
                   for index in read_json(ra_dir / REWARD_ALL_FNAME) for name in (PATCH_FNAME, SHARED_EDIT_FNAME))


def scored_directories(run: Path, last: int) -> List[Path]:
    """Return the directories of the run at `run` in which it scored rulesets up to its episode `last`: each
    episode's rule-amendment directory, which holds its candidates', its incumbent's and its judging tool's. What a
    run keeps for its length is taken up from them: its intent rubric's scores (`IntentScorer.restore`) and, with
    `rule_amendment.inconsistency_run_cache`, its term's single-rule verdicts (`InconsistencyTerm.restore`)."""
    return [_episode(run, number) for number in range(last + 1)]


def _batches(sg_dir: Path) -> int:
    """Return how many scenario batches a generating episode sampled: the number its record holds, which must be
    the number of batch directories it left (ValueError)."""
    recorded = read_json(sg_dir / REWARD_OPTIMAL_FNAME).get("num_batches")
    left = sum(1 for path in sg_dir.iterdir() if path.is_dir() and _SAMPLE_DIR_RE.fullmatch(path.name))
    if recorded != left:
        raise ValueError(f"{sg_dir} is damaged: it records {recorded} scenario batches and holds {left}. "
                         f"{_RESTORE}")
    return left


def _copy_directory_names(run: Path, last: int) -> List[str]:
    """Return the directories of the run at `run` that a run continuing it after episode `last` copies: its episodes
    0 to `last` and, where it has one, its Prime Agent's. Each must be a directory of the run's own, not a link to
    one (ValueError)."""
    names = [f"episode_{number}" for number in range(last + 1)]
    names += [PRIME_AGENT_DIRNAME] if os.path.lexists(run / PRIME_AGENT_DIRNAME) else []
    for name in names:
        if (run / name).is_symlink() or not (run / name).is_dir():
            raise ValueError(f"{run / name} is not a directory of the run's own (a link, or a file): it is not "
                             "copied. Restore the directory from a backup, or choose another run to continue")
    return names


def _link_target(path: Path, run: Path) -> str:
    """Return the text of the link at `path`, a link in a directory of the run at `run` that a continuation copies.
    Raises ValueError for a link the copy would not leave as it is in that run: one in a Prime Agent's directory,
    whatever it names (the sessions to come would read and write through it); one whose text is an absolute path
    to a place in the run (the copy's link would name it there still, and the episodes to come would read and write
    the run that is continued); and one whose text is a relative path that leaves the run, as it is spelled or once
    the links on its way are followed (from the copy it names another place)."""
    named = os.readlink(path)
    inside = path.relative_to(run)
    if inside.parts[0] == PRIME_AGENT_DIRNAME:
        raise ValueError(f"{path} is a link in what a Prime Agent amender keeps between sessions, which the sessions "
                         "to come would read and write through: such a run cannot be continued. Restore the agent's "
                         "directory from a backup that holds no link, or start a new run from episode 0")
    tops = (os.path.abspath(run), os.path.realpath(run))
    if os.path.isabs(named):
        if any(os.path.commonpath([spelled, top]) == top
               for spelled, top in zip((os.path.normpath(named), os.path.realpath(named)), tops)):
            raise ValueError(f"{path} is a link to a place in the run by its absolute path ({named}): the copy's "
                             "link would name it there still, so such a run cannot be continued. Replace the link "
                             "with what it names")
    else:
        reached = (os.path.normpath(os.path.join(tops[0], inside.parent, named)),
                   os.path.realpath(os.path.join(path.parent, named)))
        if any(os.path.commonpath([spelled, top]) != top for spelled, top in zip(reached, tops)):
            raise ValueError(f"{path} is a link to a place outside the run by a relative path ({named}), which "
                             "names another place from a copy: such a run cannot be continued. Replace the link with "
                             "what it names")
    return named


def _raise_walk_error(error: OSError) -> None:
    """Raise the error `os.walk` met listing a directory, which it would otherwise pass over as one that holds
    nothing."""
    raise error


def _copy_fingerprints(run: Path, last: int) -> Dict[str, str]:
    """Return what the directories a continuation copies (`_copy_directory_names`) hold, by path in the run: each
    regular file with its SHA-256, each link with its text (`_link_target`, which refuses some) and each directory
    as one, an empty one among them, which an agent's session may list. A file of another kind is left out, as the
    copy leaves it. An error of listing a directory or reading a file (OSError) is raised as it is."""
    found: Dict[str, str] = {}
    for name in _copy_directory_names(run, last):
        for directory, subdirectories, files in os.walk(run / name, onerror=_raise_walk_error):
            for entry in sorted((*subdirectories, *files)):
                path = Path(directory, entry)
                key = path.relative_to(run).as_posix()
                if path.is_symlink():
                    found[key] = f"link to {_link_target(path, run)}"
                elif path.is_dir():
                    found[key] = "directory"
                elif path.is_file():
                    found[key] = sha256_file(path)
    return found


def read_state(run: Path, last: int, weights: RewardWeights) -> RunState:
    """Return the run at `run` as it stood when its episode `last` ended (`RunState`), under the reward `weights` it
    ran with. A scenario the run skipped in a later episode, one it was stopped in, is not skipped here. A run some
    of whose files are lost or hold something else than a run writes is refused (ValueError), an episode with a
    generator's files and no record of the scenarios it kept among them: no episode that ended leaves them so."""
    try:
        return _read_state(Path(run), last, weights)
    except (FileNotFoundError, NotADirectoryError, KeyError, TypeError) as error:
        raise ValueError(f"{run} is damaged: a file of its episodes 0 to {last} is lost, or holds something else "
                         f"than a run writes ({type(error).__name__}: {error}). {_RESTORE}") from error


def _read_state(run: Path, last: int, weights: RewardWeights) -> RunState:
    """Return what `read_state` does, raising a lost file or a value of another type as the reader that met it
    does (OSError, KeyError, TypeError), which `read_state` raises as a damaged run."""
    sg_history: List[SGTrajectory] = []
    sg_prior: Optional[str] = None
    generated: List[int] = []
    batches = 0
    # a generating episode generates under the ruleset the episode before it chose; episode 0 under the starting one
    rule_set = starting_rule_set_path(run)
    for number in range(last + 1):
        sg_dir = _episode(run, number, "scenario_generation")
        trajectory = recorded_sg_trajectory(sg_dir, rule_set)
        if trajectory is not None:
            sg_history.append(trajectory)
            generated.append(number)
            sg_prior = read_json(sg_dir / PRIOR_FNAME)["prior"]
            if not isinstance(sg_prior, str):
                raise ValueError(f"{sg_dir} is damaged: its {PRIOR_FNAME} holds no text as its prior. {_RESTORE}")
            batches += _batches(sg_dir)
        elif sg_dir.is_dir() and any(sg_dir.iterdir()):
            raise ValueError(f"{sg_dir} is damaged: it holds a generator's files and no {REWARD_OPTIMAL_FNAME}. "
                             f"{_RESTORE}")
        rule_set = _episode(run, number) / OPTIMAL_RULE_SET_FNAME
    if not generated:
        raise ValueError(f"{run} is damaged: it holds no record of the scenarios a generating episode kept up "
                         f"to its episode {last} ({REWARD_OPTIMAL_FNAME} in scenario_generation/), and episode 0 "
                         f"always generates. {_RESTORE}")
    ra_prior = read_json(_episode(run, last) / PRIOR_FNAME)["prior"]
    if not isinstance(ra_prior, str):
        raise ValueError(f"{run} is damaged: its amender's {PRIOR_FNAME} holds no text as its prior. {_RESTORE}")
    return RunState(
        last_episode=last,
        ra_history=[recorded_ra_trajectory(_episode(run, number), weights) for number in range(last + 1)],
        ra_prior=ra_prior, sg_history=sg_history, sg_prior=sg_prior, batches=batches,
        skipped=recorded_skips(run, last), generated=generated,
        unopposed_episodes=[number for number in range(1, last + 1) if _unopposed(_episode(run, number))],
        copy_fingerprints=_copy_fingerprints(run, last))


__all__ = ["CONFIG_KEY", "ENDING_KEYS", "PLACE_KEYS", "Continued", "RunState", "check_engines", "copy_episodes",
           "last_complete_episode", "read_state", "refuse_overlap", "scored_directories",
           "settings_changed", "state_to_continue"]
