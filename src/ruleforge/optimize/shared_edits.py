from __future__ import annotations

import argparse
import dataclasses
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Collection, Dict, List, Mapping, Optional, Sequence, Tuple

from ruleforge.core.artifacts import write_text_atomically
from ruleforge.core.constants import (
    OPTIMAL_RULE_SET_FNAME,
    PATCH_ERROR_FNAME,
    POSTERIOR_SAMPLE_FNAME,
    RUN_RECORD_DIR,
    SHARED_EDIT_FNAME,
    SHARED_EDITS_FNAME,
)
from ruleforge.core.files import write_json_sidecar
from ruleforge.optimize.patches import checked_rule_set
from ruleforge.optimize.run_artifacts import (read_json, read_jsonl_objects, recorded_shared_edit, rule_pairs,
                                              rule_set_digest, starting_rule_set_path)
from ruleforge.rulesets.rules import (format_rule, is_meta_rule_id, round_trip_refusal, rule_identity,
                                      save_rule_set_as_jsonl)
from ruleforge.tasks.history import format_shared_edit_sources

logger = logging.getLogger(__name__)

# The edits other runs kept, shared with a run (rule_amendment.shared_edits_path): a file `python -m
# ruleforge.optimize.shared_edits` writes from finished runs, which a run's amender is shown beside its prior and of
# which each rule-amendment step tries one on its standing ruleset as an extra candidate. A run that continues one
# that was given a file may be given a newer one: the edits it holds are then the newer file's, numbered so that an
# edit keeps the row it had under an earlier file (`SharedEdits.continued`).

_KEY = "rule_amendment.shared_edits_path"
#: What a refusal of a run's damaged or missing record of its shared edits says to do about it.
_RESTORE = "Restore the file from a backup, or start a new run from episode 0"
#: What the file's first row and each row after it say they are.
HEADER_KIND, EDIT_KIND = "shared_edits", "edit"
#: The file's format, which its first row names.
FORMAT_VERSION = 1
#: The names an amender's session holds the edits and the last episode's candidates under: its REPL's variables, and
#: the stems of a Prime Agent session's data files. `SharedEdits.hold_in` puts the edits there, and what a prompt
#: says of where they are (`REPL_HOLDS`, `files_hold`) is made of the same names.
CONTEXT_KEY, _CANDIDATES_KEY = "shared_edits", "candidates"
#: How a prompt names where its session holds the edits and the last episode's candidates, for the amender in the
#: REPL.
REPL_HOLDS = (f"The REPL variable `{CONTEXT_KEY}`", f"`{_CANDIDATES_KEY}`")


def files_hold(data_dir: str) -> Tuple[str, str]:
    """Return how a prompt names where its session holds the edits and the last episode's candidates, for a session
    that holds its variables as JSON files under `data_dir` (a Prime Agent session), one file a variable."""
    return f"The file `{data_dir}/{CONTEXT_KEY}.json`", f"`{data_dir}/{_CANDIDATES_KEY}.json`"


def _source_refusal(source: Any) -> Optional[str]:
    """Return why `source` is no record of a run that kept an edit (its directory's name, its seed or None, the
    episode its ruleset was read at), or None."""
    if not isinstance(source, dict) or not isinstance(source.get("run"), str) or not source["run"]:
        return "a source names no run"
    if source.get("seed") is not None and type(source["seed"]) is not int:
        return f"the seed of run {source['run']!r} is no whole number"
    if type(source.get("episode")) is not int:
        return f"run {source['run']!r} names no episode"
    return None


def _edit_refusal(edit: Any) -> Optional[str]:
    """Return why `edit` is not one a run can try, whatever its row, or None: it must say it is an edit, name a rule
    and a text that read back as written when a ruleset holds them, hold the original's text or None and the rule it
    stood after or None (each under its key: an edit without one is no edit), and name the runs that kept it."""
    if not isinstance(edit, dict) or edit.get("kind") != EDIT_KIND:
        return f'not an edit (a JSON object with "kind": "{EDIT_KIND}")'
    for key, optional in (("rule", False), ("text", False), ("original", True), ("after", True)):
        if key not in edit:
            return f"it holds no {key}"
        value = edit[key]
        if not (isinstance(value, str) and value) and not (optional and value is None):
            return f"its {key} is {value!r}, which is no text" + (" or null" if optional else "")
    refusal = round_trip_refusal([{"id": edit["rule"], "rule": edit["text"]}], "the edit", exact_ids=False)
    if refusal is not None:
        return refusal
    sources = edit.get("sources")
    if not isinstance(sources, list) or not sources:
        return "it names no run that kept it"
    return next((refusal for refusal in map(_source_refusal, sources) if refusal is not None), None)


def _edit_key(edit: Mapping[str, Any]) -> Tuple[Any, str]:
    """Return what makes two edits the same edit: the rule they set (`rule_identity`) and the text they set it to."""
    return rule_identity(edit["rule"]), edit["text"]


def _checked_edits(edits: Sequence[Any], holder: str, *, numbered: bool = True) -> Tuple[Dict[str, Any], ...]:
    """Return `edits` as a run holds them, refused (ValueError, naming `holder`) when one is not an edit
    (`_edit_refusal`), its row is no whole number of at least 0, two set one rule to one text, or two share a row.
    `numbered` edits are a file's as it is read, each at the row of its place; the others are a run's under a newer
    file (`SharedEdits.continued`), whose rows may leave gaps."""
    seen: Dict[Tuple[Any, str], int] = {}
    rows: Dict[int, int] = {}
    for number, edit in enumerate(edits):
        refusal = _edit_refusal(edit)
        if refusal is None and (type(edit.get("row")) is not int or edit["row"] < 0):
            refusal = f"its row is {edit.get('row')!r}, which is no whole number of at least 0"
        if refusal is None and numbered and edit["row"] != number:
            refusal = f"its row is {edit['row']!r}, and it is the file's edit {number}"
        if refusal is not None:
            raise ValueError(f"{holder}, edit {number}: {refusal}")
        first = seen.setdefault(_edit_key(edit), number)
        if first != number:
            raise ValueError(f"{holder}, edit {number}: the same rule and text as edit {first}, and an edit is "
                             "listed once")
        first = rows.setdefault(edit["row"], number)
        if first != number:
            raise ValueError(f"{holder}, edit {number}: row {edit['row']} is edit {first}'s too")
    return tuple(dict(edit) for edit in edits)


def _file_entry(path: Path | str, sha256: str, first_episode: int,
                edits: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Return what a run records of one file it was given: where it was, its SHA-256, its count of edits, the first
    episode whose step read it and its edits under the rows the run holds them at."""
    return {"path": str(path), "sha256": sha256, "count": len(edits), "first_episode": first_episode,
            "edits": [dict(edit) for edit in edits]}


def _entry_refusal(entry: Any) -> Optional[str]:
    """Return why `entry` does not have the form of what a run records of a file (`_file_entry`; the record itself
    has it too, for its last file), or None: a path and a SHA-256 that are text, a first episode that is a whole
    number of at least 1, a list of edits and their count. Whether the edits are edits is `_checked_edits`'s to
    say."""
    if not isinstance(entry, dict):
        return "not a JSON object"
    for key in ("path", "sha256"):
        if not isinstance(entry.get(key), str) or not entry[key]:
            return f"its {key} is {entry.get(key)!r}, which is no text"
    if type(entry.get("first_episode")) is not int or entry["first_episode"] < 1:
        return f"its first episode is {entry.get('first_episode')!r}, which is no whole number of at least 1"
    if not isinstance(entry.get("edits"), list):
        return "it holds no list of edits"
    if type(entry.get("count")) is not int or entry["count"] != len(entry["edits"]):
        return f"its count is {entry.get('count')!r}, and it holds {len(entry['edits'])} edits"
    return None


def _record_files(record: Any) -> Tuple[Dict[str, Any], ...]:
    """Return the files a run's `record` of its shared edits (`SharedEdits.record`) says the run and the runs it
    continues were given, oldest first, each as `_file_entry` makes it. A record without `files` and `retired` (one
    written before a run could be given a newer file) is one file's: the record's own. Raises ValueError, saying
    what is wrong, for a record that is not what a run writes: one that is no JSON object or lacks a field or holds
    one of another type (`_entry_refusal`, the starting ruleset's digest, both of `files` and `retired` or
    neither); a file whose edits are not edits, the first file's at the rows of their places (`_checked_edits`);
    first episodes that do not rise from file to file; two files that give one row to different edits or one edit
    two rows; a path, SHA-256, count, edits or first episode that is not the last file's (the first file's, for the
    first episode); and `retired` edits that are not those the files leave retired (`_retired`)."""
    refusal = _entry_refusal(record)
    if refusal is not None:
        raise ValueError(refusal)
    if not isinstance(record.get("starting_rule_set_sha256"), str):
        raise ValueError("it names no digest of the starting ruleset")
    if "files" not in record and "retired" not in record:
        return (_file_entry(record["path"], record["sha256"], record["first_episode"],
                            _checked_edits(record["edits"], "its edits")),)
    files, retired = record.get("files"), record.get("retired")
    if not isinstance(files, list) or not files or not isinstance(retired, list):
        raise ValueError("it holds no list of the files the run was given, or no list of retired edits")
    checked: List[Dict[str, Any]] = []
    rows: Dict[int, Tuple[Any, str]] = {}
    keys: Dict[Tuple[Any, str], int] = {}
    for number, entry in enumerate(files):
        named = f"file {number}"
        refusal = _entry_refusal(entry)
        if refusal is not None:
            raise ValueError(f"{named}: {refusal}")
        if checked and entry["first_episode"] <= checked[-1]["first_episode"]:
            raise ValueError(f"{named}: it was first read at episode {entry['first_episode']}, no later than the "
                             f"file before it (episode {checked[-1]['first_episode']})")
        edits = _checked_edits(entry["edits"], named, numbered=not checked)
        for edit in edits:
            if rows.setdefault(edit["row"], _edit_key(edit)) != _edit_key(edit):
                raise ValueError(f"{named}: row {edit['row']} is another edit's in an earlier file")
            if keys.setdefault(_edit_key(edit), edit["row"]) != edit["row"]:
                raise ValueError(f"{named}: the edit at row {edit['row']} had row {keys[_edit_key(edit)]} in an "
                                 "earlier file")
        checked.append(_file_entry(entry["path"], entry["sha256"], entry["first_episode"], edits))
    for key, name in (("path", "path"), ("sha256", "SHA-256"), ("count", "count"), ("edits", "edits")):
        if record[key] != checked[-1][key]:
            raise ValueError(f"it does not hold its last file's {name}")
    if record["first_episode"] != checked[0]["first_episode"]:
        raise ValueError(f"its first episode is {record['first_episode']}, and its first file was read from episode "
                         f"{checked[0]['first_episode']}")
    if retired != _retired(checked):
        raise ValueError("its retired edits are not those its earlier files hold and its last file lacks")
    return tuple(checked)


def _retired(files: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Return the edits of `files` (a run's, oldest first) that the last file lacks, each as the newest file that
    held it has it, in the order of their rows."""
    current = {edit["row"] for edit in files[-1]["edits"]} if files else set()
    held: Dict[int, Dict[str, Any]] = {}
    for entry in files[:-1]:
        for edit in entry["edits"]:
            if edit["row"] not in current:
                held[edit["row"]] = dict(edit)
    return [held[row] for row in sorted(held)]


def _identity_taken(rules: Sequence[Sequence[str]], edit: Mapping[str, Any]) -> bool:
    """Return whether `edit` adds a rule (one the starting ruleset lacks) under an identity that `rules` holds with
    another text: the rule `rules` holds there is none of the starting ruleset's, so it is the run's own addition
    (or another edit it took), which the two runs happened to number alike and which the edit says nothing about."""
    if edit["original"] is not None:
        return False
    identity = rule_identity(edit["rule"])
    return any(rule_identity(rule_id) == identity and text != edit["text"] for rule_id, text in rules)


def applied(rules: Sequence[Sequence[str]], edit: Mapping[str, Any]) -> List[List[str]]:
    """Return the ruleset `rules` (each rule's id and text, in order) with the shared `edit` applied: the rule its id
    names (`rule_identity`) set to its text, under the id `rules` spells it with. A rule that `rules` lacks is put
    after the rule it stood after in the run that kept it; when `rules` lacks that one too, or it stood first, a
    meta-rule and a rule that stood first go after the last meta-rule, and any other rule at the end. An edit that
    adds a rule under an identity `rules` already holds (`_identity_taken`) changes nothing: it is never written
    over the rule that stands there."""
    held = [rule_identity(rule_id) for rule_id, _ in rules]
    rules = [list(rule) for rule in rules]
    identity = rule_identity(edit["rule"])
    if identity in held:
        if not _identity_taken(rules, edit):
            rules[held.index(identity)][1] = edit["text"]
        return rules
    after = None if edit["after"] is None else rule_identity(edit["after"])
    if after in held:
        at = held.index(after) + 1
    elif is_meta_rule_id(edit["rule"]) or edit["after"] is None:
        at = max((index + 1 for index, (rule_id, _) in enumerate(rules) if is_meta_rule_id(rule_id)), default=0)
    else:
        at = len(rules)
    return [*rules[:at], [edit["rule"], edit["text"]], *rules[at:]]


def _written(rules: Sequence[Sequence[str]]) -> str:
    """Return a ruleset's rules (id and text) as the text a run writes a ruleset from, one rule a line."""
    return "\n".join(format_rule({"id": rule_id, "rule": text}) for rule_id, text in rules)


@dataclass(frozen=True)
class SharedCandidate:
    """A step's extra candidate: the shared `edit` it tries, the ruleset the edit makes of the step's standing one,
    as text, and the rows passed over on the way to it: `held`, because the standing ruleset already held their
    text, and `taken`, because they add a rule under an identity the standing ruleset holds with a text of its own
    (`_identity_taken`). `refusal` says why the ruleset is not one a run keeps (`checked_rule_set`), when it is not:
    the candidate is then not scored."""

    edit: Dict[str, Any]
    rule_set: str
    held: Tuple[int, ...]
    taken: Tuple[int, ...] = ()
    refusal: Optional[str] = None

    def marker(self) -> Dict[str, Any]:
        """Return what the candidate's directory records of it (`SHARED_EDIT_FNAME`)."""
        return {"row": self.edit["row"], "rule": self.edit["rule"], "sources": self.edit["sources"],
                "held": list(self.held), "taken": list(self.taken)}


@dataclass(frozen=True)
class SharedEdits:
    """The edits a run is given (`rule_amendment.shared_edits_path`): the file they were read from, the digest of
    the starting ruleset of the runs that kept them, the edits in the file's order, and the SHA-256 of the file's
    bytes. An edit holds its `row` (the number a run's prompts and markers name it by: its place in the file's
    order for a file as it is read and for a run's first file, and under a newer file the row `continued` gives
    it), the `rule` it sets and its `text`, the rule's `original` text (None for a rule the starting ruleset lacks),
    the rule it stood `after` in the run that kept it (None when it stood first) and its `sources`, the runs that
    kept it. A run given a file with no edit holds one of these with none: whether a run was given edits is asked
    of None, and what there is to show of none is this class's to say (`section`, `hold_in`).

    An instance is one of two things, told apart by `files`. With none it is a file as it was read (`read`), which
    a run makes its own by the episode that first reads it (`first_read_at`, `continued`: only a file as it was
    read has them). With some it is what a run holds: `files` are the files the run and the runs it continues were
    given and a complete step read, oldest first and this one last, each as the run records it (`_file_entry`), and
    only then is there something to record, to ask an episode of (`record`, `at`) or to have retired. Under a file
    that is not the first, an edit an earlier file held keeps the row it had there and a new one takes a row no
    file has used (`continued`), so `edits`' rows may leave gaps; an edit the earlier files held and this one
    lacks is `retired`: neither shown nor tried."""

    path: Path
    starting_rule_set_sha256: str
    edits: Tuple[Dict[str, Any], ...]
    sha256: str
    files: Tuple[Dict[str, Any], ...] = ()

    def __len__(self) -> int:
        return len(self.edits)

    @property
    def retired(self) -> List[Dict[str, Any]]:
        """The edits the earlier files held and this one lacks (`_retired`): no step tries one and no prompt lists
        one, and each keeps its row, which a later file that holds the edit again gives back to it."""
        return _retired(self.files)

    def known(self) -> Dict[int, Dict[str, Any]]:
        """Return every edit the run has held, the retired ones too, by its row."""
        return {edit["row"]: edit for edit in (*self.retired, *self.edits)}

    @classmethod
    def read(cls, path: Path | str) -> "SharedEdits":
        """Return the edits of the file at `path`, as `python -m ruleforge.optimize.shared_edits` writes it, read
        once: the edits held are those of the bytes whose SHA-256 is held. Raises ValueError, naming the setting,
        for a file that is missing or cannot be read, holds a line that is no JSON object or one with a lone
        surrogate in it (`read_jsonl_objects`), does not start with a header row of this format that names the
        starting ruleset's digest, or holds a row that is not an edit a run can try or repeats another
        (`_checked_edits`). A file with a header and no edit is read: the runs it was made from kept none."""
        path = Path(path)
        numbered, sha256 = read_jsonl_objects(
            path, f"{_KEY}={path}", row="row",
            advice="Name a file written by `python -m ruleforge.optimize.shared_edits`, or leave the setting null")
        rows = [row for _, row in numbered]
        header = rows[0] if rows else {}
        if (header.get("kind") != HEADER_KIND or header.get("version") != FORMAT_VERSION
                or not isinstance(header.get("starting_rule_set_sha256"), str)):
            raise ValueError(f"{_KEY}={path}: the file does not start with the header row of a file of shared edits "
                             f'("kind": "{HEADER_KIND}", "version": {FORMAT_VERSION}, "starting_rule_set_sha256"). '
                             "Name a file written by `python -m ruleforge.optimize.shared_edits`")
        return cls(path=path, starting_rule_set_sha256=header["starting_rule_set_sha256"],
                   edits=_checked_edits(rows[1:], f"{_KEY}={path}"), sha256=sha256)

    @classmethod
    def from_record(cls, record: Any, holder: str = "the run's record of its shared edits") -> "SharedEdits":
        """Return the edits a run holds by its `record` of them (`SharedEdits.record`, as a run wrote it to
        `SHARED_EDITS_FNAME`), with the files it and the runs it continues were given. `holder` names the record: the
        file it was read from. Raises ValueError, naming `holder` and saying what to do about it, for a record that
        is not one a run writes (`_record_files`)."""
        try:
            files = _record_files(record)
        except ValueError as error:
            raise ValueError(f"{holder} is damaged: {error}. {_RESTORE}") from None
        return cls(path=Path(record["path"]), starting_rule_set_sha256=record["starting_rule_set_sha256"],
                   edits=tuple(dict(edit) for edit in files[-1]["edits"]), sha256=record["sha256"], files=files)

    def at(self, episode: int) -> Optional["SharedEdits"]:
        """Return the edits as the rule-amendment step of `episode` held them: those of the newest file first read
        at or before it, with the files up to that one. None for an episode before the first file's, and for edits
        that know no file's first episode (a file as it was read)."""
        held = [entry for entry in self.files if entry["first_episode"] <= episode]
        if not held:
            return None
        if len(held) == len(self.files):
            return self
        last = held[-1]
        return dataclasses.replace(self, path=Path(last["path"]), sha256=last["sha256"], files=tuple(held),
                                   edits=tuple(dict(edit) for edit in last["edits"]))

    def _refuse_held(self, asked: str) -> None:
        """Refuse (ValueError) `asked`, which makes a run's edits of a file as it was read, of edits a run already
        holds: their files and rows would be made over."""
        if self.files:
            raise ValueError(f"{self.path}: {asked} is asked of a file of shared edits as it was read "
                             "(`SharedEdits.read`), and these are edits a run holds, with the files it was given")

    def first_read_at(self, episode: int) -> "SharedEdits":
        """Return these edits, a file's as it was read, as a run holds them whose first file of shared edits this is
        and whose rule-amendment step of `episode` is the first to read it. Raises ValueError for edits a run
        already holds."""
        self._refuse_held("first_read_at")
        return dataclasses.replace(self, files=(_file_entry(self.path, self.sha256, episode, self.edits),))

    def continued(self, before: Optional["SharedEdits"], last_episode: int) -> "SharedEdits":
        """Return these edits, a file's as it was read, as a run holds them that continues, after its episode
        `last_episode`, a run that held `before` (what `recorded_shared_edits` returns; None for a run that was
        given none, whose continuation first reads the file at episode `last_episode` + 1).

        Only the files a step of that run's complete episodes read count: one it was given and ended before reading
        is left out, with the rows only it held. When none is left, this file is the run's first. When this file is
        the last one read, by its SHA-256, the run holds what that run held, at this file's path. Any other file is
        a newer one: each of its edits that a file before it held (the same rule and text, `_edit_key`) keeps the
        row it had there, with what this file says of its sources and place, and every other edit takes the next
        row above all the run has used, in this file's order; the file is first read at episode `last_episode` + 1,
        and the edits it lacks are retired.

        Raises ValueError for edits a run already holds (a file as it was read is continued), when `before`'s runs
        started from another ruleset than this file's (which `check_start` and the continuation's own check of the
        starting rules leave only a record edited by hand to show), and when this file has the SHA-256 of the last
        file read and other edits than `before` holds of it."""
        self._refuse_held("continued")
        if before is None:
            return self.first_read_at(last_episode + 1)
        if before.starting_rule_set_sha256 != self.starting_rule_set_sha256:
            raise ValueError(f"{_KEY}={self.path}: its edits were kept by runs that started from another ruleset "
                             f"(digest {self.starting_rule_set_sha256}) than the edits the continued run was given "
                             f"(digest {before.starting_rule_set_sha256}). Share edits between runs of one starting "
                             "ruleset")
        read = tuple(entry for entry in before.files if entry["first_episode"] <= last_episode)
        if not read:
            return self.first_read_at(last_episode + 1)
        if read[-1]["sha256"] == self.sha256:
            held = read[-1]["edits"]
            if [{**edit, "row": None} for edit in held] != [{**edit, "row": None} for edit in self.edits]:
                raise ValueError(f"{_KEY}={self.path}: the file is the one the continued run was given, by its "
                                 "SHA-256, and that run's record of its shared edits holds other edits for it than "
                                 f"the file does: the record is damaged. {_RESTORE}")
            files = (*read[:-1], {**read[-1], "path": str(self.path)})
            return dataclasses.replace(self, edits=tuple(dict(edit) for edit in held), files=files)
        rows = {_edit_key(edit): edit["row"] for entry in read for edit in entry["edits"]}
        free = max(rows.values(), default=-1) + 1
        merged: List[Dict[str, Any]] = []
        for edit in self.edits:
            row = rows.get(_edit_key(edit))
            if row is None:
                row, free = free, free + 1
            merged.append({**edit, "row": row})
        files = (*read, _file_entry(self.path, self.sha256, last_episode + 1, merged))
        return dataclasses.replace(self, edits=tuple(merged), files=files)

    def check_start(self, rules: Path | str) -> None:
        """Refuse (ValueError) a run that starts from the ruleset file at `rules` when the runs that kept the edits
        started from other rules (`rule_set_digest`): an edit's original text, and the rule it replaces, would be
        another ruleset's."""
        found = rule_set_digest(rules)
        if found != self.starting_rule_set_sha256:
            raise ValueError(f"{_KEY}={self.path}: its edits were kept by runs that started from another ruleset "
                             f"(digest {self.starting_rule_set_sha256}) than this run's {rules} (digest {found}). "
                             "Share edits between runs of one starting ruleset, or leave the setting null")

    def next_candidate(self, standing: Path | str, tried: Collection[int]) -> Optional[SharedCandidate]:
        """Return the extra candidate of a step whose standing ruleset is the file at `standing`: the first edit, in
        the file's order, whose row is not in `tried` and that changes the standing ruleset when applied
        (`applied`), with the ruleset it makes. An edit the standing ruleset already holds is passed over, and so is
        one that adds a rule under an identity the standing ruleset holds with a text of its own (`_identity_taken`:
        applying it would write another run's new rule over this run's); both stay untried, and a later step, whose
        ruleset may hold another text or lack the rule, is asked about them again. None when no such edit is left."""
        rules = rule_pairs(standing)
        held: List[int] = []
        taken: List[int] = []
        for edit in self.edits:
            if edit["row"] in tried:
                continue
            if _identity_taken(rules, edit):
                taken.append(edit["row"])
                continue
            revised = applied(rules, edit)
            if revised == rules:
                held.append(edit["row"])
                continue
            text, refusal = _written(revised), None
            try:
                checked_rule_set(text, f"shared edit {edit['row']} of {self.path}")
            except ValueError as error:
                refusal = str(error)
            return SharedCandidate(edit=edit, rule_set=text, held=tuple(held), taken=tuple(taken), refusal=refusal)
        return None

    def section(self, holds: Optional[Tuple[str, str]] = None) -> str:
        """Return what a sampling prompt shows after the amender's prior: a section that lists every edit with its
        rule, the runs that kept it and its text, under a heading that says what the edits are and that each is
        also tried as an extra candidate; when an earlier file of the run listed edits and was another file than
        this one, so that the amender was shown another list before, also that an edit keeps its number and is not
        tried twice. With `holds` (how the prompt names where its session holds the edits, and the last episode's
        candidates), it says where a session finds both as data. Nothing for no edit."""
        if not self.edits:
            return ""
        data = "" if holds is None else (
            f" {holds[0]} holds them as a list, one dict an edit: `row`, `rule`, `text`, `original` (the original "
            "rule's text, None for a rule the original rule set lacks) and `sources` (the runs that kept it). In "
            f"{holds[1]}, an extra candidate has `shared_edit` (its edit's `row`, `rule` and `sources`) and no "
            "`patch`.")
        listed = "\n\n".join(
            f"Edit {edit['row']}: {edit['rule']}"
            f"{'' if edit['original'] is not None else ', a rule the original rule set lacks'}"
            f" (kept by {format_shared_edit_sources(edit['sources'])})\n{edit['text']}" for edit in self.edits)
        renewed = any(entry["edits"] and entry["sha256"] != self.sha256 for entry in self.files[:-1])
        again = ("" if not renewed else
                 " The list was renewed since the first one you were given: an edit keeps its number from list to "
                 "list, and one that was already tried under an earlier list is not tried again.")
        return f"""

# Edits Other Runs Kept
Each edit below is one rule's text in the rule set that another run of this experiment held at its latest episode. Those runs started from the same original rule set as yours, scored their rule sets on scenarios of their own, and each kept a revision holding this text over the rule set it had before. The edits are offered as evidence, not as instructions: they were scored on other scenarios and beside other rules than yours, so you may adopt, adapt or ignore any of them. Each is also tried once on the current rule set as an extra candidate beside your own, one an episode in the order listed, and replaces the current rule set only if it scores highest.{again}{data}

{listed}"""

    def variable(self) -> List[Dict[str, Any]]:
        """Return the edits as an amender's session holds them as data: each edit's `row`, `rule`, `text`,
        `original` and `sources`."""
        return [{key: edit[key] for key in ("row", "rule", "text", "original", "sources")} for edit in self.edits]

    def hold_in(self, context: Dict[str, Any]) -> None:
        """Put the edits among a session's variables `context` (`variable`, under `CONTEXT_KEY`), where the section
        says a session finds them; nothing for no edit, as the section then says nothing."""
        if self.edits:
            context[CONTEXT_KEY] = self.variable()

    def record(self) -> Dict[str, Any]:
        """Return what a run records of its shared edits: the path it was given, the file's SHA-256, the starting
        ruleset's digest, the edits and their count, `first_episode` (the first episode whose step read any file of
        shared edits), the `retired` edits and the `files` the run and the runs it continues were given, each with
        the first episode whose step read it and its edits as the run held them then. Raises ValueError for a file
        as it was read, which no run holds yet (`first_read_at`, `continued`)."""
        if not self.files:
            raise ValueError(f"{self.path}: a run records the shared edits it holds, with the episode that first "
                             "read their file, and these are a file's as it was read")
        return {"path": str(self.path), "sha256": self.sha256, "count": len(self.edits),
                "starting_rule_set_sha256": self.starting_rule_set_sha256,
                "first_episode": self.files[0]["first_episode"], "edits": list(self.edits),
                "retired": self.retired, "files": list(self.files)}

    def write_record(self, run_dir: Path) -> Path:
        """Write `record` to the run's record of itself (`SHARED_EDITS_FNAME`) and return the file."""
        return write_json_sidecar(Path(run_dir) / RUN_RECORD_DIR / SHARED_EDITS_FNAME, self.record())


def write_candidate(directory: Path, candidate: SharedCandidate) -> bool:
    """Write a step's extra `candidate` in its sample `directory`, made if it is missing, and return whether it can
    be scored: what made it (`SharedCandidate.marker`) as `SHARED_EDIT_FNAME`, and its ruleset as
    `POSTERIOR_SAMPLE_FNAME`, as any candidate's is written, or, for a ruleset no run keeps, why it is refused as
    `PATCH_ERROR_FNAME`, where a candidate's directory says why it has no reward."""
    directory.mkdir(parents=True, exist_ok=True)
    write_json_sidecar(directory / SHARED_EDIT_FNAME, candidate.marker())
    if candidate.refusal is not None:
        write_text_atomically(directory / PATCH_ERROR_FNAME, candidate.refusal)
        return False
    save_rule_set_as_jsonl(candidate.rule_set, directory / POSTERIOR_SAMPLE_FNAME)
    return True


def _marker_refusal(directory: Path, marker: Mapping[str, Any], shown: Optional[SharedEdits]) -> Optional[str]:
    """Return why the `marker` of the candidate scored in `directory` is not that of an extra candidate of a step
    that held the edits `shown` (None: a step that held none), or None: its row must be one of the edits the step
    held (no retired one, and none a later file brought), with that edit's rule (`rule_identity`) and the runs that
    kept it as the step's file named them, and the candidate's ruleset, where the step wrote one, must hold the
    rule with the edit's text, which tells two edits of one rule apart."""
    edit = None if shown is None else next((edit for edit in shown.edits if edit["row"] == marker["row"]), None)
    if edit is None:
        return "the step held no edit under that row"
    if rule_identity(edit["rule"]) != rule_identity(marker["rule"]):
        return f"the step held the edit of {edit['rule']} under that row"
    if marker["sources"] != edit["sources"]:
        return "the step's file names other runs that kept that row's edit"
    candidate = directory / POSTERIOR_SAMPLE_FNAME
    if candidate.is_file() and [rule_identity(edit["rule"]), edit["text"]] not in [
            [rule_identity(rule_id), text] for rule_id, text in rule_pairs(candidate)]:
        return f"the candidate's ruleset ({POSTERIOR_SAMPLE_FNAME}) does not hold that row's text for the rule"
    return None


def tried_rows(run_dir: Path | str, last: int, edits: SharedEdits) -> set[int]:
    """Return the rows of `edits` (a run's, with its files) that the run at `run_dir` tried as extra candidates up
    to its episode `last`, from its candidates' markers (`SHARED_EDIT_FNAME`): a run that continues it tries the
    others, so an edit tried under an earlier file is not tried again under a newer one that holds it. Each marker
    is held against the edits the run held at the marker's episode (`SharedEdits.at`, `_marker_refusal`). Raises
    ValueError for a marker that is not one of them: the run tried the edits of a file its record does not hold,
    or the marker or the record is damaged."""
    tried: set[int] = set()
    for number in range(1, last + 1):
        shown = edits.at(number)
        for directory in sorted((Path(run_dir) / f"episode_{number}" / "rule_amendment").glob("sample_*")):
            marker = recorded_shared_edit(directory)
            if marker is None:
                continue
            refusal = _marker_refusal(directory, marker, shown)
            if refusal is not None:
                held = "no file of shared edits" if shown is None else f"the shared edits of {shown.path}"
                raise ValueError(f"{directory / SHARED_EDIT_FNAME} names edit {marker['row']} of {marker['rule']}, "
                                 f"and by the run's record its step of episode {number} held {held}: {refusal}. The "
                                 "run tried the edits of a file its record does not hold, or one of the two is "
                                 f"damaged. {_RESTORE}")
            tried.add(marker["row"])
    return tried


def _given_edits(run_dir: Path, named: Optional[str], last: int) -> Optional[str]:
    """Return what shows that the run at `run_dir` was given shared edits, or None when nothing does: `named`, the
    file its recorded config names (None: none), or a candidate of its episodes 1 to `last` that holds a shared
    edit's marker. A run given a file with no edit has no marker, and only its config shows it."""
    if named is not None:
        return f"its config names {_KEY}={named}"
    for number in range(1, last + 1):
        found = sorted((run_dir / f"episode_{number}" / "rule_amendment").glob(f"sample_*/{SHARED_EDIT_FNAME}"))
        if found:
            return f"{found[0]} holds a shared edit its step tried"
    return None


def recorded_shared_edits(run_dir: Path | str, *, named: Optional[str] = None,
                          last: int = 0) -> Optional[SharedEdits]:
    """Return the shared edits the run at `run_dir` holds by its record of them (`SHARED_EDITS_FNAME`, read by
    `SharedEdits.from_record`), or None for a run that was given none. A run without the record that was given
    edits (`_given_edits`: `named` is the file its recorded config names, `last` its last complete episode, whose
    candidates' markers are looked for) lost it, and is refused. Raises ValueError, naming the record's file and
    what to do about it, for a lost record and for one that holds no JSON or is not one a run writes."""
    path = Path(run_dir) / RUN_RECORD_DIR / SHARED_EDITS_FNAME
    try:
        record = read_json(path)
    except (FileNotFoundError, NotADirectoryError):
        given = _given_edits(Path(run_dir), named, last)
        if given is not None:
            raise ValueError(f"{path} is missing, and the run was given shared edits ({given}): without its record "
                             "of them, the edits its amender was shown and the rows its steps tried cannot be "
                             f"told. {_RESTORE}") from None
        return None
    except ValueError:
        record = None
    return SharedEdits.from_record(record, str(path))


def continued_shared_edits(source: Path | str, shared: Optional[SharedEdits], last_episode: int, *,
                           named: Optional[str] = None) -> Optional[SharedEdits]:
    """Return the edits a run holds that continues the run at `source` after its episode `last_episode` with the
    edits `shared` (a file's, as the run read it; None: with none): `shared` as the run's first file when that run
    was given no edits, which is how an arm's runs first share theirs, and else `shared` under that run's rows
    (`SharedEdits.continued`: the file that run was given, or a newer one). None for no edits on either side.
    `named` is the file that run's recorded config names (None: none). Raises ValueError when that run was given
    edits and this one names none (its steps would lose their extra candidate), when that run's record of its
    edits is lost or damaged (`recorded_shared_edits`), and when it cannot take these edits
    (`SharedEdits.continued`)."""
    before = recorded_shared_edits(source, named=named, last=last_episode)
    if shared is None:
        if before is not None:
            raise ValueError(f"{source} gave its amender the shared edits of {before.path} and tried one at each "
                             f"step, and this run names none: set {_KEY} to that file or to a newer file of shared "
                             "edits, or start a new run from episode 0")
        return None
    return shared.continued(before, last_episode)


def _finished(run: Path, episode: Optional[int]) -> Any:
    """Return the finished run at `run` as the ranking of finished runs reads it (`select.summarize`: at its last
    complete episode, a run that continues another by the episodes it holds). Raises ValueError for a run with no
    complete episode, one that did not finish copying the run it continues, one whose last complete episode is not
    `episode` (None: any), and one without its starting ruleset."""
    # deferred: the amenders import this module, so the package loads it while it is itself being imported, before
    # it has loaded the ranking of finished runs
    from ruleforge.optimize.select import exclusion, summarize

    summary = summarize(run)
    refusal = exclusion(summary, min_last_episode=0)
    if refusal is not None:
        raise ValueError(f"{run}: {refusal}. Give runs that ended an episode")
    if episode is not None and summary.last_episode != episode:
        raise ValueError(f"{run}: its last complete episode is {summary.last_episode}, and the edits are collected "
                         f"at episode {episode}. Give each run's directory of the stage that ended that episode")
    start_path = starting_rule_set_path(run)
    if not start_path.is_file():
        raise ValueError(f"{run}: {start_path.relative_to(run)} is missing, so the rules the run kept cannot be "
                         "told from those it started from")
    return summary


def _kept_edits(run: Path, episode: Optional[int] = None) -> Tuple[str, Dict[str, Any], List[Dict[str, Any]]]:
    """Return, for the finished run at `run` (`_finished`, which says which run is refused), the digest of the
    ruleset it started from, how it is named as a source (its directory's name, its seed, its last complete
    episode) and the edits it kept, in its ruleset's order: each rule of the ruleset it held at that episode whose
    text is not the starting ruleset's for the rule of that identity, or that the starting ruleset lacks. A rule it
    deleted is no edit."""
    summary = _finished(run, episode)
    start_path = starting_rule_set_path(run)
    start = {rule_identity(rule_id): text for rule_id, text in rule_pairs(start_path)}
    kept = rule_pairs(summary.ruleset_path)
    edits = [{"rule": rule_id, "text": text, "original": start.get(rule_identity(rule_id)),
              "after": kept[position - 1][0] if position else None}
             for position, (rule_id, text) in enumerate(kept) if start.get(rule_identity(rule_id)) != text]
    return (rule_set_digest(start_path),
            {"run": run.name, "seed": summary.seed, "episode": summary.last_episode}, edits)


def _held_edits(run: Path, episode: Optional[int] = None) -> Tuple[str, Dict[str, Any], set[Tuple[Any, str]]]:
    """Return, for the finished run at `run` (`_finished`), the digest of the ruleset it started from, how it is
    named (as `_kept_edits` names a source) and every rule and text (`_edit_key`) of the rulesets it kept at its
    complete episodes: what the run itself held, whether it wrote the text or took it from another run."""
    summary = _finished(run, episode)
    held = {(rule_identity(rule_id), text) for number in range(summary.last_episode + 1)
            for rule_id, text in rule_pairs(run / f"episode_{number}" / "rule_amendment" / OPTIMAL_RULE_SET_FNAME)}
    return (rule_set_digest(starting_rule_set_path(run)),
            {"run": run.name, "seed": summary.seed, "episode": summary.last_episode}, held)


def collect(runs: Sequence[Path | str], *, target: Path | str | None = None,
            episode: Optional[int] = None) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Return the file of the edits the finished `runs` kept, as its header row and its edit rows. The runs are read
    as the ranking of finished runs reads them (`_finished`: each one's last complete episode, which with `episode`
    must be that episode, so that no file mixes the cuts of two stages). The edits are taken one from each run in
    turn, in the order the runs are given and within a run in its ruleset's order, so the first rows come from
    different runs; an edit two runs kept (the same rule, the same text) is one row that names both.

    With `target`, the run the file is made for, an edit is left out whose text that run itself kept for the rule
    at any of its complete episodes (`_held_edits`): a run that took the target's edit would otherwise hand it back
    as its own, to be listed and tried on the run that wrote it. The header names the target and how many edits were
    left out.

    Raises ValueError for no run, a directory given twice, a `target` that is one of the runs, a run `_finished`
    refuses, and runs (the target among them) that started from different rulesets."""
    directories = [Path(run) for run in runs]
    if not directories:
        raise ValueError("no run was given: name the runs whose kept edits to share")
    resolved = [directory.resolve() for directory in directories]
    if len(set(resolved)) != len(resolved):
        raise ValueError("a run was given twice: name each run once")
    if target is not None and Path(target).resolve() in resolved:
        raise ValueError(f"{target} is the run the file is made for and one of the runs whose edits it holds: a run "
                         "is given the edits the other runs kept. Name the other runs alone")
    read = [_kept_edits(directory, episode) for directory in directories]
    own = None if target is None else _held_edits(Path(target), episode)
    digests = {digest for digest, _, _ in read} | ({own[0]} if own is not None else set())
    if len(digests) != 1:
        named = [*zip(directories, (digest for digest, _, _ in read)), *([(target, own[0])] if own else [])]
        listed = "; ".join(f"{directory}: {digest}" for directory, digest in named)
        raise ValueError(f"the runs started from different rulesets ({listed}): edits are shared between runs of "
                         "one starting ruleset")
    rows: List[Dict[str, Any]] = []
    placed: Dict[Tuple[Any, str], Dict[str, Any]] = {}
    left_out: set[Tuple[Any, str]] = set()
    for position in range(max(len(edits) for _, _, edits in read)):
        for _, source, edits in read:
            if position >= len(edits):
                continue
            edit = edits[position]
            key = _edit_key(edit)
            if own is not None and key in own[2]:
                left_out.add(key)
            elif key in placed:
                placed[key]["sources"].append(source)
            else:
                placed[key] = {"kind": EDIT_KIND, "row": len(rows), **edit, "sources": [source]}
                rows.append(placed[key])
    header = {"kind": HEADER_KIND, "version": FORMAT_VERSION, "starting_rule_set_sha256": digests.pop(),
              "runs": [{**source, "directory": str(directory), "edits": len(edits)}
                       for directory, (_, source, edits) in zip(directories, read)]}
    if own is not None:
        header["for"] = {**own[1], "directory": str(target), "left_out": len(left_out)}
    _checked_edits(rows, "the runs' kept edits")
    return header, rows


def write_shared_edits(runs: Sequence[Path | str], out: Path | str, *, target: Path | str | None = None,
                       episode: Optional[int] = None) -> SharedEdits:
    """Write the edits the finished `runs` kept (`collect`, which says what `target` and `episode` are) to the file
    `out`, which must not exist (FileExistsError), and return them as a run reads them. The runs are only read."""
    out = Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"{out} exists: a file of shared edits is written once. Choose a new path")
    header, rows = collect(runs, target=target, episode=episode)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomically(out, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in (header, *rows)))
    return SharedEdits.read(out)


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Write the edits finished runs kept (each rule of a run's last ruleset whose text is not the "
                    "starting ruleset's) to a file that another run of the same starting ruleset is given as "
                    "rule_amendment.shared_edits_path. The runs are only read.")
    parser.add_argument("--run", type=Path, action="append", required=True, dest="runs", metavar="RUN_DIR",
                        help="a run whose kept edits to share; give it once for each run, in the order their edits "
                             "are taken in turn (for one seed of an arm: the arm's other seeds)")
    parser.add_argument("--for", type=Path, dest="target", metavar="RUN_DIR",
                        help="the run the file is made for, which is none of the --run ones: an edit whose text "
                             "that run itself kept at any episode is left out, so that no run hands it back its "
                             "own edit")
    parser.add_argument("--episode", type=int,
                        help="the episode the edits are collected at: a run (the --for one too) whose last complete "
                             "episode is another is refused, so that no file mixes two stages' cuts")
    parser.add_argument("--out", type=Path, required=True, help="the file to write; it must not exist")
    args = parser.parse_args(argv)
    try:
        edits = write_shared_edits(args.runs, args.out, target=args.target, episode=args.episode)
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))
    without = "" if args.target is None else f", without those {args.target} kept itself"
    print(f"{args.out}: {len(edits)} edits kept by {len(args.runs)} runs{without} (SHA-256 {edits.sha256})")


__all__ = ["CONTEXT_KEY", "EDIT_KIND", "FORMAT_VERSION", "HEADER_KIND", "REPL_HOLDS", "SharedCandidate",
           "SharedEdits", "applied", "collect", "continued_shared_edits", "files_hold", "main",
           "recorded_shared_edits", "tried_rows", "write_candidate", "write_shared_edits"]


if __name__ == "__main__":
    main()
