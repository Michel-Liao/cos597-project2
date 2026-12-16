from __future__ import annotations

import os
from pathlib import Path

import pytest

from ruleforge.core.paths import (
    ARTIFACT_ROOT_ENV,
    REPOSITORY_SCHEME,
    absolute_strings,
    artifact_uri_or_path,
    file_fingerprint,
    is_artifact_uri,
    is_repository_uri,
    iter_files,
    repository_root,
    resolve,
    skipped_symlinks,
    to_uri,
    tree_digest,
    walk_strictly,
)
from ruleforge.core.errors import ArtifactRootError
from ruleforge.env import artifact_root
from tests.fake_scandir import failing_scandir, vanishing_scandir


@pytest.fixture
def root(tmp_path):
    (tmp_path / "ruleset-size" / "gemma").mkdir(parents=True)
    return tmp_path


@pytest.fixture
def env(root):
    return {ARTIFACT_ROOT_ENV: str(root)}


def test_an_unset_root_raises_rather_than_defaulting(root):
    with pytest.raises(ArtifactRootError, match="is unset"):
        artifact_root({})


def test_an_empty_root_is_treated_as_unset():
    with pytest.raises(ArtifactRootError, match="is unset"):
        artifact_root({ARTIFACT_ROOT_ENV: ""})


def test_a_root_that_is_not_a_directory_raises(tmp_path):
    missing = tmp_path / "not-mounted"
    with pytest.raises(ArtifactRootError, match="not a directory"):
        artifact_root({ARTIFACT_ROOT_ENV: str(missing)})


def test_a_file_as_root_raises(tmp_path):
    handle = tmp_path / "f"
    handle.write_text("x")
    with pytest.raises(ArtifactRootError, match="not a directory"):
        artifact_root({ARTIFACT_ROOT_ENV: str(handle)})


def test_artifact_root_reads_the_process_environment_by_default(root, monkeypatch):
    monkeypatch.setenv(ARTIFACT_ROOT_ENV, str(root))
    assert artifact_root() == root


def test_a_user_home_root_is_expanded(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    assert artifact_root({ARTIFACT_ROOT_ENV: "~"}) == tmp_path


def test_a_path_under_the_root_round_trips(root, env):
    target = root / "ruleset-size" / "gemma"
    uri = to_uri(target, env)
    assert uri == "artifact://ruleset-size/gemma"
    assert resolve(uri, env) == target


def test_a_path_outside_the_root_has_no_uri_form(root, env, tmp_path):
    outside = tmp_path.parent / "elsewhere"
    with pytest.raises(ValueError, match="not under"):
        to_uri(outside, env)


def test_a_provenance_record_takes_the_uri_where_one_exists_else_the_absolute_path(root, env, tmp_path, monkeypatch):
    assert artifact_uri_or_path(root / "ruleset-size" / "gemma", env) == "artifact://ruleset-size/gemma"
    outside = tmp_path.parent / "elsewhere"
    assert artifact_uri_or_path(outside, env) == str(outside.resolve())
    # No root configured: every path is outside one.
    assert artifact_uri_or_path(root / "ruleset-size", {}) == str((root / "ruleset-size").resolve())
    # A relative or ~ spelling is recorded as the file it names.
    monkeypatch.chdir(tmp_path.parent)
    monkeypatch.setenv("HOME", str(tmp_path.parent))
    assert artifact_uri_or_path("elsewhere", env) == artifact_uri_or_path("~/elsewhere", env) == str(outside.resolve())


def test_is_artifact_uri_distinguishes_the_two_forms():
    assert is_artifact_uri("artifact://a/b") is True
    assert is_artifact_uri("/abs/a/b") is False


def test_a_plain_path_resolves_unchanged_without_a_root():
    # Callers accept either form; only the URI needs the root.
    assert resolve("/tmp/x", {}) == Path("/tmp/x")


def test_a_repository_uri_resolves_without_an_artifact_root():
    target = resolve("repo://results", {})
    assert target == repository_root() / "results"
    assert target.is_dir()


def test_repository_uri_detection_is_separate_from_artifacts():
    assert is_repository_uri(f"{REPOSITORY_SCHEME}results") is True
    assert is_artifact_uri(f"{REPOSITORY_SCHEME}results") is False


@pytest.mark.parametrize(
    "uri", ["repo://", "repo:///etc/passwd", "repo://../../etc"]
)
def test_a_repository_uri_cannot_escape_the_checkout(uri):
    with pytest.raises(ValueError):
        resolve(uri, {})


def test_a_uri_requires_the_root_even_when_a_plain_path_would_not():
    with pytest.raises(ArtifactRootError):
        resolve("artifact://a", {})


def test_a_uri_cannot_escape_the_root(env):
    with pytest.raises(ValueError, match="escapes the artifact root"):
        resolve("artifact://../../etc/passwd", env)


def test_a_uri_cannot_carry_an_absolute_path(env):
    with pytest.raises(ValueError, match="absolute path after the scheme"):
        resolve("artifact:///etc/passwd", env)


def test_the_root_itself_round_trips(root, env):
    assert resolve(to_uri(root, env), env) == root


def _write(path: Path, content: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def test_the_digest_is_stable_across_roots(tmp_path):
    for name in ("a", "b"):
        _write(tmp_path / name / "x.jsonl", b"one")
        _write(tmp_path / name / "sub" / "y.json", b"two")
    assert tree_digest(tmp_path / "a") == tree_digest(tmp_path / "b")


def test_changed_content_changes_the_digest(tmp_path):
    _write(tmp_path / "x.jsonl", b"one")
    before = tree_digest(tmp_path)
    _write(tmp_path / "x.jsonl", b"two")
    assert tree_digest(tmp_path) != before


def test_a_renamed_file_changes_the_digest(tmp_path):
    _write(tmp_path / "x.jsonl", b"one")
    before = tree_digest(tmp_path)
    (tmp_path / "x.jsonl").rename(tmp_path / "y.jsonl")
    assert tree_digest(tmp_path) != before


def test_an_added_file_changes_the_digest(tmp_path):
    _write(tmp_path / "x.jsonl", b"one")
    before = tree_digest(tmp_path)
    _write(tmp_path / "z.jsonl", b"three")
    assert tree_digest(tmp_path) != before


def test_truncation_is_caught_by_the_head_tail_method(tmp_path):
    path = _write(tmp_path / "x.jsonl", b"a" * 200_000)
    before = tree_digest(tmp_path)
    path.write_bytes(b"a" * 100_000)
    assert tree_digest(tmp_path) != before


def test_a_tail_edit_is_caught_on_a_file_larger_than_one_block(tmp_path):
    path = _write(tmp_path / "x.jsonl", b"a" * 200_000)
    before = tree_digest(tmp_path)
    path.write_bytes(b"a" * 199_999 + b"b")
    assert tree_digest(tmp_path) != before


def test_a_mid_file_edit_is_missed_by_head_tail_and_caught_by_full(tmp_path):
    """The documented tradeoff, pinned so it is not discovered by surprise."""
    path = _write(tmp_path / "x.jsonl", b"a" * 300_000)
    head_before = tree_digest(tmp_path, method="head_tail")
    full_before = tree_digest(tmp_path, method="full")
    edited = bytearray(b"a" * 300_000)
    edited[150_000] = ord("b")
    path.write_bytes(bytes(edited))
    assert tree_digest(tmp_path, method="head_tail") == head_before
    assert tree_digest(tmp_path, method="full") != full_before


def test_an_unknown_fingerprint_method_raises(tmp_path):
    path = _write(tmp_path / "x.jsonl", b"one")
    with pytest.raises(ValueError, match="unknown fingerprint method"):
        file_fingerprint(path, "sha1-ish")


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads a mode-0 directory")
def test_a_directory_the_digest_cannot_list_raises_and_is_never_left_out(tmp_path):
    """rglob passes over a directory it cannot list: the digest would describe the tree without it, as unchanged."""
    _write(tmp_path / "x.jsonl", b"one")
    _write(tmp_path / "sub" / "y.json", b"two")
    before = tree_digest(tmp_path)
    (tmp_path / "sub").chmod(0)
    try:
        with pytest.raises(PermissionError):
            tree_digest(tmp_path)
    finally:
        (tmp_path / "sub").chmod(0o700)
    assert tree_digest(tmp_path) == before


def test_an_entry_whose_type_cannot_be_read_is_still_walked_into(tmp_path, monkeypatch):
    _write(tmp_path / "x.jsonl", b"one")
    _write(tmp_path / "sub" / "deeper" / "y.json", b"two")
    before = tree_digest(tmp_path)
    monkeypatch.setattr(os, "scandir", failing_scandir(is_dir_fails={"sub", "deeper"}))
    assert tree_digest(tmp_path) == before
    assert [path.relative_to(tmp_path).as_posix() for path in iter_files(tmp_path)] == ["sub/deeper/y.json", "x.jsonl"]


def test_the_digest_and_its_symlink_check_read_one_listing(tmp_path, monkeypatch):
    """A directory whose second listing fails (its permissions changed between two scans)."""
    _write(tmp_path / "x.jsonl", b"one")
    _write(tmp_path / "sub" / "y.json", b"two")
    before = tree_digest(tmp_path)
    monkeypatch.setattr(os, "scandir", failing_scandir(relisting_fails={tmp_path, tmp_path / "sub"}))
    assert tree_digest(tmp_path) == before
    with pytest.raises(PermissionError):  # a second walk through the same stand-in lists them again
        tree_digest(tmp_path)


def test_the_walk_finds_what_rglob_found_in_a_tree_it_can_read(tmp_path):
    """No committed digest moves."""
    _write(tmp_path / "a.json", b"1")
    _write(tmp_path / ".hidden" / "b.jsonl", b"2")
    _write(tmp_path / "x" / "y" / "c.JSON", b"3")
    _write(tmp_path / "outside" / "d.json", b"4")
    (tmp_path / "x" / "link.json").symlink_to(tmp_path / "a.json")
    (tmp_path / "x" / "dangling.json").symlink_to(tmp_path / "nowhere.json")
    (tmp_path / "x" / "linked_dir").symlink_to(tmp_path / "outside")
    os.mkfifo(tmp_path / "x" / "pipe.json")
    patterns = ("*.jsonl", "*.json")
    found = list(iter_files(tmp_path, patterns))
    assert found == sorted({path for pattern in patterns for path in tmp_path.rglob(pattern) if path.is_file()})
    assert [path.relative_to(tmp_path).as_posix() for path in found] == [
        ".hidden/b.jsonl", "a.json", "outside/d.json", "x/link.json"]
    assert skipped_symlinks(tmp_path) == [tmp_path / "x" / "linked_dir"]


def test_the_walk_never_lists_a_directory_it_is_told_not_to_descend(tmp_path, monkeypatch):
    _write(tmp_path / "keep" / "a.json", b"1")
    _write(tmp_path / "draw-000" / "b.json", b"2")
    listed, real = [], os.scandir

    def recording(path="."):
        listed.append(Path(path))
        return real(path)

    monkeypatch.setattr(os, "scandir", recording)
    walked = walk_strictly(tmp_path, descend=lambda directory: not directory.name.startswith("draw-"))
    assert sorted(path.relative_to(tmp_path).as_posix() for path, _ in walked) == ["draw-000", "keep", "keep/a.json"]
    assert sorted(listed) == [tmp_path, tmp_path / "keep"]


def test_an_entry_gone_while_the_strict_walk_reaches_it_is_passed_over_only_when_asked(tmp_path, monkeypatch):
    def plant() -> None:
        _write(tmp_path / "keep" / "a.json", b"1")
        _write(tmp_path / "state.json.x.tmp", b"2")
        _write(tmp_path / "gone" / "b.json", b"3")

    plant()
    monkeypatch.setattr(os, "scandir", vanishing_scandir({"state.json.x.tmp"}, {tmp_path / "gone"}))
    walked = sorted(path.relative_to(tmp_path).as_posix() for path, _ in walk_strictly(tmp_path, missing_ok=True))
    assert walked == ["gone", "keep", "keep/a.json"]
    for after, before in (({"state.json.x.tmp"}, ()), ((), {tmp_path / "gone"})):
        plant()
        monkeypatch.setattr(os, "scandir", vanishing_scandir(after, before))
        with pytest.raises(FileNotFoundError):
            list(walk_strictly(tmp_path))


def test_a_pattern_naming_a_path_is_refused(tmp_path):
    """A pattern matches a file's name; one with a '/' would match nothing, and the digest would describe nothing."""
    _write(tmp_path / "sub" / "a.json", b"1")
    with pytest.raises(ValueError, match=r"\['sub/\*\.json'\]: a pattern matches a file's name, not a path"):
        tree_digest(tmp_path, patterns=("*.jsonl", "sub/*.json"))


def test_only_matching_patterns_are_walked(tmp_path):
    _write(tmp_path / "x.jsonl", b"one")
    before = tree_digest(tmp_path)
    _write(tmp_path / "notes.txt", b"ignored")
    assert tree_digest(tmp_path) == before


def test_iter_files_is_sorted_and_deduplicated(tmp_path):
    _write(tmp_path / "b.jsonl", b"1")
    _write(tmp_path / "a.json", b"2")
    found = list(iter_files(tmp_path, ("*.json", "*.jsonl", "*.js*")))
    assert found == sorted(found)
    assert len(found) == len(set(found))


def test_an_empty_tree_digests_without_error(tmp_path):
    assert isinstance(tree_digest(tmp_path), str)


def test_a_small_file_does_not_double_count_its_only_block(tmp_path):
    _write(tmp_path / "x.jsonl", b"tiny")
    assert isinstance(tree_digest(tmp_path), str)


def test_a_missing_tree_raises_rather_than_digesting_like_an_empty_one(tmp_path):
    """rglob suppresses the missing-directory error."""
    with pytest.raises(FileNotFoundError):
        tree_digest(tmp_path / "nope")


def test_a_symlinked_subdirectory_cannot_read_outside_the_root(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "escape").symlink_to(outside)
    env = {ARTIFACT_ROOT_ENV: str(root)}
    with pytest.raises(ValueError, match="outside the artifact root"):
        resolve("artifact://escape", env)


def test_a_symlink_staying_inside_the_root_resolves(tmp_path):
    root = tmp_path / "root"
    (root / "real").mkdir(parents=True)
    (root / "link").symlink_to(root / "real")
    env = {ARTIFACT_ROOT_ENV: str(root)}
    assert resolve("artifact://link", env) == (root / "real").resolve()


def test_a_symlinked_directory_makes_the_digest_refuse(tmp_path):
    """rglob does not descend symlinks, so the digest would cover less than it claims."""
    tree = tmp_path / "tree"
    (tree / "real").mkdir(parents=True)
    (tree / "real" / "a.jsonl").write_text("1")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "b.jsonl").write_text("2")
    (tree / "link").symlink_to(outside)

    with pytest.raises(ValueError, match="symlinked director"):
        tree_digest(tree)
    assert isinstance(tree_digest(tree, allow_symlinks=True), str)


def test_skipped_symlinks_names_what_the_walk_will_miss(tmp_path):
    (tmp_path / "real").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "real")
    assert [p.name for p in skipped_symlinks(tmp_path)] == ["link"]


def test_a_tree_without_symlinks_needs_no_override(tmp_path):
    (tmp_path / "a.jsonl").write_text("1")
    assert skipped_symlinks(tmp_path) == []
    assert isinstance(tree_digest(tmp_path), str)


def test_size_is_what_distinguishes_files_with_identical_ends(tmp_path):
    """Two files of the same byte, differing only in length."""
    path = _write(tmp_path / "x.jsonl", b"a" * 150_000)
    before = tree_digest(tmp_path)
    path.write_bytes(b"a" * 200_000)
    assert tree_digest(tmp_path) != before


@pytest.mark.parametrize(
    "value",
    [
        "/home/user/weights",            # plain absolute path
        "--download-dir=/scratch/x",     # embedded, invisible to startswith
        "/.cache/huggingface/hub",       # dot after the slash
        "/-tmp/x",                       # dash after the slash
        "//scratch/shared/weights",      # double slash: startswith catches it
        "/ home/user",                   # space after the slash: ditto
        "${oc.env:ROOT,/scratch/dflt}",  # default-bearing env form is banned
        "--cache-dir=/.cache/hub",       # embedded + dot: needs the widened
        "--tmp=/-scratch/x",             # regex class, startswith can't see it
        "after </think> at /scratch/x",  # a path beside a closing tag is still one
        "<code> /scratch/x",             # and so is one after an opening tag
        "</think>/scratch/x",            # and one straight after a closing tag
        "x</scratch/a",                  # a path straight after '<' is no tag
        "cat </scratch/x.jsonl",         # shell input redirection
        "</home/user/models>",           # a path in angle brackets
        "see </tmp/x>",
    ],
)
def test_the_absolute_string_predicate_catches_both_shape_families(value):
    assert list(absolute_strings({"k": value})) == [("k", value)]


@pytest.mark.parametrize(
    "value",
    [
        "https://host/path",             # URL scheme
        "${oc.env:ROOT}/weights",        # sanctioned env reference
        "../../data/rules/x.jsonl",      # a relative form (task configs name the checkout's data/...)
        "artifact://ruleset-size/gemma",      # the committed reference form
        "repo://results/final_eval",     # committed compact provenance
        "/",                             # a bare slash is not a path
        "plain text with no path",
        "kappa_*/viol: seed-cluster",    # glob-star prose in a provenance note
        "inconsistency_graded/inconsistency_binary: two-way",    # metric-name prose, slash mid-word
        "its answer after its last </think>, and",  # a closing tag
        "</think>",                      # the tag alone
        "</channel-end>",                # a tag name with a dash
    ],
)
def test_portable_strings_are_not_flagged(value):
    assert list(absolute_strings({"k": value})) == []


def test_the_walker_reports_the_key_path_through_nesting():
    payload = {"a": {"b": ["ok", {"c": "/abs/path"}]}}
    assert list(absolute_strings(payload)) == [("a.b[1].c", "/abs/path")]


def test_a_repository_symlink_cannot_read_outside_the_checkout(tmp_path, monkeypatch):
    """`..` is refused by spelling; a symlink inside the tree is refused after resolution."""
    from ruleforge.core import paths

    root = tmp_path / "checkout"
    (root / "results").mkdir(parents=True)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (root / "results" / "link").symlink_to(outside, target_is_directory=True)
    monkeypatch.setattr(paths, "repository_root", lambda: root)
    with pytest.raises(ValueError, match="outside the repository root"):
        resolve(f"{REPOSITORY_SCHEME}results/link/golden.json")


def test_repository_inputs_need_a_source_checkout(tmp_path, monkeypatch):
    """An installed wheel has no pyproject.toml beside src/ruleforge: it must refuse, not guess."""
    from ruleforge.core import paths

    installed = tmp_path / "site-packages" / "ruleforge" / "repro" / "paths.py"
    installed.parent.mkdir(parents=True)
    monkeypatch.setattr(paths, "__file__", str(installed))
    with pytest.raises(ArtifactRootError, match="outside a ruleforge source checkout"):
        repository_root()


def test_second_place_is_where_the_kernel_takes_a_spelling_when_that_is_not_the_place_written_out(tmp_path,
                                                                                                  monkeypatch):
    from ruleforge.core.paths import second_place

    (tmp_path / "work" / "data").mkdir(parents=True)
    (tmp_path / "elsewhere" / "child").mkdir(parents=True)
    (tmp_path / "work" / "link").symlink_to(tmp_path / "elsewhere" / "child")
    monkeypatch.chdir(tmp_path / "work")
    monkeypatch.setenv("HOME", str(tmp_path / "work"))
    reached = Path(os.path.realpath(tmp_path)) / "elsewhere" / "x"
    assert second_place("link/../x", tmp_path / "work" / "x") == reached
    assert second_place(str(tmp_path / "work" / "link" / ".." / "x"), tmp_path / "work" / "x") == reached
    assert second_place("~/data", tmp_path / "work" / "data") is None
    assert second_place("data", tmp_path / "work" / "data") is None


def test_made_on_the_way_is_the_first_missing_directory_a_dotdot_leaves(tmp_path, monkeypatch):
    from ruleforge.core.paths import made_on_the_way

    (tmp_path / "work" / "there").mkdir(parents=True)
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "work" / "link").symlink_to(tmp_path / "elsewhere")
    monkeypatch.chdir(tmp_path / "work")
    work, real = tmp_path / "work", Path(os.path.realpath(tmp_path))
    assert made_on_the_way("new/../x") == real / "work" / "new"
    assert made_on_the_way(str(work / "there" / "new" / ".." / ".." / "x")) == real / "work" / "there" / "new"
    assert made_on_the_way("link/new/../x") == real / "elsewhere" / "new"
    assert made_on_the_way("there/../b/c/../d") == real / "work" / "b" / "c"
    assert made_on_the_way("a/../b/../x") == real / "work" / "a"  # the first of several
    assert made_on_the_way("there/../x/y") is None  # through a directory that is there: one place
    assert made_on_the_way("../x") is None and made_on_the_way("/..") is None
    assert made_on_the_way("new/./x") is None and made_on_the_way(Path("new")) is None
    (work / "dangling").symlink_to(tmp_path / "missing")
    assert made_on_the_way("dangling/../x") is None  # the link is there: the kernel follows it (and fails)


def test_one_place_takes_a_spelling_as_written_and_refuses_one_the_kernel_takes_elsewhere(tmp_path, monkeypatch):
    """``link/../x`` is ``./x`` written out and ``<link's target's parent>/x`` to the kernel: refused."""
    from ruleforge.core.paths import one_place

    (tmp_path / "work" / "data").mkdir(parents=True)
    (tmp_path / "work" / "data" / "rows.jsonl").write_text("{}\n")
    (tmp_path / "elsewhere" / "child").mkdir(parents=True)
    (tmp_path / "work" / "link").symlink_to(tmp_path / "elsewhere" / "child")
    monkeypatch.chdir(tmp_path / "work")
    monkeypatch.setenv("HOME", str(tmp_path / "work"))
    assert one_place("data/./x/..") == tmp_path / "work" / "data"
    assert one_place("~/data") == one_place(Path("data")) == tmp_path / "work" / "data"
    assert one_place("missing/../new") == tmp_path / "work" / "new"  # a place to make: one place, as written out
    assert one_place("data/rows.jsonl", kind="file") == tmp_path / "work" / "data" / "rows.jsonl"
    assert one_place("link", kind="directory") == tmp_path / "work" / "link"
    with pytest.raises(ValueError, match="names two places"):
        one_place("link/../child")
    for given, kind in [("missing/../data", "directory"), ("missing/../data/rows.jsonl", "file"),
                        ("data", "file"), ("data/rows.jsonl", "directory")]:
        with pytest.raises(ValueError, match=f"is no {kind} there"):
            one_place(given, kind=kind)
