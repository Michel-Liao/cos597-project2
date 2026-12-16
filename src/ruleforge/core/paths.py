from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import stat
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

from ruleforge.core.digests import sha256_file
from ruleforge.core.errors import ArtifactRootError
from ruleforge.env import artifact_root

ARTIFACT_ROOT_ENV = "RULEFORGE_ARTIFACT_ROOT"
ARTIFACT_SCHEME = "artifact://"
REPOSITORY_SCHEME = "repo://"
_BLOCK = 65536


def is_artifact_uri(value: str) -> bool:
    """Return whether ``value`` is an ``artifact://`` reference."""
    return value.startswith(ARTIFACT_SCHEME)


def is_repository_uri(value: str) -> bool:
    """Return whether ``value`` is a ``repo://`` reference."""
    return value.startswith(REPOSITORY_SCHEME)


def repository_root() -> Path:
    """Return the source checkout containing this module; ``repo://`` resolves only from a checkout."""
    for candidate in Path(__file__).resolve().parents:
        if (candidate / "pyproject.toml").is_file() and (
            candidate / "src" / "ruleforge"
        ).is_dir():
            return candidate
    raise ArtifactRootError(
        "cannot resolve repo:// input outside a ruleforge source checkout"
    )


def to_uri(path: Path | str, env: dict[str, str] | None = None) -> str:
    """Return the ``artifact://`` form of a path under the artifact root; raise for one outside it."""
    root = artifact_root(env)
    resolved = Path(path).expanduser().resolve()
    try:
        relative = resolved.relative_to(root.resolve())
    except ValueError as error:
        raise ValueError(
            f"{resolved} is not under {ARTIFACT_ROOT_ENV} ({root}), so it has "
            "no artifact:// form. A committed file must not record it."
        ) from error
    return ARTIFACT_SCHEME + relative.as_posix()


def artifact_uri_or_path(path: Path | str, env: dict[str, str] | None = None) -> str:
    """Return a path's ``artifact://`` form where it has one, else its resolved absolute path."""
    try:
        return to_uri(path, env)
    except (ArtifactRootError, ValueError):
        return str(Path(path).expanduser().resolve())


def resolve(uri: str, env: dict[str, str] | None = None) -> Path:
    """Resolve an ``artifact://`` or ``repo://`` URI to a path inside its root; a plain path is returned
    ``~``-expanded."""
    if is_repository_uri(uri):
        relative = uri[len(REPOSITORY_SCHEME):]
        if not relative or relative.startswith("/"):
            raise ValueError(
                f"{uri!r} must name a relative path inside the repository"
            )
        if ".." in Path(relative).parts:
            raise ValueError(f"{uri!r} escapes the repository root via '..'")
        root = repository_root().resolve()
        target = (root / relative).resolve()
        if not target.is_relative_to(root):
            raise ValueError(
                f"{uri!r} resolves to {target}, outside the repository root "
                f"({root})"
            )
        return target
    if not is_artifact_uri(uri):
        return Path(uri).expanduser()
    relative = uri[len(ARTIFACT_SCHEME):]
    if relative.startswith("/"):
        raise ValueError(
            f"{uri!r} has an absolute path after the scheme; artifact:// "
            "references are relative to the root by construction"
        )
    if ".." in Path(relative).parts:
        raise ValueError(
            f"{uri!r} escapes the artifact root via '..'. A committed "
            "reference must stay inside the tree it names."
        )
    root = artifact_root(env).resolve()
    target = (root / relative).resolve()
    if not target.is_relative_to(root):
        raise ValueError(
            f"{uri!r} resolves to {target}, outside the artifact root "
            f"({root}). A committed reference must stay inside the tree it "
            "names, symlinks included."
        )
    return target


PLACE_KINDS: dict[str, Callable[[str], bool]] = {"directory": os.path.isdir, "file": os.path.isfile}


def second_place(text: str, written: Path) -> Path | None:
    """Return where the kernel takes the spelling ``text`` when that differs from ``written`` (a ``..`` after a
    symlink)."""
    reached = Path(os.path.realpath(os.path.join(os.getcwd(), os.path.expanduser(text))))
    return reached if Path(os.path.realpath(written)) != reached else None


def made_on_the_way(text: str | os.PathLike[str]) -> Path | None:
    """Return the missing directory that ``mkdir(parents=True)`` on ``text`` would create and then leave by a ``..``, or
    None."""
    spelled = Path(os.path.join(os.getcwd(), os.fspath(text)))
    for index, part in enumerate(spelled.parts):
        before = Path(*spelled.parts[:index])
        if part == ".." and not os.path.lexists(before):
            return Path(os.path.realpath(before))
    return None


def one_place(given: str | os.PathLike[str], *, kind: str | None = None) -> Path:
    """Return ``given`` as one absolute, normalized path; refuse a spelling the kernel would take elsewhere. ``kind``
    (``"directory"`` or ``"file"``) also requires that such an entry exists along the path as walked."""
    text = os.fspath(given)
    walked = os.path.join(os.getcwd(), os.path.expanduser(text))
    written = Path(os.path.normpath(walked))
    reached = second_place(text, written)
    if reached is not None:
        raise ValueError(f"{text} names two places: {written} as written out, and {reached} where the kernel takes "
                         "it (a '..' after a symlink, taken from the link's target); give the place without that '..'")
    if kind is not None and not PLACE_KINDS[kind](walked):
        raise ValueError(f"{text} is no {kind} there (as the kernel walks the path given, each '..' taken where it "
                         "stands)")
    return written


# ${oc.env:VAR} without a default; a default would be a literal absolute path.
_OC_ENV_REF = re.compile(r"\$\{oc\.env:\s*\w+\s*\}")

# A closing tag such as "</think>", spared before matching.
_CLOSING_TAG = re.compile(r"</[A-Za-z][\w-]*>")

# A "/"-rooted token anywhere in a string; the lookbehind spares URL schemes, "${...}/", "../" and glob stars.
_LITERAL_ABSOLUTE = re.compile(r"(?<![\w}:/.*])/[\w.-]")


def _is_absolute_string(value: str) -> bool:
    if value.startswith("/") and len(value) > 1:
        return True
    return _LITERAL_ABSOLUTE.search(_CLOSING_TAG.sub(" ", _OC_ENV_REF.sub("ENV", value))) is not None


def absolute_strings(node: Any, path: str = "") -> Iterator[tuple[str, str]]:
    """Yield ``(key path, value)`` for every literal absolute path among a payload's string values."""
    if isinstance(node, dict):
        for key, value in node.items():
            yield from absolute_strings(value, f"{path}.{key}" if path else str(key))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from absolute_strings(value, f"{path}[{index}]")
    elif isinstance(node, str):
        if _is_absolute_string(node):
            yield path, node


def walk_strictly(
    top: Path, descend: Callable[[Path], bool] | None = None, *, missing_ok: bool = False
) -> Iterator[tuple[Path, os.stat_result]]:
    """Yield every entry under ``top`` with its ``lstat``, descending real directories only, raising every ``OSError``.
    With ``missing_ok``, an entry or directory that vanishes mid-walk is skipped instead."""
    gone = (FileNotFoundError, NotADirectoryError) if missing_ok else ()
    pending = [Path(top)]
    while pending:
        directory = pending.pop()
        try:
            with os.scandir(directory) as entries:
                names = [entry.name for entry in entries]
        except gone:
            continue
        for name in names:
            path = directory / name
            try:
                info = path.lstat()
            except gone:
                continue
            if stat.S_ISDIR(info.st_mode) and (descend is None or descend(path)):
                pending.append(path)
            yield path, info


def _scan(tree: Path, patterns: Iterable[str]) -> tuple[list[Path], list[Path]]:
    if not tree.is_dir():
        raise FileNotFoundError(f"{tree} is not a directory")
    patterns = tuple(patterns)
    if paths := [pattern for pattern in patterns if "/" in pattern]:
        raise ValueError(f"{paths}: a pattern matches a file's name, not a path (it would match nothing)")
    files: list[Path] = []
    links: list[Path] = []
    for path, info in walk_strictly(tree):
        linked = stat.S_ISLNK(info.st_mode)
        if linked and path.is_dir():
            links.append(path)
        elif any(fnmatch.fnmatchcase(path.name, pattern) for pattern in patterns) and (
            stat.S_ISREG(info.st_mode) or (linked and path.is_file())
        ):
            files.append(path)
    return sorted(files), sorted(links)


def iter_files(tree: Path, patterns: Iterable[str] = ("*.jsonl", "*.json")) -> Iterator[Path]:
    """Yield the files under ``tree`` whose names match a pattern, sorted; symlinked directories are not descended."""
    yield from _scan(Path(tree), patterns)[0]


def skipped_symlinks(tree: Path) -> list[Path]:
    """Return the symlinked directories under ``tree`` that ``iter_files`` does not descend."""
    return _scan(Path(tree), ())[1]


def file_fingerprint(path: Path, method: str = "head_tail") -> str:
    """Return a file's digest: ``full`` hashes all bytes, ``head_tail`` the size plus the first and last 64 KiB."""
    if method not in ("full", "head_tail"):
        raise ValueError(f"unknown fingerprint method {method!r}")
    if method == "full":
        return sha256_file(path)

    size = path.stat().st_size
    digest = hashlib.sha256(str(size).encode("utf-8"))
    with path.open("rb") as handle:
        digest.update(handle.read(_BLOCK))
        if size > _BLOCK:
            # The clamp keeps the committed digest value stable; do not change it.
            handle.seek(max(size - _BLOCK, _BLOCK))
            digest.update(handle.read(_BLOCK))
    return digest.hexdigest()


def tree_digest(
    tree: Path,
    method: str = "head_tail",
    patterns: Iterable[str] = ("*.jsonl", "*.json"),
    allow_symlinks: bool = False,
) -> str:
    """Return one digest over a tree's matching files (names relative to ``tree``); refuse symlinked directories unless
    allowed."""
    root = Path(tree)
    files, skipped = _scan(root, patterns)
    if skipped and not allow_symlinks:
        raise ValueError(
            f"{root} contains {len(skipped)} symlinked director"
            f"{'y' if len(skipped) == 1 else 'ies'} (e.g. {skipped[0]}). "
            "The walk does not descend them, so the digest would not cover "
            "their contents. Pass allow_symlinks=True to accept that."
        )
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\x1e")
        digest.update(file_fingerprint(path, method).encode("utf-8"))
        digest.update(b"\x1d")
    return digest.hexdigest()
