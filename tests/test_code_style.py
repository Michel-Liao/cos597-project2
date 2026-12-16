import ast
import io
import os
import re
import subprocess
import tokenize
from pathlib import Path

import pytest
import yaml

from tests.conftest import requires_git_worktree

REPO = Path(__file__).resolve().parents[1]

PROSE = ("README.md", "data/README.md", "NOTICE", "CITATION.cff", "docs/development.md", "docs/extending.md",
         "docs/measure.md", "docs/reproduce.md", "docs/rerun.md", "docs/ruleforge.md", "docs/ruleforge_package.md",
         "docs/training.md", "docs/training_report.md")
#: Files in scope that keep their bytes, and why.
EXEMPT = {
    "configs/paper/prompt_ablation_arms.yaml": "the prompt-ablation golden records its sha256 "
                                               "(tests/test_prompt_ablation_frozen.py pins it)",
}

PROCESS = re.compile(
    r"\bledgers?\s+(?:D\d|entr(?:y|ies)\b|rules?\s+\d)|\bledger's\s+reading\b|feature[- ]port[- ]ledger"
    r"|\brecord(?:ed|s|ing)?\b[^.;]{0,80}?\bin\s+the\s+ledger\b|\bin\s+the\s+ledger\s+and\s+(?:in\s+)?the\b"
    r"|\breview\s+round|\bthe\s+author\b|\bthe\s+reviewers\b|\bmichel\b"
    r"|\bclaude\s+code\b|\bclaude\s+session|claude\.ai|/tmp/claude|\bcodex\b|slurm_scratch"
    r"|/home/|/scratch/(?!x\b|<)"
    r"|smrc_wt|\bwf_[0-9a-f]{6}|\bslurm\s+\d{4,6}\b",
    re.IGNORECASE,
)
FIGURE_NUMBER = re.compile(r"figure_?\d|table_?1", re.IGNORECASE)
LEDGER_ID = re.compile(r"(?<![\w])D\d{1,3}(?:\.\d+)?(?![\w])")
OLD_IMPORT = re.compile(r"(?<![\w.])(?:import|from)\s+smrc(?![\w])")
AUTHORSHIP = frozenset({"README.md", "docs/ruleforge_package.md", "CITATION.cff", "NOTICE", "data/hub_cards/dataset.md",
                        "data/hub_cards/model.md"})
AUTHOR_NAMES = re.compile(r"michel", re.IGNORECASE)


def findings(text: str, *, authorship: bool = False) -> list[str]:
    """The process citations in one unit of comment or prose text."""
    flat = re.sub(r"\s+", " ", re.sub(r"(?m)^[ \t]*#[:!]?", " ", text))
    hits = [m.group(0) for m in PROCESS.finditer(flat)] + [m.group(0) for m in LEDGER_ID.finditer(flat)]
    return [hit for hit in hits if not (authorship and AUTHOR_NAMES.fullmatch(hit))]


def python_units(source: str) -> list[tuple[int, str]]:
    """Each docstring, and each run of comments on consecutive lines, with its first line."""
    units = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            doc = ast.get_docstring(node, clean=False)
            if doc is not None:
                units.append((node.body[0].lineno, doc))
    run: list[str] = []
    start = last = 0
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type != tokenize.COMMENT:
            continue
        line = token.start[0]
        if run and line != last + 1:
            units.append((start, "\n".join(run)))
            run = []
        if not run:
            start = line
        run.append(token.string)
        last = line
    if run:
        units.append((start, "\n".join(run)))
    return units


def literal_ids(source: str) -> list[str]:
    """The decision ids in a module's string literals, f-string pieces included, docstrings not."""
    tree = ast.parse(source)
    docstrings = {id(node.body[0].value) for node in ast.walk(tree)
                  if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                  and node.body and isinstance(node.body[0], ast.Expr)}
    return [match.group(0) for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings
            for match in LEDGER_ID.finditer(node.value)]


def _runs(comments: dict[int, str]) -> list[tuple[int, str]]:
    """Comments on consecutive lines joined into one unit, with its first line."""
    units: list[tuple[int, str]] = []
    for number in sorted(comments):
        if units and number == units[-1][0] + units[-1][1].count("\n") + 1:
            units[-1] = (units[-1][0], units[-1][1] + "\n" + comments[number])
        else:
            units.append((number, comments[number]))
    return units


def _comment_start(line: str, i: int) -> bool:
    return line[i] == "#" and (i == 0 or line[i - 1] in " \t")


def _toml_lex(line: str, quote: str | None) -> tuple[int | None, str | None]:
    """One TOML line entered inside ``quote`` (None, or the open string's delimiter)."""
    i = 0
    while i < len(line):
        if quote:
            if line[i] == "\\" and quote[0] == '"':
                i += 2
                continue
            if line.startswith(quote, i):
                i, quote = i + len(quote), None
                continue
        elif line.startswith(('"""', "'''"), i):
            quote, i = line[i:i + 3], i + 3
            continue
        elif line[i] in "\"'":
            quote = line[i]
        elif _comment_start(line, i):
            return i, None
        i += 1
    return None, quote if quote and len(quote) == 3 else None


#: A heredoc's start, ``<<WORD``, ``<<-WORD`` or with the word quoted.
HEREDOC = re.compile(r"<<(?P<dash>-?)[ \t]*(?P<q>['\"]?)(?P<word>[A-Za-z_][A-Za-z0-9_]*)(?P=q)")


def _shell_lex(line: str, quote: str | None) -> tuple[int | None, list[tuple[str, bool]], str | None]:
    """One shell line entered inside ``quote`` (None, ``'`` or ``"``)."""
    heredocs: list[tuple[str, bool]] = []
    i = 0
    while i < len(line):
        char = line[i]
        if quote == "'":
            quote = None if char == "'" else quote
        elif quote == '"':
            if char == "\\":
                i += 1
            elif char == '"':
                quote = None
        elif char == "\\":
            i += 1
        elif char in "'\"":
            quote = char
        elif _comment_start(line, i):
            return i, heredocs, quote
        elif line.startswith("<<", i) and not line.startswith("<<<", i):
            match = HEREDOC.match(line, i)
            if match:
                heredocs.append((match.group("word"), bool(match.group("dash"))))
                i = match.end()
                continue
        i += 1
    return None, heredocs, quote


def toml_units(source: str) -> list[tuple[int, str]]:
    comments, quote = {}, None
    for number, line in enumerate(source.split("\n"), 1):
        column, quote = _toml_lex(line, quote)
        if column is not None:
            comments[number] = line[column:]
    return _runs(comments)


def yaml_units(source: str) -> list[tuple[int, str]]:
    """YAML comments: a ``#`` outside every scalar the scanner reads (block and quoted scalars are data)."""
    data_lines: dict[int, list[tuple[int, int]]] = {}
    for token in yaml.scan(source):
        if isinstance(token, yaml.ScalarToken):
            a, b = token.start_mark, token.end_mark
            for line in range(a.line, b.line + 1):
                data_lines.setdefault(line + 1, []).append(
                    (a.column if line == a.line else 0, b.column if line == b.line else 10**9))
    lines = source.split("\n")
    masked = []
    for number, line in enumerate(lines, 1):
        chars = list(line)
        for a, b in data_lines.get(number, []):
            for i in range(a, min(b, len(chars))):
                chars[i] = "x"
        masked.append("".join(chars))
    comments = {}
    for number, line in enumerate(masked, 1):
        column = next((i for i in range(len(line)) if _comment_start(line, i)), None)
        if column is not None:
            comments[number] = line[column:]
    return [(n, _first_comment(lines, masked, n, text)) for n, text in _runs(comments)]


def _first_comment(lines, masked, number, text):
    out = []
    for offset, part in enumerate(text.split("\n")):
        line, mline = lines[number - 1 + offset], masked[number - 1 + offset]
        out.append(line[len(mline) - len(part):])
    return "\n".join(out)


def shell_units(source: str) -> list[tuple[int, str]]:
    """Shell comments, outside quotes (carried across lines) and heredoc bodies."""
    comments: dict[int, str] = {}
    pending: list[tuple[str, bool]] = []
    quote = None
    for number, line in enumerate(source.split("\n"), 1):
        if pending:
            word, tabs = pending[0]
            if (line.lstrip("\t") if tabs else line) == word:
                pending.pop(0)
            continue
        if quote is None and (line.startswith("#!") or line.lstrip().startswith("#SBATCH")):
            continue
        column, opened, quote = _shell_lex(line, quote)
        if column is not None:
            comments[number] = line[column:]
        pending.extend(opened)
    if pending:
        raise ValueError(f"a heredoc ({pending[0][0]}) never terminates")
    return _runs(comments)


def scanned_files() -> list[tuple[str, str]]:
    """(path, kind) for every file in the scope the cleanup covered."""
    out = []
    for top, suffixes, kind in (("src", (".py",), "python"), ("tests", (".py",), "python"),
                                ("configs", (".yaml", ".yml"), "yaml"),
                                (".github", (".yaml", ".yml"), "yaml")):
        for directory, subdirs, names in os.walk(REPO / top):
            here = Path(directory).relative_to(REPO).as_posix()
            subdirs[:] = sorted(d for d in subdirs if d != "__pycache__" and f"{here}/{d}" != "tests/fixtures")
            out += [(f"{here}/{name}", kind) for name in sorted(names)
                    if name.endswith(suffixes) and f"{here}/{name}" not in EXEMPT]
    out += [(rel, "toml") for rel in ("pyproject.toml", ".env.example") if (REPO / rel).is_file()]
    out += [(rel, "prose") for rel in PROSE if (REPO / rel).is_file()]
    out += [("data/hub_inventory.yaml", "yaml"), *(("/".join(path.parts[-3:]), "prose")
                                                  for path in sorted((REPO / "data/hub_cards").glob("*.md")))]
    return out


def units(rel: str, kind: str) -> list[tuple[int, str]]:
    source = (REPO / rel).read_text(encoding="utf-8")
    if kind == "python":
        return python_units(source)
    if kind == "shell":
        return shell_units(source)
    if kind == "yaml":
        return yaml_units(source)
    if kind == "toml":
        return toml_units(source)
    return [(1, source)]


def test_no_module_has_a_docstring_or_reads_one():
    found = []
    for rel, kind in scanned_files():
        if kind == "python":
            tree = ast.parse((REPO / rel).read_text(encoding="utf-8"))
            if ast.get_docstring(tree) is not None:
                found.append(f"{rel}: a module docstring")
            if any(isinstance(node, ast.Name) and node.id == "__doc__" for node in ast.walk(tree)):
                found.append(f"{rel}: reads __doc__")
    assert found == []


@requires_git_worktree
def test_no_tracked_file_is_named_by_a_figure_or_table_number():
    tracked = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True, check=True).stdout.split()
    assert [path for path in tracked if FIGURE_NUMBER.search(path)] == []


def test_no_function_or_class_is_named_by_a_figure_or_table_number():
    found = [f"{rel}:{node.lineno}: {node.name}" for rel, kind in scanned_files() if kind == "python"
             for node in ast.walk(ast.parse((REPO / rel).read_text(encoding="utf-8")))
             if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
             and FIGURE_NUMBER.search(node.name)]
    assert found == []


#: A figure or table number, or a version or plan word, outside the docs' one table.
WORDS = re.compile(r"(?<![\w/-])(?:GRPO v2|v[12](?![\w.])|§\s?\d|Figures? \d|Tables? \d|Method [AB]\b|P'{1,3}(?!\w))")


def test_no_figure_number_or_version_word_in_a_comment_or_docstring():
    found = [f"{rel}:{line}: {WORDS.findall(text)}" for rel, kind in scanned_files() if kind != "prose"
             and rel != "tests/test_code_style.py" for line, text in units(rel, kind) if WORDS.search(text)]
    assert found == []


def test_the_population_record_names_no_person_decision_or_internal_population():
    record = (REPO / "data/populations/frozen_500_r3.jsonl.manifest.json").read_text(encoding="utf-8")
    assert findings(record) == [] and WORDS.findall(record) == []


def test_the_hub_inventory_keeps_a_short_header():
    lines = (REPO / "data/hub_inventory.yaml").read_text(encoding="utf-8").split("\n")
    assert all(line.startswith("#") for line in lines[:3]) and not lines[3].startswith("#")


def test_every_exempt_file_exists():
    assert [rel for rel in EXEMPT if not (REPO / rel).is_file()] == []


def test_the_scan_covers_each_kind_of_file():
    kinds = {kind for _, kind in scanned_files()}
    assert kinds == {"python", "yaml", "toml", "prose"}
    assert len([rel for rel, kind in scanned_files() if kind == "python"]) > 300
    assert {"data/hub_inventory.yaml", "data/hub_cards/dataset.md", "data/hub_cards/model.md"} <= {
        rel for rel, _ in scanned_files()}


@pytest.mark.parametrize("kind", ["python", "yaml", "toml", "prose"])
def test_no_process_citation_in_comments_docstrings_or_release_prose(kind):
    found = [f"{rel}:{line}: {hits}" for rel, k in scanned_files() if k == kind
             for line, text in units(rel, k) if (hits := findings(text, authorship=rel in AUTHORSHIP))]
    assert found == [], "process citations (ledger ids, reviews, people, private paths):\n" + "\n".join(found)


def test_no_decision_id_in_a_string_literal_under_src():
    found = sorted((rel, hit) for rel, kind in scanned_files() if kind == "python" and rel.startswith("src/")
                   for hit in literal_ids((REPO / rel).read_text(encoding="utf-8")))
    assert found == []


def test_a_decision_id_in_a_string_literal_is_found():
    assert literal_ids('MESSAGE = "kept (ledger D99)"\n') == ["D99"]
    assert literal_ids('def f(a):\n    raise ValueError(f"{a} is refused (D44.2)")\n') == ["D44.2"]
    assert literal_ids('"""About D1."""\ndef f():\n    """About D2."""\n    return "D42_BOUNDS, 2D, d30"\n') == []


def test_an_author_s_name_is_allowed_only_in_the_release_s_authorship():
    assert findings("Michel Liao, Nimra Nadeem", authorship=True) == []
    assert findings("# per Michel's call") == ["Michel"]
    assert findings("the author's call", authorship=True) == ["the author"]


def test_nothing_imports_the_old_namespace():
    found = []
    for rel, kind in scanned_files():
        source = (REPO / rel).read_text(encoding="utf-8")
        found += [f"{rel}: {m.group(0)}" for m in OLD_IMPORT.finditer(source)]
        if kind == "python":
            for node in ast.walk(ast.parse(source)):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else (
                    [node.module] if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module else [])
                found += [f"{rel}:{node.lineno}: {name}" for name in names if name.split(".")[0] == "smrc"]
    assert found == []
    assert not (REPO / "src" / "smrc").exists()


@pytest.mark.parametrize("text", [
    "# Claude Haiku 5.5 through Anthropic's Message Batches API (half the standard price)",  # a model's name
    "#: D42_BOUNDS names each bound",  # an identifier that embeds a number
    "# the 2D grid of scenarios by draws, and the d30 serving block",
    "# every attempt's per-request digest in the ledger, for the condition's ruleset",  # the campaign ledger
    "#: the raw output whose digest the ledger row records",
])
def test_legitimate_text_is_not_flagged(text):
    assert findings(text) == []


@pytest.mark.parametrize("text", [
    "# the smoothing the\n# author chose",
    "#: kept (ledger D99)",
    "#: D44.2: the reconstruction",
    "# see /home/user/models",
    "# under /home/<you>/models",
    "# (review round 16)",
    "# the ledger entry that decided it",
    "#: the joins ledger rule 3 depends on",
    "# Record the printed SHA-256 in the ledger and the trainer's provenance",
    "# It is recorded in the\n# ledger before any anchor runs.",
    "# Record in the ledger the last commit",
])
def test_process_citations_are_flagged(text):
    assert findings(text) != []


def test_data_inside_a_string_literal_is_not_scanned():
    source = 'NAME = "fig5-gemma-2026-10-07 D99 the author"  # the run\n'
    assert [findings(text) for _, text in python_units(source)] == [[]]
    assert [text for _, text in yaml_units('a: "x # D99"\nb: |\n  y # D99\n# the comment\n')] == ["# the comment"]
    assert [text for _, text in shell_units("cat <<'EOF'\n# D99\nEOF\necho '# D99' # ok\n")] == ["# ok"]


def test_a_hash_inside_a_multiline_string_is_data():
    toml = 'a = """\n# D99 inside the string\n"""\nb = \'\'\'\n# D98\n\'\'\'\nc = "x" # the comment\n'
    assert [text for _, text in toml_units(toml)] == ["# the comment"]
    shell = "echo 'one\n# D99 still quoted'\nprintf \"a\n# D98 too\"\n# the comment\n"
    assert [text for _, text in shell_units(shell)] == ["# the comment"]


def test_a_quoted_heredoc_marker_opens_no_heredoc():
    assert [text for _, text in shell_units("echo '<<EOF'\n# the comment\n")] == ["# the comment"]
    assert [text for _, text in shell_units("cat <<-EOF\n\t# D99\n\tEOF\n# after\n")] == ["# after"]


def test_an_unterminated_heredoc_is_refused():
    with pytest.raises(ValueError, match="never terminates"):
        shell_units("cat <<EOF\n# D99\n")
