from __future__ import annotations

import ast
import importlib
import importlib.util
import json
import subprocess

import pytest

from ruleforge.core.paths import repository_root
from tests.conftest import requires_git_worktree

#: Each script that ran a paper program, and the module that is the program (``python -m MODULE``).
PROGRAMS = (
    "ruleforge.experiments.ruleset_size.build",
    "ruleforge.experiments.ruleset_size.generate_subsets",
    "ruleforge.experiments.ruleset_size.verify_subsets",
    "ruleforge.experiments.ruleforge.build",
    "ruleforge.experiments.ruleforge.plot",
    "ruleforge.experiments.prompt_ablation.build",
    "ruleforge.experiments.leniency.build",
    "ruleforge.experiments.prompt_ablation.templates",
    "ruleforge.experiments.hierarchy.build",
    "ruleforge.experiments.reproduce.verify_rerun",
    "ruleforge.experiments.training.build",
    "ruleforge.experiments.training.build_grpo_data",
)


@requires_git_worktree
def test_no_script_is_left_in_the_tree(repo_root):
    tracked = subprocess.run(["git", "ls-files", "--", "scripts"], cwd=repo_root, capture_output=True, text=True,
                             check=True).stdout.split()
    assert tracked == []


@pytest.mark.parametrize("module", sorted(PROGRAMS))
def test_a_module_s_command_line_has_its_help_and_runs_as_a_program(module, capsys):
    """Its ``main`` takes ``--help``, and ``python -m MODULE`` runs that ``main`` (its program block calls it)."""
    with pytest.raises(SystemExit) as exit_info:
        importlib.import_module(module).main(["--help"])
    assert exit_info.value.code == 0 and capsys.readouterr().out.startswith("usage: ")
    tree = ast.parse(importlib.util.find_spec(module).loader.get_source(module))
    [block] = [node for node in tree.body if isinstance(node, ast.If) and ast.unparse(node.test) == "__name__ == '__main__'"]
    assert "main()" in ast.unparse(block)


# The paper's files: the programs find this checkout's, and refuse what is not the paper's there.


def _refused(main, argv, capsys) -> str:
    with pytest.raises(SystemExit) as exit_info:
        main([str(word) for word in argv])
    assert exit_info.value.code == 2
    return capsys.readouterr().err


def test_a_table_without_an_arm_map_is_refused_among_the_paper_s_files(capsys, tmp_path):
    """The paper's golden without its arm map (as an ``--estimates`` table records none)."""
    from ruleforge.experiments.prompt_ablation import build as build_table

    repo = repository_root()
    golden = json.loads((repo / "results/prompt_ablation/prompt_ablation.json").read_text(encoding="utf-8"))
    del golden["provenance"]["arm_map"]
    source = tmp_path / "table.json"
    source.write_text(json.dumps(golden), encoding="utf-8")
    target = repo / "figures" / "never_written.csv"
    err = _refused(build_table.main, ["--from_golden", source, "--csv", target], capsys)
    assert "hold(s) the paper's prompt-ablation files; this output is not one of them" in err
    assert not target.exists()


def test_a_leniency_golden_of_another_forced_style_is_refused_among_the_paper_s_files(capsys, monkeypatch):
    """The paper's golden read as if its forced style were not the paper's."""
    from ruleforge.experiments.leniency import build as build_leniency

    repo = repository_root()
    monkeypatch.setattr(build_leniency, "FORCED", "forced-grpo")
    target = repo / "results" / "prompt_ablation" / "never_written.csv"
    err = _refused(build_leniency.main, ["--from_golden", repo / "results/leniency/leniency.json",
                                             "--csv", target], capsys)
    assert "hold(s) the paper's prompt-ablation files; this output is not one of them" in err
    assert not target.exists()


def test_templates_other_than_the_paper_s_set_are_refused_among_the_paper_s_files(capsys):
    from ruleforge.experiments.prompt_ablation import templates

    target = repository_root() / "figures" / "never_written"
    err = _refused(templates.main, ["--template", "naive", "--output-dir", target], capsys)
    assert "hold(s) the paper's prompt-ablation files" in err and not target.exists()


def test_a_training_panel_is_refused_among_the_paper_s_files_unless_it_is_that_panel_s_own(capsys, monkeypatch):
    from ruleforge.experiments.training import build as build_family

    repo = repository_root()
    monkeypatch.chdir(repo)  # the family's words name its ruleset relative to the checkout, where it runs
    target = repo / "figures" / "never_written.pdf"
    err = _refused(build_family.main, ["--from_golden", repo / "results/training/gemma.json", "--figure-a", target],
                   capsys)
    assert "would be among the paper's files" in err and not target.exists()
    readout = repo / "results" / "training" / "never_written"
    err = _refused(build_family.main, ["--family", "gemma", "--population", "pop-a22af097", "--out-dir", readout],
                   capsys)
    assert "would be among the paper's files" in err and not readout.exists()


# Branches the producers' own tests leave.


def test_an_arm_map_variable_needs_an_arm_map(capsys):
    from ruleforge.experiments.prompt_ablation import build as build_table

    err = _refused(build_table.main, ["--estimates", "x.json", "--arm-map-var", "pop=pop-a22af097"], capsys)
    assert "--arm-map-var gives an arm map's variables; it needs --arm-map" in err

