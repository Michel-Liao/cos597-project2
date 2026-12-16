from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from ruleforge.experiments.training import paper_families
from ruleforge.experiments.training import judgment_changes as jc
from ruleforge.experiments.training.family_readout import FamilyArm
from ruleforge.experiments.training.paper_families import PaperFamily
from tests.support.training_campaign import _roots  # noqa: F401 -- an autouse fixture
from tests import test_training_family_readout as family_tests
from tests.test_training_family_readout import LABELS, PREFIX

#: Root A (base and grpo) and root B (final alone, its reference in A), analysed: the family tests' fixture.
two_roots = family_tests.two_roots
POP = "pop-0123abcd"
MEMBERS = {"gemma": ("final", "artifact://B/root"), "qwen": ("grpo", "artifact://A/root")}
#: What each family's golden holds, derived by hand from the fake judge's answers at draw 0.
EXPECTED = {
    "gemma": {
        "changes": {"per_rule": (24, 0), "full_set": (12, 12)},
        "member_counts": {"per_rule": {"yes": 11, "unsure": 0, "no": 13, "n": 24},
                          "full_set": {"yes": 12, "unsure": 0, "no": 0, "n": 12}},
    },
    "qwen": {
        "changes": {"per_rule": (24, 0), "full_set": (12, 11)},
        "member_counts": {"per_rule": {"yes": 11, "unsure": 0, "no": 13, "n": 24},
                          "full_set": {"yes": 11, "unsure": 0, "no": 1, "n": 12}},
    },
}
#: Each arm's (n, changed) between its draws 0 and 1, by kind, derived by hand from the fake judge's answers.
DRAW_TO_DRAW = {"base": {"per_rule": (24, 0), "full_set": (12, 1)}, "grpo": {"per_rule": (24, 2), "full_set": (12, 1)},
                "final": {"per_rule": (24, 1), "full_set": (12, 0)}}


def synthetic(member: str, root: str, *arms: FamilyArm) -> PaperFamily:
    return PaperFamily(
        arms=(FamilyArm("base", "artifact://A/root", f"{PREFIX}/base"), FamilyArm(member, root, f"{PREFIX}/{member}"),
              *arms),
        labels={"base": LABELS["base"], member: LABELS[member]}, exploratory={}, rule_set="unused", merge_manifests={})


@pytest.fixture
def renamed(tmp_path, two_roots, monkeypatch):
    """The two roots under their rebased names, each switch standing for a synthetic family, in a scratch checkout."""
    for name in ("A", "B"):
        shutil.copytree(tmp_path / name / "root", tmp_path / name / f"root-{POP}")
    monkeypatch.setattr(paper_families, "GEMMA_FAMILY", synthetic(*MEMBERS["gemma"]))
    monkeypatch.setattr(paper_families, "QWEN_FAMILY", synthetic(*MEMBERS["qwen"]))
    monkeypatch.setattr(jc, "repository_root", lambda: tmp_path / "repo")
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "0")
    return tmp_path


def run(argv, capsys) -> tuple[int, str]:
    try:
        code = jc.main([str(arg) for arg in argv])
    except SystemExit as exit_info:
        code = exit_info.code
    return code, capsys.readouterr().err


def build(renamed, capsys, *families: str) -> dict:
    golden = renamed / "out" / "judgment_changes.json"
    code, err = run(["--population", POP, "--golden", golden,
                     *[word for name in families or MEMBERS for word in ("--family", name)]], capsys)
    assert code == 0, err
    return json.loads(golden.read_text())


def test_each_family_s_changes_and_counts_are_the_fake_judge_s_at_draw_0(renamed, capsys):
    golden = build(renamed, capsys)
    assert (golden["source"], golden["schema_version"], golden["draw"], golden["population"]) == (
        jc.SOURCE, jc.SCHEMA_VERSION, 0, POP)
    assert golden["definition"] == jc.DEFINITION and list(golden["families"]) == list(MEMBERS)
    for name, (member, root) in MEMBERS.items():
        family = golden["families"][name]
        assert (family["reference"], family["member"]) == ("base", member)
        assert family["labels"] == {"base": LABELS["base"], member: LABELS[member]}
        assert {kind: (row["n"], row["changed"]) for kind, row in family["changes"].items()} == EXPECTED[name]["changes"]
        for kind, label in jc.COMPARISONS:
            row = family["changes"][kind]
            assert row["label"] == label and row["change_rate"] == row["changed"] / row["n"]
            # the transition matrix, rows the base and columns the trained arm, holds the same pairs
            matrix = family["transitions"][kind]
            assert sum(map(sum, (r.values() for r in matrix.values()))) == row["n"]
            assert row["n"] - sum(matrix[label][label] for label in matrix) == row["changed"]
            assert {label: sum(r[label] for r in matrix.values()) for label in matrix} == {
                label: family["member_counts"][kind][label] for label in matrix}
        assert family["member_counts"] == EXPECTED[name]["member_counts"]
        assert family["transitions"]["n_common"] == 12
        # each arm against itself, draw 0 against draw 1 (two draws: one pair), pooled as its one pair
        assert list(family["draw_to_draw"]) == ["base", member]
        for arm, within in family["draw_to_draw"].items():
            expected = {kind: {"n": n, "changed": changed} for kind, (n, changed) in DRAW_TO_DRAW[arm].items()}
            assert within["n_pairs"] == 1 and within["pairs"] == [{"draws": [0, 1], **expected}]
            for kind, (n, changed) in DRAW_TO_DRAW[arm].items():
                assert within[kind] == {"n": n, "changed": changed, "change_rate": changed / n,
                                        "min_change_rate": changed / n, "max_change_rate": changed / n}
        arms = family["provenance"]["arms"]
        assert [arms[label]["root"] for label in ("base", member)] == [f"artifact://A/root-{POP}", f"{root}-{POP}"]
        assert arms[member]["condition_id"] == f"{PREFIX}/{member}" and arms[member]["prompt_style"] == "forced-grpo"
        # one campaign per root, the base's first (base and grpo share root A)
        assert [campaign["root"] for campaign in family["provenance"]["campaigns"]] == list(
            dict.fromkeys([f"artifact://A/root-{POP}", f"{root}-{POP}"]))
        assert all(campaign["estimates_sha256"] for campaign in family["provenance"]["campaigns"])
        assert family["provenance"]["n_decoder_draws"] == 2


def test_the_counts_are_the_trained_arm_s_own_draw_0_labels(renamed, capsys):
    """Read again straight from the member's draw-000 outcomes, apart from the readers and the transitions."""
    golden = build(renamed, capsys, "gemma")
    rows = [json.loads(line) for line in
            (renamed / "B" / f"root-{POP}" / PREFIX / "final" / "draw-000" / "bundle_outcomes.jsonl").open()]
    per_rule = [label for row in rows for label in row["rule_judgments"].values()]
    full_set = [row["full_set_judgment"] for row in rows]
    counts = golden["families"]["gemma"]["member_counts"]
    assert counts["per_rule"] == {**{label: per_rule.count(label) for label in ("yes", "unsure", "no")},
                                  "n": len(per_rule)}
    assert counts["full_set"] == {**{label: full_set.count(label) for label in ("yes", "unsure", "no")},
                                  "n": len(full_set)}


def test_a_family_of_other_than_two_arms_and_a_label_of_no_kind_are_refused(renamed):
    third = FamilyArm("grpo", "artifact://A/root", f"{PREFIX}/grpo")
    with pytest.raises(jc.JudgmentChangesError, match="3 arms; this reads a base arm and one trained arm"):
        jc.family_readout(synthetic(*MEMBERS["gemma"], third), "here")
    outcomes = renamed / "B" / "root" / PREFIX / "final" / "draw-000" / "bundle_outcomes.jsonl"
    recorded = outcomes.read_text()
    rows = [json.loads(line) for line in recorded.splitlines()]
    rows[0]["rule_judgments"]["Rule 2"] = "maybe"
    outcomes.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(jc.JudgmentChangesError, match="here: unparseable rule judgment 'maybe'"):
        jc.family_readout(synthetic(*MEMBERS["gemma"]), "here")
    # a label of no kind in a draw the panels do not read: refused where the draw-to-draw rates pair it
    outcomes.write_text(recorded)
    later = outcomes.parent.parent / "draw-001" / "bundle_outcomes.jsonl"
    rows = [json.loads(line) for line in later.open()]
    rows[0]["full_set_judgment"] = "maybe"
    later.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(jc.JudgmentChangesError, match="here arm final draws 0 and 1: unparseable"):
        jc.family_readout(synthetic(*MEMBERS["gemma"]), "here")


def test_a_family_of_one_decoder_draw_is_refused(renamed, monkeypatch):
    """The draw-to-draw rates pair two draws of an arm: a family whose roots hold one draw has none to pair."""
    opened = jc.ta.open_roots

    def one_draw(*args, **kwargs):
        roots = opened(*args, **kwargs)
        for root in roots.values():
            root.payload["n_decoder_draws"] = 1
        return roots

    monkeypatch.setattr(jc.ta, "open_roots", one_draw)
    with pytest.raises(jc.JudgmentChangesError, match="here: 1 decoder draw; the draw-to-draw rates need two or more"):
        jc.family_readout(synthetic(*MEMBERS["gemma"]), "here")


@pytest.mark.parametrize(("argv", "message"), [
    (["--family", "gemma", "--population", POP, "--golden", "g.json", "--paper", "gemma"],
     "--paper draw a golden's panels"),
    (["--family", "gemma", "--golden", "g.json"], "a build takes --family (one or more), --population and --golden"),
    (["--family", "gemma", "--population", "pop-XYZ", "--golden", "g.json"],
     "population 'pop-XYZ' is not pop-<first 8 hex"),
])
def test_a_build_is_refused_its_render_flags_a_missing_flag_and_a_bad_population(renamed, capsys, monkeypatch, argv,
                                                                                  message):
    monkeypatch.chdir(renamed)
    code, err = run(argv, capsys)
    assert code == 2 and message in err


def test_a_build_never_writes_into_the_checkout_s_results_and_never_over_a_golden_without_force(renamed, capsys):
    inside = renamed / "repo" / "results" / "training" / "judgment_changes.json"
    code, err = run(["--family", "gemma", "--population", POP, "--golden", inside], capsys)
    assert code == 2 and "would be among the paper's files (results, figures)" in err and not inside.exists()
    first = build(renamed, capsys, "gemma")
    golden = renamed / "out" / "judgment_changes.json"
    code, err = run(["--family", "gemma", "--population", POP, "--golden", golden], capsys)
    assert code == 2 and "exists already; pass --force" in err
    code, err = run(["--family", "gemma", "--family", "gemma", "--population", POP, "--golden", golden, "--force"],
                    capsys)
    assert code == 0 and json.loads(golden.read_text()) == first


@pytest.fixture
def golden_path(renamed, capsys) -> Path:
    build(renamed, capsys)
    return renamed / "out" / "judgment_changes.json"


@pytest.mark.parametrize("paper", sorted(MEMBERS))
def test_a_render_draws_each_family_s_two_panels(golden_path, capsys, paper):
    out = golden_path.parent
    code, err = run(["--from_golden", golden_path, "--paper", paper, "--figure-changes", out / f"{paper}_changes.pdf",
                     "--figure-counts", out / f"{paper}_counts.png", "--dpi", "40"], capsys)
    assert code == 0, err
    assert (out / f"{paper}_changes.pdf").stat().st_size > 0 and (out / f"{paper}_counts.png").stat().st_size > 0
    code, err = run(["--from_golden", golden_path, "--paper", paper, "--figure-counts", out / "alone.pdf"], capsys)
    assert code == 0 and (out / "alone.pdf").stat().st_size > 0


def test_a_render_is_refused_build_flags_missing_outputs_and_what_is_no_such_golden(golden_path, capsys):
    out = golden_path.parent
    figure = ["--figure-changes", out / "x.pdf"]
    other = out / "other.json"
    other.write_text(json.dumps({"source": "training_family", "schema_version": 1}))
    broken = out / "broken.json"
    broken.write_text("not json")
    for argv, message in (
        (["--paper", "gemma", *figure, "--population", POP], "do not also pass --population"),
        (["--paper", "gemma"], "pass --paper and --figure-changes or --figure-counts"),
        ([*figure], "pass --paper and --figure-changes or --figure-counts"),
    ):
        code, err = run(["--from_golden", golden_path, *argv], capsys)
        assert code == 2 and message in err, argv
    for source, message in ((other, "is no judgment-changes golden"), (broken, "Expecting value"),
                            (out / "absent.json", "No such file")):
        code, err = run(["--from_golden", source, "--paper", "gemma", *figure], capsys)
        assert code == 2 and message in err, source
    golden = json.loads(golden_path.read_text())
    del golden["families"]["qwen"]
    golden_path.write_text(json.dumps(golden))
    code, err = run(["--from_golden", golden_path, "--paper", "qwen", *figure], capsys)
    assert code == 2 and "holds no family 'qwen' (it holds ['gemma'])" in err
    assert not (out / "x.pdf").exists()


def test_the_panels_draw_the_golden_s_values_under_the_arms_display_labels(golden_path):
    pytest.importorskip("matplotlib", reason="needs the viz group")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_hex

    from ruleforge.experiments import style
    from ruleforge.experiments.training.judgment_changes_figure import arm_names, build_figure, panel_values

    golden = json.loads(golden_path.read_text())
    assert arm_names(golden, "gemma") == ("Base Gemma", "Trained Gemma")  # the labels the panels draw
    assert panel_values(golden, "gemma", "changes") == [
        {"label": "Individual-rule judgments", "n": 24, "rate": 0.0}, {"label": "Full-ruleset judgments", "n": 12,
                                                                      "rate": 1.0}]
    assert panel_values(golden, "qwen", "counts") == [
        {"label": "Individual-rule judgments", "yes": 11, "unsure": 0, "no": 13, "n": 24},
        {"label": "Full-ruleset judgments", "yes": 11, "unsure": 0, "no": 1, "n": 12}]
    with pytest.raises(ValueError, match="unknown panel 'flips'"):
        panel_values(golden, "gemma", "flips")
    bold = ("bold", style.VALUE_LABEL["fontsize"], style.VALUE_LABEL["color"])

    changes = build_figure(golden, "gemma", "changes")
    axes = changes.axes[0]
    assert [patch.get_height() for patch in axes.patches] == [0.0, 1.0]
    assert [text.get_text() for text in axes.texts] == ["0.0%", "100.0%"]
    assert [text.get_text() for text in axes.get_xticklabels()] == [
        "Individual-rule judgments\n(24 judgments)", "Full-ruleset judgments\n(12 judgments)"]
    assert axes.get_ylabel() == "Base-to-GRPO change rate" and axes.get_ylim() == (0.0, 1.0)
    assert [text.get_text() for text in axes.get_legend().get_texts()] == ["Base Gemma → Trained Gemma"]
    assert {(t.get_fontweight(), t.get_fontsize(), to_hex(t.get_color()).upper()) for t in axes.texts} == {bold}
    plt.close(changes)

    counts = build_figure(golden, "gemma", "counts")
    axes = counts.axes[0]
    # yes, unsure, no for each kind: bars from 1 to their counts, a zero count no bar, its label at the floor
    assert [patch.get_height() for patch in axes.patches] == [10, 11, 0, 0, 12, 0]
    assert [text.get_text() for text in axes.texts] == ["11", "12", "0", "0", "13", "0"]
    assert [text.get_position()[1] for text in axes.texts][2] == pytest.approx(1.18)
    assert axes.get_yscale() == "log" and axes.get_ylim() == pytest.approx((1, 100_000))
    assert axes.get_ylabel() == "Judgment count (log scale)"
    assert [text.get_text() for text in axes.get_xticklabels()] == [
        "Individual-rule judgments\n(n = 24)", "Full-ruleset judgments\n(n = 12)"]
    legend = axes.get_legend()
    assert legend.get_title().get_text() == "Trained Gemma"
    assert [text.get_text() for text in legend.get_texts()] == ["Yes", "Unsure", "No"]
    assert {(t.get_fontweight(), t.get_fontsize(), to_hex(t.get_color()).upper()) for t in axes.texts} == {bold}
    plt.close(counts)
