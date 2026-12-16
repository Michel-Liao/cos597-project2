from __future__ import annotations

import argparse
import itertools
import json
import logging
from pathlib import Path
from typing import Any, Mapping, Sequence

from ruleforge.core.artifacts import write_text_atomically
from ruleforge.core.errors import ArtifactRootError
from ruleforge.core.paths import repository_root
from ruleforge.evaluate.estimates import estimates_source
from ruleforge.evaluate.report import TRANSITION_LABELS, ScoringError, judgment_transitions
from ruleforge.experiments.goldens import read_json_golden
from ruleforge.experiments.training.paper_families import PAPER_OUTPUTS, PaperFamily
from ruleforge.experiments.prompt_ablation import arms as ta
from ruleforge.experiments.paper_outputs import paper_paths

logger = logging.getLogger(__name__)

SOURCE = "judgment_changes"
SCHEMA_VERSION = 1
#: The decoder draw the panels read from each arm.
DRAW = 0
#: The two kinds of judgment, by their ``judgment_transitions`` key, with the panels' names for them.
COMPARISONS = (("per_rule", "Individual-rule judgments"), ("full_set", "Full-ruleset judgments"))
DEFINITION = (
    f"Decoder draw {DRAW} of each arm, as its accepted bundle outcomes hold it. Change rate: the share of paired "
    "judgments whose label differs between the base arm and the trained arm (ruleforge.evaluate.report."
    "judgment_transitions, rows the base, columns the trained): individual-rule judgments paired by scenario and "
    "rule, full-ruleset judgments by scenario, over the pairs whose two labels are both valid (yes, unsure or no; "
    "every pair, since an accepted bundle holds no other label). Counts: the trained arm's labels at the same draw. "
    "Each arm's draw is its own temperature-1 sample, so a change rate holds the decoder's sampling variation beside "
    "the training's. Draw to draw: each arm's change rate between two of its own draws, paired and counted alike, "
    "for every pair of its draws, pooled over the pairs (each pair of draws holds the same n, so the pooled rate is "
    "their mean), with the lowest and the highest pair's rate: the change sampling alone gives."
)
#: The checkout's directories a build never writes its golden into (the golden updater installs it).
PAPER_DIRS = ("results", "figures")
#: Refusals a build turns into usage errors.
REFUSALS = (ValueError, ArtifactRootError)
#: Argparse names of the flags only a render takes, and only a build takes.
RENDER_FLAGS = ("paper", "figure_changes", "figure_counts")
BUILD_FLAGS = ("family", "population", "golden", "force")


class JudgmentChangesError(ValueError):
    """A family's arms cannot be read as this golden reads them."""


def _rows(cells: Mapping[tuple[str, int], Mapping[str, Any]], draw: int) -> dict[str, dict[str, Any]]:
    """Return an arm's outcomes at ``draw``, by scenario, in the row shape ``judgment_transitions`` reads."""
    return {
        scenario: {"full_set_judgment": row["full_set_judgment"],
                   "rules": [{"rule_id": rule, "judgment": label} for rule, label in row["rule_judgments"].items()]}
        for (scenario, index), row in cells.items() if index == draw
    }


def _counts(rows: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    """Return an arm's yes, unsure and no counts and their total ``n``, by kind of judgment."""
    labels = {"per_rule": [rule["judgment"] for row in rows.values() for rule in row["rules"]],
              "full_set": [row["full_set_judgment"] for row in rows.values()]}
    return {kind: {**{label: found.count(label) for label in TRANSITION_LABELS}, "n": len(found)}
            for kind, found in labels.items()}


def _changes(base: Mapping[str, Mapping[str, Any]], other: Mapping[str, Mapping[str, Any]],
             where: str) -> dict[str, Any]:
    """Return the transitions of ``base`` against ``other`` with each kind's ``n`` and ``changed``."""
    try:
        transitions = judgment_transitions(base, other)
    except ScoringError as error:
        raise JudgmentChangesError(f"{where}: {error}") from error
    summaries = transitions["summaries"]
    return {"transitions": transitions,
            **{kind: {"n": summaries[kind]["n"], "changed": summaries[kind]["n"] - summaries[kind]["unchanged"]}
               for kind, _ in COMPARISONS}}


def _draw_to_draw(cells: Mapping[tuple[str, int], Mapping[str, Any]], n_draws: int, where: str) -> dict[str, Any]:
    """Return an arm's change rates between every pair of its own draws, pooled per kind with the lowest and highest
    pair."""
    draws = [_rows(cells, draw) for draw in range(n_draws)]
    pairs = []
    for first, second in itertools.combinations(range(n_draws), 2):
        changes = _changes(draws[first], draws[second], f"{where} draws {first} and {second}")
        pairs.append({"draws": [first, second], **{kind: changes[kind] for kind, _ in COMPARISONS}})
    pooled = {}
    for kind, _ in COMPARISONS:
        n, changed = sum(pair[kind]["n"] for pair in pairs), sum(pair[kind]["changed"] for pair in pairs)
        rates = [pair[kind]["changed"] / pair[kind]["n"] for pair in pairs]
        pooled[kind] = {"n": n, "changed": changed, "change_rate": changed / n, "min_change_rate": min(rates),
                        "max_change_rate": max(rates)}
    return {"n_pairs": len(pairs), **pooled, "pairs": pairs}


def family_readout(family: PaperFamily, where: str) -> dict[str, Any]:
    """Return one family's judgment changes, draw-to-draw rates and trained-arm counts at :data:`DRAW`."""
    if len(family.arms) != 2:
        raise JudgmentChangesError(f"{where}: {len(family.arms)} arms; this reads a base arm and one trained arm")
    reference, member = family.arms
    roots = ta.open_roots({arm.root: arm.root for arm in family.arms}, where, allow_incomplete=False,
                          allow_stack_mismatch=False)
    first = roots[reference.root].payload
    n_draws = int(first["n_decoder_draws"])
    if n_draws < 2:
        raise JudgmentChangesError(f"{where}: {n_draws} decoder draw; the draw-to-draw rates need two or more")
    specs, cells = {}, {}
    for arm in family.arms:
        root = roots[arm.root]
        specs[arm.label] = ta.registered_condition(root, arm.condition_id, f"{where} arm {arm.label}")
        cells[arm.label], _ = ta.arm_outcomes(root, specs[arm.label], n_draws, f"{where} arm {arm.label}")
    rows = {label: _rows(arm_cells, DRAW) for label, arm_cells in cells.items()}
    changes = _changes(rows[reference.label], rows[member.label], where)
    draw_to_draw = {label: _draw_to_draw(arm_cells, n_draws, f"{where} arm {label}")
                    for label, arm_cells in cells.items()}
    return {
        "reference": reference.label,
        "member": member.label,
        "labels": {arm.label: family.labels.get(arm.label, arm.label) for arm in family.arms},
        "changes": {kind: {"label": label, **changes[kind], "change_rate": changes[kind]["changed"] / changes[kind]["n"]}
                    for kind, label in COMPARISONS},
        "draw_to_draw": draw_to_draw,
        "member_counts": _counts(rows[member.label]),
        "transitions": changes["transitions"],
        "provenance": {
            "arms": {arm.label: {"root": arm.root, "campaign_id": roots[arm.root].payload["campaign_id"],
                                 "condition_id": specs[arm.label].public_id,
                                 "condition_fingerprint": specs[arm.label].fingerprint,
                                 "prompt_style": specs[arm.label].prompt_style}
                     for arm in family.arms},
            "campaigns": [{**estimates_source(root.payload), "root": uri} for uri, root in roots.items()],
            "scenario_manifest_sha256": first["scenario_manifest_sha256"],
            "n_decoder_draws": n_draws,
        },
    }


def build_golden(names: Sequence[str], population: str) -> dict[str, Any]:
    """Return the golden of the paper families ``names``, each read from its roots renamed for ``population``."""
    return {
        "schema_version": SCHEMA_VERSION,
        "source": SOURCE,
        "definition": DEFINITION,
        "draw": DRAW,
        "population": population,
        "families": {name: family_readout(PAPER_OUTPUTS[name].family.on_population(population), f"family {name}")
                     for name in names},
    }


def read_golden(path: Path) -> dict[str, Any]:
    """Return the golden at ``path``, refusing one this module did not write."""
    golden = read_json_golden(path, "golden", error=JudgmentChangesError)
    if not isinstance(golden, dict) or golden.get("source") != SOURCE or golden.get("schema_version") != SCHEMA_VERSION:
        raise JudgmentChangesError(f"{path} is no judgment-changes golden (source {SOURCE!r}, schema_version "
                                   f"{SCHEMA_VERSION})")
    return golden


def _given(args: argparse.Namespace, names: Sequence[str]) -> list[str]:
    return [f"--{name.replace('_', '-')}" for name in names if getattr(args, name)]


def _build(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    if given := _given(args, RENDER_FLAGS):
        parser.error(f"{', '.join(given)} draw a golden's panels (--from_golden); a build writes the golden")
    if not (args.family and args.population and args.golden):
        parser.error("a build takes --family (one or more), --population and --golden; or pass --from_golden")
    if hits := paper_paths([args.golden], repo_root=repository_root(), dirs=PAPER_DIRS):
        parser.error(f"{hits[0]} would be among the paper's files ({', '.join(PAPER_DIRS)}); write the golden "
                     "elsewhere and copy it over the golden once two rebuilds agree")
    if args.golden.exists() and not args.force:
        parser.error(f"{args.golden} exists already; pass --force to overwrite it")
    try:
        golden = build_golden(list(dict.fromkeys(args.family)), args.population)
    except REFUSALS as error:
        parser.error(str(error))
    args.golden.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomically(args.golden, json.dumps(golden, indent=2, sort_keys=True, allow_nan=False) + "\n")
    logger.info("wrote %s", args.golden)
    return 0


def _render(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    from ruleforge.experiments.training.judgment_changes_figure import draw

    if given := _given(args, BUILD_FLAGS):
        parser.error(f"--from_golden draws an installed golden's panels; do not also pass {', '.join(given)}")
    figures = {panel: path for panel, path in (("changes", args.figure_changes), ("counts", args.figure_counts))
               if path is not None}
    if not (args.paper and figures):
        parser.error("--from_golden draws one family's panels: pass --paper and --figure-changes or --figure-counts")
    try:
        golden = read_golden(args.from_golden)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.paper not in golden["families"]:
        parser.error(f"{args.from_golden} holds no family {args.paper!r} (it holds {sorted(golden['families'])})")
    for panel, path in figures.items():
        draw(golden, args.paper, panel, path, dpi=args.dpi)
        logger.info("wrote %s", path)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the judgment-changes golden of the training families, or draw its panels.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", action="append", choices=sorted(PAPER_OUTPUTS),
                        help="a paper family to read (repeatable; paper_families.PAPER_OUTPUTS)")
    parser.add_argument("--population", metavar="POP",
                        help="pop-<first 8 hex of the population's scenario manifest>: the families' roots renamed for it")
    parser.add_argument("--golden", type=Path, help="where a build writes the golden (outside results/ and figures/)")
    parser.add_argument("--force", action="store_true", help="overwrite an earlier build's golden")
    parser.add_argument("--from_golden", type=Path, default=None, help="draw a family's panels from an installed golden")
    parser.add_argument("--paper", choices=sorted(PAPER_OUTPUTS), help="--from_golden: the family whose panels to draw")
    parser.add_argument("--figure-changes", type=Path, default=None, help="--from_golden: where to draw the changes")
    parser.add_argument("--figure-counts", type=Path, default=None, help="--from_golden: where to draw the counts")
    parser.add_argument("--dpi", type=int, default=200, help="raster resolution of a .png panel (default: %(default)s)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    return _render(parser, args) if args.from_golden is not None else _build(parser, args)


if __name__ == "__main__":
    raise SystemExit(main())
