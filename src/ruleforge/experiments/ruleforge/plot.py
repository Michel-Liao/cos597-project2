from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ruleforge.experiments.ruleforge.comparison import DATA_VERSION as CAMPAIGN_DATA_VERSION, TRANSITION_METHOD
from ruleforge.evaluate.stack import recorded_mismatch_refusal

from ruleforge.experiments import style as theme


#: Display names of the golden's labels; a label not listed is drawn as given.
DISPLAY_LABELS = {
    "Seed 5 (winner)": "Revised ruleset 1",
    "Seed 9 (runner-up)": "Revised ruleset 2",
}

#: (fill, edge, hatch) per bar position: initial, winner, runner-up.
BAR_STYLE = (
    (theme.PASTEL_BLUE, theme.DARK_BLUE, ""),
    (theme.PASTEL_CORAL, theme.DARK_CORAL, "//"),
    (theme.PASTEL_GREEN, theme.DARK_GREEN, ".."),
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Draw the RuleForge comparison panels from a campaign golden.")
    parser.add_argument("--from_golden", type=Path, required=True, help="The golden payload to draw.")
    parser.add_argument("--figure_a", type=Path, default=None, help="Draw panel A here.")
    parser.add_argument("--figure_b", type=Path, default=None, help="Draw panel B here.")
    parser.add_argument(
        "--dpi",
        type=int,
        default=None,
        help="Raster resolution for a .png panel (the committed PNG "
        "siblings use 200); vector formats ignore it.",
    )
    parser.add_argument(
        "--allow-stack-mismatch",
        action="store_true",
        help="draw a campaign golden built from estimates that report "
        "inference-stack mismatches (provenance.stack_mismatches)",
    )
    args = parser.parse_args(argv)

    stats = json.loads(args.from_golden.read_text(encoding="utf-8"))
    version = stats.get("data_version")
    if version != CAMPAIGN_DATA_VERSION:
        parser.error(
            f"{args.from_golden} has data_version {version!r}, expected "
            f"{CAMPAIGN_DATA_VERSION}; regenerate it from its producer"
        )
    refusal = recorded_mismatch_refusal(stats.get("provenance") or {}, str(args.from_golden))
    if refusal is not None and not args.allow_stack_mismatch:
        parser.error(refusal)
    for panel, out_path in (("a", args.figure_a), ("b", args.figure_b)):
        if out_path:
            draw(stats, out_path, panel, dpi=args.dpi, allow_stack_mismatch=args.allow_stack_mismatch)
            print(f"wrote {out_path}")


def build_figure(stats: dict, panel: str, *, allow_stack_mismatch: bool = False):
    """Return one panel (``"a"`` or ``"b"``) from its golden, alone; stack mismatches are refused unless
    ``allow_stack_mismatch``."""
    if panel not in {"a", "b"}:
        raise ValueError(f"unknown RuleForge panel: {panel!r}")
    refusal = recorded_mismatch_refusal(stats.get("provenance") or {}, "the RuleForge golden")
    if refusal is not None and not allow_stack_mismatch:
        raise ValueError(refusal)
    if (
        stats.get("transition_method") != TRANSITION_METHOD
        or stats.get("transition_units") != "share"
        or not stats.get("provenance", {}).get("complete")
    ):
        raise ValueError("campaign figures require complete expected-share provenance")
    labels = stats["labels"]
    if len(labels) < 2:
        raise ValueError("The RuleForge comparison requires an initial and at least one revision")
    # Imported here so the module imports without the viz group.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    with matplotlib.rc_context(theme.SOFT_STYLE):
        # Both panels are laid out side by side, then the one not asked for is removed and the other resized.
        fig, (ax_a, ax_b) = plt.subplots(
            1,
            2,
            figsize=(10.8, 4.0),
            gridspec_kw={"width_ratios": (1.08, 1.0)},
        )
        theme.style_soft_axes(ax_a)
        theme.style_soft_axes(ax_b)

        # Panel A: marginal rates and their shared-resample bootstrap CIs.
        for index, label in enumerate(labels):
            entry = stats["rulesets"][label]
            mean = entry["mean"]
            fill, edge, hatch = BAR_STYLE[index % len(BAR_STYLE)]
            ax_a.bar(
                [index],
                [mean],
                0.62,
                yerr=[[mean - entry["ci_low"]], [entry["ci_high"] - mean]],
                capsize=3,
                color=fill,
                edgecolor=edge,
                hatch=hatch,
                linewidth=0.9,
                error_kw={"linewidth": 0.9, "color": theme.TICK_COLOR},
            )
            ax_a.annotate(
                f"{mean:.3f}",
                (index, entry["ci_high"] + 0.015),
                ha="center",
                va="bottom",
                **theme.VALUE_LABEL,
            )
        ax_a.set_xticks(range(len(labels)))
        ax_a.set_xticklabels([DISPLAY_LABELS.get(label, label) for label in labels])
        ax_a.set_ylabel("Inconsistency rate")
        ax_a.set_ylim(0, 1)

        # Panel B: expected shares. Fixed extends left; regressed extends right.
        revisions = labels[1:]
        transitions = [
            stats["paired_transitions"][f"{label} - {labels[0]}"] for label in revisions
        ]
        y_positions = np.arange(len(revisions), dtype=float)
        fixed_rates = np.array([row["fixed"] for row in transitions])
        regressed_rates = np.array([row["regressed"] for row in transitions])
        ax_b.barh(
            y_positions,
            -fixed_rates,
            height=0.48,
            color=theme.PASTEL_GREEN,
            edgecolor=theme.DARK_GREEN,
            linewidth=1.0,
            zorder=3,
        )
        ax_b.barh(
            y_positions,
            regressed_rates,
            height=0.48,
            color=theme.PASTEL_CORAL,
            edgecolor=theme.DARK_CORAL,
            linewidth=1.0,
            zorder=3,
        )
        for y, fixed_rate, regressed_rate in zip(y_positions, fixed_rates, regressed_rates, strict=True):
            ax_b.text(
                -fixed_rate / 2,
                y,
                f"{fixed_rate:.1%}",
                ha="center",
                va="center",
                fontsize=8.5,
                fontweight="bold",
                color=theme.LABEL_COLOR,
            )
            ax_b.text(
                regressed_rate + 0.008,
                y,
                f"{regressed_rate:.1%}",
                ha="left",
                va="center",
                fontsize=8.5,
                fontweight="bold",
                color=theme.LABEL_COLOR,
            )
        ax_b.axvline(0, color=theme.SPINE_COLOR, linewidth=1.0, zorder=2)
        limit = max(float(fixed_rates.max()), float(regressed_rates.max())) + 0.075
        ax_b.set_xlim(-limit, limit)
        ax_b.set_ylim(len(revisions) - 0.5, -0.82)
        ax_b.set_yticks(y_positions)
        ax_b.set_yticklabels([DISPLAY_LABELS.get(label, label) for label in revisions])
        ax_b.xaxis.set_major_formatter(
            FuncFormatter(lambda value, _position: f"{abs(value):.0%}")
        )
        ax_b.grid(False)
        ax_b.grid(axis="x", color=theme.GRID_COLOR, linewidth=1.0, linestyle="-")
        ax_b.set_axisbelow(True)
        ax_b.set_xlabel("Expected share per draw")
        ax_b.text(
            0.02,
            0.98,
            "Fixed\n(inconsistent → consistent)",
            transform=ax_b.transAxes,
            ha="left",
            va="top",
            fontsize=8.2,
            color=theme.DARK_GREEN,
            fontweight="bold",
        )
        ax_b.text(
            0.98,
            0.98,
            "Regressed\n(consistent → inconsistent)",
            transform=ax_b.transAxes,
            ha="right",
            va="top",
            fontsize=8.2,
            color=theme.DARK_CORAL,
            fontweight="bold",
        )
        if panel == "a":
            ax_b.remove()
            fig.set_size_inches(5.5, 4.0)
            ax_a.set_position([0.14, 0.18, 0.83, 0.74])
        else:
            ax_a.remove()
            fig.set_size_inches(5.5, 4.0)
            ax_b.set_position([0.20, 0.18, 0.77, 0.74])
    return fig


def draw(
    stats: dict,
    out_path: Path,
    panel: str,
    dpi: int | None = None,
    allow_stack_mismatch: bool = False,
) -> None:
    """Draw one panel (``"a"`` or ``"b"``) from its golden to ``out_path``."""
    import matplotlib.pyplot as plt

    fig = build_figure(stats, panel=panel, allow_stack_mismatch=allow_stack_mismatch)
    theme.save_soft_figure(fig, out_path, dpi=dpi)
    plt.close(fig)


if __name__ == "__main__":
    main()
