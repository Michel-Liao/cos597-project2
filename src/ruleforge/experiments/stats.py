from __future__ import annotations

import numpy as np
from scipy.stats import binomtest, norm, wilcoxon

DEFAULT_ALPHA = 0.05


def mcnemar_counts(
    base: np.ndarray,
    tuned: np.ndarray,
) -> tuple[int, int]:
    """Return the discordant pair counts ``(b, c)`` of two aligned 0/1 error arrays (1 = inconsistent): ``b`` where
    only the base erred, ``c`` where only the trained model did."""
    base = np.asarray(base)
    tuned = np.asarray(tuned)
    if base.shape != tuned.shape:
        raise ValueError(f"arrays must be aligned, got {base.shape} vs {tuned.shape}")
    if not np.all(np.isin(base, (0, 1))) or not np.all(np.isin(tuned, (0, 1))):
        raise ValueError("mcnemar_counts requires binary 0/1 error indicators")
    return (
        int(np.sum((base == 1) & (tuned == 0))),
        int(np.sum((base == 0) & (tuned == 1))),
    )


def exact_mcnemar_p(b: int, c: int) -> float:
    """Return the two-sided exact McNemar p-value for discordant counts; 1.0 when there are none."""
    if b < 0 or c < 0:
        raise ValueError(f"counts must be non-negative, got b={b}, c={c}")
    total = b + c
    if total == 0:
        return 1.0
    return float(binomtest(min(b, c), total, 0.5, alternative="two-sided").pvalue)


def wilcoxon_p(diffs: np.ndarray) -> float:
    """Return the two-sided Wilcoxon signed-rank p-value of paired differences; 1.0 when all are zero."""
    diffs = np.asarray(diffs, dtype=float)
    if diffs.size == 0:
        raise ValueError("no paired differences; nothing to test")
    if not np.any(diffs != 0.0):
        return 1.0
    return float(wilcoxon(diffs, alternative="two-sided").pvalue)


def analytic_power(
    n: int,
    p_disc: float,
    delta: float,
    alpha: float = DEFAULT_ALPHA,
) -> float:
    """Return the normal-approximation McNemar power to detect a marginal-rate difference ``delta`` with ``n`` pairs
    of which a proportion ``p_disc`` is discordant."""
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if p_disc > 1.0:
        raise ValueError(f"p_disc is a proportion, got {p_disc}")
    magnitude = abs(delta)
    if p_disc <= 0 or n <= 0:
        return 0.0
    # (b - c)/n cannot exceed (b + c)/n.
    if magnitude > p_disc:
        raise ValueError(
            f"|delta|={magnitude} exceeds p_disc={p_disc}; the marginal "
            "difference cannot be larger than the discordance rate"
        )
    denominator = np.sqrt(max(p_disc - magnitude * magnitude, 1e-12))
    z = (
        magnitude * np.sqrt(n) - norm.ppf(1 - alpha / 2) * np.sqrt(p_disc)
    ) / denominator
    return float(norm.cdf(z))


def mcnemar_mde(
    n: int,
    p_disc: float,
    target: float,
    dmax: float = 0.30,
    step: float = 0.0025,
) -> float:
    """Return the smallest ``|delta|`` that reaches ``target`` power (a grid scan, linearly interpolated), or NaN when
    none below ``dmax`` does."""
    if p_disc <= 0 or n <= 0:
        return float("nan")
    dmax = min(dmax, p_disc)
    grid = np.arange(0.0, dmax + step, step)
    # Scan [0, dmax] inclusive: arange may overshoot an off-lattice dmax, and dropping the overshoot alone would lose
    # the top slice of the feasible region.
    grid = np.unique(np.append(grid[grid < dmax], dmax))
    powers = np.array([analytic_power(n, p_disc, d) for d in grid])
    reached = np.where(powers >= target)[0]
    if reached.size == 0:
        return float("nan")

    index = int(reached[0])
    if index == 0:
        return 0.0
    x0, x1 = grid[index - 1], grid[index]
    y0, y1 = powers[index - 1], powers[index]
    return float(x0 + (target - y0) * (x1 - x0) / (y1 - y0))
