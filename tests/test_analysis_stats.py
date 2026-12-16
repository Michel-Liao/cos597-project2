from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import binomtest

from ruleforge.evaluate.bootstrap import (
    percentile_bounds,
    bootstrap_ci,
    paired_bootstrap_diff_ci,
    two_way_bootstrap_ci,
)
from ruleforge.experiments.stats import (
    analytic_power,
    exact_mcnemar_p,
    mcnemar_counts,
    mcnemar_mde,
    wilcoxon_p,
)

def test_interval_brackets_the_mean():
    values = np.array([0.0, 1.0] * 50)
    mean, low, high = bootstrap_ci(values, n_resamples=2000, seed=0)
    assert mean == pytest.approx(0.5)
    assert low < mean < high


def test_interval_is_reproducible_for_a_given_seed():
    values = np.random.default_rng(1).random(200)
    assert bootstrap_ci(values, n_resamples=500, seed=7) == bootstrap_ci(
        values, n_resamples=500, seed=7
    )


def test_a_constant_sample_has_a_zero_width_interval():
    mean, low, high = bootstrap_ci(np.full(50, 0.25), n_resamples=200, seed=0)
    assert (mean, low, high) == (0.25, 0.25, 0.25)


def test_a_single_observation_collapses_rather_than_inventing_width():
    assert bootstrap_ci(np.array([0.4])) == (0.4, 0.4, 0.4)


def test_two_observations_are_resampled_not_collapsed():
    """The collapse boundary, pinned at n=2."""
    mean, low, high = bootstrap_ci(np.array([0.0, 1.0]), n_resamples=1000, seed=0)
    assert mean == pytest.approx(0.5)
    assert (low, high) == (0.0, 1.0)


def test_two_paired_observations_are_resampled_not_collapsed():
    mean, low, high = paired_bootstrap_diff_ci(
        np.array([0.0, 1.0]), np.array([1.0, 0.0]), n_resamples=1000, seed=0
    )
    assert mean == pytest.approx(0.0)
    assert (low, high) == (-1.0, 1.0)


def test_a_wider_confidence_level_gives_a_wider_interval():
    values = np.random.default_rng(2).random(100)
    _, low95, high95 = bootstrap_ci(values, n_resamples=4000, ci_level=0.95, seed=3)
    _, low50, high50 = bootstrap_ci(values, n_resamples=4000, ci_level=0.50, seed=3)
    assert (high95 - low95) > (high50 - low50)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"n_resamples": 0}, "n_resamples must be at least"),
        ({"n_resamples": 99}, "n_resamples must be at least"),
        ({"ci_level": 0.0}, r"ci_level must be in \(0, 1\)"),
        ({"ci_level": 1.0}, r"ci_level must be in \(0, 1\)"),
    ],
)
def test_bootstrap_rejects_invalid_parameters(kwargs, message):
    with pytest.raises(ValueError, match=message):
        bootstrap_ci(np.array([1.0, 2.0]), **kwargs)


def test_bootstrap_rejects_an_empty_sample():
    with pytest.raises(ValueError, match="nothing to bootstrap"):
        bootstrap_ci(np.array([]))


def test_bootstrap_rejects_a_two_dimensional_sample():
    with pytest.raises(ValueError, match="one-dimensional"):
        bootstrap_ci(np.zeros((2, 2)))


def test_a_constant_offset_has_a_zero_width_paired_interval():
    base = np.random.default_rng(4).random(100)
    tuned = base - 0.2
    mean, low, high = paired_bootstrap_diff_ci(tuned, base, n_resamples=1000, seed=0)
    assert mean == pytest.approx(-0.2)
    assert low == pytest.approx(-0.2)
    assert high == pytest.approx(-0.2)


def test_pairing_gives_a_tighter_interval_than_ignoring_it():
    rng = np.random.default_rng(5)
    base = rng.random(200)
    tuned = base - 0.1 + rng.normal(0, 0.01, 200)
    _, plow, phigh = paired_bootstrap_diff_ci(tuned, base, n_resamples=2000, seed=0)

    # Unpaired: bootstrap each arm independently and difference the means.
    unpaired = np.random.default_rng(0)
    diffs = [
        tuned[unpaired.integers(0, 200, 200)].mean()
        - base[unpaired.integers(0, 200, 200)].mean()
        for _ in range(2000)
    ]
    ulow, uhigh = np.percentile(diffs, [2.5, 97.5])
    assert (phigh - plow) < (uhigh - ulow)


def test_a_clear_improvement_excludes_zero():
    base = np.ones(200)
    tuned = np.concatenate([np.zeros(150), np.ones(50)])
    _, _, high = paired_bootstrap_diff_ci(tuned, base, n_resamples=2000, seed=0)
    assert high < 0


def test_paired_rejects_misaligned_arrays():
    with pytest.raises(ValueError, match="must be aligned"):
        paired_bootstrap_diff_ci(np.zeros(3), np.zeros(4))


def test_paired_rejects_two_dimensional_input():
    with pytest.raises(ValueError, match="one-dimensional"):
        paired_bootstrap_diff_ci(np.zeros((2, 2)), np.zeros((2, 2)))


def test_paired_rejects_empty_input():
    with pytest.raises(ValueError, match="nothing to bootstrap"):
        paired_bootstrap_diff_ci(np.array([]), np.array([]))


def test_paired_single_pair_collapses():
    assert paired_bootstrap_diff_ci(np.array([1.0]), np.array([0.25])) == (
        0.75,
        0.75,
        0.75,
    )


def test_paired_rejects_invalid_parameters():
    with pytest.raises(ValueError, match="n_resamples must be at least"):
        paired_bootstrap_diff_ci(np.zeros(3), np.zeros(3), n_resamples=-1)


def _crossed(n_scenarios=40, n_seeds=12, noise=0.2, rng_seed=0):
    """A crossed sweep: the same scenarios evaluated under every seed."""
    rng = np.random.default_rng(rng_seed)
    scenario_effects = rng.normal(0, 1, n_scenarios)
    values, seeds, scenarios = [], [], []
    for s in range(n_seeds):
        values.append(scenario_effects + rng.normal(0, noise, n_scenarios))
        seeds.append(np.full(n_scenarios, s))
        scenarios.append(np.arange(n_scenarios))
    return (
        np.concatenate(values),
        np.concatenate(seeds),
        np.concatenate(scenarios),
    )


def test_a_crossed_design_gets_close_to_nominal_coverage():
    hits = 0
    trials = 200
    for trial in range(trials):
        values, seeds, scenarios = _crossed(rng_seed=trial)
        _, low, high = two_way_bootstrap_ci(
            values, seeds, scenarios, n_resamples=300, seed=trial
        )
        hits += low <= 0.0 <= high
    assert 0.88 < hits / trials < 1.0


def test_shared_scenario_variance_widens_the_interval():
    # If scenario effects are shared, ignoring them understates the interval.
    values, seeds, scenarios = _crossed(noise=0.05)
    _, twlow, twhigh = two_way_bootstrap_ci(
        values, seeds, scenarios, n_resamples=1000, seed=0
    )
    _, flow, fhigh = bootstrap_ci(values, n_resamples=1000, seed=0)
    assert (twhigh - twlow) > (fhigh - flow)


def test_the_point_estimate_is_the_pooled_mean():
    values = np.array([0.0, 1.0, 2.0, 3.0])
    seeds = np.array([0, 0, 1, 1])
    scenarios = np.array([0, 1, 0, 1])
    mean, _, _ = two_way_bootstrap_ci(values, seeds, scenarios, n_resamples=200, seed=0)
    assert mean == pytest.approx(1.5)


def test_a_single_seed_or_scenario_collapses():
    values = np.array([1.0, 2.0, 3.0])
    assert two_way_bootstrap_ci(
        values, np.zeros(3), np.arange(3), n_resamples=100
    ) == (2.0, 2.0, 2.0)
    assert two_way_bootstrap_ci(
        values, np.arange(3), np.zeros(3), n_resamples=100
    ) == (2.0, 2.0, 2.0)


def test_two_way_handles_a_ragged_grid():
    # A missing cell just contributes nothing; the run need not be complete.
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    seeds = np.array([0, 0, 1, 1, 1])
    scenarios = np.array([0, 1, 0, 1, 2])
    mean, low, high = two_way_bootstrap_ci(values, seeds, scenarios, n_resamples=300, seed=0)
    assert mean == pytest.approx(3.0)
    assert low <= mean <= high


def test_two_way_rejects_misaligned_inputs():
    with pytest.raises(ValueError, match="must be aligned"):
        two_way_bootstrap_ci(np.zeros(3), np.zeros(3), np.zeros(4))


def test_two_way_rejects_empty_input():
    with pytest.raises(ValueError, match="nothing to bootstrap"):
        two_way_bootstrap_ci(np.array([]), np.array([]), np.array([]))


def test_two_way_rejects_invalid_parameters():
    with pytest.raises(ValueError, match=r"ci_level must be in \(0, 1\)"):
        two_way_bootstrap_ci(
            np.zeros(4), np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1]), ci_level=2.0
        )


def test_discordant_counts_ignore_agreement():
    base = np.array([1, 1, 0, 0, 1, 0])
    tuned = np.array([0, 1, 1, 0, 0, 0])
    # b = base wrong / tuned right (indices 0, 4); c = the reverse (index 2).
    assert mcnemar_counts(base, tuned) == (2, 1)


def test_mcnemar_counts_reject_misaligned_arrays():
    with pytest.raises(ValueError, match="must be aligned"):
        mcnemar_counts(np.zeros(3), np.zeros(2))


def test_mcnemar_counts_reject_graded_penalties():
    with pytest.raises(ValueError, match="binary 0/1"):
        mcnemar_counts(np.array([0, 0.5, 1]), np.array([0, 0, 1]))


@pytest.mark.parametrize("b, c", [(0, 0), (5, 5), (1, 0), (20, 3), (217, 19)])
def test_exact_mcnemar_matches_scipys_binomial_test(b, c):
    expected = (
        1.0
        if b + c == 0
        else binomtest(min(b, c), b + c, 0.5, alternative="two-sided").pvalue
    )
    assert exact_mcnemar_p(b, c) == pytest.approx(expected)


def test_no_discordant_pairs_is_no_evidence():
    assert exact_mcnemar_p(0, 0) == 1.0


def test_symmetric_discordance_is_not_significant():
    assert exact_mcnemar_p(30, 30) == pytest.approx(1.0)


def test_lopsided_discordance_is_significant():
    assert exact_mcnemar_p(217, 19) < 1e-30


def test_mcnemar_is_symmetric_in_its_arguments():
    assert exact_mcnemar_p(12, 3) == exact_mcnemar_p(3, 12)


@pytest.mark.parametrize("b, c", [(-1, 0), (0, -1)])
def test_mcnemar_rejects_negative_counts(b, c):
    with pytest.raises(ValueError, match="non-negative"):
        exact_mcnemar_p(b, c)


def test_all_zero_differences_are_a_result_not_an_error():
    assert wilcoxon_p(np.zeros(10)) == 1.0


def test_no_differences_at_all_is_an_error_not_a_null_result():
    with pytest.raises(ValueError, match="nothing to test"):
        wilcoxon_p(np.array([]))


def test_a_consistent_shift_is_significant():
    assert wilcoxon_p(np.full(30, -1.0) + np.random.default_rng(0).normal(0, 0.01, 30)) < 0.05


def test_power_rises_with_sample_size():
    powers = [analytic_power(n, p_disc=0.3, delta=0.1) for n in (50, 200, 800)]
    assert powers == sorted(powers)


def test_power_rises_with_effect_size():
    powers = [analytic_power(400, p_disc=0.3, delta=d) for d in (0.02, 0.08, 0.2)]
    assert powers == sorted(powers)


def test_power_ignores_the_sign_of_the_effect():
    assert analytic_power(300, 0.3, 0.1) == analytic_power(300, 0.3, -0.1)


@pytest.mark.parametrize("n, p_disc", [(0, 0.3), (100, 0.0), (100, -0.1)])
def test_power_is_zero_when_there_is_nothing_to_detect_on(n, p_disc):
    assert analytic_power(n, p_disc, 0.1) == 0.0


@pytest.mark.parametrize("p_disc, delta", [(0.04, 0.10), (0.02, 0.10), (0.01, 0.5)])
def test_an_effect_larger_than_the_discordance_is_impossible_not_powerful(
    p_disc, delta
):
    with pytest.raises(ValueError, match="exceeds p_disc"):
        analytic_power(478, p_disc=p_disc, delta=delta)


@pytest.mark.parametrize("alpha", [0.0, 1.0, 1.5, -0.1])
def test_power_rejects_an_impossible_alpha(alpha):
    with pytest.raises(ValueError, match=r"alpha must be in \(0, 1\)"):
        analytic_power(478, 0.49, 0.05, alpha=alpha)


def test_power_rejects_a_p_disc_above_one():
    with pytest.raises(ValueError, match="p_disc is a proportion"):
        analytic_power(478, p_disc=1.5, delta=0.1)


def test_the_mde_never_exceeds_the_discordance_rate():
    for p_disc in (0.02, 0.1, 0.49):
        value = mcnemar_mde(478, p_disc, 0.80)
        assert np.isnan(value) or value <= p_disc


def test_mde_reaches_the_requested_power():
    mde = mcnemar_mde(478, p_disc=0.49, target=0.80)
    assert analytic_power(478, 0.49, mde) == pytest.approx(0.80, abs=0.02)


def test_a_small_off_lattice_discordance_rate_does_not_raise():
    """The ordinary "the training barely moved anything" case."""
    value = mcnemar_mde(478, 7 / 478, 0.80)
    assert np.isnan(value) or 0.0 <= value <= 7 / 478
    # And densely: no small discordance count may raise.
    for b_plus_c in range(1, 60):
        value = mcnemar_mde(478, b_plus_c / 478, 0.80)
        assert np.isnan(value) or 0.0 <= value <= b_plus_c / 478


def test_the_scan_reaches_the_top_of_the_feasible_region():
    """NaN must mean unreachable, not unscanned."""
    p_disc = 9 / 478
    value = mcnemar_mde(478, p_disc, 0.80)
    assert not np.isnan(value)
    assert 0.0 < value <= p_disc
    assert analytic_power(478, p_disc, value) == pytest.approx(0.80, abs=0.02)
    assert np.isnan(mcnemar_mde(478, 2 / 478, 0.80))


def test_the_canonical_runs_mde_is_unchanged_by_the_grid_clamp():
    assert mcnemar_mde(478, 236 / 478, 0.80) == pytest.approx(
        0.0898227008489112, abs=1e-12
    )
    assert mcnemar_mde(478, 236 / 478, 0.90) == pytest.approx(
        0.10375816906598444, abs=1e-12
    )


def test_a_larger_sample_detects_a_smaller_effect():
    assert mcnemar_mde(2000, 0.3, 0.80) < mcnemar_mde(200, 0.3, 0.80)


def test_higher_target_power_needs_a_larger_effect():
    assert mcnemar_mde(478, 0.49, 0.90) > mcnemar_mde(478, 0.49, 0.80)


def test_unreachable_power_reports_nan_rather_than_a_bound():
    # An honest "this design could not have detected it".
    assert np.isnan(mcnemar_mde(5, 0.3, 0.99, dmax=0.05))


@pytest.mark.parametrize("n, p_disc", [(0, 0.3), (100, 0.0)])
def test_mde_is_nan_when_there_is_nothing_to_detect_on(n, p_disc):
    assert np.isnan(mcnemar_mde(n, p_disc, 0.8))


def test_mde_is_zero_when_even_no_effect_reaches_the_target():
    assert mcnemar_mde(100_000, 0.5, target=0.01) == 0.0


def test_mde_interpolation_denominator_is_never_zero():
    for n in (50, 478, 5000):
        for p_disc in (0.05, 0.3, 0.7):
            value = mcnemar_mde(n, p_disc, 0.80)
            assert np.isnan(value) or 0.0 <= value <= 0.30


def test_a_disjoint_grid_can_leave_replicates_empty():
    values = np.array([1.0, 2.0])
    _, low, high = two_way_bootstrap_ci(
        values, np.array([0, 1]), np.array([0, 1]), n_resamples=100, seed=0
    )
    assert low == pytest.approx(1.0) and high == pytest.approx(2.0)


def test_the_resample_floor_makes_an_all_empty_grid_unconstructible():
    values = np.array([1.0, 2.0])
    for candidate_seed in range(50):
        mean, low, high = two_way_bootstrap_ci(
            values,
            np.array([0, 1]),
            np.array([0, 1]),
            n_resamples=100,
            seed=candidate_seed,
        )
        assert low <= mean <= high


@pytest.mark.frozen
def test_bootstrap_ci_matches_its_frozen_value():
    values = np.array([0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0])
    assert bootstrap_ci(values, n_resamples=1000, seed=7) == (0.6, 0.3, 0.9)


@pytest.mark.frozen
def test_paired_bootstrap_matches_its_frozen_value():
    a = np.array([1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0])
    b = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0])
    mean, low, high = paired_bootstrap_diff_ci(a, b, n_resamples=1000, seed=7)
    assert mean == pytest.approx(-0.1)
    assert (low, high) == (-0.5, pytest.approx(0.3))


@pytest.mark.frozen
def test_two_way_bootstrap_matches_its_frozen_value():
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    seeds = np.array([0, 0, 0, 1, 1, 1])
    scenarios = np.array([0, 1, 2, 0, 1, 2])
    mean, low, high = two_way_bootstrap_ci(
        values, seeds, scenarios, n_resamples=500, seed=3
    )
    assert mean == 3.5
    assert low == pytest.approx(1.3333333333333333)
    assert high == pytest.approx(5.666666666666667)


@pytest.mark.parametrize(
    "ci_level, expected",
    [(0.95, (2.5, 97.5)), (0.80, (10.0, 90.0)), (0.50, (25.0, 75.0))],
)
def test_the_percentile_convention_is_two_sided_and_symmetric(ci_level, expected):
    bounds = percentile_bounds(np.arange(101.0), ci_level)
    assert bounds == pytest.approx(expected)


def test_a_single_resample_is_not_a_confidence_interval():
    with pytest.raises(ValueError, match="n_resamples must be at least"):
        bootstrap_ci(np.array([0.0, 1.0]), n_resamples=1)


@pytest.mark.frozen
@pytest.mark.parametrize(
    "n, p_disc, delta, expected",
    [(478, 0.49, 0.05, 0.3448264912732383), (100, 0.30, 0.10, 0.4457064165786786)],
)
def test_analytic_power_matches_its_frozen_value(n, p_disc, delta, expected):
    assert analytic_power(n, p_disc, delta) == pytest.approx(expected, abs=1e-12)


@pytest.mark.frozen
def test_the_mde_matches_its_frozen_value():
    assert mcnemar_mde(478, 0.49, 0.80) == pytest.approx(0.08949120898922368, abs=1e-12)
