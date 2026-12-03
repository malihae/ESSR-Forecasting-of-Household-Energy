import numpy as np
import pandas as pd
import pytest

from src.monte_carlo import (
    histogram,
    inverse_cdf,
    nearest_positive_definite,
    norm_cdf,
    simulate,
    spearman_matrix,
    summarize,
)

LEVELS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]


def _quantiles(horizon=12, level=100.0, spread=0.35):
    steps = np.arange(1, horizon + 1)[:, None]
    levels = np.asarray(LEVELS)[None, :]
    return level * (1.0 + spread * (levels - 0.5)) * (1.0 + 0.1 * (steps - 6) / 6)


def _corr(value=0.4):
    matrix = np.full((3, 3), value)
    np.fill_diagonal(matrix, 1.0)
    return matrix


def test_inverse_cdf_is_monotone_and_non_negative():
    values = [10, 12, 20, 30, 40, 50, 60, 70, 80, 90, 95]
    x, y = inverse_cdf(LEVELS, values)
    assert np.all(np.diff(x) > 0)
    assert np.all(np.diff(y) >= -1e-9)
    assert y.min() >= 0
    # The median is reproduced exactly and the tails stay ordered.
    assert np.interp(0.5, x, y) == pytest.approx(50)


def test_inverse_cdf_rejects_bad_levels():
    with pytest.raises(ValueError):
        inverse_cdf([0.5, 0.4], [10, 20])


def test_spearman_recovers_strong_positive_dependence():
    rng = np.random.default_rng(7)
    base = rng.normal(size=200)
    samples = np.column_stack([base, 2 * base + rng.normal(scale=0.1, size=200), rng.normal(size=200)])
    corr = spearman_matrix(samples)
    assert corr.shape == (3, 3)
    assert np.allclose(np.diag(corr), 1.0)
    assert corr[0, 1] > 0.9
    assert abs(corr[0, 2]) < 0.3
    assert np.all(np.linalg.eigvalsh(corr) > 0)


def test_nearest_positive_definite_repairs_an_indefinite_matrix():
    bad = np.array([[1.0, 0.99, -0.99], [0.99, 1.0, 0.99], [-0.99, 0.99, 1.0]])
    assert np.linalg.eigvalsh(bad).min() < 0
    fixed = nearest_positive_definite(bad)
    assert np.linalg.eigvalsh(fixed).min() > 0
    assert np.allclose(np.diag(fixed), 1.0)
    assert np.allclose(fixed, fixed.T)


def test_norm_cdf_matches_reference_values():
    assert norm_cdf(0.0) == pytest.approx(0.5)
    assert norm_cdf(1.959963984540054) == pytest.approx(0.975, abs=1e-6)
    assert norm_cdf(-1.0) == pytest.approx(0.158655, abs=1e-5)


def test_simulation_shapes_ordering_and_bounds():
    monthly, annual = simulate(
        _quantiles(), _quantiles(level=200), _quantiles(level=80), _corr(), LEVELS, scenarios=2000, seed=1
    )
    assert monthly.shape == (2000, 12)
    assert annual.shape == (2000,)
    assert np.isfinite(annual).all()
    assert annual.min() >= 0
    assert np.percentile(annual, 50) == pytest.approx((100 / 280), rel=0.2)
    q10, q50, q90 = np.nanpercentile(monthly, [10, 50, 90], axis=0)
    assert np.all(q10 <= q50 + 1e-9) and np.all(q50 <= q90 + 1e-9)


def test_same_seed_is_reproducible():
    args = (_quantiles(), _quantiles(level=200), _quantiles(level=80), _corr(), LEVELS)
    first = simulate(*args, scenarios=500, seed=11)[1]
    second = simulate(*args, scenarios=500, seed=11)[1]
    third = simulate(*args, scenarios=500, seed=12)[1]
    assert np.array_equal(first, second)
    assert not np.array_equal(first, third)


def test_correlation_shapes_annual_dispersion():
    # Solar and demand that move together cancel out in the ratio, so positive
    # dependence narrows the annual distribution and negative dependence widens it.
    negative = simulate(_quantiles(), _quantiles(level=200), _quantiles(level=80), _corr(-0.8), LEVELS, 3000, 3)[1]
    independent = simulate(_quantiles(), _quantiles(level=200), _quantiles(level=80), _corr(0.0), LEVELS, 3000, 3)[1]
    positive = simulate(_quantiles(), _quantiles(level=200), _quantiles(level=80), _corr(0.8), LEVELS, 3000, 3)[1]
    assert negative.std() > independent.std() > positive.std()


def test_scenario_quality_controls():
    with pytest.raises(ValueError):
        simulate(_quantiles(), _quantiles(level=200), _quantiles(level=80), _corr(), LEVELS, scenarios=10)
    with pytest.raises(ValueError):
        simulate(_quantiles()[:, :5], _quantiles(level=200), _quantiles(level=80), _corr(), LEVELS, scenarios=500)


def test_summary_and_threshold_probability():
    monthly, annual = simulate(_quantiles(), _quantiles(level=200), _quantiles(level=80), _corr(), LEVELS, 4000, 5)
    summary = summarize(monthly, annual, threshold=0.35)
    assert summary["p05"] <= summary["p10"] <= summary["p50"] <= summary["p90"] <= summary["p95"]
    assert 0.0 <= summary["prob_meet"] <= 1.0
    assert summary["prob_meet"] == pytest.approx(float(np.mean(annual >= 0.35)), abs=1e-6)
    assert len(summary["monthly_q50"]) == 12
    edges = summary["hist"]["edges"]
    assert len(edges) == len(summary["hist"]["counts"]) + 1
    assert edges[0] == 0 and edges[-1] >= 1


def test_zero_demand_months_are_nan_not_infinite():
    monthly, annual = simulate(
        np.zeros((12, len(LEVELS))), np.zeros((12, len(LEVELS))), np.zeros((12, len(LEVELS))),
        _corr(), LEVELS, scenarios=300, seed=2,
    )
    assert np.isnan(monthly).all()
    assert np.isnan(annual).all()
    with pytest.raises(ValueError):
        summarize(monthly, annual)


def test_histogram_handles_empty_input():
    assert histogram(np.array([np.nan])) == {"edges": [], "counts": []}


def test_simulate_household_wrapper_reads_columns():
    from src.monte_carlo import simulate_household

    rows = []
    for variable, level in (("pv", 100), ("elec", 200), ("gas", 80)):
        for step in range(1, 13):
            row = {"variable": variable, "step": step}
            row.update({f"q{int(round(q * 100)):02d}": level for q in LEVELS})
            rows.append(row)
    train = pd.DataFrame(np.random.default_rng(0).uniform(50, 150, size=(24, 3)), columns=["pv", "elec", "gas"])
    monthly, annual = simulate_household(pd.DataFrame(rows), train, LEVELS, scenarios=400, seed=9)
    assert monthly.shape == (400, 12)
    assert annual.mean() == pytest.approx(100 / 280, rel=0.1)
