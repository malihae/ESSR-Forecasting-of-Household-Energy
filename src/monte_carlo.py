"""Gaussian-copula Monte Carlo of the energy self-sufficiency ratio.

Implements the simulation described in the paper's methodology section
(Eq. 1-4):

1. Draw correlated standard normals with a Gaussian copula whose correlation
   matrix is the Spearman rank correlation of the three training series.
2. Map each normal through the standard normal CDF to a uniform draw.
3. Map each uniform through the inverse of the quantile forecast for that
   month and variable.
4. Form monthly and annual ratios PV / (electricity + gas).

Only numpy lives here. The API imports this module directly, so the deployed
function does not need pandas or scipy.
"""

from __future__ import annotations

import math

import numpy as np

# pandas is only used by the offline convenience wrapper below, and is imported
# inside it so the deployed API needs nothing beyond numpy.
TARGETS = ("pv", "elec", "gas")
SQRT2 = math.sqrt(2.0)


def norm_cdf(z):
    """Standard normal CDF without scipy.

    Abramowitz & Stegun 26.2.17, maximum absolute error 1.5e-7. Vectorised,
    which matters: a 5,000-scenario, 12-month run evaluates it 180,000 times.
    """
    z = np.asarray(z, dtype=float)
    x = np.abs(z) / SQRT2
    t = 1.0 / (1.0 + 0.3275911 * x)
    poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t
    erf = 1.0 - poly * np.exp(-x * x)
    return 0.5 * (1.0 + np.sign(z) * erf)


def _rank_average(values: np.ndarray) -> np.ndarray:
    """Ranks with ties averaged, the input to Spearman's rho."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(len(values), dtype=float)

    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1) + 1.0
        start = end
    return ranks


def spearman_matrix(samples: np.ndarray) -> np.ndarray:
    """Spearman rank correlation of an (n_months, n_variables) array."""
    samples = np.asarray(samples, dtype=float)
    if samples.ndim != 2 or samples.shape[0] < 3:
        raise ValueError("need a 2-D array with at least three rows")

    ranked = np.column_stack([_rank_average(samples[:, j]) for j in range(samples.shape[1])])
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.corrcoef(ranked, rowvar=False)
    corr = np.nan_to_num(np.atleast_2d(corr), nan=0.0, posinf=0.0, neginf=0.0)
    corr = np.clip((corr + corr.T) / 2.0, -0.999, 0.999)
    np.fill_diagonal(corr, 1.0)
    return nearest_positive_definite(corr)


def nearest_positive_definite(corr: np.ndarray, floor: float = 1e-6) -> np.ndarray:
    """Project a symmetric matrix onto the positive-definite cone.

    Sample rank correlations need not be positive definite (three series over
    a few years can produce an indefinite matrix). Clipping the eigenvalues
    keeps the Cholesky factor valid while staying close to the estimate.
    """
    corr = np.asarray(corr, dtype=float)
    if corr.ndim != 2 or corr.shape[0] != corr.shape[1]:
        raise ValueError("correlation matrix must be square")

    corr = (corr + corr.T) / 2.0
    eigenvalues, eigenvectors = np.linalg.eigh(corr)
    eigenvalues = np.clip(eigenvalues, floor, None)
    projected = (eigenvectors * eigenvalues) @ eigenvectors.T

    scale = np.sqrt(np.clip(np.diag(projected), floor, None))
    projected = projected / np.outer(scale, scale)
    projected = (projected + projected.T) / 2.0
    np.fill_diagonal(projected, 1.0)
    return projected


def inverse_cdf(levels, values) -> tuple[np.ndarray, np.ndarray]:
    """Piecewise-linear quantile function, extended linearly into the tails.

    Returns the interpolation grid. Values are clipped at zero because the
    physical quantities cannot be negative, and forced to be monotone so a
    noisy forecast cannot produce crossing quantiles.
    """
    levels = np.asarray(levels, dtype=float)
    values = np.asarray(values, dtype=float)
    if levels.ndim != 1 or values.shape != levels.shape:
        raise ValueError("levels and values must be 1-D and the same length")
    if len(levels) < 2:
        raise ValueError("at least two quantile levels are required")
    if not np.all(np.diff(levels) > 0):
        raise ValueError("quantile levels must be strictly increasing")
    if not np.isfinite(values).all():
        raise ValueError("quantile values must be finite")

    values = np.maximum.accumulate(values)

    low = values[0] - (values[1] - values[0]) / (levels[1] - levels[0]) * levels[0]
    high = values[-1] + (values[-1] - values[-2]) / (levels[-1] - levels[-2]) * (1.0 - levels[-1])

    grid_x = np.concatenate(([0.0], levels, [1.0]))
    grid_y = np.maximum(np.concatenate(([low], values, [high])), 0.0)
    return grid_x, grid_y


def _quantile_grid(levels, rows) -> tuple[np.ndarray, np.ndarray]:
    """Grid for every horizon step, shape (steps, levels + 2)."""
    grids = [inverse_cdf(levels, row) for row in np.asarray(rows, dtype=float)]
    return np.array([g[0] for g in grids]), np.array([g[1] for g in grids])


def simulate(
    pv_quantiles,
    elec_quantiles,
    gas_quantiles,
    corr,
    levels,
    scenarios: int = 5000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate monthly and annual ESSR.

    ``*_quantiles`` are (horizon, n_levels) arrays. Returns ``monthly`` of
    shape (scenarios, horizon) and ``annual`` of shape (scenarios,).
    """
    scenarios = int(scenarios)
    if not 200 <= scenarios <= 200_000:
        raise ValueError("scenarios must be between 200 and 200000")

    q_pv = np.asarray(pv_quantiles, dtype=float)
    q_elec = np.asarray(elec_quantiles, dtype=float)
    q_gas = np.asarray(gas_quantiles, dtype=float)
    for name, array in (("pv", q_pv), ("elec", q_elec), ("gas", q_gas)):
        if array.ndim != 2 or array.shape[1] != len(levels):
            raise ValueError(f"{name} quantiles must have shape (horizon, {len(levels)})")
    if not (q_pv.shape == q_elec.shape == q_gas.shape):
        raise ValueError("pv, electricity and gas must share the same horizon")

    corr = nearest_positive_definite(np.asarray(corr, dtype=float))
    if corr.shape != (3, 3):
        raise ValueError("correlation matrix must be 3x3 for pv, elec, gas")

    horizon = q_pv.shape[0]
    rng = np.random.default_rng(int(seed))
    cholesky = np.linalg.cholesky(corr)

    # Independent normals -> correlated normals -> uniforms. Same seed and
    # same inputs give identical results, which the API relies on.
    normals = rng.standard_normal((scenarios, horizon, 3)) @ cholesky.T
    uniforms = norm_cdf(normals)

    x_pv = np.empty((scenarios, horizon))
    x_elec = np.empty((scenarios, horizon))
    x_gas = np.empty((scenarios, horizon))

    for target, series, out in (
        ("pv", q_pv, x_pv),
        ("elec", q_elec, x_elec),
        ("gas", q_gas, x_gas),
    ):
        grid_x, grid_y = _quantile_grid(levels, series)
        for step in range(horizon):
            out[:, step] = np.interp(uniforms[:, step, TARGETS.index(target)], grid_x[step], grid_y[step])

    demand = x_elec + x_gas
    monthly = x_pv / np.where(demand > 1e-9, demand, np.nan)
    annual = x_pv.sum(axis=1) / np.where(demand.sum(axis=1) > 1e-9, demand.sum(axis=1), np.nan)

    # Household-months with zero demand carry no ratio. They are rare and are
    # reported as NaN rather than silently turned into a large number.
    monthly = np.where(np.isfinite(monthly), monthly, np.nan)
    annual = np.where(np.isfinite(annual), annual, np.nan)
    return monthly, annual


def _frame_quantiles(frame: pd.DataFrame, levels, variable: str, horizon: int) -> np.ndarray:
    columns = [f"q{int(round(float(level) * 100)):02d}" for level in levels]
    subset = frame[frame["variable"] == variable].sort_values("step")
    if len(subset) != horizon:
        raise ValueError(f"expected {horizon} forecast rows for {variable}, found {len(subset)}")
    missing = [column for column in columns if column not in subset.columns]
    if missing:
        raise ValueError(f"forecast file is missing quantile columns: {', '.join(missing)}")
    return subset[columns].to_numpy(dtype=float)


def simulate_household(
    forecasts,
    train_frame,
    levels,
    scenarios: int = 5000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Convenience wrapper around :func:`simulate` for the offline pipeline.

    ``forecasts`` and ``train_frame`` are pandas DataFrames; the annotation is
    left loose so importing this module does not require pandas.
    """
    from pandas import DataFrame  # noqa: F401  (documented dependency)

    horizon = int(forecasts["step"].max())
    corr = spearman_matrix(train_frame[list(TARGETS)].to_numpy(dtype=float))
    return simulate(
        _frame_quantiles(forecasts, levels, "pv", horizon),
        _frame_quantiles(forecasts, levels, "elec", horizon),
        _frame_quantiles(forecasts, levels, "gas", horizon),
        corr,
        levels,
        scenarios=scenarios,
        seed=seed,
    )


def _clean(values) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return values[np.isfinite(values)]


def histogram(values, bins: int = 40, upper: float | None = None) -> dict:
    """Histogram with a stable, interpretable x-range for the dashboard."""
    values = _clean(values)
    if values.size == 0:
        return {"edges": [], "counts": []}
    high = float(np.nanmax(values))
    ceiling = max(1.0, math.ceil(high * 20.0) / 20.0)
    if upper is not None:
        ceiling = max(ceiling, upper)
    counts, edges = np.histogram(values, bins=bins, range=(0.0, ceiling))
    return {"edges": edges.round(4).tolist(), "counts": counts.tolist()}


def summarize(monthly: np.ndarray, annual: np.ndarray, threshold: float | None = None) -> dict:
    """Summary statistics for one household's simulated distribution."""
    annual = _clean(annual)
    if annual.size == 0:
        raise ValueError("no finite annual simulations")

    monthly = np.asarray(monthly, dtype=float)
    result = {
        "mean": float(annual.mean()),
        "std": float(annual.std(ddof=1)) if annual.size > 1 else 0.0,
        "p05": float(np.percentile(annual, 5)),
        "p10": float(np.percentile(annual, 10)),
        "p50": float(np.percentile(annual, 50)),
        "p90": float(np.percentile(annual, 90)),
        "p95": float(np.percentile(annual, 95)),
        "monthly_q05": np.nanpercentile(monthly, 5, axis=0).round(6).tolist(),
        "monthly_q10": np.nanpercentile(monthly, 10, axis=0).round(6).tolist(),
        "monthly_q50": np.nanpercentile(monthly, 50, axis=0).round(6).tolist(),
        "monthly_q90": np.nanpercentile(monthly, 90, axis=0).round(6).tolist(),
        "monthly_q95": np.nanpercentile(monthly, 95, axis=0).round(6).tolist(),
        "hist": histogram(annual),
        "scenarios": int(annual.size),
    }
    if threshold is not None:
        result["threshold"] = float(threshold)
        result["prob_meet"] = float(np.mean(annual >= float(threshold)))
    return result
