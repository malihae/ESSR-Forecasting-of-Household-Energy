"""Accuracy, calibration and distributional validation.

Point accuracy: MAE, RMSE and MASE (seasonal period 12).
Probabilistic calibration: 80% interval coverage and mean pinball loss.
Distributional agreement across households: KS test and Wasserstein distance
between the actual and predicted annual ESSR distributions, mirroring the
CDF comparison in the paper.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance

from .utils import TARGETS, quantile_columns


def _mean_or_none(values) -> float | None:
    finite = [float(value) for value in values if value is not None and np.isfinite(value)]
    return float(np.mean(finite)) if finite else None


def mase(actual, forecast, train, season: int = 12) -> float:
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    train = np.asarray(train, dtype=float)
    if train.size <= season:
        return float("nan")
    scale = np.mean(np.abs(train[season:] - train[:-season]))
    if not np.isfinite(scale) or scale <= 1e-12:
        return float("nan")
    return float(np.mean(np.abs(actual - forecast)) / scale)


def pinball_loss(actual, quantiles: np.ndarray, levels) -> float:
    """Mean quantile (pinball) loss over rows and levels."""
    actual = np.asarray(actual, dtype=float)[:, None]
    quantiles = np.asarray(quantiles, dtype=float)
    levels = np.asarray(levels, dtype=float)[None, :]
    errors = actual - quantiles
    loss = np.maximum(levels * errors, (levels - 1.0) * errors)
    return float(np.mean(loss))


def point_metrics(frame: pd.DataFrame, splits, season: int = 12) -> list[dict]:
    rows = []
    for (household, variable), group in frame.groupby(["household_id", "variable"], sort=True):
        group = group.sort_values("step")
        train = splits[household][0][variable].to_numpy(dtype=float)
        actual = group["actual"].to_numpy(dtype=float)
        forecast = group["forecast"].to_numpy(dtype=float)
        rows.append(
            {
                "household_id": household,
                "variable": variable,
                "MAE": float(np.mean(np.abs(actual - forecast))),
                "RMSE": float(np.sqrt(np.mean((actual - forecast) ** 2))),
                "MASE": mase(actual, forecast, train, season),
                "n": int(len(group)),
            }
        )
    return rows


def coverage(frame: pd.DataFrame, levels, nominal: float = 0.8) -> dict:
    """Empirical coverage of the central ``nominal`` interval."""
    levels = np.asarray(levels, dtype=float)
    columns = quantile_columns(levels)
    lower_index = int(np.argmin(np.abs(levels - (1.0 - nominal) / 2.0)))
    upper_index = int(np.argmin(np.abs(levels - (1.0 + nominal) / 2.0)))
    lower, upper = columns[lower_index], columns[upper_index]

    frame = frame.copy()
    frame["hit"] = (frame["actual"] >= frame[lower]) & (frame["actual"] <= frame[upper])
    by_variable = frame.groupby("variable")["hit"].mean().mul(100.0)
    return {
        "nominal": nominal * 100.0,
        "by_variable": {str(k): float(v) for k, v in by_variable.items()},
        "overall": float(frame["hit"].mean() * 100.0),
        "lower": lower,
        "upper": upper,
    }


def evaluate_run(frame: pd.DataFrame, splits, levels, season: int = 12) -> dict:
    """Aggregate a forecast table into the payload used by reports and the site."""
    rows = point_metrics(frame, splits, season)
    columns = quantile_columns(levels) if levels is not None else []
    has_quantiles = bool(columns) and all(column in frame.columns for column in columns)

    if not has_quantiles:
        by_variable = []
        for variable in TARGETS:
            subset = [row for row in rows if row["variable"] == variable]
            if not subset:
                continue
            by_variable.append(
                {
                    "variable": variable,
                    "MAE": float(np.mean([row["MAE"] for row in subset])),
                    "RMSE": float(np.mean([row["RMSE"] for row in subset])),
                    "MASE": _mean_or_none([row["MASE"] for row in subset]),
                    "households": len(subset),
                }
            )
        return {
            "model": str(frame["model"].iloc[0]) if "model" in frame else "unknown",
            "point": by_variable,
            "coverage": None,
            "pinball": None,
            "per_household": rows,
        }

    pinball = []
    for _, group in frame.groupby(["household_id", "variable"]):
        pinball.append(
            pinball_loss(
                group.sort_values("step")["actual"].to_numpy(dtype=float),
                group.sort_values("step")[columns].to_numpy(dtype=float),
                levels,
            )
        )

    by_variable = []
    for variable in TARGETS:
        subset = [row for row in rows if row["variable"] == variable]
        if not subset:
            continue
        by_variable.append(
            {
                "variable": variable,
                "MAE": float(np.mean([row["MAE"] for row in subset])),
                "RMSE": float(np.mean([row["RMSE"] for row in subset])),
                "MASE": _mean_or_none([row["MASE"] for row in subset]),
                "households": len(subset),
            }
        )

    return {
        "model": str(frame["model"].iloc[0]) if "model" in frame else "unknown",
        "point": by_variable,
        "coverage": coverage(frame, levels),
        "pinball": float(np.mean(pinball)) if pinball else float("nan"),
        "per_household": rows,
    }


def distribution_metrics(actual, predicted, samples=None) -> dict:
    """Compare two annual ESSR distributions across households."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    actual = actual[np.isfinite(actual)]
    predicted = predicted[np.isfinite(predicted)]
    if actual.size < 2 or predicted.size < 2:
        raise ValueError("need at least two households for distribution tests")

    ks = ks_2samp(actual, predicted)
    result = {
        "n": int(actual.size),
        "mae_annual": float(np.mean(np.abs(actual - predicted))),
        "bias_annual": float(np.mean(predicted - actual)),
        "ks_stat": float(ks.statistic),
        "ks_p": float(ks.pvalue),
        "wasserstein": float(wasserstein_distance(actual, predicted)),
    }

    if samples is not None:
        widths = []
        for draws in samples.values():
            draws = np.asarray(draws, dtype=float)
            draws = draws[np.isfinite(draws)]
            if draws.size:
                widths.append(float(np.percentile(draws, 90) - np.percentile(draws, 10)))
        if widths:
            result["mean_interval_width"] = float(np.mean(widths))
    return result
