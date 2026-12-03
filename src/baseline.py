"""Seasonal naive baseline: repeat the last 12 months.

This is the reference model used in the validation table. It is deliberately
simple, and it is the number a useful forecaster has to beat.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .utils import TARGETS


def seasonal_naive(history, horizon: int = 12, season: int = 12) -> np.ndarray:
    history = np.asarray(history, dtype=float)
    if history.size < 1:
        raise ValueError("empty history")
    last_season = history[-season:] if history.size >= season else history
    repeats = int(np.ceil(horizon / len(last_season)))
    return np.tile(last_season, repeats)[:horizon]


def run(cfg: dict, splits) -> pd.DataFrame:
    rows = []
    for household, (train, test) in splits.items():
        for target in TARGETS:
            forecast = seasonal_naive(train[target].to_numpy(dtype=float), int(cfg["horizon"]))
            for step, month in enumerate(pd.DatetimeIndex(test["month"]), start=1):
                rows.append(
                    {
                        "household_id": household,
                        "variable": target,
                        "month": month,
                        "step": step,
                        "actual": float(test[target].iloc[step - 1]),
                        "forecast": float(forecast[step - 1]),
                    }
                )
    frame = pd.DataFrame(rows)
    frame["model"] = "SeasonalNaive"
    return frame


if __name__ == "__main__":  # pragma: no cover
    from .utils import load_config, load_households, split_households

    config = load_config()
    frame = run(config, split_households(load_households(config), config))
    frame.to_csv("outputs/baseline_forecasts.csv", index=False)
    print(f"wrote outputs/baseline_forecasts.csv ({len(frame)} rows)")
