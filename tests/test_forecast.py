import numpy as np
import pandas as pd
import pytest

from src.forecast import StandinForecaster, forecast_all
from src.utils import load_config, quantile_columns, split_households


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def _series(months=36, level=500.0, amplitude=0.5, noise=0.05, seed=3):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2019-01-01", periods=months, freq="MS")
    values = level * (1 + amplitude * np.sin(2 * np.pi * (dates.month - 3) / 12))
    values = values * (1 + rng.normal(0, noise, months))
    return dates, np.maximum(values, 0)


def test_quantiles_are_ordered_and_non_negative(cfg):
    dates, values = _series()
    train, future = dates[:24], dates[24:]
    forecaster = StandinForecaster(cfg)
    quantiles = forecaster.predict(values[:24], train, future)

    assert quantiles.shape == (len(cfg["quantiles"]), 12)
    assert np.isfinite(quantiles).all()
    assert quantiles.min() >= 0
    assert np.all(np.diff(quantiles, axis=0) >= -1e-9)


def test_median_follows_the_seasonal_shape(cfg):
    dates, values = _series(level=600, amplitude=0.6, noise=0.02)
    future = dates[24:]
    forecaster = StandinForecaster(cfg)
    quantiles = forecaster.predict(values[:24], dates[:24], future)
    median = quantiles[list(cfg["quantiles"]).index(0.5)]
    expected = 600 * (1 + 0.6 * np.sin(2 * np.pi * (future.month - 3) / 12))
    assert np.mean(np.abs(median - expected) / expected) < 0.15


def test_intervals_widen_with_the_horizon(cfg):
    dates, values = _series()
    forecaster = StandinForecaster(cfg)
    quantiles = forecaster.predict(values[:24], dates[:24], dates[24:])
    levels = list(cfg["quantiles"])
    width = quantiles[levels.index(0.9)] - quantiles[levels.index(0.1)]
    assert width[-1] > width[0]


def test_backtest_calibration_on_seasonal_data(cfg):
    dates, values = _series(months=48, level=700, amplitude=0.45, noise=0.08)
    train, test = dates[:36], dates[36:]
    forecaster = StandinForecaster(cfg)
    quantiles = forecaster.predict(values[:36], train, test)
    levels = list(cfg["quantiles"])
    inside = (values[36:] >= quantiles[levels.index(0.1)]) & (values[36:] <= quantiles[levels.index(0.9)])
    coverage = inside.mean()
    # Nominal 80%; the backtest is short, so allow a wide band around it.
    assert 0.55 <= coverage <= 0.98


def test_forecast_all_matches_the_split(cfg, tmp_path):
    dates, _ = _series(months=36)
    rows = []
    for household in ("H1", "H2"):
        _, pv = _series(months=36, level=400, seed=1)
        _, elec = _series(months=36, level=700, seed=2)
        _, gas = _series(months=36, level=300, seed=3)
        for index, month in enumerate(dates):
            rows.append(
                {"household_id": household, "month": month, "pv": pv[index], "elec": elec[index], "gas": gas[index]}
            )
    frame = pd.DataFrame(rows)
    split = split_households(frame, cfg)
    result = forecast_all(cfg, StandinForecaster(cfg), split)

    assert len(result) == 2 * 3 * cfg["horizon"]
    assert set(result["household_id"]) == {"H1", "H2"}
    for column in quantile_columns(cfg["quantiles"]) + ["actual", "forecast", "step"]:
        assert column in result.columns
