import json

import numpy as np
import pandas as pd
import pytest

from src.fetch_public_data import _monthly_from_wide
from src.generate_mock_data import generate
from src.utils import annual_essr, dataset_meta, load_config, load_households, split_households


def test_generator_is_deterministic_and_complete():
    first = generate(seed=4, households=5)
    second = generate(seed=4, households=5)
    assert first.equals(second)
    assert first["household_id"].nunique() == 5
    assert first["month"].nunique() == 39
    assert (first[["pv", "elec", "gas"]] >= 0).all().all()


def test_load_and_split_round_trip(tmp_path):
    frame = generate(seed=1, households=3)
    path = tmp_path / "households.csv"
    frame.to_csv(path, index=False)
    (tmp_path / "households.meta.json").write_text(json.dumps({"name": "Test set", "real": False}))

    cfg = load_config()
    cfg["data_path"] = str(path)
    loaded = load_households(cfg, path)
    assert len(loaded) == 3 * 39
    assert dataset_meta(cfg, loaded, path)["name"] == "Test set"

    split = split_households(loaded, cfg)
    assert len(split) == 3
    train, test = split["H01"]
    assert len(train) == cfg["train_months"]
    assert len(test) == cfg["horizon"]
    assert train["month"].max() < test["month"].min()


def test_split_rejects_short_series(tmp_path):
    frame = generate(seed=2, households=1).head(10)
    path = tmp_path / "short.csv"
    frame.to_csv(path, index=False)
    cfg = load_config()
    cfg["data_path"] = str(path)
    loaded = load_households(cfg, path)
    with pytest.raises(ValueError, match="months"):
        split_households(loaded, cfg)


def test_load_rejects_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"household_id": ["H1"], "month": ["2020-01-01"]}).to_csv(path, index=False)
    cfg = load_config()
    with pytest.raises(ValueError, match="missing required column"):
        load_households(cfg, path)


def test_annual_essr_matches_hand_calculation():
    frame = pd.DataFrame({"pv": [60.0, 40.0], "elec": [150.0, 50.0], "gas": [50.0, 0.0]})
    assert annual_essr(frame) == pytest.approx(100 / 250)


def test_wide_half_hourly_converter_aggregates_by_month():
    frame = pd.DataFrame(
        {
            "Customer": [1, 1, 2, 2],
            "Generator Capacity": [2.0, 2.0, 1.5, 1.5],
            "Postcode": [2000, 2000, 2100, 2100],
            "Consumption Category": ["GG", "GC", "GG", "GC"],
            "date": ["1-Jul-10", "1-Jul-10", "15-Aug-10", "15-Aug-10"],
            "0:30": [0.5, 1.0, 0.25, 2.0],
            "1:00": [0.5, 1.0, 0.75, 2.0],
        }
    )
    monthly, layout = _monthly_from_wide(frame)
    assert layout["layout"] == "wide-half-hourly"
    july = monthly[(monthly.source_id == 1) & (monthly.month == pd.Timestamp("2010-07-01"))].iloc[0]
    august = monthly[(monthly.source_id == 2) & (monthly.month == pd.Timestamp("2010-08-01"))].iloc[0]
    assert july.pv == pytest.approx(1.0)
    assert july.elec == pytest.approx(2.0)
    assert august.pv == pytest.approx(1.0)
    assert august.elec == pytest.approx(4.0)


def test_wide_converter_needs_both_channels():
    frame = pd.DataFrame(
        {
            "Customer": [1],
            "Consumption Category": ["GG"],
            "date": ["1-Jul-10"],
            "0:30": [0.5],
        }
    )
    with pytest.raises(ValueError, match="generation and consumption"):
        _monthly_from_wide(frame)
