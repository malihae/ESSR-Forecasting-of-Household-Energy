"""Configuration, paths, and the train/test split shared by every stage.

Paths in config.yaml are resolved against the repository root, not the current
working directory. That keeps `python -m src.pipeline`, `uvicorn api.index:app`
and the Vercel function consistent.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]

TARGETS = ("pv", "elec", "gas")
REQUIRED_COLUMNS = ("household_id", "month", *TARGETS)


def project_path(value: str | Path, base: Path | None = None) -> Path:
    """Resolve a config path against the repository root."""
    path = Path(value)
    return path if path.is_absolute() else (base or ROOT) / path


def load_config(path: str | Path | None = None) -> dict:
    config_path = Path(path) if path else ROOT / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"config not found: {config_path}")
    with open(config_path, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ValueError(f"{config_path} did not contain a YAML mapping")
    return cfg


def quantile_columns(levels: Iterable[float]) -> list[str]:
    """Column names for quantile levels, e.g. 0.05 -> q05, 0.9 -> q90."""
    columns = []
    for level in levels:
        level = float(level)
        if not 0.0 < level < 1.0:
            raise ValueError(f"quantile level outside (0, 1): {level}")
        columns.append(f"q{int(round(level * 100)):02d}")
    return columns


def load_households(cfg: dict, path: str | Path | None = None) -> pd.DataFrame:
    """Load the monthly household table and validate its shape."""
    data_path = project_path(path or cfg["data_path"])
    if not data_path.exists():
        raise FileNotFoundError(
            f"data file not found: {data_path}\n"
            "Build it first with `python -m src.generate_mock_data` or "
            "`python -m src.fetch_public_data`."
        )

    frame = pd.read_csv(data_path)
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(
            f"{data_path.name} is missing required column(s): {', '.join(missing)}. "
            f"Found: {', '.join(frame.columns)}"
        )

    frame["household_id"] = frame["household_id"].astype(str)
    frame["month"] = pd.to_datetime(frame["month"], errors="coerce")
    if frame["month"].isna().any():
        bad = int(frame["month"].isna().sum())
        raise ValueError(f"{bad} row(s) have an unparseable month")

    for target in TARGETS:
        frame[target] = pd.to_numeric(frame[target], errors="coerce")

    numeric = frame[list(TARGETS)].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        bad = int((~np.isfinite(numeric)).any(axis=1).sum())
        raise ValueError(
            f"{bad} row(s) have missing or non-numeric PV/electricity/gas values. "
            "Run src/preprocess.py or clean the source file first."
        )
    if (numeric < 0).any():
        bad = int((numeric < 0).any(axis=1).sum())
        raise ValueError(f"{bad} row(s) contain negative energy values")

    frame = frame.sort_values(["household_id", "month"]).reset_index(drop=True)
    if frame.duplicated(["household_id", "month"]).any():
        raise ValueError("duplicate (household_id, month) rows; aggregate them first")

    return frame


def split_households(frame: pd.DataFrame, cfg: dict) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """Split each household into consecutive train and test windows.

    Every household must have at least ``train_months + horizon`` contiguous
    months. Gaps are rejected because the seasonal models assume a regular
    monthly grid.
    """
    train_months = int(cfg["train_months"])
    horizon = int(cfg["horizon"])
    needed = train_months + horizon
    splits: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}

    for household, group in frame.groupby("household_id", sort=True):
        group = group.sort_values("month").reset_index(drop=True)
        months = group["month"]
        if len(group) < needed:
            raise ValueError(
                f"{household} has {len(group)} months; {needed} are needed "
                f"({train_months} train + {horizon} test)"
            )
        expected = pd.date_range(months.iloc[0], periods=needed, freq="MS")
        if not (months.iloc[:needed].reset_index(drop=True) == expected).all():
            raise ValueError(f"{household} has a gap or duplicate in its monthly series")
        splits[str(household)] = (
            group.iloc[:train_months].reset_index(drop=True),
            group.iloc[train_months:needed].reset_index(drop=True),
        )

    if not splits:
        raise ValueError("no households to split")
    return splits


def annual_essr(frame: pd.DataFrame) -> float:
    """Annual energy self-sufficiency ratio, PV / (electricity + gas)."""
    pv = float(frame["pv"].sum())
    demand = float(frame["elec"].sum() + frame["gas"].sum())
    return pv / demand if demand > 0 else float("nan")


def dataset_meta(cfg: dict, frame: pd.DataFrame, data_path: str | Path | None = None) -> dict:
    """Describe the loaded dataset for reports and the dashboard.

    A ``<data>.meta.json`` file written next to the CSV (by the fetcher or the
    mock generator) takes precedence over the static block in config.yaml, so
    provenance follows the file that was actually loaded.
    """
    meta = dict(cfg.get("dataset") or {})
    sibling = project_path(data_path or cfg["data_path"]).with_suffix(".meta.json")
    if sibling.exists():
        try:
            with open(sibling, encoding="utf-8") as handle:
                meta.update(json.load(handle))
        except (json.JSONDecodeError, OSError):
            pass

    meta.update(
        {
            "households": int(frame["household_id"].nunique()),
            "months": int(frame["month"].nunique()),
            "first_month": frame["month"].min().strftime("%Y-%m"),
            "last_month": frame["month"].max().strftime("%Y-%m"),
            "units": "MJ/month",
        }
    )
    return meta
