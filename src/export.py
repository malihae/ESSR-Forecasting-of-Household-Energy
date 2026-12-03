"""Build the JSON files the dashboard and the API read.

Two payloads:

``data_export/dashboard.json`` (also copied to ``public/data/dashboard.json``)
    Everything the page renders: per-household distributions, monthly bands,
    validation tables, dataset provenance.

``data_export/inference.json``
    The minimum the API needs to run a what-if scenario: quantile forecasts,
    the copula correlation matrix and the quantile grid. Deliberately free of
    pandas objects so the serverless function stays small.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import TARGETS, annual_essr, project_path, quantile_columns

SCHEMA = 1


def _clean(value):
    """JSON-safe numbers: round floats, turn NaN/inf into None."""
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return round(number, 6) if math.isfinite(number) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def _fingerprint(households: pd.DataFrame, cfg: dict) -> str:
    payload = "|".join(
        [
            ",".join(sorted(households["household_id"].unique())),
            str(households["month"].min().date()),
            str(households["month"].max().date()),
            str(cfg["train_months"]),
            str(cfg["horizon"]),
            str(cfg.get("quantiles")),
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(_clean(payload), handle, allow_nan=False, separators=(",", ":"))
    print(f"  wrote {path.relative_to(project_path('.'))} ({path.stat().st_size / 1024:.0f} KB)")


def build_run(
    cfg: dict,
    forecast_frame: pd.DataFrame,
    results: dict,
    split,
    evaluation: dict,
    baseline_evaluation: dict | None = None,
) -> dict:
    """Assemble one model run: per-household results plus validation."""
    model = str(forecast_frame["model"].iloc[0])
    households = {}

    for household, result in results.items():
        _, test = split[household]
        monthly_actual = []
        for step in range(int(cfg["horizon"])):
            row = test.iloc[step]
            demand = float(row["elec"] + row["gas"])
            monthly_actual.append(float(row["pv"]) / demand if demand > 0 else None)

        entry = dict(result)
        entry.update(
            {
                "id": household,
                "actual_annual": annual_essr(test),
                "actual_monthly": monthly_actual,
                "test_months": [month.strftime("%Y-%m") for month in pd.DatetimeIndex(test["month"])],
                "annual_energy": {
                    "pv": float(test["pv"].sum()),
                    "elec": float(test["elec"].sum()),
                    "gas": float(test["gas"].sum()),
                },
                "train_months": int(len(split[household][0])),
            }
        )
        households[household] = entry

    actual = np.array([households[h]["actual_annual"] for h in households], dtype=float)
    predicted = np.array([households[h]["mean"] for h in households], dtype=float)

    return {
        "key": str(cfg.get("_run_key", model.lower())),
        "model": model,
        "label": cfg.get("_run_label", model),
        "mode": cfg.get("_run_mode", ""),
        "engine": cfg.get("_run_engine", ""),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "households": households,
        "summary": {
            "n": int(len(households)),
            "mae": float(np.mean(np.abs(actual - predicted))),
            "bias": float(np.mean(predicted - actual)),
            "mean_actual": float(np.nanmean(actual)),
            "mean_predicted": float(np.nanmean(predicted)),
        },
        "scatter": [
            {
                "id": household,
                "actual": float(households[household]["actual_annual"]),
                "predicted": float(households[household]["mean"]),
            }
            for household in households
        ],
        "validation": {
            "model": model,
            "point": evaluation.get("point", []),
            "coverage": evaluation.get("coverage"),
            "pinball": evaluation.get("pinball"),
            "baseline": baseline_evaluation,
        },
        "distribution": cfg.get("_distribution"),
    }


def build_inference(run: dict, forecast_frame: pd.DataFrame, split, cfg: dict) -> dict:
    """Quantile grids and copula matrices for the API, without pandas objects."""
    from .monte_carlo import spearman_matrix

    levels = np.asarray(cfg["quantiles"], dtype=float)
    columns = quantile_columns(levels)
    households = {}

    for household, (train, _) in split.items():
        forecast = forecast_frame[forecast_frame["household_id"] == household]
        quantiles = {}
        for target in TARGETS:
            subset = forecast[forecast["variable"] == target].sort_values("step")
            quantiles[target] = subset[columns].to_numpy(dtype=float).round(6).tolist()
        households[household] = {
            "quantiles": quantiles,
            "corr": spearman_matrix(train[list(TARGETS)].to_numpy(dtype=float)).round(6).tolist(),
        }

    return {
        "run": run["key"],
        "label": run["label"],
        "mode": run["mode"],
        "engine": run["engine"],
        "levels": levels.round(6).tolist(),
        "horizon": int(cfg["horizon"]),
        "households": households,
    }


def write_dashboard(cfg: dict, run: dict, households: pd.DataFrame) -> Path:
    """Merge a run into the dashboard payload and copy it to public/data."""
    export_dir = project_path(cfg["export_dir"])
    dashboard_path = export_dir / "dashboard.json"
    fingerprint = _fingerprint(households, cfg)

    dashboard = None
    if dashboard_path.exists():
        try:
            with open(dashboard_path, encoding="utf-8") as handle:
                dashboard = json.load(handle)
            if dashboard.get("meta", {}).get("fingerprint") != fingerprint:
                print("  data or split changed; discarding previous runs")
                dashboard = None
        except (json.JSONDecodeError, OSError):
            dashboard = None

    if dashboard is None:
        dashboard = {"schema": SCHEMA, "meta": {}, "runs": {}}

    dashboard["meta"] = {
        "schema": SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "fingerprint": fingerprint,
        "dataset": cfg.get("_dataset"),
        "split": {"train_months": int(cfg["train_months"]), "horizon": int(cfg["horizon"])},
        "scenarios": int(cfg["mc_scenarios"]),
        "seed": int(cfg["seed"]),
        "levels": np.asarray(cfg["quantiles"], dtype=float).round(6).tolist(),
        "threshold": float(cfg.get("risk_threshold", 0.5)),
        "units": "MJ/month",
        "paper": {
            "title": "Probabilistic forecasting of household energy self-sufficiency",
            "citation": "Yamasaki, Wu, Nagahara, Energies 19(2), 362 (2026)",
            "doi": "10.3390/en19020362",
        },
    }
    dashboard["runs"][run["key"]] = run
    dashboard["default_run"] = "chronos" if "chronos" in dashboard["runs"] else run["key"]

    _write_json(dashboard_path, dashboard)
    _write_json(project_path(cfg["public_data_dir"]) / "dashboard.json", dashboard)
    return dashboard_path


def write_inference(cfg: dict, run: dict, forecast_frame: pd.DataFrame, split, households: pd.DataFrame) -> Path:
    """Write the per-run inference payload, replacing stale runs if data changed."""
    export_dir = project_path(cfg["export_dir"])
    path = export_dir / "inference.json"
    fingerprint = _fingerprint(households, cfg)

    payload = None
    if path.exists():
        try:
            with open(path, encoding="utf-8") as handle:
                payload = json.load(handle)
            if payload.get("fingerprint") != fingerprint:
                payload = None
        except (json.JSONDecodeError, OSError):
            payload = None

    if payload is None:
        payload = {"schema": SCHEMA, "runs": {}}

    payload.update(
        {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "fingerprint": fingerprint,
            "threshold": float(cfg.get("risk_threshold", 0.5)),
            "seed": int(cfg["seed"]),
            "scenarios_default": int(cfg["mc_scenarios"]),
            "scenarios_max": int(cfg.get("api_max_scenarios", 20000)),
            "dataset": cfg.get("_dataset"),
            "horizon": int(cfg["horizon"]),
            "levels": np.asarray(cfg["quantiles"], dtype=float).round(6).tolist(),
        }
    )
    payload["runs"][run["key"]] = build_inference(run, forecast_frame, split, cfg)
    _write_json(path, payload)
    return path
