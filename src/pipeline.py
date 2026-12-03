"""Run one forecasting backend end to end.

    python -m src.pipeline --backend standin
    python -m src.pipeline --backend chronos --model checkpoints/chronos-ft/final-checkpoint

The pipeline loads the monthly table, builds the train/test split, runs the
Seasonal Naive baseline and the chosen forecaster, simulates the annual ESSR
distribution for every household, evaluates both models, and writes the
dashboard/API payloads plus figures.

Each backend writes its own run into data_export/. Runs are merged, so you can
produce the demo run locally and add the Chronos run later on a GPU machine
without re-running the rest.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import baseline, evaluate, export, plots
from .forecast import describe, forecast_all, get_forecaster
from .monte_carlo import simulate_household, summarize
from .utils import (
    annual_essr,
    dataset_meta,
    load_config,
    load_households,
    project_path,
    split_households,
)


def _log(message: str = "") -> None:
    print(message, flush=True)


def run(
    backend: str = "standin",
    model: str | None = None,
    data: str | None = None,
    train_months: int | None = None,
    scenarios: int | None = None,
    threshold: float | None = None,
    reuse: bool = False,
    figures: bool = True,
    config: str | None = None,
) -> dict:
    started = time.perf_counter()
    cfg = load_config(config)
    if data:
        cfg["data_path"] = data
    if train_months:
        cfg["train_months"] = int(train_months)
    if scenarios:
        cfg["mc_scenarios"] = int(scenarios)
    if threshold is not None:
        cfg["risk_threshold"] = float(threshold)

    identity = describe(backend, model, cfg)
    cfg["_run_key"] = identity["key"]
    cfg["_run_label"] = identity["label"]
    cfg["_run_mode"] = identity["mode"]
    cfg["_run_engine"] = identity["engine"]

    _log(f"== ESSR pipeline, backend={identity['key']}")
    frame = load_households(cfg)
    splits = split_households(frame, cfg)
    cfg["_dataset"] = dataset_meta(cfg, frame)
    _log(
        f"   {len(splits)} households | {cfg['_dataset'].get('first_month')} to "
        f"{cfg['_dataset'].get('last_month')} | {cfg['train_months']} train + {cfg['horizon']} test months"
    )
    if float(frame["gas"].abs().sum()) == 0:
        _log("   note: gas is zero throughout; ESSR reduces to PV / electricity")

    outputs = project_path(cfg["outputs_dir"])
    outputs.mkdir(parents=True, exist_ok=True)

    stage = time.perf_counter()
    baseline_frame = baseline.run(cfg, splits)
    baseline_frame.to_csv(outputs / "baseline_forecasts.csv", index=False)
    baseline_eval = evaluate.evaluate_run(baseline_frame, splits, None)
    baseline_eval["model"] = "SeasonalNaive"
    _log(f"-- baseline Seasonal Naive finished in {time.perf_counter() - stage:.1f}s")

    cache = outputs / f"forecasts_{identity['key']}.csv"
    levels = np.asarray(cfg["quantiles"], dtype=float)
    if reuse and cache.exists():
        forecast_frame = pd.read_csv(cache, parse_dates=["month"])
        _log(f"-- reusing {cache.relative_to(project_path('.'))} ({len(forecast_frame):,} rows)")
    else:
        stage = time.perf_counter()
        forecaster = get_forecaster(backend, cfg, model=model)
        forecast_frame = forecast_all(cfg, forecaster, splits)
        forecast_frame.to_csv(cache, index=False)
        _log(f"-- {identity['label']} finished in {time.perf_counter() - stage:.1f}s")

    stage = time.perf_counter()
    results, samples = {}, {}
    for household, (train, test) in splits.items():
        household_forecast = forecast_frame[forecast_frame["household_id"] == household]
        monthly, annual = simulate_household(
            household_forecast,
            train,
            levels,
            scenarios=int(cfg["mc_scenarios"]),
            seed=int(cfg["seed"]),
        )
        results[household] = summarize(monthly, annual, threshold=cfg.get("risk_threshold"))
        results[household]["actual"] = annual_essr(test)
        samples[household] = annual
    _log(
        f"-- {cfg['mc_scenarios']:,} scenarios per household finished in "
        f"{time.perf_counter() - stage:.1f}s"
    )

    evaluation = evaluate.evaluate_run(forecast_frame, splits, levels)
    actual_annual = np.array([results[h]["actual"] for h in results], dtype=float)
    predicted_annual = np.array([results[h]["mean"] for h in results], dtype=float)
    distribution = evaluate.distribution_metrics(actual_annual, predicted_annual, samples)
    cfg["_distribution"] = distribution

    run_payload = export.build_run(
        cfg, forecast_frame, results, splits, evaluation, baseline_evaluation=baseline_eval
    )
    export.write_dashboard(cfg, run_payload, frame)
    export.write_inference(cfg, run_payload, forecast_frame, splits, frame)

    annual_table = pd.DataFrame(
        {
            "household_id": list(results),
            "actual_annual": actual_annual,
            "predicted_mean": predicted_annual,
            "p10": [results[h]["p10"] for h in results],
            "p90": [results[h]["p90"] for h in results],
            "prob_meet_threshold": [results[h].get("prob_meet") for h in results],
        }
    )
    annual_table.to_csv(outputs / f"annual_essr_{identity['key']}.csv", index=False)

    validation_rows = []
    for label, payload in (("SeasonalNaive", baseline_eval), (identity["label"], evaluation)):
        for row in payload.get("point", []):
            validation_rows.append({"model": label, **row})
    pd.DataFrame(validation_rows).to_csv(outputs / f"validation_{identity['key']}.csv", index=False)

    if figures:
        try:
            plots.make_figures(cfg, run_payload)
        except ImportError:
            _log("   matplotlib not installed; skipped figures")

    _log("")
    _log(f"   model comparison (mean over households)")
    _log(f"   {'model':28s} {'variable':8s} {'MAE':>9s} {'RMSE':>9s} {'MASE':>7s}")
    for label, payload in (("SeasonalNaive", baseline_eval), (identity["label"], evaluation)):
        for row in payload.get("point", []):
            mase_text = f"{row['MASE']:7.3f}" if row.get("MASE") is not None else "      -"
            _log(
                f"   {label[:28]:28s} {row['variable']:8s} {row['MAE']:9.1f} "
                f"{row['RMSE']:9.1f} {mase_text}"
            )
    if evaluation.get("coverage"):
        coverage = evaluation["coverage"]
        _log(
            f"   80% interval coverage: {coverage['overall']:.1f}% overall "
            f"({', '.join(f'{k} {v:.1f}%' for k, v in coverage['by_variable'].items())})"
        )
    _log(
        f"   annual ESSR: MAE {distribution['mae_annual']:.4f}, "
        f"KS {distribution['ks_stat']:.3f} (p={distribution['ks_p']:.3f}), "
        f"Wasserstein {distribution['wasserstein']:.4f}"
    )
    _log(f"== done in {time.perf_counter() - started:.1f}s")
    return run_payload


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=["standin", "chronos"], default="standin")
    parser.add_argument("--model", help="fine-tuned Chronos checkpoint directory")
    parser.add_argument("--data", help="override data_path from config.yaml")
    parser.add_argument("--train-months", type=int)
    parser.add_argument("--scenarios", type=int)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--reuse", action="store_true", help="reuse cached forecasts if present")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--config")
    args = parser.parse_args(argv)

    run(
        backend=args.backend,
        model=args.model,
        data=args.data,
        train_months=args.train_months,
        scenarios=args.scenarios,
        threshold=args.threshold,
        reuse=args.reuse,
        figures=not args.no_figures,
        config=args.config,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
