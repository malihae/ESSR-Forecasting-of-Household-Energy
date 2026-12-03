"""FastAPI service for the ESSR dashboard.

Run locally:

    uvicorn api.index:app --reload
    # http://localhost:8000

On Vercel the same object is imported as a serverless function. The service
reads ``data_export/inference.json``, which the offline pipeline writes. It
needs numpy, fastapi and pydantic only, so the deployed bundle stays small.

Endpoints
---------
GET  /api/health            service and run availability
GET  /api/meta              dataset, split and quantile grid
GET  /api/households        household ids for a run
GET  /api/household/{id}    quantile forecasts and copula matrix
POST /api/whatif            Monte Carlo scenario with PV/demand/gas scaling

The interactive schema (``/api/docs``) and its OpenAPI file are switched off
unless ``ESSR_API_DOCS=1`` is set, so the public deployment answers only the
endpoints the dashboard calls.
"""

from __future__ import annotations

import json
import os
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.monte_carlo import simulate, summarize

VERSION = "1.0.0"
ROOT = Path(__file__).resolve().parents[1]
INFERENCE_PATH = ROOT / "data_export" / "inference.json"
PUBLIC_DIR = ROOT / "public"

def docs_enabled() -> bool:
    """Interactive docs are a local convenience, not part of the public site."""
    return os.environ.get("ESSR_API_DOCS", "").strip().lower() in {"1", "true", "yes", "on"}


app = FastAPI(
    title="Household energy self-sufficiency forecasting",
    version=VERSION,
    description=(
        "Probabilistic annual ESSR from Chronos quantile forecasts and a "
        "Gaussian-copula Monte Carlo."
    ),
    docs_url="/api/docs" if docs_enabled() else None,
    redoc_url=None,
    openapi_url="/api/openapi.json" if docs_enabled() else None,
)


class Scenario(BaseModel):
    household_id: str = Field(min_length=1, max_length=32, pattern=r"^[A-Za-z0-9_-]+$")
    run: str | None = Field(default=None, max_length=32)
    pv_scale: float = Field(default=1.0, ge=0.2, le=3.0, description="Multiply PV generation")
    demand_scale: float = Field(default=1.0, ge=0.2, le=3.0, description="Multiply electricity demand")
    gas_scale: float = Field(default=1.0, ge=0.2, le=3.0, description="Multiply gas demand")
    scenarios: int = Field(default=5000, ge=200, le=50_000)
    threshold: float = Field(default=0.5, ge=0.0, le=2.0, description="ESSR target for P(ESSR >= threshold)")


@lru_cache(maxsize=1)
def load_inference() -> dict:
    """Read the inference payload once per process."""
    if not INFERENCE_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail=(
                "data_export/inference.json is missing. Run `python -m src.pipeline` "
                "to build it, then redeploy."
            ),
        )
    try:
        with open(INFERENCE_PATH, encoding="utf-8") as handle:
            payload = json.load(handle)
    except (json.JSONDecodeError, OSError) as error:
        raise HTTPException(status_code=503, detail=f"inference payload unreadable: {error}") from error
    if not payload.get("runs"):
        raise HTTPException(status_code=503, detail="inference payload contains no runs")
    return payload


def select_run(payload: dict, requested: str | None) -> tuple[str, dict]:
    runs = payload["runs"]
    key = requested or payload.get("default_run") or ("chronos" if "chronos" in runs else next(iter(runs)))
    if key not in runs:
        raise HTTPException(
            status_code=404,
            detail=f"unknown run '{key}'; available: {', '.join(sorted(runs))}",
        )
    return key, runs[key]


def select_household(run: dict, household_id: str) -> dict:
    households = run.get("households", {})
    if household_id not in households:
        raise HTTPException(status_code=404, detail=f"unknown household '{household_id}'")
    return households[household_id]


def scenario_response(payload: dict, run_key: str, run: dict, entry: dict, body: Scenario) -> dict:
    levels = payload["levels"]
    scenarios = int(body.scenarios)
    maximum = int(payload.get("scenarios_max", 20_000))
    if scenarios > maximum:
        raise HTTPException(status_code=422, detail=f"scenarios must be <= {maximum}")

    quantiles = entry["quantiles"]
    seed = int(payload.get("seed", 42))

    def simulate_scenario(pv_scale: float, demand_scale: float, gas_scale: float):
        return simulate(
            np.asarray(quantiles["pv"], dtype=float) * pv_scale,
            np.asarray(quantiles["elec"], dtype=float) * demand_scale,
            np.asarray(quantiles["gas"], dtype=float) * gas_scale,
            np.asarray(entry["corr"], dtype=float),
            levels,
            scenarios=scenarios,
            seed=seed,
        )

    started = time.perf_counter()
    monthly, annual = simulate_scenario(body.pv_scale, body.demand_scale, body.gas_scale)
    result = summarize(monthly, annual, threshold=body.threshold)

    # Same seed and same draw count: the difference is the scenario's effect,
    # not simulation noise.
    reference_monthly, reference_annual = simulate_scenario(1.0, 1.0, 1.0)
    reference = summarize(reference_monthly, reference_annual, threshold=body.threshold)
    elapsed = (time.perf_counter() - started) * 1000.0

    return {
        "household_id": body.household_id,
        "run": run_key,
        "label": run.get("label", run_key),
        "mode": run.get("mode", ""),
        "scales": {"pv": body.pv_scale, "demand": body.demand_scale, "gas": body.gas_scale},
        "threshold": body.threshold,
        "scenarios": scenarios,
        **result,
        "reference": {
            "mean": reference["mean"],
            "p10": reference["p10"],
            "p90": reference["p90"],
            "prob_meet": reference.get("prob_meet"),
        },
        "delta_mean": result["mean"] - reference["mean"],
        "delta_prob_meet": (
            result["prob_meet"] - reference["prob_meet"]
            if result.get("prob_meet") is not None and reference.get("prob_meet") is not None
            else None
        ),
        "elapsed_ms": round(elapsed, 1),
    }


@app.get("/api/health")
def health() -> dict:
    try:
        payload = load_inference()
    except HTTPException as error:
        return JSONResponse(status_code=503, content={"status": "unavailable", "detail": error.detail})
    return {
        "status": "ok",
        "version": VERSION,
        "runs": sorted(payload["runs"]),
        "default_run": payload["runs"] and select_run(payload, None)[0],
        "generated_at": payload.get("generated_at"),
        "horizon": payload.get("horizon"),
        "levels": payload.get("levels"),
    }


@app.get("/api/meta")
def meta() -> JSONResponse:
    payload = load_inference()
    body = {
        "version": VERSION,
        "generated_at": payload.get("generated_at"),
        "dataset": payload.get("dataset"),
        "horizon": payload.get("horizon"),
        "levels": payload.get("levels"),
        "threshold": payload.get("threshold"),
        "scenarios_default": payload.get("scenarios_default"),
        "scenarios_max": payload.get("scenarios_max"),
        "runs": [
            {
                "key": key,
                "label": run.get("label"),
                "mode": run.get("mode"),
                "engine": run.get("engine"),
                "households": len(run.get("households", {})),
            }
            for key, run in payload["runs"].items()
        ],
    }
    return JSONResponse(body, headers={"Cache-Control": "public, max-age=300"})


@app.get("/api/households")
def households(run: str | None = Query(default=None, max_length=32)) -> dict:
    payload = load_inference()
    key, selected = select_run(payload, run)
    return {
        "run": key,
        "label": selected.get("label"),
        "households": sorted(selected.get("households", {})),
    }


@app.get("/api/household/{household_id}")
def household(household_id: str, run: str | None = Query(default=None, max_length=32)) -> dict:
    if not household_id.replace("-", "").replace("_", "").isalnum():
        raise HTTPException(status_code=422, detail="invalid household id")
    payload = load_inference()
    key, selected = select_run(payload, run)
    entry = select_household(selected, household_id)
    return {
        "run": key,
        "label": selected.get("label"),
        "mode": selected.get("mode"),
        "engine": selected.get("engine"),
        "household_id": household_id,
        "horizon": payload.get("horizon"),
        "levels": payload.get("levels"),
        "quantiles": entry["quantiles"],
        "corr": entry["corr"],
    }


@app.post("/api/whatif")
def whatif(body: Scenario) -> JSONResponse:
    payload = load_inference()
    key, run = select_run(payload, body.run)
    entry = select_household(run, body.household_id)
    result = scenario_response(payload, key, run, entry, body)
    return JSONResponse(result, headers={"Cache-Control": "no-store"})


@app.get("/api/export")
def export() -> FileResponse:
    path = ROOT / "public" / "data" / "dashboard.json"
    if not path.exists():
        raise HTTPException(status_code=503, detail="dashboard payload missing; run the pipeline")
    return FileResponse(path, media_type="application/json", headers={"Cache-Control": "public, max-age=300"})


@app.get("/api")
def api_index() -> dict:
    body = {
        "service": "Household ESSR forecasting API",
        "version": VERSION,
        "endpoints": [
            "/api/health",
            "/api/meta",
            "/api/households",
            "/api/household/{id}",
            "/api/whatif",
            "/api/export",
        ],
    }
    if docs_enabled():
        body["docs"] = "/api/docs"
    return body


if PUBLIC_DIR.exists():
    # Local development and Docker: the same process serves the dashboard.
    # On Vercel the static files in public/ are served by the platform, and the
    # function is only reached through /api/*, so this mount is unused there.
    # Vercel's built-in function route keeps the request path intact, which is
    # why the routes below need no prefix rewriting.
    app.mount("/", StaticFiles(directory=str(PUBLIC_DIR), html=True), name="site")
