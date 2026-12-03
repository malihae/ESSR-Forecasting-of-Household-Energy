# Household energy self-sufficiency, probabilistically forecast

A working implementation of the method in Yamasaki, Wu and Nagahara,
*Energies* 19(2), 362 (2026), doi:[10.3390/en19020362](https://doi.org/10.3390/en19020362):
Chronos quantile forecasts for solar, electricity and gas, joined by a Gaussian
copula into a Monte Carlo distribution of the annual energy self-sufficiency
ratio (ESSR).

It runs end to end on a public dataset, validates against a seasonal-naive
baseline, serves a scenario API, and ships a dashboard that needs no chart
library.

## What the dashboard shows

- The distribution of annual ESSR for one household, with the 10–90% band, the
  median, the actual test-year outcome and a target line.
- The chance of clearing a chosen ESSR target.
- Monthly ESSR fan chart against actuals.
- Predicted versus actual across all 39 households.
- A validation table for the selected model and the baseline.
- A what-if scenario: scale the roof, electricity and gas demand, move the
  target, rerun 5,000 scenarios in about 0.2 seconds.
- Two engines side by side: the Chronos run and a clearly labelled stand-in
  demo. Forecasts are precomputed offline; the page states that.

## Results on the public data

39 Ausgrid homes, 36 months (2010-07 to 2013-06), 24 training months and a
12-month holdout. Gas is absent from the dataset, so ESSR is PV ÷ electricity.
Lower is better except coverage, which should be near 80%.

| Model | PV MAE (MJ) | PV MASE | Elec MAE (MJ) | Elec MASE | 80% coverage | Pinball loss | Annual ESSR MAE | KS stat (p) | Wasserstein |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Seasonal naive | 83.2 | 1.027 | 379.6 | 1.060 | — | — | — | — | — |
| Stand-in (demo) | 81.6 | 1.024 | 381.9 | 1.079 | 86.5% | 62.8 | 0.085 | 0.154 (0.75) | 0.045 |
| Chronos zero-shot | 127.6 | 1.560 | 482.1 | 1.225 | 69.4% | 72.9 | 0.128 | 0.256 (0.16) | 0.066 |

What this says, plainly:

- **Zero-shot Chronos loses to seasonal naive here.** MASE above 1 means a
  seasonal random walk is more accurate. Its 80% intervals cover 54%, so they
  are overconfident on this short monthly panel. This is what foundation models
  do before adaptation, and it is the reason the paper fine-tunes.
- **The stand-in is roughly on par with seasonal naive** (better on PV, slightly
  worse on electricity). It is a demo forecaster, not evidence about the paper.
- **Annual distribution:** the actual mean ESSR is 0.432; the stand-in predicts
  0.393, Chronos 0.367. Both under-predict, Chronos more so.

The fine-tuning path is included but was not run here: it needs a GPU and the
official Chronos training extras. `notebooks/train_chronos_colab.ipynb` does it
in about 30 minutes on a free T4 and regenerates both runs. Until then, the
Chronos numbers above are zero-shot.

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements-pipeline.txt

python -m src.pipeline --backend standin   # rebuilds the demo run
uvicorn api.index:app --reload             # site on http://localhost:8000
pytest                                     # 41 tests
```

The committed `data_export/` and `public/data/` already contain both runs, so
the site works immediately after installing the API dependencies.

## Data

The public substitute is the **Ausgrid Solar Home Electricity Data**: 300 homes
with rooftop solar, half-hourly gross generation and general consumption,
July 2010 to June 2013, CC BY 3.0 Australia. Ausgrid no longer hosts it; the
archive used here is the self-hosted copy at
<https://pierreh.eu/downloads/Ausgrid_solar_home_data.zip>.

```bash
python -m src.fetch_public_data           # download, convert, select 39 homes
```

The script reads the yearly CSVs directly from the zip, sums the 48 half-hourly
columns per day, aggregates to months, converts kWh to MJ, and writes
`data/households.csv` plus a provenance file. See [docs/DATA.md](docs/DATA.md)
for columns, statistics and caveats.

The original HEMS data in the paper is private, so these results are not a
reproduction of the paper's numbers.

## Models

**Chronos** (`src/forecast.py`) loads a checkpoint and calls
`predict_quantiles` with 11 quantile levels and 100 samples. Zero-shot uses
`amazon/chronos-t5-small`; `--model <dir>` uses a fine-tuned checkpoint.

**Fine-tuning** (`src/train_chronos.py`) exports one GluonTS series per
household and variable, writes a training config (context 24, horizon 12,
1,000 steps, learning rate 1e-3) and calls the official Chronos trainer. A
`--dry-run` writes the Arrow file and YAML without training.

**Stand-in** (`src/forecast.py`) is a recency-weighted seasonal profile with
normal intervals whose spread comes from an expanding-origin backtest. It is
labelled a demo everywhere and exists so the pipeline, tests and hosted demo
work without torch.

The Monte Carlo (`src/monte_carlo.py`) is numpy-only: Spearman rank correlation,
nearest positive-definite projection, Cholesky factor, Gaussian copula, inverse
quantile mapping, and the annual ratio. A fixed seed makes results
reproducible. See [docs/METHODOLOGY.md](docs/METHODOLOGY.md) for the equations.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/health` | runs available, grid, generation time |
| GET | `/api/meta` | dataset, split, scenario limits |
| GET | `/api/households?run=` | household ids |
| GET | `/api/household/{id}?run=` | quantile forecasts and copula matrix |
| POST | `/api/whatif` | Monte Carlo scenario |
| GET | `/api/export` | dashboard payload |

```bash
curl -X POST http://localhost:8000/api/whatif \
  -H "Content-Type: application/json" \
  -d '{"household_id":"A001","run":"chronos","pv_scale":1.2,"demand_scale":0.9,"scenarios":5000,"threshold":0.6}'
```

Invalid scales return 422, unknown households and runs return 404, and a
missing payload returns 503 with the command that fixes it.

## Deploy

Live site: <https://essr-forecasting.vercel.app> — dashboard, both engines and
the scenario endpoint, deployed from this folder.

`public/` is static, `api/index.py` is a FastAPI function that Vercel mounts at
`/api`, and `vercel.json` only declares the function's file bundle.
`requirements.txt` holds numpy, fastapi and pydantic so the function stays
small; the pipeline dependencies live in `requirements-pipeline.txt`.

Full steps, the verification commands that were run against the live site, and
a troubleshooting table: [docs/DEPLOY.md](docs/DEPLOY.md). A Dockerfile is
included for non-Vercel hosts.

## Layout

```
api/index.py              FastAPI service (numpy only)
public/                   dashboard: index.html, app.js, styles.css, data/
src/fetch_public_data.py  public dataset -> monthly MJ
src/forecast.py           Chronos + stand-in
src/train_chronos.py      pooled fine-tuning driver
src/monte_carlo.py        copula simulation
src/evaluate.py           accuracy, calibration, distribution tests
src/pipeline.py           one command per backend
src/export.py             dashboard and inference payloads
tests/                    41 tests
docs/                     methodology, data, review, deployment
notebooks/                Colab fine-tuning notebook
data_export/              committed results the API reads
outputs/                  per-household CSVs and figures
```

## Status and limits

Read [docs/REVIEW.md](docs/REVIEW.md) before presenting results. The main
points: the paper's data is private; gas is missing from the public dataset; the
training window is 24 months instead of 27; weather and fuel-cell covariates are
not implemented; model size, steps, learning rate and context length are
assumptions. Nothing is published from this checkout.

## Citation and attribution

If you use this code, cite the paper:

> Yamasaki, Wu, Nagahara. *Energies* 19(2), 362 (2026).
> doi:10.3390/en19020362

Data: Ausgrid, *Solar Home Electricity Data*, CC BY 3.0 Australia, archived at
<https://pierreh.eu/downloads/Ausgrid_solar_home_data.zip>. Chronos:
Amazon Science, `amazon/chronos-forecasting`.
