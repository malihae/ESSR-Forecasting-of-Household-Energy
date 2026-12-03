# Review notes

**Status:** working prototype for review. It implements the paper's forecasting
and simulation pipeline on an open dataset. It is not a reproduction of the
paper's numbers, and it should not be read as one.

## What has been built

| Component | Location | State |
| --- | --- | --- |
| Data acquisition and conversion | `src/fetch_public_data.py` | Runs from a public link; no manual download |
| Synthetic smoke-test data | `src/generate_mock_data.py` | Works; used by the tests |
| Chronos forecasting | `src/forecast.py` | Zero-shot and fine-tuned paths |
| Pooled fine-tuning driver | `src/train_chronos.py` | Exports Arrow, writes config, calls the official trainer |
| Stand-in forecaster | `src/forecast.py` | Labelled demo; calibrated on a backtest |
| Gaussian-copula Monte Carlo | `src/monte_carlo.py` | Equation-level implementation, positive-definite repair |
| Evaluation | `src/evaluate.py` | MAE, RMSE, MASE, coverage, pinball, KS, Wasserstein |
| Pipeline | `src/pipeline.py` | One command per backend; merges runs |
| API | `api/index.py` | Validated FastAPI service, numpy-only |
| Dashboard | `public/` | Static, no external libraries, responsive |
| Deployment | `vercel.json`, `Dockerfile`, `docs/DEPLOY.md` | Ready to deploy, not deployed by this repository |
| Tests | `tests/` | 41 tests, all passing locally |

## Evidence gathered

- The pipeline runs end to end on 39 public households, 36 months, and writes
  forecasts, metrics, four figures and both web payloads.
- The API was exercised over HTTP, not only imported: health, metadata,
  household lookup, scenario runs, 404s and 422s.
- Scenario compute is about 0.2 s for 5,000 scenarios on the development
  machine, deterministic for a fixed seed.
- The stand-in's 80% interval coverage on the public data is 76.5% for
  electricity and 83.1% for PV (86.5% overall including the constant gas
  series), after its calibration was changed from empirical residuals to a
  normal interval scaled from the backtest spread.
- Data aggregation was checked against the raw meter file: monthly GC totals
  reproduce the raw daily mean, and the prepared file's three-year total matches
  the per-year totals.
- The fine-tuning driver was dry-run end to end: 78 pooled series exported to
  Arrow, training YAML written with the intended context, horizon and step
  count. Training itself was not run (no GPU in this environment).

## Results on the public data

39 homes, 24 training months, 12-month holdout. Gas is absent, so ESSR is
PV ÷ electricity. Lower is better except coverage (target 80%).

| Model | PV MAE | PV MASE | Elec MAE | Elec MASE | Coverage 80% | Pinball | Annual ESSR MAE | KS (p) | Wasserstein |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Seasonal naive | 83.2 | 1.027 | 379.6 | 1.060 | — | — | — | — | — |
| Stand-in (demo) | 81.6 | 1.024 | 381.9 | 1.079 | 86.5% | 62.8 | 0.085 | 0.154 (0.75) | 0.045 |
| Chronos zero-shot | 127.6 | 1.560 | 482.1 | 1.225 | 69.4% | 72.9 | 0.128 | 0.256 (0.16) | 0.066 |

Interpretation:

- Zero-shot Chronos is less accurate than a seasonal random walk on this panel
  (MASE > 1) and its 80% intervals cover 54% of outcomes, so it is
  overconfident. The likely causes are the short monthly history, no covariates
  and no adaptation. This is consistent with the paper's decision to fine-tune,
  not evidence against the method.
- The stand-in is roughly level with seasonal naive and clearly better
  calibrated. It is still only a demo.
- Both models under-predict the mean annual ratio (actual 0.432; stand-in 0.393;
  Chronos 0.367). A fine-tuned checkpoint should be tested on the same split
  before drawing conclusions.

## What the numbers do and do not show

The public dataset is a substitute, not the paper's data. Three differences
matter most:

1. **No gas.** ESSR is PV ÷ electricity here. The paper's ratio includes gas,
   so a household with gas heating would score lower in the paper's definition.
2. **A shorter history.** 24 training months instead of 27, because the archive
   is three years long.
3. **A different sample.** 39 of 300 Ausgrid homes, with utility-side exclusion
   of extreme consumers in the first year. Not a random sample of households.

The Chronos run in this repository is **zero-shot**. Zero-shot results are a
property of the released checkpoint and this data, not of the paper's training
procedure. After a fine-tuned run, regenerate the dashboard and replace the
Chronos row above.

## Known limitations

1. **Private data.** The paper's HEMS dataset cannot be obtained, so exact
   reproduction is impossible. Any claim of matching the paper's numbers would
   be false.
2. **Covariates.** The paper lists weather and fuel-cell inputs but does not
   describe how they enter the model. They are not implemented.
3. **Unspecified hyperparameters.** Model size (`t5-small`), 1,000 fine-tuning
   steps, learning rate $10^{-3}$ and context length 24 are assumptions, not
   values taken from the paper.
4. **Stand-in model.** The fallback forecaster is a seasonal profile, not a
   foundation model. It exists to keep the demo and tests functional without a
   GPU. Its intervals are calibrated on a short backtest and should not be
   presented as a result of the paper's method.
5. **Scenario semantics.** The sliders multiply forecast levels. They do not
   model panel degradation, new loads, tariffs, batteries or behaviour.
6. **Statistical power.** The KS test compares 39 actual and 39 predicted
   annual ratios. A non-significant p-value is weak evidence of agreement; the
   statistic and Wasserstein distance are reported alongside it for that reason.
7. **MASE for constant series.** Gas has no variation in the public data, so
   MASE is undefined and shown as a dash. It is not zero.
8. **Deployment is not evidence.** The repository is deployable, but nothing is
   published from this working copy. A Vercel deployment must be performed by
   the owner of the account.
9. **No authentication or rate limiting.** The API is read-only and public by
   design. It has no per-user state, so there is nothing to protect, but a
   production deployment should still add platform rate limits if it is shared
   widely.
10. **Licence.** The data is CC BY 3.0 Australia and must be attributed. The
    self-hosted archive is a third-party copy; if it disappears, the fetch
    script needs a new URL.

## Suggested next steps

1. Run the Colab notebook to produce a fine-tuned checkpoint and replace the
   zero-shot run in `data_export/`. Compare MAE, MASE and pinball loss against
   the zero-shot and stand-in runs; the dashboard already supports two runs.
2. Decide how to represent gas. Options: keep PV ÷ electricity and state it
   clearly, or obtain a dataset with gas and re-run both models so the ratio
   matches the paper.
3. Ask the supervisor for the paper's hyperparameters and covariate handling. If
   they are available, the only code that changes is `src/train_chronos.py` and
   the feature assembly in `src/forecast.py`.
4. Extend the evaluation with a rolling-origin backtest over several test years
   instead of a single holdout. The public archive supports three origins.
5. If the paper's dataset can be shared under an agreement, the pipeline accepts
   it through `src/preprocess.py` with the same columns; no model code changes.

## How to verify quickly

```bash
pip install -r requirements-pipeline.txt
python -m src.pipeline --backend standin
pytest
uvicorn api.index:app --reload
```

Then open <http://localhost:8000>, change the household, and run one scenario.
`outputs/annual_essr_standin.csv` has the per-household numbers behind the
dashboard; `outputs/validation_standin.csv` has the metric table.
