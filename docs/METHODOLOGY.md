# Methodology

This note describes exactly what the code does. Where the paper leaves a
setting unspecified, the choice made here is stated and marked as an assumption.

## 1. Quantity of interest

For household $h$ and month $m$, let $x_{h,m,\mathrm{pv}}$ be solar generation
and $x_{h,m,\mathrm{elec}}$, $x_{h,m,\mathrm{gas}}$ be electricity and gas
consumption, all in MJ. The monthly self-sufficiency ratio is

$$
r_{h,m} = \frac{x_{h,m,\mathrm{pv}}}{x_{h,m,\mathrm{elec}} + x_{h,m,\mathrm{gas}}},
$$

and the annual ratio used for planning is the ratio of annual totals,

$$
R_h = \frac{\sum_{m} x_{h,m,\mathrm{pv}}}{\sum_{m} \left(x_{h,m,\mathrm{elec}} + x_{h,m,\mathrm{gas}}\right)}.
$$

The annual ratio is not the average of the monthly ratios. A household can be
self-sufficient in summer and not in winter.

## 2. Data and split

The monthly table has one row per household and month and three targets. Each
household contributes a contiguous training window and the following 12 months
as the test year. The public dataset supports 24 training months; the paper
uses 27. Both give a 12-month horizon.

No scaling is applied to the targets before forecasting. Chronos normalises
internally, and the stand-in works on relative errors, so the MJ scale does not
need to be redefined.

## 3. Quantile forecasts

For each household and target, a forecaster returns a grid of quantiles for the
next 12 months,

$$
\hat{q}_{h,m,v}(\tau), \qquad \tau \in \{0.05, 0.1, \ldots, 0.9, 0.95\}.
$$

**Chronos.** A Chronos checkpoint is loaded through `BaseChronosPipeline` and
queried with `predict_quantiles`, so the quantiles come from the model's
distribution head rather than from post-processing samples. Each series is
forecast independently, as in the paper. The context is the full training
window. Zero-shot uses the released checkpoint; `--model` points at a
fine-tuned checkpoint directory.

**Pooled fine-tuning.** `src/train_chronos.py` exports one GluonTS series per
household and target (gas is skipped when it is constant), then writes a
training config and invokes the official Chronos `train.py`. The configuration
is: `amazon/chronos-t5-small`, 1,000 steps, learning rate $10^{-3}$, batch size
32, context length 24, prediction length 12, seed 42. These values are
assumptions; the paper does not publish them.

**Stand-in.** `StandinForecaster` is a placeholder for machines without torch:

1. A monthly profile is the recency-weighted mean of each calendar month
   (weights $0.75^{\text{years ago}}$).
2. The model is re-fitted at expanding origins inside the training window and
   relative errors $(y-\hat{y})/\max(\hat{y}, 0.05\bar{y})$ are collected.
3. The error spread is widened by $\sqrt{h}$ across horizons and by 10% to
   account for estimating it from a short backtest, then mapped through normal
   quantiles.

It is labelled "demo" in every output. It is not the paper's model, and its
accuracy is not evidence about the paper.

## 4. Gaussian copula

The three targets are correlated: sunny months have more PV and often different
consumption. The copula captures that without assuming a joint distribution.

1. Compute the Spearman rank correlation $\mathbf{P}$ of the three training
   series.
2. Project onto the positive-definite cone. For the eigendecomposition
   $\mathbf{P} = \mathbf{V}\mathbf{\Lambda}\mathbf{V}^\top$, replace
   $\mathbf{\Lambda}$ with $\max(\lambda_i, 10^{-6})$ and rescale the diagonal to
   one. Sample rank correlations over short windows are often indefinite; the
   Cholesky factor would otherwise fail.
3. Draw

$$
\mathbf{z}_s \sim \mathcal{N}(\mathbf{0}, \mathbf{P}), \qquad
u_{s,m,v} = \Phi(z_{s,m,v}),
$$

   where $\Phi$ is the standard normal CDF.
4. Map each uniform through the inverse quantile function for that month,

$$
x_{s,m,v} = \hat{F}^{-1}_{m,v}(u_{s,m,v}).
$$

The inverse is piecewise linear through the forecast quantiles and extended
linearly into the tails. Values are clipped at zero and forced to be monotone
in $\tau$, so a noisy forecast cannot produce crossing quantiles.

Finally,

$$
R_s = \frac{\sum_m x_{s,m,\mathrm{pv}}}{\sum_m (x_{s,m,\mathrm{elec}} + x_{s,m,\mathrm{gas}})},
\qquad
r_{s,m} = \frac{x_{s,m,\mathrm{pv}}}{x_{s,m,\mathrm{elec}} + x_{s,m,\mathrm{gas}}}.
$$

With 5,000 scenarios the mean, standard deviation, percentiles, the probability
of clearing a target $P(R \geq \tau_0)$, and a histogram are reported. A fixed
seed makes every number reproducible. Household-months with zero demand carry no
ratio and are reported as missing rather than as an infinite value.

## 5. Validation

Point accuracy, per household and variable:

- **MAE** — mean absolute error in MJ per month.
- **RMSE** — root mean squared error, sensitive to the largest misses.
- **MASE** — MAE divided by the in-sample seasonal-naive error, so values below
  1 beat a seasonal random walk. Undefined when the training series is constant
  (for example a missing gas channel); reported as a dash.

Probabilistic calibration:

- **80% interval coverage** — share of actual months inside the 10th–90th
  quantiles. Nominal is 80%; values far below mean overconfident intervals.
- **Mean pinball loss** — average quantile loss across all supplied quantiles.
  Lower is better, and it rewards sharpness as well as calibration.

Distribution across households:

- **KS statistic and p-value** — two-sample Kolmogorov–Smirnov test between the
  39 actual annual ratios and the 39 predicted means. With 39 observations the
  test has limited power; the statistic is reported as a descriptive measure of
  separation, not as proof of equivalence.
- **Wasserstein distance** — earth mover's distance between the same two sets,
  in ESSR units.
- **Bias** — mean predicted minus mean actual.

## 6. Scenario analysis

The interactive scenario multiplies the quantile grid of each target by a scale
before simulation:

$$
\tilde{q}_{m,\mathrm{pv}} = s_{\mathrm{pv}}\hat{q}_{m,\mathrm{pv}}, \quad
\tilde{q}_{m,\mathrm{elec}} = s_{\mathrm{d}}\hat{q}_{m,\mathrm{elec}}, \quad
\tilde{q}_{m,\mathrm{gas}} = s_{\mathrm{g}}\hat{q}_{m,\mathrm{gas}}.
$$

The same seed and draw count are used for the reference case ($s=1$), so the
reported difference reflects the scenario rather than simulation noise. This
models a larger roof, a change in demand, or a different gas connection while
keeping the forecast shape fixed. It does not model panel degradation,
efficiency changes, tariffs or behavioural response.

## 7. Reproducibility

```
python -m src.pipeline --backend standin
python -m src.pipeline --backend chronos --model <checkpoint>
pytest
```

Every stage is deterministic given the seed. `data_export/dashboard.json` and
`data_export/inference.json` are the artifacts the site and API read; both are
committed, so the deployment does not need to run the pipeline. Package versions
are pinned loosely in `requirements.txt` and `requirements-pipeline.txt`.

## 8. Deviations from the paper

| Item | Paper | This implementation | Reason |
| --- | --- | --- | --- |
| Households | 39 | 39 | Kept for comparability |
| Training window | 27 months | 24 months | Public archive spans three years |
| Gas | Metered | Zero in the public data | Ausgrid has no gas channel |
| Covariates (weather, fuel cell) | Listed | Not used | Paper does not specify how they enter the model |
| Chronos size | Not stated | `t5-small` | Assumption |
| Fine-tuning | Pooled | Pooled | As described |
| Steps / learning rate | Not stated | 1,000 / 1e-3 | Assumption |
| Context length | Not stated | 24 months | Assumption |
| Data | Private HEMS | Ausgrid solar homes | Only open substitute available |
