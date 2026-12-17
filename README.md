# Wavelet features for ML on financial time series

Daily Brent crude prices, 1987–2026 (9,152 observations). This repo covers the full workflow:

| Area | What's implemented | Where |
|---|---|---|
| **Wavelet analysis** | DWT multi-resolution decomposition (additive MRA), wavelet shrinkage denoising (VisuShrink, soft threshold), IDWT reconstruction with a perfect-reconstruction check, CWT scalogram (complex Morlet) | `src/wavelet_ml/wavelets.py` |
| **Feature engineering** | Causal, rolling-window wavelet features: distance from the denoised path, its slope, noise level, and how return energy splits across scales D1–D4/A4. Also standard return, volatility and moving-average features | `wavelets.py`, `features.py` |
| **Labeling** | Triple-barrier labels with volatility-scaled barriers | `labeling.py` |
| **Training and out-of-sample validation** | Expanding walk-forward with purging (no training label overlaps the test window). Logistic regression and gradient boosting. AUC, log loss, Brier score, and a long/short backtest with costs | `validation.py`, `run_pipeline.py` |
| **Leakage ablation** | Same features built two ways, causal vs full-sample denoising, to show how much a common wavelet mistake inflates results | `run_pipeline.py`, `tests/` |

## The main finding

Denoising the whole price series once and then building features from it is a common shortcut. It leaks the future, because the DWT filters at time *t* use prices after *t*.

| Features (gradient boosting) | OOS AUC | Backtest Sharpe |
|---|---|---|
| Baseline technical features | 0.508 | -0.08 |
| + causal wavelet features | 0.514 | -0.14 |
| + **leaky** wavelet features (full-sample denoise) | **0.745** | **5.18** |

The leaky version looks like a breakthrough, but it isn't achievable in live trading. The causal version is the honest result. With logistic regression, wavelet features raise out-of-sample AUC from 0.503 to 0.520 (mean per-fold AUC from 0.520 to 0.526). That's a small lift, and it's within fold-to-fold noise. That is what next-10-day direction on a liquid commodity usually looks like.

`tests/test_wavelets.py` checks this directly. It changes all future prices and asserts that no causal feature up to time *t* changes, and that the leaky one does.

![walk-forward AUC](reports/figures/04_walk_forward_auc.png)
![backtest](reports/figures/05_backtest_equity.png)

## Wavelet analysis

![MRA](reports/figures/01_mra_decomposition.png)

The five-level `db4` decomposition splits log price into a trend (A5) and detail bands from 2–4 days (D1) up to 32–64 days (D5). The bands add back to the original series with a maximum error of 7e-15.

![denoising](reports/figures/02_denoising.png)

![scalogram](reports/figures/03_cwt_scalogram.png)

The CWT scalogram shows volatility energy spreading from short to long periods during the Gulf War, 2008, the 2014–16 supply glut, COVID and 2022. Those are the regime shifts the energy-share features are designed to pick up.

## How it works

1. **Causal wavelet features** (`rolling_wavelet_features`). For each day *t*, only the trailing 256 days are used:
   - DWT, threshold the detail coefficients, then IDWT to get a denoised path.
   - `wv_dev` = today's log price minus the denoised value
   - `wv_slope` = 5-day slope of the denoised path
   - `wv_noise` = size of the removed noise relative to daily volatility
   - `wv_eD1..4`, `wv_eA` = share of return energy at each scale (from a periodized DWT)
2. **Triple-barrier labels**. Barriers sit at ±1.5 × EWMA daily vol × √10 around today's price, with a 10-day vertical barrier. The label is 1 if the upper barrier is hit first, or if price ends above today's level. The decision date `t1` is kept so overlapping labels can be purged.
3. **Purged walk-forward**. Eight expanding-window folds, each tested on about 3.4 years. The test blocks run from Dec 1997 to Dec 2026, about 29 years in total. Training rows whose label resolves inside the test block are removed.
4. **Evaluation**. Pooled and per-fold AUC, accuracy, log loss and Brier score. The backtest goes long or short on P(up) > 0.5 using next-day returns, with a 2 bp cost per position change.

## Run it

```bash
pip install -r requirements.txt
python run_pipeline.py                 # about 20 seconds; writes reports/results.md, results.json and figures
python -m pytest -q                    # 20 tests: reconstruction, MRA additivity, denoising, CWT, no look-ahead, labels, purging
```

Other assets: `python run_pipeline.py --csv prices.csv --price-col Close` (any CSV with a date and a price column, e.g. a yfinance export). Wavelet, decomposition level, window, horizon, barrier width, folds and costs are all CLI flags.

## Layout

```
data/brent-daily.csv          Brent spot, USD/bbl (EIA, via github.com/datasets/oil-prices)
src/wavelet_ml/wavelets.py    DWT / MRA / denoise / IDWT / CWT, causal and leaky feature builders
src/wavelet_ml/features.py    baseline return, volatility and moving-average features
src/wavelet_ml/labeling.py    triple-barrier labels
src/wavelet_ml/validation.py  purged walk-forward splitter
run_pipeline.py               end-to-end run, figures, results
tests/                        unit tests
reports/                      generated results and figures
```

## Limitations and next steps

- **Boundary effects:** the newest point in each trailing window sits on the DWT boundary, so causal features are noisier than their full-sample versions. That's the honest cost. A MODWT / à trous transform with causal filters would reduce it.
- **Calibration:** gradient boosting log loss (0.77) is worse than a constant 0.5 forecast (0.693), so its probabilities are overconfident. Stronger regularization or isotonic calibration on an inner fold would help. Logistic regression is better calibrated (0.70).
- **Statistical significance:** one asset and eight folds can't tell a 0.02 AUC lift apart from noise. The next steps would be to run across a panel of futures, use combinatorial purged CV, and report a deflated Sharpe ratio.
- **Labels:** the triple barrier is symmetric. Meta-labeling (a primary trend signal plus a secondary model for bet sizing) is a natural extension.
