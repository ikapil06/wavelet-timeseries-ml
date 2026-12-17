# Results

Data: brent-daily.csv, 1987-05-20 to 2026-12-15 (9,152 daily prices); 8,886 labelled rows after warm-up.
Wavelet db4, level 4, trailing window 256; triple barrier 1.5 x vol x sqrt(10), horizon 10 days; 8 purged walk-forward folds, first training set 2000 rows.

IDWT reconstruction max error: 5.33e-15  
MRA additivity max error: 7.11e-15

| features                                    | model    |   oos_auc |   fold_auc_mean |   fold_auc_std |   folds_auc_above_0.5 |   accuracy |   log_loss |   strategy_sharpe |   buy_hold_sharpe |
|:--------------------------------------------|:---------|----------:|----------------:|---------------:|----------------------:|-----------:|-----------:|------------------:|------------------:|
| baseline                                    | logistic |     0.503 |           0.52  |          0.028 |                     6 |      0.509 |      0.699 |             0.187 |             0.146 |
| baseline                                    | gbm      |     0.508 |           0.503 |          0.061 |                     6 |      0.505 |      0.771 |            -0.078 |             0.146 |
| baseline + causal wavelet                   | logistic |     0.52  |           0.526 |          0.047 |                     6 |      0.52  |      0.703 |             0.232 |             0.146 |
| baseline + causal wavelet                   | gbm      |     0.514 |           0.513 |          0.046 |                     6 |      0.51  |      0.772 |            -0.137 |             0.146 |
| baseline + causal wavelet (dev, slope only) | logistic |     0.505 |           0.52  |          0.028 |                     6 |      0.511 |      0.699 |             0.232 |             0.146 |
| baseline + causal wavelet (dev, slope only) | gbm      |     0.502 |           0.498 |          0.063 |                     4 |      0.498 |      0.773 |            -0.332 |             0.146 |
| baseline + LEAKY wavelet (dev, slope only)  | logistic |     0.766 |           0.772 |          0.037 |                     8 |      0.703 |      0.581 |             6.509 |             0.146 |
| baseline + LEAKY wavelet (dev, slope only)  | gbm      |     0.745 |           0.749 |          0.044 |                     8 |      0.682 |      0.61  |             5.179 |             0.146 |

## Permutation importance (gradient boosting, causal wavelet set, last test block)

|            |   AUC drop |
|:-----------|-----------:|
| vol_ratio  |     0.0241 |
| dist_ma200 |     0.0146 |
| wv_eD4     |     0.0138 |
| ret_10d    |     0.011  |
| wv_noise   |     0.0057 |
| wv_eD3     |     0.0033 |
| wv_dev     |     0.0033 |
| wv_slope   |     0.0032 |
| ret_1d     |     0.0018 |
| ret_5d     |     0.0014 |
