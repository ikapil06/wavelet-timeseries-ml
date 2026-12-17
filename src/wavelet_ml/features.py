"""Baseline (non-wavelet) features. Every column at date t uses data up to t only."""
from __future__ import annotations

import numpy as np
import pandas as pd


def baseline_features(log_price: pd.Series) -> pd.DataFrame:
    r = log_price.diff()
    f = pd.DataFrame(index=log_price.index)
    for k in (1, 5, 10, 21, 63):
        f[f"ret_{k}d"] = log_price - log_price.shift(k)
    for k in (21, 63):
        f[f"vol_{k}d"] = r.rolling(k).std()
    f["vol_ratio"] = f["vol_21d"] / f["vol_63d"]
    ma50 = log_price.rolling(50).mean()
    ma200 = log_price.rolling(200).mean()
    f["dist_ma50"] = log_price - ma50
    f["dist_ma200"] = log_price - ma200
    f["zscore_21d"] = (r - r.rolling(21).mean()) / r.rolling(21).std()
    return f.replace([np.inf, -np.inf], np.nan)
