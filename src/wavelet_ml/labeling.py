"""Triple-barrier labels with volatility-scaled barriers (Lopez de Prado, AFML ch. 3)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def ewm_daily_vol(log_price: pd.Series, span: int = 50) -> pd.Series:
    """Exponentially weighted daily volatility of log returns, known at each close."""
    return log_price.diff().ewm(span=span, min_periods=span).std()


def triple_barrier_labels(
    log_price: pd.Series,
    horizon: int = 10,
    barrier_mult: float = 1.5,
    vol_span: int = 50,
) -> pd.DataFrame:
    """Label each date by which barrier the price touches first over the next ``horizon`` days.

    Barriers sit at +/- barrier_mult * daily_vol * sqrt(horizon) around today's log price.
      label = 1  upper barrier first, or above today's price when time runs out
      label = 0  lower barrier first, or at/below today's price when time runs out
    ``t1`` is the position of the bar where the label was decided. The validation
    code uses it to purge training rows whose outcome overlaps the test period.
    """
    p = log_price.to_numpy(dtype=float)
    vol = ewm_daily_vol(log_price, vol_span).to_numpy()
    n = len(p)
    label = np.full(n, np.nan)
    t1 = np.full(n, -1, dtype=int)
    touched = np.zeros(n, dtype=int)  # +1 upper, -1 lower, 0 vertical barrier

    for t in range(n - horizon):
        if np.isnan(vol[t]):
            continue
        width = barrier_mult * vol[t] * np.sqrt(horizon)
        path = p[t + 1 : t + 1 + horizon] - p[t]
        up = np.flatnonzero(path >= width)
        dn = np.flatnonzero(path <= -width)
        first_up = up[0] if up.size else horizon
        first_dn = dn[0] if dn.size else horizon
        if first_up < first_dn:
            label[t], t1[t], touched[t] = 1, t + 1 + first_up, 1
        elif first_dn < first_up:
            label[t], t1[t], touched[t] = 0, t + 1 + first_dn, -1
        else:
            label[t], t1[t] = float(path[-1] > 0), t + horizon

    return pd.DataFrame({"label": label, "t1": t1, "barrier": touched}, index=log_price.index)
