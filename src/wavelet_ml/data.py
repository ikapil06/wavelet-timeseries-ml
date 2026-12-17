"""Loading daily prices into a clean, date-indexed series."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def load_prices(path: str | Path, date_col: str = "Date", price_col: str = "Price") -> pd.Series:
    """Read a CSV of daily prices and return a sorted, de-duplicated price series.

    Works with any CSV that has a date column and a price column, e.g. an export
    from yfinance (``Date``, ``Close``) or the EIA Brent file in ``data/``.
    """
    df = pd.read_csv(path, usecols=[date_col, price_col], parse_dates=[date_col])
    s = (
        df.dropna()
        .drop_duplicates(subset=date_col, keep="last")
        .set_index(date_col)[price_col]
        .sort_index()
        .astype(float)
    )
    s = s[s > 0]  # log prices need positive values
    s.name = "price"
    return s


def log_returns(price: pd.Series) -> pd.Series:
    return np.log(price).diff().rename("ret")
