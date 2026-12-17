"""Wavelet tools: DWT multi-resolution analysis, denoising, IDWT reconstruction, CWT.

Two kinds of functions live here:

* Full-sample transforms (``mra``, ``denoise``, ``cwt_power``) for analysis and plots.
  They look at the whole series, so they must never be used to build model features.
* Causal transforms (``rolling_wavelet_features``, ``causal_denoise``) that only use
  data up to time t when producing the value at time t. These are the ones the
  model sees.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pywt


def max_level(n: int, wavelet: str) -> int:
    """Deepest DWT level that still makes sense for a series of length n."""
    return pywt.dwt_max_level(n, pywt.Wavelet(wavelet).dec_len)


def reconstruction_error(x: np.ndarray, wavelet: str = "db4", level: int = 4) -> float:
    """Max absolute error of IDWT(DWT(x)) vs x. Should be at floating-point precision."""
    x = np.asarray(x, dtype=float)
    coeffs = pywt.wavedec(x, wavelet, level=level, mode="symmetric")
    x_hat = pywt.waverec(coeffs, wavelet, mode="symmetric")[: len(x)]
    return float(np.max(np.abs(x - x_hat)))


def mra(x: np.ndarray, wavelet: str = "db4", level: int = 4) -> dict[str, np.ndarray]:
    """Additive multi-resolution analysis.

    Each component is rebuilt with IDWT from one band of coefficients (all others set
    to zero), so the components add back up to the original series:
        x = A_level + D_level + ... + D_1
    D_1 is the finest scale (2-4 day swings on daily data), A_level the smooth trend.
    """
    x = np.asarray(x, dtype=float)
    coeffs = pywt.wavedec(x, wavelet, level=level, mode="symmetric")
    out: dict[str, np.ndarray] = {}
    for i in range(len(coeffs)):
        keep = [c if j == i else np.zeros_like(c) for j, c in enumerate(coeffs)]
        comp = pywt.waverec(keep, wavelet, mode="symmetric")[: len(x)]
        name = f"A{level}" if i == 0 else f"D{level - i + 1}"
        out[name] = comp
    return out


def universal_threshold(detail_finest: np.ndarray, n: int) -> float:
    """VisuShrink threshold: sigma * sqrt(2 ln n), with sigma from the MAD of the finest details."""
    sigma = np.median(np.abs(detail_finest)) / 0.6745
    return float(sigma * np.sqrt(2.0 * np.log(n)))


def denoise(
    x: np.ndarray, wavelet: str = "db4", level: int = 4, mode: str = "soft"
) -> np.ndarray:
    """Wavelet shrinkage denoising: DWT -> threshold detail coefficients -> IDWT.

    The approximation band is kept untouched; only detail bands are shrunk.
    """
    x = np.asarray(x, dtype=float)
    coeffs = pywt.wavedec(x, wavelet, level=level, mode="symmetric")
    thr = universal_threshold(coeffs[-1], len(x))
    shrunk = [coeffs[0]] + [pywt.threshold(c, thr, mode=mode) for c in coeffs[1:]]
    return pywt.waverec(shrunk, wavelet, mode="symmetric")[: len(x)]


def cwt_power(
    x: np.ndarray, scales: np.ndarray, wavelet: str = "morl", sampling_period: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Continuous wavelet transform power |W(s, t)|^2 and the matching periods."""
    coefs, freqs = pywt.cwt(np.asarray(x, dtype=float), scales, wavelet,
                            sampling_period=sampling_period, method="fft")
    return np.abs(coefs) ** 2, 1.0 / freqs


def causal_denoise(
    x: np.ndarray, window: int = 256, wavelet: str = "db4", level: int = 4
) -> np.ndarray:
    """Denoised value at t using only x[t-window+1 .. t] (NaN during warm-up)."""
    x = np.asarray(x, dtype=float)
    out = np.full(len(x), np.nan)
    for t in range(window - 1, len(x)):
        out[t] = denoise(x[t - window + 1 : t + 1], wavelet, level)[-1]
    return out


def rolling_wavelet_features(
    log_price: pd.Series,
    window: int = 256,
    wavelet: str = "db4",
    level: int = 4,
    slope_lookback: int = 5,
) -> pd.DataFrame:
    """Causal wavelet features, one row per date, built from a trailing window only.

    For each date t, on the last ``window`` observations:
      * wv_dev      : log price minus its wavelet-denoised value (distance from the smooth path)
      * wv_slope    : slope of the denoised path over the last ``slope_lookback`` days
      * wv_noise    : size of the removed noise relative to daily volatility in the window
      * wv_eD1..DL  : share of return energy in each detail scale (which horizons drive volatility)
      * wv_eA       : share of return energy left in the approximation
    """
    p = log_price.to_numpy(dtype=float)
    r = np.diff(p, prepend=np.nan)
    n = len(p)
    cols = ["wv_dev", "wv_slope", "wv_noise"] + [f"wv_eD{j}" for j in range(1, level + 1)] + ["wv_eA"]
    feats = np.full((n, len(cols)), np.nan)

    for t in range(window, n):
        pw = p[t - window + 1 : t + 1]
        rw = r[t - window + 1 : t + 1]

        smooth = denoise(pw, wavelet, level)
        dev = pw[-1] - smooth[-1]
        slope = (smooth[-1] - smooth[-1 - slope_lookback]) / slope_lookback
        noise_share = np.std(pw - smooth) / (np.std(np.diff(pw)) + 1e-12)

        rc = pywt.wavedec(rw - rw.mean(), wavelet, level=level, mode="periodization")
        energy = np.array([np.sum(c ** 2) for c in rc])
        energy = energy / (energy.sum() + 1e-12)
        # rc = [A_L, D_L, ..., D_1]  ->  reorder to D1..DL, A
        e_details = energy[1:][::-1]
        feats[t] = [dev, slope, noise_share, *e_details, energy[0]]

    return pd.DataFrame(feats, index=log_price.index, columns=cols)


def leaky_wavelet_features(
    log_price: pd.Series, wavelet: str = "db4", level: int = 4, slope_lookback: int = 5
) -> pd.DataFrame:
    """The common mistake, kept on purpose for the leakage ablation.

    Denoising the whole series at once means the "smooth" value at t already knows
    prices after t. Models trained on this look great in backtests and fail live.
    """
    p = log_price.to_numpy(dtype=float)
    smooth = denoise(p, wavelet, level)
    slope = (smooth - np.roll(smooth, slope_lookback)) / slope_lookback
    slope[:slope_lookback] = np.nan
    return pd.DataFrame(
        {"wv_dev": p - smooth, "wv_slope": slope}, index=log_price.index
    )
