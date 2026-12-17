import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wavelet_ml import wavelets as wv  # noqa: E402

rng = np.random.default_rng(42)


@pytest.mark.parametrize("wavelet", ["haar", "db4", "sym8"])
@pytest.mark.parametrize("n", [255, 256, 1001])
def test_idwt_perfectly_reconstructs(wavelet, n):
    x = np.cumsum(rng.normal(size=n))
    assert wv.reconstruction_error(x, wavelet, level=4) < 1e-9


def test_mra_components_add_back_to_signal():
    x = np.cumsum(rng.normal(size=777))
    comps = wv.mra(x, "db4", level=5)
    assert set(comps) == {"A5", "D5", "D4", "D3", "D2", "D1"}
    assert np.allclose(sum(comps.values()), x, atol=1e-9)


def test_denoising_moves_signal_closer_to_truth():
    t = np.linspace(0, 8 * np.pi, 2048)
    truth = np.sin(t) + 0.3 * np.sin(5 * t)
    noisy = truth + rng.normal(scale=0.4, size=t.size)
    clean = wv.denoise(noisy, "db4", level=5)
    assert np.mean((clean - truth) ** 2) < 0.3 * np.mean((noisy - truth) ** 2)


def test_cwt_finds_the_dominant_period():
    period = 32.0
    x = np.sin(2 * np.pi * np.arange(2048) / period)
    power, periods = wv.cwt_power(x, np.geomspace(4, 128, 80), "cmor1.5-1.0")
    peak = periods[np.argmax(power[:, 500:1500].mean(axis=1))]
    assert abs(peak - period) / period < 0.1


def _random_walk(n=700):
    idx = pd.bdate_range("2000-01-03", periods=n)
    return pd.Series(np.cumsum(rng.normal(scale=0.01, size=n)) + 4.0, index=idx)


def test_rolling_wavelet_features_never_look_ahead():
    """Changing the future must not change any feature value up to t."""
    p = _random_walk()
    cut = 500
    f_orig = wv.rolling_wavelet_features(p, window=128, level=3)
    p_shocked = p.copy()
    p_shocked.iloc[cut + 1 :] += rng.normal(scale=0.5, size=len(p) - cut - 1)
    f_shocked = wv.rolling_wavelet_features(p_shocked, window=128, level=3)
    pd.testing.assert_frame_equal(f_orig.iloc[: cut + 1], f_shocked.iloc[: cut + 1])


def test_full_sample_denoising_does_look_ahead():
    """Documents why the leaky variant is wrong: the past changes when the future does."""
    p = _random_walk()
    cut = 500
    f_orig = wv.leaky_wavelet_features(p)
    p_shocked = p.copy()
    p_shocked.iloc[cut + 1 :] += 0.5
    f_shocked = wv.leaky_wavelet_features(p_shocked)
    assert not np.allclose(f_orig["wv_dev"].iloc[cut - 5 : cut + 1], f_shocked["wv_dev"].iloc[cut - 5 : cut + 1])


def test_energy_shares_sum_to_one():
    f = wv.rolling_wavelet_features(_random_walk(400), window=128, level=3).dropna()
    shares = f[["wv_eD1", "wv_eD2", "wv_eD3", "wv_eA"]].sum(axis=1)
    assert np.allclose(shares, 1.0, atol=1e-9)
