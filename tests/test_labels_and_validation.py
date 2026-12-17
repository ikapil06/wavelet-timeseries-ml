import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wavelet_ml.labeling import triple_barrier_labels  # noqa: E402
from wavelet_ml.validation import purged_walk_forward  # noqa: E402


def _series(values):
    return pd.Series(values, index=pd.bdate_range("2020-01-01", periods=len(values)), dtype=float)


def test_upper_barrier_hit_first_gives_label_one():
    rng = np.random.default_rng(0)
    base = np.cumsum(rng.normal(scale=0.01, size=120))
    path = base.copy()
    path[101:] = path[100] + np.linspace(0.02, 0.4, 19)  # strong rally after t=100
    out = triple_barrier_labels(_series(path), horizon=10, barrier_mult=1.0, vol_span=20)
    assert out["label"].iloc[100] == 1
    assert out["barrier"].iloc[100] == 1
    assert 100 < out["t1"].iloc[100] <= 110


def test_lower_barrier_hit_first_gives_label_zero():
    rng = np.random.default_rng(1)
    path = np.cumsum(rng.normal(scale=0.01, size=120))
    path[101:] = path[100] - np.linspace(0.02, 0.4, 19)
    out = triple_barrier_labels(_series(path), horizon=10, barrier_mult=1.0, vol_span=20)
    assert out["label"].iloc[100] == 0
    assert out["barrier"].iloc[100] == -1


def test_last_horizon_rows_have_no_label():
    out = triple_barrier_labels(_series(np.cumsum(np.ones(200) * 0.001)), horizon=10, vol_span=20)
    assert out["label"].iloc[-10:].isna().all()


def test_purged_walk_forward_has_no_overlap_or_leak():
    n, horizon = 3000, 10
    t1 = np.arange(n) + horizon  # each label resolves 10 rows later
    for train, test in purged_walk_forward(t1, n_splits=5, min_train=1000):
        assert train.max() < test.min()  # training strictly before test
        assert (t1[train] < test.min()).all()  # no training label uses test-period prices
        assert test.min() - train.max() >= horizon  # purge gap is at least the label horizon


def test_walk_forward_covers_every_row_after_min_train_once():
    t1 = np.arange(2500) + 5
    tests = np.concatenate([te for _, te in purged_walk_forward(t1, n_splits=4, min_train=900)])
    assert np.array_equal(tests, np.arange(900, 2500))
