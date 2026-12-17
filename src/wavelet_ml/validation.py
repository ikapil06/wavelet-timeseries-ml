"""Walk-forward splits with purging, so no training label peeks into the test window."""
from __future__ import annotations

from collections.abc import Iterator

import numpy as np


def purged_walk_forward(
    t1: np.ndarray,
    n_splits: int = 8,
    min_train: int = 1500,
    embargo: int = 0,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window walk-forward splits over row positions 0..len(t1)-1.

    Each test block comes strictly after its training data. A training row i is
    dropped (purged) if its label is only decided at t1[i] >= the test block's first
    row, because that label was formed using prices inside the test period.
    ``embargo`` adds extra rows of gap before the test block.
    """
    n = len(t1)
    test_size = (n - min_train) // n_splits
    if test_size <= 0:
        raise ValueError("Not enough rows for this many splits.")
    for k in range(n_splits):
        test_start = min_train + k * test_size
        test_end = n if k == n_splits - 1 else test_start + test_size
        candidates = np.arange(0, max(0, test_start - embargo))
        train = candidates[t1[candidates] < test_start]
        test = np.arange(test_start, test_end)
        yield train, test
