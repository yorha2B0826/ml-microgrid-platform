"""Rolling Walk-Forward splitter with Purging & Embargo to eliminate label overlap leakage.

Owner: Shared / Member 2 & Member 3

Reference: Marcos Lopez de Prado, *Advances in Financial Machine Learning* (Chapter 7).
"""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PurgedWalkForwardSplit:
    """Single walk-forward fold indices."""

    fold: int
    train_idx: np.ndarray
    test_idx: np.ndarray
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


class PurgedWalkForwardSplitter:
    """Time-series Rolling Walk-Forward splitter with Purging & Embargo.

    Parameters
    ----------
    train_days:
        Number of unique trading dates in each training window.
    test_days:
        Number of unique trading dates in each out-of-sample test window.
    purge_days:
        Number of trading dates purged at the end of the training window when label end times
        (`label_end_dates`) are not explicitly provided (e.g. equal to max holding period H).
    embargo_days:
        Extra buffer trading dates between the purged train end and test start.
    step_days:
        Step size between consecutive folds (defaults to `test_days`).
    """

    def __init__(
        self,
        train_days: int = 504,
        test_days: int = 63,
        purge_days: int = 10,
        embargo_days: int = 5,
        step_days: int | None = None,
    ) -> None:
        if train_days <= 0 or test_days <= 0:
            raise ValueError("train_days and test_days must be positive integers.")
        if purge_days < 0 or embargo_days < 0:
            raise ValueError("purge_days and embargo_days must be non-negative.")
        self.train_days = train_days
        self.test_days = test_days
        self.purge_days = purge_days
        self.embargo_days = embargo_days
        self.step_days = step_days or test_days

    def split(
        self,
        dates: pd.Series,
        label_end_dates: pd.Series | None = None,
    ) -> Iterator[PurgedWalkForwardSplit]:
        """Yield leak-free (train_idx, test_idx) splits over panel timestamps.

        When `label_end_dates` is supplied (for Triple-Barrier labels spanning variable horizons),
        any training sample whose `label_end_date >= test_start` is explicitly purged.
        """
        dt = pd.to_datetime(dates)
        unique_dates = pd.DatetimeIndex(sorted(dt.unique()))
        n_dates = len(unique_dates)

        gap = self.purge_days + self.embargo_days
        cursor = 0
        fold = 0

        while cursor + self.train_days + gap + self.test_days <= n_dates:
            train_start = unique_dates[cursor]
            train_end_raw = unique_dates[cursor + self.train_days - 1]
            test_start_pos = cursor + self.train_days + gap
            test_end_pos = test_start_pos + self.test_days - 1
            test_start = unique_dates[test_start_pos]
            test_end = unique_dates[test_end_pos]

            train_mask = (dt >= train_start) & (dt <= train_end_raw)
            if label_end_dates is not None:
                end_dt = pd.to_datetime(label_end_dates)
                train_mask &= end_dt < test_start

            test_mask = (dt >= test_start) & (dt <= test_end)

            train_idx = np.flatnonzero(train_mask.to_numpy())
            test_idx = np.flatnonzero(test_mask.to_numpy())

            if len(train_idx) > 0 and len(test_idx) > 0:
                yield PurgedWalkForwardSplit(
                    fold=fold,
                    train_idx=train_idx,
                    test_idx=test_idx,
                    train_start=train_start,
                    train_end=dt.iloc[train_idx].max(),
                    test_start=test_start,
                    test_end=test_end,
                )
                fold += 1

            cursor += self.step_days
