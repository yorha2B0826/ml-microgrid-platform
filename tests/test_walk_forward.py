"""Unit tests verifying Purged & Embargoed Walk-Forward splitting prevents look-ahead leakage."""

import pandas as pd

from quant.validation.walk_forward import PurgedWalkForwardSplitter


def test_purged_walk_forward_no_label_overlap() -> None:
    dates = pd.bdate_range("2022-01-03", periods=120)
    # Simulate 2 stocks per trading day with a 10-day forward Triple-Barrier label horizon
    rows = []
    for d in dates:
        for sym in ("000001.SZ", "600519.SH"):
            rows.append({"date": d, "symbol": sym, "label_end": d + pd.Timedelta(days=14)})
    df = pd.DataFrame(rows)

    splitter = PurgedWalkForwardSplitter(
        train_days=60,
        test_days=20,
        purge_days=5,
        embargo_days=5,
    )
    splits = list(splitter.split(df["date"], label_end_dates=df["label_end"]))

    assert len(splits) >= 2
    for split in splits:
        # Strict temporal order: every training sample and its label end precede test_start
        assert df.iloc[split.train_idx]["date"].max() < split.test_start
        assert df.iloc[split.train_idx]["label_end"].max() < split.test_start
        assert len(set(split.train_idx).intersection(set(split.test_idx))) == 0
