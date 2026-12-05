"""Data-quality checks shared by Phase 0 profiling and ingestion gates."""
from __future__ import annotations

import pandas as pd


def series_quality(df: pd.DataFrame, col: str, freq: str = "h") -> dict:
    idx = df.index
    if idx.tz is None or str(idx.tz) != "UTC":
        raise ValueError("index must be tz-aware UTC")
    dup = int(idx.duplicated().sum())
    full = pd.date_range(idx.min(), idx.max(), freq=freq)
    missing_ts = full.difference(idx)
    s = df[col]
    q = s.quantile([0.25, 0.75])
    iqr = q.iloc[1] - q.iloc[0]
    outliers = int(((s < q.iloc[0] - 3 * iqr) | (s > q.iloc[1] + 3 * iqr)).sum())
    return {
        "column": col,
        "start_utc": idx.min().isoformat(),
        "end_utc": idx.max().isoformat(),
        "rows": int(len(df)),
        "expected_rows": int(len(full)),
        "duplicate_timestamps": dup,
        "missing_timestamps": int(len(missing_ts)),
        "missing_timestamp_examples": [t.isoformat() for t in missing_ts[:5]],
        "null_values": int(s.isna().sum()),
        "min": float(s.min()), "max": float(s.max()), "mean": float(s.mean()),
        "negative_values": int((s < 0).sum()),
        "iqr3_outliers": outliers,
    }


def align(load: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Inner-join on exact UTC interval starts (overlap period only, DR §3.2)."""
    return load.join(prices, how="inner")


def quality_gate(report: dict, max_missing_frac: float = 0.02) -> list[str]:
    """Return list of gate failures (empty = pass)."""
    fails = []
    for key in ("load", "price"):
        r = report[key]
        if r["duplicate_timestamps"]:
            fails.append(f"{key}: duplicate timestamps")
        gap = (r["missing_timestamps"] + r["null_values"]) / max(r["expected_rows"], 1)
        if gap > max_missing_frac:
            fails.append(f"{key}: {gap:.2%} missing > {max_missing_frac:.0%}")
    # Negative load is NOT a failure: the ETA main board is net of on-site CHP generation (Phase 0).
    return fails
