"""Phase 0 profiling report (DR §7, §10). Run before freezing contracts."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from gridflex.data.quality import align, quality_gate, series_quality


def dst_days(idx: pd.DatetimeIndex, tz: str = "Europe/Berlin") -> list[dict]:
    loc = idx.tz_convert(tz)
    counts = pd.Series(1, index=loc.date).groupby(level=0).sum()
    return [{"date": str(d), "hours": int(n)} for d, n in counts.items() if n != 24]


def profile(load: pd.DataFrame, prices: pd.DataFrame, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    aligned = align(load, prices)
    report = {
        "load": series_quality(load, "load_kw"),
        "price": series_quality(prices, "price_eur_mwh"),
        "overlap": {
            "start_utc": aligned.index.min().isoformat(),
            "end_utc": aligned.index.max().isoformat(),
            "rows": int(len(aligned)),
        },
        "non_24h_local_days": dst_days(aligned.index),
        "negative_price_hours": int((prices["price_eur_mwh"] < 0).sum()),
        "negative_load_hours": int((load["load_kw"] < 0).sum()),
        "resolved": [
            "Timezone: naive Europe/Berlin wall clock (repeated 02:00 on fall-back, missing 02:00 on spring-forward).",
            "Sign: values are NET of on-site generation; negative hours = CHP surplus (mostly winter nights).",
            "v1 and v2 files agree exactly on overlap after localisation.",
        ],
        "open_questions": [
            "Is each value the mean power over the hour or an instantaneous sample? (energy = P*dt assumes mean)",
            "Does `Time` label the interval start or end? (assumed start; ask dataset author)",
            "Production schedule: is it the plan as known in advance, or revised after the fact? (blocks use as feature)",
            "Cause of the two 25-hour gaps (2024-08-31, 2025-02-27).",
        ],
    }
    report["gate_failures"] = quality_gate(report)
    (out_dir / "quality_report.json").write_text(json.dumps(report, indent=2))
    (out_dir / "profiling_report.md").write_text(_markdown(report))
    return report


def _markdown(r: dict) -> str:
    def tbl(d: dict) -> str:
        return "\n".join(f"| {k} | {v} |" for k, v in d.items() if not isinstance(v, list))
    lines = ["# Phase 0 Profiling Report", "",
             "## Load", "| field | value |", "|---|---|", tbl(r["load"]), "",
             "## Price", "| field | value |", "|---|---|", tbl(r["price"]), "",
             "## Overlap", "| field | value |", "|---|---|", tbl(r["overlap"]), "",
             f"Negative price hours: **{r['negative_price_hours']}**  ", f"Negative (net-export) load hours: **{r['negative_load_hours']}**", "",
             "## Resolved", *[f"- {q}" for q in r["resolved"]], "",
             "## Non-24h local days (DST)", *[f"- {d['date']}: {d['hours']} h" for d in r["non_24h_local_days"]], "",
             "## Gate", "PASS" if not r["gate_failures"] else "\n".join(f"- FAIL: {f}" for f in r["gate_failures"]), "",
             "## Open questions (must be resolved before schema freeze)",
             *[f"- [ ] {q}" for q in r["open_questions"]]]
    return "\n".join(lines) + "\n"
