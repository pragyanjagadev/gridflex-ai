"""Phase 0 profiling. Usage:
  python scripts/phase0_profile.py --synthetic
  python scripts/phase0_profile.py --eta path/to/eta.csv --smard path/to/smard.csv [--eta-tz Europe/Berlin]
  python scripts/phase0_profile.py --eta path/to/eta.csv --fetch-smard
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gridflex.config import Settings  # noqa: E402
from gridflex.data import eta, smard, synthetic  # noqa: E402
from gridflex.data.profiling import profile  # noqa: E402
from gridflex.data.store import DataStore  # noqa: E402
from gridflex.schemas import Provenance  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--synthetic", action="store_true")
ap.add_argument("--eta")
ap.add_argument("--eta-tz", default="UTC")
ap.add_argument("--smard")
ap.add_argument("--fetch-smard", action="store_true")
ap.add_argument("--write-clean", action="store_true", help="write clean layer only if the quality gate passes")
a = ap.parse_args()

if a.synthetic:
    load, prices = synthetic.synthetic_load(), synthetic.synthetic_prices()
    kind = "synthetic"
else:
    load = eta.load_eta_csv(a.eta, source_tz=a.eta_tz)
    if a.fetch_smard:
        prices = smard.fetch_smard_prices(load.index.min(), load.index.max() + __import__("pandas").Timedelta(hours=1))
    else:
        prices = smard.load_smard_csv(a.smard)
    kind = "real"

settings = Settings.from_env()
out = settings.data_dir / "reports"
report = profile(load, prices, out)
print(f"Report written to {out}/profiling_report.md")
print("GATE:", "PASS" if not report["gate_failures"] else report["gate_failures"])
if a.write_clean and (not report["gate_failures"] or kind == "synthetic"):
    store = DataStore(settings.data_dir)
    store.write("load", load, Provenance(source=a.eta or "synthetic", dataset_kind=kind, license="CC BY 4.0" if kind == "real" else None,
                                         notes=eta.ETA_ATTRIBUTION if kind == "real" else "SYNTHETIC development data"))
    store.write("prices", prices, Provenance(source="SMARD" if kind == "real" else "synthetic", dataset_kind=kind,
                                             notes=smard.ATTRIBUTION if kind == "real" else "SYNTHETIC development data"))
    print("Clean layer written.")
