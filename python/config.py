"""Every script reads its settings from here, so the cutoff and the boxes can't drift apart between steps."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
RESULTS = ROOT / "results"

# The paper carries the date 16 Dec 2026, and no data from after that day's close goes into any estimate.
CUTOFF = "2026-12-16"
CALIBRATION = ("2019-01-01", "2025-12-31")
HOLDOUT = ("2026-01-01", CUTOFF)

# Boxes are lon_min, lat_min, lon_max, lat_max and the same numbers sit in prereg/PREREGISTRATION.md, so change both or neither.
AOIS = {
    "gate": (56.15, 26.20, 56.65, 26.70),
    "fujairah": (56.30, 24.95, 56.75, 25.45),
    "yanbu": (37.95, 23.85, 38.35, 24.25),
    "ras_tanura": (50.05, 26.55, 50.45, 26.95),
    "kharg": (50.20, 29.10, 50.45, 29.35),
    "malacca": (100.70, 2.60, 101.10, 3.00),
}

# The chokepoints we compare Hormuz with, spelled the way PortWatch spells them.
CHOKEPOINTS = ["Strait of Hormuz", "Malacca Strait", "Bab el-Mandeb Strait", "Suez Canal", "Cape of Good Hope"]
