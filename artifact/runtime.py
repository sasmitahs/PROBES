"""Configure imports within this artifact, never from the author's workspace."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT / "experiments"
BASELINE = EXPERIMENTS / "probes_baseline_replication_20261103"


def configure():
    paths = (
        ROOT / "vendor/binagg/src",
        ROOT / "vendor/diffprivlib",
        BASELINE / "supplied/PROBES",
        BASELINE / "extension",
        EXPERIMENTS / "chen_realworld_20261105",
        EXPERIMENTS / "chen_information_weighted_p3_20261104",
        ROOT / "legacy",
    )
    for path in reversed(paths):
        sys.path.insert(0, str(path))

