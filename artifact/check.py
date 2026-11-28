"""Run focused recovered-algorithm and artifact checks in one test process."""

import os
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

from runtime import ROOT, configure

configure()
sys.path.insert(0, str(ROOT / "experiments/sprobes_joint_gaussian_tables_20261108"))

import pytest

if __name__ == "__main__":
    raise SystemExit(pytest.main([
        "-q", "-p", "no:cacheprovider",
        str(ROOT / "test_artifact.py"),
        str(ROOT / "experiments/chen_information_weighted_p3_20261104/test_algorithm.py"),
        str(ROOT / "experiments/chen_realworld_20261105/test_engine.py"),
        str(ROOT / "experiments/probes_baseline_replication_20261103/extension/test_mechanisms.py"),
        str(ROOT / "experiments/sprobes_joint_gaussian_tables_20261108/test_mechanism.py"),
    ]))
