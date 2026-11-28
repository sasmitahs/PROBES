"""Regenerate test data and check saved coefficients; replay selected Chen fits."""

import argparse
from collections import Counter
import hashlib
import json
import os
import time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

from runtime import ROOT, configure

configure()
import engine
import prepare
from audit import read_record
from reproduce import data


def check_predictions(dataset, dimension, multiplier, repeat, outcomes, measured_key):
    train, response, test, truth, info = data(dataset, dimension, multiplier, repeat)
    coefficients = np.asarray([outcome["coefficients"] for outcome in outcomes], dtype=float)
    if coefficients.shape != (len(outcomes), dimension + 1) or not np.isfinite(coefficients).all():
        raise ValueError(f"Invalid saved coefficients: {dataset}, p={dimension}")
    prediction = info["y_min"] + info["y_scale"] * (test @ coefficients[:, 1:].T + coefficients[:, 0])
    mse = np.mean((prediction - truth[:, None]) ** 2, axis=0)
    measured = np.sqrt(mse) if measured_key == "rmse" else mse
    expected = np.asarray([outcome[measured_key] for outcome in outcomes])
    np.testing.assert_allclose(measured, expected, rtol=2e-9, atol=1e-9,
                               err_msg=f"{dataset}, p={dimension}, repeat={repeat}")
    return train, response


def replay_chen(train, response, epsilon, seed, outcome):
    config = engine.configuration(len(response), train.shape[1], epsilon, "appendix_c1")
    config["gamma"] *= 4
    actual = engine.fit(np.column_stack((np.ones(len(train)), train)), response, seed, config)
    if actual["status"] != "success":
        raise ValueError(f"Replayed Chen fit failed: {actual}")
    np.testing.assert_allclose(actual["coefficients"], outcome["coefficients"], rtol=2e-9, atol=1e-10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-predictions", action="store_true",
                        help="Check all available IID test splits instead of first/last repeats")
    args = parser.parse_args()
    counts = Counter()
    started = time.monotonic()
    low = ROOT / "experiments/chen_synthetic_iid_c4_20261107/raw"
    for folder in sorted(low.iterdir()):
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.json")):
            record = read_record(path)
            repeat = record["repeat"]
            if not args.all_predictions and repeat not in (0, 99):
                continue
            p, multiplier = record["cell"]
            outcome = record["outcome"]
            if outcome["status"] != "success":
                raise ValueError(f"Archived Chen failure: {path}")
            train, response = check_predictions("iid", p, multiplier, repeat, [outcome], "mse")
            counts["chen_iid_predictions"] += 1
            if repeat in (0, 99):
                replay_chen(train, response, 1., record["noise_seed"], outcome)
                counts["chen_fits_replayed"] += 1
        print("Checked low-dimensional Chen", folder.name, flush=True)
    high = ROOT / "recorded/sprobes_iid_highp_20261109_v2/raw"
    for folder in sorted(high.glob("p*-m10000")):
        for path in sorted(folder.glob("*.json")):
            record = read_record(path)
            p, repeat = record["dimension"], record["repeat"]
            if not args.all_predictions and repeat not in (0, 99):
                continue
            outcomes = [value for value in record["outcomes"].values() if value["status"] == "success"]
            train, response = check_predictions("iid", p, 10000, repeat, outcomes, "mse")
            counts["iid_high_predictions"] += len(outcomes)
            if repeat in (0, 99):
                seed = int.from_bytes(hashlib.sha256(
                    f"iid-highp-20261109|{p}|10000|{repeat}|Chen".encode()).digest()[:4], "little")
                replay_chen(train, response, 1., seed, record["outcomes"]["Chen"])
                counts["chen_fits_replayed"] += 1
        print("Checked high-dimensional IID", folder.name, flush=True)
    for directory, epsilon05 in (("chen_c_sweep_20261106", False), ("chen_epsilon05_c4_20261107", True)):
        for path in sorted((ROOT / "recorded" / directory / "cells").glob("*-c4.json")):
            record = read_record(path)
            if epsilon05:
                dataset, p = record["cell"]
                epsilon = .5
            else:
                dataset, p, epsilon, constant = record["cell"]
                if epsilon not in (1, 10) or dataset == "D6":
                    continue
            outcomes = record["outcomes"]
            if len(outcomes) != 100 or any(outcome["status"] != "success" for outcome in outcomes):
                raise ValueError(f"Incomplete archived Chen cell: {path}")
            train, response = check_predictions(dataset, p, 0, 0, outcomes, "rmse")
            counts["chen_realworld_predictions"] += len(outcomes)
            for repeat in (0, 99):
                seed = int.from_bytes(hashlib.sha256(
                    f"chen-real-v1|{dataset}|{p}|{repeat}|42".encode()).digest()[:8], "big")
                replay_chen(train, response, epsilon, seed, outcomes[repeat])
                counts["chen_fits_replayed"] += 1
        print("Checked real-world Chen", directory, flush=True)
    joint = ROOT / "experiments/sprobes_joint_gaussian_tables_20261108/output"
    for path in sorted(joint.glob("*-p*-e*.json")):
        record = read_record(path)
        dataset = "D6" if record["benchmark"] == "d6_archived" else "correlated"
        multiplier = 0 if dataset == "D6" else 10000
        check_predictions(dataset, record["dimension"], multiplier, 0, record["records"], "rmse")
        counts["joint_release_predictions"] += len(record["records"])
    result = dict(status="passed", mode="all-predictions" if args.all_predictions else "first-and-last-iid",
                  counts=dict(counts), seconds=time.monotonic() - started,
                  note="All listed predictions recomputed on regenerated test data. Only counted Chen fits rerun; not a full fresh benchmark.")
    report = ROOT / "reports/replay.json"
    report.parent.mkdir(exist_ok=True)
    report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
