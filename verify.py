"""Verify local data, compressed records, summaries, and optional predictions."""

import argparse
import csv
import json
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import benchmark as bench
import tables


def verify(predictions=False):
    manifest = json.loads((bench.ROOT / "data/manifest.json").read_text())
    for name in manifest:
        bench.load_dataset(name)
    reference = list(csv.DictReader((bench.ROOT / "results/comparison.csv").open()))
    keys = [tuple(row[key] for key in ("table", "dataset", "p", "epsilon", "multiplier", "method"))
            for row in reference]
    if len(keys) != len(set(keys)) or len(keys) != len(tables.settings()["unique_printed_cells"]):
        raise ValueError("Printed-cell coverage is incomplete or duplicated")
    summary = {}
    record_count = prediction_count = 0
    minimum = 100
    for number in tables.EMPIRICAL:
        for case, records in tables.archived_records(number):
            record_count += len(records)
            aggregates = tables.aggregate(case, records, 100)
            for row in aggregates:
                minimum = min(minimum, row["successes"])
                summary[case["index"], row["method"]] = row
            if predictions:
                remaining = set(case["methods"])
                for record in records:
                    successful = [method for method in remaining if record["outcomes"][method]["status"] == "success"]
                    if not successful:
                        continue
                    _, _, test, truth, info = bench.data(case, record["repeat"])
                    for method in successful:
                        outcome = record["outcomes"][method]
                        coefficients = np.asarray(outcome["coefficients"])
                        prediction = info["y_min"] + info["y_scale"] * (coefficients[0] + test @ coefficients[1:])
                        mse = float(np.mean((truth - prediction)**2))
                        np.testing.assert_allclose(mse, outcome["mse"], rtol=2e-9, atol=1e-9)
                        remaining.remove(method)
                        prediction_count += 1
                    if not remaining:
                        break
                if remaining:
                    raise ValueError(f"No successful prediction for {case['index']}: {remaining}")
    for row in reference:
        aggregate = summary[int(row["case"]), row["method"]]
        if any(int(row[key]) != aggregate[key] for key in ("successes", "failures", "attempts")):
            raise ValueError("Summary outcome counts differ")
        if aggregate["value"] is None:
            if row["measured"]:
                raise ValueError("A failed-repetition cell has a success-only mean")
        else:
            np.testing.assert_allclose(aggregate["value"], float(row["measured"]), rtol=1e-12, atol=1e-12)
    if minimum < 1:
        raise ValueError("Some settings have no successful fits")
    return dict(status="passed", datasets=len(manifest), records=record_count,
                printed_cells=len(reference), predictions_recomputed=prediction_count,
                minimum_successful_repetitions=minimum)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", action="store_true")
    args = parser.parse_args()
    print(json.dumps(verify(args.predictions), indent=2))
