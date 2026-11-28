"""Verify fresh raw results and the one-success criterion without original paths."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def verify(predictions=False):
    plan = json.loads((ROOT / "provenance/plan.json").read_text())
    fingerprint = digest(plan)
    source_rows = list(csv.DictReader((ROOT / "every_cell.csv").open()))
    indexed = defaultdict(list)
    for row in source_rows:
        indexed[int(row["case"])].append(row)
    success_counts = []
    cases_checked = records_checked = predictions_checked = 0
    for case in plan["cases"]:
        counts = Counter()
        measurements = defaultdict(list)
        outcomes_for_prediction = {}
        for repeat in range(100):
            path = ROOT / "raw" / f"case-{case['index']:03d}" / f"{repeat:03d}.json"
            record = json.loads(path.read_text())
            checksum = record.pop("checksum")
            if (digest(record) != checksum or record["protocol"] != fingerprint
                    or record["case"] != case["index"] or record["repeat"] != repeat
                    or set(record["outcomes"]) != set(case["methods"])):
                raise ValueError(f"Corrupt or misidentified record: {path}")
            for method, outcome in record["outcomes"].items():
                text = (f"artifact-validation-v1|{case['dataset']}|{case['p']}|"
                        f"{case['multiplier'] or 10000}|{repeat}|{method}")
                seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "little")
                if outcome["seed"] != seed:
                    raise ValueError(f"Unexpected seed: {path}, {method}")
                if outcome["status"] == "failure":
                    if not outcome.get("error"):
                        raise ValueError(f"Missing failure explanation: {path}")
                    continue
                if outcome["status"] != "success" or not math.isfinite(outcome["mse"]):
                    raise ValueError(f"Invalid outcome: {path}")
                if not math.isclose(outcome["rmse"] ** 2, outcome["mse"], rel_tol=1e-12, abs_tol=1e-12):
                    raise ValueError(f"Metric identity mismatch: {path}")
                counts[method] += 1
                metric = "mse" if case["dataset"] == "iid" else "rmse"
                scale = 1000. if metric == "mse" else 1.
                measurements[method].append(outcome[metric] * scale)
                outcomes_for_prediction.setdefault(method, (repeat, outcome))
            records_checked += 1
        for method in case["methods"]:
            if counts[method] < 1:
                raise ValueError(f"No successful fit: {case['index']} {method}")
            success_counts.append(counts[method])
        for row in indexed[case["index"]]:
            method = row["method"]
            if (int(row["successes"]) != counts[method]
                    or int(row["attempts"]) != 100 or int(row["failures"]) != 100 - counts[method]):
                raise ValueError(f"Summary counts differ: {case['index']} {method}")
            if counts[method] == 100:
                mean = math.fsum(measurements[method]) / 100
                if not math.isclose(mean, float(row["measured"]), rel_tol=1e-12, abs_tol=1e-12):
                    raise ValueError(f"Summary mean differs: {case['index']} {method}")
            elif row["measured"] or row["status"] != "failed_repetitions":
                raise ValueError("Incomplete-success cell must not have a success-only mean")
        if predictions:
            import numpy as np
            import reproduce
            # Usually every method has a first-repeat success; group any exceptions by repeat.
            grouped = defaultdict(list)
            for method, (repeat, outcome) in outcomes_for_prediction.items():
                grouped[repeat].append((method, outcome))
            for repeat, outcomes in grouped.items():
                _, _, test, truth, info = reproduce.data(
                    case["dataset"], case["p"], case["multiplier"] or 10000, repeat)
                for method, outcome in outcomes:
                    coefficients = np.asarray(outcome["coefficients"])
                    predicted = info["y_min"] + info["y_scale"] * (coefficients[0] + test @ coefficients[1:])
                    mse = float(np.mean((truth - predicted) ** 2))
                    np.testing.assert_allclose(mse, outcome["mse"], rtol=2e-9, atol=1e-9)
                    predictions_checked += 1
        cases_checked += 1
    if len(source_rows) != len(plan["unique_printed_cells"]):
        raise ValueError("Printed-cell coverage differs from plan")
    result = dict(status="passed", criterion="at_least_one_success_per_method_setting",
                  cases=cases_checked, printed_cells=len(source_rows), records=records_checked,
                  minimum_successful_repetitions=min(success_counts),
                  predictions_recomputed=predictions_checked,
                  numerical_agreement_claim=False,
                  note="Timeouts/failures retained; one-success functionality is not full numerical reproduction.")
    (ROOT / "functionality.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", action="store_true",
                        help="Recompute at least one saved successful prediction per method and setting")
    args = parser.parse_args()
    print(json.dumps(verify(args.predictions), indent=2))
