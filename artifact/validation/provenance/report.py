"""Independently aggregate all fresh outcomes and account for every printed cell."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

import run


def aggregates(plan):
    result = {}
    fingerprint = run.digest(plan)
    for case in plan["cases"]:
        records = []
        for repeat in range(plan["repeats"]):
            path = run.ROOT / "raw" / f"case-{case['index']:03d}" / f"{repeat:03d}.json"
            if not path.exists():
                continue
            value = json.loads(path.read_text())
            checksum = value.pop("checksum")
            if (run.digest(value) != checksum or value["protocol"] != fingerprint
                    or value["case"] != case["index"] or value["repeat"] != repeat
                    or set(value["outcomes"]) != set(case["methods"])):
                raise ValueError(f"Corrupt or misidentified repeat: {path}")
            for method, outcome in value["outcomes"].items():
                if outcome["seed"] != run.noise_seed(case, repeat, method):
                    raise ValueError(f"Noise seed mismatch: {path}, {method}")
                if outcome["status"] not in ("success", "failure"):
                    raise ValueError(f"Unknown outcome status: {path}, {method}")
                if outcome["status"] == "success":
                    if (not math.isfinite(outcome["mse"]) or outcome["mse"] < 0
                            or not math.isclose(outcome["rmse"] ** 2, outcome["mse"],
                                                rel_tol=1e-12, abs_tol=1e-12)):
                        raise ValueError(f"Invalid saved metric: {path}, {method}")
            records.append(value)
        for method in case["methods"]:
            outcomes = [record["outcomes"][method] for record in records]
            failures = [row for row in outcomes if row["status"] == "failure"]
            complete = len(outcomes) == plan["repeats"] and not failures
            metric = "mse" if case["dataset"] == "iid" else "rmse"
            scale = 1000. if metric == "mse" else 1.
            measured = sd = None
            if complete:
                values = [row[metric] * scale for row in outcomes]
                measured = math.fsum(values) / len(values)
                sd = math.sqrt(math.fsum((value - measured) ** 2 for value in values) / (len(values) - 1))
            key = (case["table"], case["dataset"], case["p"], case["epsilon"],
                   case["multiplier"], method)
            result[key] = dict(case=case["index"], attempts=len(outcomes),
                               successes=len(outcomes) - len(failures), failures=len(failures),
                               measured=measured, sample_sd=sd,
                               failure_messages=json.dumps(dict(Counter(row["error"] for row in failures))))
    return result


def comparison(plan, evidence):
    rows = []
    for cell in plan["unique_printed_cells"]:
        table, dataset, p, epsilon, multiplier, method = (
            cell[key] for key in ("table", "dataset", "p", "epsilon", "multiplier", "method"))
        if method == "OLS":
            epsilon = min(case["epsilon"] for case in plan["cases"]
                          if (case["table"], case["dataset"], case["p"], case["multiplier"])
                          == (table, dataset, p, multiplier))
        measured = evidence[table, dataset, p, epsilon, multiplier, method]
        row = cell | measured
        if measured["attempts"] != plan["repeats"]:
            row["status"] = "pending_repetitions"
        elif measured["failures"]:
            row["status"] = "failed_repetitions"
        else:
            expected = float(cell["printed"])
            difference = abs(measured["measured"] - expected)
            relative = difference / abs(expected) if expected else (0. if difference == 0 else None)
            half_ulp = .5 * 10. ** -cell["decimal_places"]
            row["relative_error"] = relative
            row["status"] = ("matches_rounding" if difference <= half_ulp + 1e-12
                             else "within_5_percent" if relative is not None and relative <= .05
                             else "disagrees_over_5_percent")
            row["standard_error"] = measured["sample_sd"] / math.sqrt(plan["repeats"])
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    plan = run.registered()
    rows = comparison(plan, aggregates(plan))
    output = run.ROOT / "reports"
    output.mkdir(exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    for name, subset in (("every_cell.csv", rows),
                         ("disagreements.csv", [row for row in rows if row["status"] == "disagrees_over_5_percent"]),
                         ("failures.csv", [row for row in rows if row["status"] == "failed_repetitions"])):
        with (output / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(subset)
    counts = dict(Counter(row["status"] for row in rows))
    result = dict(all_cells_attempted=not counts.get("pending_repetitions", 0),
                  all_cells_have_100_successes=not (counts.get("pending_repetitions", 0)
                                                   or counts.get("failed_repetitions", 0)),
                  all_cells_agree_within_5_percent=all(row["status"] in
                  ("matches_rounding", "within_5_percent") for row in rows),
                  printed_cells=len(rows), repetitions_per_setting=plan["repeats"], status=counts,
                  protocol_sha256=run.digest(plan), report_source_sha256=run.sha(Path(__file__)),
                  per_table={table: dict(Counter(row["status"] for row in rows if row["table"] == table))
                             for table in sorted({row["table"] for row in rows})},
                  note="Fresh deterministic validation seeds. Standard errors describe Monte Carlo variation, not multiple-comparison significance.")
    run.atomic_json(output / "completion.json", result)
    print(json.dumps(result, indent=2))
    if args.require_complete and not result["all_cells_attempted"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
