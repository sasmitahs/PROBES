"""Audit the uncapped high-p BinAgg recovery without rewriting parent records."""

import argparse
import csv
import math
from pathlib import Path
import statistics

import audit_extension as audit
from recover_binagg import METHOD, OUTPUT, manifest
from run_extension import digest, file_hash, method_seed
from shard_extension import SYNTHETIC, shard_config


def audit_recovery(output=OUTPUT, require_complete=True):
    output = Path(output)
    expected_manifest = manifest()
    audit.require(audit.load_json(output / "protocol.json") == expected_manifest,
                  "Recovery protocol mismatch")
    results = []
    expected_files = set()
    for index in (11, 12):
        directory, protocol, config = shard_config(index)
        audit.check_protocol(protocol)
        for repeat in range(100):
            path = output / f"binagg-p{config['dimension']}-{repeat:04d}.json"
            expected_files.add(path.name)
            if not path.exists():
                continue
            record = audit.load_json(path)
            checksum = record.pop("record_sha256", None)
            audit.require(checksum == audit.digest(record), f"Recovery checksum mismatch: {path}")
            audit.require(record["manifest_sha256"] == digest(expected_manifest) and
                          record["config"] == config and record["repeat"] == repeat,
                          f"Recovery identity mismatch: {path}")
            seed = (42 + config["dimension"] * 1000003 +
                    config["n_total"] // config["dimension"] * 10007 + repeat * 97) % (2**32 - 1)
            audit.require(record["cell_seed"] == seed and record["seed"] == method_seed(seed, METHOD)
                          and record["n_train"] == config["n_total"] * 4 // 5
                          and record["n_test"] == config["n_total"] // 5,
                          f"Recovery seed/split mismatch: {path}")
            original_path = directory / f"repeat-{digest(config)[:16]}-{repeat:04d}.json"
            if original_path.exists():
                original_rows = audit.check_record(original_path, protocol, config, repeat)
                original = audit.load_json(original_path)
                previous = next(row for row in original_rows if row["method"] == METHOD)
                audit.require(previous["status"] == "failure" and previous["error"].startswith("TimeoutError:")
                              and record["original_sha256"] == file_hash(original_path)
                              and record["original_path"] == str(original_path)
                              and record["other_rows"] is None,
                              f"Original timeout provenance mismatch: {path}")
                rows = [row for row in original_rows if row["method"] != METHOD]
            else:
                audit.require(record["original_sha256"] is None and record["original_path"] is None,
                              f"Unexpected original provenance: {path}")
                rows = record["other_rows"]
                audit.require(isinstance(rows, list), f"Missing other method rows: {path}")
            audit.require([row["method"] for row in rows] ==
                          [method for method in audit.expected_methods(config) if method != METHOD],
                          f"Other method coverage mismatch: {path}")
            for row in rows:
                audit.require(row["seed"] == method_seed(seed, row["method"]) and
                              row["n_train"] == record["n_train"] and row["n_test"] == record["n_test"],
                              f"Other row provenance mismatch: {path}")
                check_outcome(row, path)
            check_outcome(record, path)
            audit.require(record["seconds"] >= 0 and math.isfinite(record["seconds"]),
                          f"Invalid elapsed time: {path}")
            results.append((config, repeat, rows + [{"method": METHOD, **record}]))
    unexpected = {path.name for path in output.glob("binagg-*.json")} - expected_files
    audit.require(not unexpected, f"Unexpected recovery files: {unexpected}")
    audit.require(not require_complete or len(results) == 200,
                  f"Incomplete recovery: {len(results)}/200 repeats")
    return results


def check_outcome(row, path):
    audit.require(row["status"] in ("success", "failure"), f"Invalid status: {path}")
    if row["status"] == "success":
        audit.require(isinstance(row["mse"], (int, float)) and math.isfinite(row["mse"])
                      and row["mse"] >= 0 and len(row["coefficients"]) > 0
                      and all(math.isfinite(value) for value in row["coefficients"]),
                      f"Invalid success: {path}")
    else:
        audit.require(row["mse"] is None and isinstance(row.get("error"), str) and row["error"],
                      f"Invalid failure: {path}")


def export(output, report):
    report = Path(report)
    audit.require(not report.exists(), "Report destination already exists")
    results = audit_recovery(output)
    summary = []
    for dimension in (40, 60):
        subset = [rows for config, _, rows in results if config["dimension"] == dimension]
        for method in audit.expected_methods({"dataset": "synthetic", "dimension": dimension}):
            rows = [next(row for row in record if row["method"] == method) for record in subset]
            values = [row["mse"] for row in rows if row["status"] == "success"]
            summary.append({"dimension": dimension, "method": method, "success_count": len(values),
                            "failure_count": len(rows) - len(values), "expected_repeats": 100,
                            "mean_mse": statistics.mean(values) if len(values) == 100 else None,
                            "sample_sd_mse": statistics.stdev(values) if len(values) == 100 else None,
                            "success_only_mean_mse": statistics.mean(values) if values else None})
    report.mkdir(parents=True)
    with (report / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    (report / "RESULTS.md").write_text(
        "# Uncapped high-dimensional BinAgg recovery\n\n"
        "Original 300-second timeout records are preserved; later repeats were run separately. "
        "Only 100/100 successes get a headline mean and sample SD. No missing or failed "
        "outcomes are dropped. Synthetic test MSE is unscaled.\n\n"
        "| p | Method | Success/100 | Failures | Mean MSE | Sample SD |\n"
        "| --- | --- | ---: | ---: | ---: | ---: |\n" +
        "\n".join(f"| {row['dimension']} | {row['method']} | {row['success_count']} | "
                  f"{row['failure_count']} | {row['mean_mse']} | {row['sample_sd_mse']} |"
                  for row in summary) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.report:
        print(f"Audited {len(export(args.output, args.report))} method summaries")
    else:
        print(f"Audited {len(audit_recovery(args.output, require_complete=False))}/200 recovered repeats")