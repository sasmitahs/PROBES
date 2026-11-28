"""Independent completeness, provenance, and numerical audit of D6 p40 baselines."""

import csv
import io
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from run_extension import _cell_seed, atomic_json, digest, file_hash, method_seed, read_repeat, source_manifest
from shard_extension import D6, ROOT


OUTPUT = ROOT / "extension/production_d6_p40_baselines"
DATA = ROOT / "extension/data/covtype.data.gz"
METHODS = ("OLS", "Naive-equal-budget", "AdaSSP-supplied",
           "DiffPrivLib-modified-supplied", "BinAgg-supplied")


def checked_row(row, method, seed, n_train, n_test):
    if (row["method"] != method or row["seed"] != method_seed(seed, method)
            or row["n_train"] != n_train or row["n_test"] != n_test
            or not np.isfinite(row["seconds"]) or row["seconds"] < 0):
        raise ValueError(f"Invalid row identity: {method}")
    if row["status"] == "success":
        if (row["mse"] is None or not np.isfinite(row["mse"]) or row["mse"] < 0
                or len(row["coefficients"]) != 41
                or not np.isfinite(row["coefficients"]).all() or "error" in row):
            raise ValueError(f"Invalid successful row: {method}")
    elif row["status"] != "failure" or row["mse"] is not None or not row.get("error"):
        raise ValueError(f"Invalid failure row: {method}")


def audit():
    protocol = json.loads((OUTPUT / "protocol.json").read_text())
    parent = json.loads((D6 / "protocol.json").read_text())
    if (protocol["schema"] != 1 or protocol["parent_sha256"] != digest(parent)
            or protocol["worker_sha256"] != file_hash(OUTPUT.parent / "d6_p40_baselines.py")
            or protocol["methods"] != list(METHODS) or protocol["repeats"] != 100
            or protocol["method_timeout"] is not None
            or protocol["configs"] != [config for config in parent["configs"] if config["dimension"] == 40]
            or parent["mode"] != "production" or parent["repeats"] != 100
            or source_manifest("d6", DATA) != parent["sources"]):
        raise ValueError("Follow-up or frozen D6 inputs changed")
    grouped = {}
    record_hashes = {}
    for config in protocol["configs"]:
        values = {method: [] for method in ("S-PROBES",) + METHODS}
        for repeat in range(100):
            original_path = D6 / f"repeat-{digest(config)[:16]}-{repeat:04d}.json"
            original = read_repeat(original_path, digest(parent), config, repeat)
            seed = _cell_seed(42, 40, config["n_total"] // 40, repeat)
            if original["seed"] != seed or len(original["rows"]) != 1:
                raise ValueError("Frozen D6 repeat seed mismatch")
            n_train, n_test = original["rows"][0]["n_train"], original["rows"][0]["n_test"]
            checked_row(original["rows"][0], "S-PROBES", seed, n_train, n_test)
            values["S-PROBES"].append(original["rows"][0])
            path = OUTPUT / f"p40-e{config['epsilon']:g}-r{repeat:04d}.json"
            record = json.loads(path.read_text())
            checksum = record.pop("record_sha256", None)
            if (checksum != digest(record) or record["manifest_sha256"] != digest(protocol)
                    or record["original_sha256"] != file_hash(original_path)
                    or record["config"] != config or record["repeat"] != repeat
                    or record["seed"] != seed or record["metadata"] != original["metadata"]
                    or [row["method"] for row in record["rows"]] != list(METHODS)):
                raise ValueError(f"Invalid follow-up record: {path}")
            record_hashes[path.name] = file_hash(path)
            for row, method in zip(record["rows"], METHODS):
                checked_row(row, method, seed, n_train, n_test)
                values[method].append(row)
        grouped[config["epsilon"]] = values
    rows = []
    for epsilon, values in grouped.items():
        for method, records in values.items():
            successes = [row["mse"] for row in records if row["status"] == "success"]
            rows.append({"epsilon": epsilon, "method": method, "repeats": len(records),
                         "successes": len(successes), "failures": len(records) - len(successes),
                         "mean_mse": mean(successes) if len(successes) == 100 else None,
                         "sample_sd_mse": stdev(successes) if len(successes) == 100 else None})
    return {"protocol_sha256": file_hash(OUTPUT / "protocol.json"),
            "parent_protocol_sha256": file_hash(D6 / "protocol.json"),
            "record_sha256": record_hashes, "summary": rows}


def render(result):
    stream = io.StringIO()
    columns = ("epsilon", "method", "repeats", "successes", "failures", "mean_mse", "sample_sd_mse")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(result["summary"])
    return stream.getvalue()


def report(result):
    lines = ["# D6 Covertype p=40: baseline follow-up", "",
             "581,012 source rows; 80/20 split; original-unit test MSE. Each epsilon has "
             "100 paired repeats and independent method seeds. S-PROBES rows are from the "
             "immutable original D6 production run; the other five methods are separately "
             "registered follow-up runs.", "",
             "| epsilon | method | successes / 100 | failures | mean test MSE +/- sample SD |",
             "| ---: | :--- | ---: | ---: | ---: |"]
    for row in result["summary"]:
        value = (f"{row['mean_mse']:.6g} +/- {row['sample_sd_mse']:.6g}"
                 if row["successes"] == 100 else "N/A (incomplete or failed repeats)")
        lines.append(f"| {row['epsilon']:g} | {row['method']} | {row['successes']} / 100 "
                     f"| {row['failures']} | {value} |")
    lines += ["", "The original p=40 D6 schedule included S-PROBES alone. Synthetic "
              "AdaSSP was run at every synthetic p; this follow-up fills the missing D6 "
              "p=40 baseline cells. Full PROBES-plain and Ada-PROBES remain excluded: the "
              "frozen implementation rejects p>12, and their full tensor needs 2*3^p "
              "entries. OLS is non-private. D6's training-derived feature selection and "
              "normalization bounds are not privately accounted; the modified DiffPrivLib "
              "wrapper is not a library-default guarantee. Do not treat these as certified "
              "end-to-end privacy comparisons.", "",
              "Checksums and row-level provenance: audit.json; numerical summary: summary.csv.", ""]
    return "\n".join(lines)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = audit()
    csv_text = render(result)
    json_path, csv_path, report_path = (OUTPUT / "audit.json", OUTPUT / "summary.csv",
                                        OUTPUT / "RESULTS.md")
    if args.check:
        if (json.loads(json_path.read_text()) != result or csv_path.read_text() != csv_text
                or report_path.read_text() != report(result)):
            raise ValueError("D6 p40 audit exports differ")
    else:
        atomic_json(json_path, result)
        csv_path.write_text(csv_text)
        report_path.write_text(report(result))
    print(f"Audited {len(result['record_sha256'])} follow-up repeats across 3 epsilons")


if __name__ == "__main__":
    main()