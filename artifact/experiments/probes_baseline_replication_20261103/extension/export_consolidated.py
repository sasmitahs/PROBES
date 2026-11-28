"""Read-only consolidation of pinned production and uncapped recovery results.

Run only after all 100 repeats per original cell and both recovery cells finish.
"""

import argparse
import csv
import json
from pathlib import Path
import statistics

import audit_binagg_recovery as recovery_audit
import audit_extension as audit
from recover_binagg import OUTPUT
from shard_extension import D6, SYNTHETIC


SYNTHETIC_DIMENSIONS = (1, 2, 3, 4, 5, 6, 8, 12, 15, 20, 24, 40, 60)
D6_DIMENSIONS = (8, 15, 20, 40)
D6_EPSILONS = (.5, 1, 10)
REPEATS = 100


def summarize_recovered(records, configs, repeats=100):
    """Use recovery outcomes, not original timeout rows, for both high-p cells."""
    audit.require(set(configs) == {40, 60}, "Expected p40 and p60 recovery configs")
    expected = {(dimension, repeat) for dimension in configs for repeat in range(repeats)}
    actual = {}
    for config, repeat, rows in records:
        dimension = config["dimension"]
        key = (dimension, repeat)
        audit.require(config == configs.get(dimension) and type(repeat) is int and key in expected,
                      f"Unexpected recovery identity: {key}")
        audit.require(key not in actual, f"Duplicate recovery repeat: {key}")
        audit.require([row.get("method") for row in rows] == audit.expected_methods(config),
                      f"Recovery methods mismatch: {key}")
        for row in rows:
            recovery_audit.check_outcome(row, key)
        actual[key] = rows
    audit.require(set(actual) == expected,
                  f"Missing recovery repeats: {len(expected - actual.keys())}/{len(expected)}")

    summaries = {}
    for dimension, config in configs.items():
        summary = {}
        applicable = audit.expected_methods(config)
        for label, method in audit.METHODS.items():
            if method not in applicable:
                summary.update({f"{label}_status": "NA", f"{label}_success_count": 0,
                                f"{label}_failure_count": 0, f"{label}_missing_count": 0,
                                f"{label}_mean_mse": None, f"{label}_sample_sd_mse": None})
                continue
            rows = [next(row for row in actual[dimension, repeat] if row["method"] == method)
                    for repeat in range(repeats)]
            values = [row["mse"] for row in rows if row["status"] == "success"]
            complete = len(values) == repeats
            summary.update({f"{label}_status": "COMPLETE" if complete else "INCOMPLETE",
                            f"{label}_success_count": len(values),
                            f"{label}_failure_count": repeats - len(values),
                            f"{label}_missing_count": 0,
                            f"{label}_mean_mse": statistics.mean(values) if complete else None,
                            f"{label}_sample_sd_mse": statistics.stdev(values) if complete and repeats > 1 else None})
        summaries[dimension] = summary
    return summaries


def consolidate(original, recovered, recovery_manifest):
    """Merge validated auditor outputs without treating replaced timeouts as failures."""
    expected = {("synthetic", dimension, 1, 10000 * dimension)
                for dimension in SYNTHETIC_DIMENSIONS}
    expected.update(("d6", dimension, epsilon, 581012)
                    for dimension in D6_DIMENSIONS for epsilon in D6_EPSILONS)
    by_config = {}
    for summary in original:
        key = tuple(summary[name] for name in ("dataset", "dimension", "epsilon", "n_total"))
        audit.require(key in expected and key not in by_config, f"Unexpected/duplicate config: {key}")
        audit.require(summary["mode"] == "production" and summary["expected_repeats"] == REPEATS,
                      f"Not a 100-repeat production config: {key}")
        if key[0] != "synthetic" or key[1] not in (40, 60):
            audit.require(summary["present_repeats"] == REPEATS and summary["missing_repeats"] == 0,
                          f"Missing original repeats: {key}")
        by_config[key] = summary
    audit.require(set(by_config) == expected, f"Missing production configs: {expected - by_config.keys()}")
    fingerprints = {dataset: {summary["protocol_sha256"] for key, summary in by_config.items()
                              if key[0] == dataset} for dataset in ("synthetic", "d6")}
    audit.require(all(len(values) == 1 for values in fingerprints.values()),
                  "Inconsistent original protocol fingerprints")
    synthetic_fingerprint = next(iter(fingerprints["synthetic"]))
    audit.require(recovery_manifest["parent_sha256"] == synthetic_fingerprint and
                  recovery_manifest["method"] == "BinAgg-supplied" and
                  recovery_manifest["dimensions"] == [40, 60] and
                  recovery_manifest["repeats"] == REPEATS and
                  recovery_manifest["method_timeout"] is None,
                  "Recovery protocol does not match the synthetic production protocol")
    high_configs = {dimension: {"dataset": "synthetic", "dimension": dimension,
                                "epsilon": 1, "n_total": 10000 * dimension}
                    for dimension in (40, 60)}
    high_metrics = summarize_recovered(recovered, high_configs, REPEATS)

    rows = []
    for key in sorted(expected, key=lambda item: (item[0] != "synthetic", item[1], item[2])):
        summary = by_config[key]
        dataset, dimension, epsilon, total = key
        high = dataset == "synthetic" and dimension in high_configs
        metrics = high_metrics[dimension] if high else summary
        config = {"dataset": dataset, "dimension": dimension, "epsilon": epsilon, "n_total": total}
        for label, method in audit.METHODS.items():
            applicable = method in audit.expected_methods(config)
            if dataset == "d6" and not applicable:
                continue
            status = metrics[f"{label}_status"]
            successes = metrics[f"{label}_success_count"]
            failures = metrics[f"{label}_failure_count"]
            missing = metrics[f"{label}_missing_count"]
            mean = metrics[f"{label}_mean_mse"]
            deviation = metrics[f"{label}_sample_sd_mse"]
            audit.require((status == "NA" and successes == failures == missing == 0 and
                           mean is None and deviation is None) if not applicable else
                          (status in ("COMPLETE", "INCOMPLETE") and
                           successes + failures + missing == REPEATS and
                           (status == "COMPLETE") == (successes == REPEATS) and
                           (mean is not None and deviation is not None) == (status == "COMPLETE")),
                          f"Invalid method counts/metrics: {key} {method}")
            source = ("uncapped recovery" if method == "BinAgg-supplied" else
                      "recovery-audited other rows") if high else "original production auditor"
            rows.append({"dataset": dataset, "mode": "production", "dimension": dimension,
                         "epsilon": epsilon, "n_total": total, "method": method,
                         "source": source, "protocol_sha256": summary["protocol_sha256"],
                         "recovery_parent_sha256": synthetic_fingerprint if high else "",
                         "recovery_manifest_sha256": audit.digest(recovery_manifest) if high else "",
                         "original_present_repeats": summary["present_repeats"],
                         "expected_repeats": REPEATS, "success_count": successes,
                         "failure_count": failures, "missing_count": missing, "status": status,
                         "mean_mse_x1000": mean * 1000 if mean is not None else None,
                         "sample_sd_mse_x1000": deviation * 1000 if deviation is not None else None})
    return rows


def render_results(rows, original, manifest, current_failures, designs):
    indexed = {(row["dataset"], row["dimension"], row["epsilon"], row["method"]): row
               for row in rows}

    def cell(dataset, dimension, epsilon, method):
        row = indexed[dataset, dimension, epsilon, method]
        if row["status"] == "NA":
            return "NA (not run)"
        if row["status"] != "COMPLETE":
            return (f"INCOMPLETE (success={row['success_count']}, "
                    f"failed={row['failure_count']}, missing={row['missing_count']})")
        return f"{row['mean_mse_x1000']:.10g} +/- {row['sample_sd_mse_x1000']:.10g}"

    lines = ["# Consolidated Extension Results", "",
             "Production results only; test MSE * 1000 (mean +/- sample SD, ddof=1).",
             "A headline value requires 100/100 successful repeats. Failed cells show no "
             "success-only mean; absent repeat records prevent export. NA means the "
             "method was not run for that configuration.", "",
             "The original p40/p60 300-second timeout records remain in their input directory. "
             "Every high-p method cell here comes from the independently audited recovery "
             "records: BinAgg was rerun without a method cap; other rows were checked "
             "against original records where present or recorded with the recovery when absent. "
             "Original timeouts are not counted as current failures; recovery failures are.", "",
             "## Synthetic (epsilon=1, n_total=10000*p, 80/20 split)", "",
             "| p | n_total | " + " | ".join(audit.METHODS.values()) + " |",
             "| ---: | ---: | " + " | ".join("---:" for _ in audit.METHODS) + " |"]
    for dimension in SYNTHETIC_DIMENSIONS:
        lines.append("| " + " | ".join([str(dimension), str(10000 * dimension)] +
                     [cell("synthetic", dimension, 1, method) for method in audit.METHODS.values()]) + " |")
    lines += ["", "## D6 Covertype (n_total=581012, S-PROBES only)", "",
              "| p | epsilon | n_total | S-PROBES |", "| ---: | ---: | ---: | ---: |"]
    for dimension in D6_DIMENSIONS:
        for epsilon in D6_EPSILONS:
            lines.append(f"| {dimension} | {epsilon:g} | 581012 | " +
                         cell("d6", dimension, epsilon, "S-PROBES") + " |")
    synthetic_fingerprint = next(row["protocol_sha256"] for row in rows
                                 if row["dataset"] == "synthetic")
    d6_fingerprint = next(row["protocol_sha256"] for row in rows if row["dataset"] == "d6")
    lines += ["", "## Audit and Provenance", "",
              f"- Original synthetic production protocol SHA256: {synthetic_fingerprint}",
              f"- Original D6 production protocol SHA256: {d6_fingerprint}",
              f"- Uncapped recovery manifest SHA256: {audit.digest(manifest)}",
              f"- Synthetic input: {SYNTHETIC}", f"- D6 input: {D6}",
              f"- Uncapped recovery input: {OUTPUT}",
              "- Both original datasets were checked for pinned source hashes, protocol "
              "fingerprints, record checksums, and repeat/method identities by the original auditor.",
              "- Recovery was checked against its parent protocol and each original "
              "timeout or separately saved other-method rows by the recovery auditor.",
              "- D6 train-derived selection/bounds are not privately accounted. "
              "Supplied baselines are labeled as supplied; DiffPrivLib is modified. "
              "Naive equal-budget splitting and full PROBES are synthetic-only."]
    for dimension in (40, 60):
        entry = next(row for row in original if row["dataset"] == "synthetic" and
                     row["dimension"] == dimension)
        lines.append(f"- p{dimension}: {entry['present_repeats']}/100 original repeat files, "
                     "100/100 independently audited recovery files.")
    lines += ["- Reconstructed S41/S61 design checks: " + "; ".join(designs), "",
              "## Current Failures", "", "```json", json.dumps(current_failures, indent=2), "```", ""]
    return "\n".join(lines)


def export_report(report):
    destination = Path(report)
    audit.require(not destination.exists() and not destination.is_symlink(),
                  "Report destination already exists; refusing to overwrite")
    destination = destination.resolve()
    audit.require(all(directory.resolve() not in destination.parents
                      for directory in (SYNTHETIC, D6, OUTPUT)),
                  "Report destination must be separate from input directories")

    original, old_failures, designs = audit.audit_directories([SYNTHETIC, D6], allow_missing=True)
    recovered = recovery_audit.audit_recovery(OUTPUT, require_complete=True)
    manifest = recovery_audit.manifest()
    rows = consolidate(original, recovered, manifest)
    prefixes = {f"repeat-{audit.digest(config)[:16]}-" for config, _, _ in recovered}
    current_failures = [{"source": "original production", **failure} for failure in old_failures
                        if not (Path(failure["file"]).parent == SYNTHETIC and
                                any(Path(failure["file"]).name.startswith(prefix)
                                    for prefix in prefixes))]
    current_failures += [{"source": "uncapped recovery" if row["method"] == "BinAgg-supplied"
                          else "recovery-audited other row", "dimension": config["dimension"],
                          "repeat": repeat, "method": row["method"], "error": row["error"]}
                         for config, repeat, method_rows in recovered for row in method_rows
                         if row["status"] == "failure"]
    text = render_results(rows, original, manifest, current_failures, designs)

    destination.mkdir(parents=True, exist_ok=False)
    with (destination / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (destination / "RESULTS.md").write_text(text)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True,
                        help="New report directory (must not already exist)")
    args = parser.parse_args(argv)
    try:
        rows = export_report(args.report)
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(2, f"Consolidated audit rejected: {error}\n")
    print(f"Audited 25 configurations and {len(rows)} method cells; "
          f"wrote {args.report}/summary.csv and RESULTS.md")


if __name__ == "__main__":
    main()