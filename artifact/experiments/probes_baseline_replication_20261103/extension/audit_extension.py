"""Read-only validation of extension records and explicit posthoc table export."""

import argparse
from collections import Counter
import csv
import hashlib
import importlib.util
from itertools import combinations
import json
import math
from pathlib import Path
import statistics


HERE = Path(__file__).resolve().parent
METHODS = {
    "OLS": "OLS", "PROBESplain": "PROBES-plain", "AdaPROBES": "Ada-PROBES",
    "SPROBES": "S-PROBES", "Naive": "Naive-equal-budget",
    "AdaSSP": "AdaSSP-supplied", "DPL": "DiffPrivLib-modified-supplied",
    "Binagg": "BinAgg-supplied",
}
SCOPE = """Production synthetic n_total = 10000*p, with 80% training and 20% test;
smoke sample sizes are explicitly listed and are not production results.
D6 reports original-response-unit test MSE without test clipping. Intended D6
scope is S-PROBES only at p=8,15,20,40 and epsilon=0.5,1,10; supplied directories
need not contain that entire grid. Train-derived D6 selection/bounds are not
privately accounted. Independent SHA256 method RNG differs from the original
sequence RNG. Naive is unregularized, with epsilon/q per query and sensitivity 1
under add/remove adjacency. AdaSSP, DPL and Binagg use supplied wrappers (DPL is
modified): these are NOT stock baseline reproductions. Checksums prove consistency,
not authenticity or a replay of training/MSE. S41/S61 blocks are reconstructed
from pinned local mechanisms, not stored block witnesses from execution.
Sample SD uses ddof=1 and is NA for one success. Any failure or missing repeat
makes the cell INCOMPLETE with no headline mean or SD; success-only statistics
are explicitly diagnostic. Unsupported methods are NA, not failures.
"""


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_json(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, f"Duplicate JSON key: {path}: {key}")
            result[key] = value
        return result

    def invalid(value):
        raise ValueError(f"Nonfinite JSON: {path}: {value}")

    return json.loads(Path(path).read_text(), object_pairs_hook=unique, parse_constant=invalid)


def required_sources():
    paths = {HERE / "run_extension.py", HERE / "mechanisms.py"}
    paths.update((HERE.parent / "supplied" / "PROBES").rglob("*.py"))
    for package in ("binagg", "diffprivlib"):
        spec = importlib.util.find_spec(package)
        require(spec is not None and spec.origin is not None, f"Missing package: {package}")
        paths.update(Path(spec.origin).parent.rglob("*.py"))
    return {str(path.resolve()) for path in paths}


def check_sources(protocol):
    sources = protocol["sources"]
    hashes = sources["sha256"]
    require(required_sources() <= set(hashes), "Source manifest missing required source files")
    require(all(isinstance(sources.get(key), str) and sources[key] for key in
                ("python", "executable")), "Missing environment provenance")
    require(set(sources["versions"]) == {"numpy", "scipy", "scikit-learn", "pandas",
                                       "diffprivlib", "binagg"}, "Invalid package provenance")
    if protocol["configs"][0]["dataset"] == "d6":
        for name in ("probes_realworld_eval.py", "covtype.data.gz"):
            require(any(Path(path).name == name for path in hashes), f"Missing D6 source: {name}")
    for filename, expected in hashes.items():
        require(Path(filename).is_absolute(), "Source paths must be absolute")
        require(file_hash(filename) == expected, f"Source hash mismatch: {filename}")


def expected_methods(config):
    if config["dataset"] == "d6":
        return ["S-PROBES"]
    dimension = config["dimension"]
    names = ["OLS"]
    if dimension <= 12:
        names += ["PROBES-plain", "Ada-PROBES"]
    if dimension in (6, 8, 12, 15, 20, 24, 40, 60):
        names += ["S-PROBES"]
    return names + list(METHODS.values())[4:]


def check_protocol(protocol):
    require(protocol["schema"] == 1 and protocol["mode"] in ("smoke", "production"),
            "Unsupported protocol schema/mode")
    require(type(protocol["repeats"]) is int and protocol["repeats"] > 0, "Invalid repeats")
    configs = protocol["configs"]
    require(isinstance(configs, list) and configs, "Empty configs")
    require(len({digest(config) for config in configs}) == len(configs), "Duplicate configs")
    require(len({config["dataset"] for config in configs}) == 1, "Mixed protocol datasets")
    for config in configs:
        require(set(config) == {"dataset", "dimension", "epsilon", "n_total"}, "Invalid config keys")
        dataset, dimension = config["dataset"], config["dimension"]
        require(dataset in ("synthetic", "d6"), "Unknown dataset")
        allowed = {8, 15, 20, 40} if dataset == "d6" else set(range(1, 13)) | {15, 20, 24, 40, 60}
        require(type(dimension) is int and dimension in allowed, "Unsupported/intended dimension")
        epsilon = config["epsilon"]
        require(type(epsilon) in (int, float) and math.isfinite(epsilon) and epsilon > 0,
                "Invalid epsilon")
        require(dataset != "d6" or epsilon in (.5, 1, 10), "Outside intended D6 epsilon scope")
        require(type(config["n_total"]) is int and config["n_total"] >= 5, "Invalid n_total")
        if protocol["mode"] == "production":
            require(config["n_total"] == (10000 * dimension if dataset == "synthetic" else 581012),
                    "Invalid production n_total")
    check_sources(protocol)


def check_blocks(blocks, points):
    require(len(blocks) == points * (points - 1) // 20, "Incorrect block count")
    require(all(len(block) == 5 and len(set(block)) == 5 and
                all(type(point) is int and 0 <= point < points for point in block)
                for block in blocks), "Invalid block")
    pairs = Counter(pair for block in blocks for pair in combinations(sorted(block), 2))
    require(pairs == Counter({pair: 1 for pair in combinations(range(points), 2)}),
            "Incorrect pair coverage")
    counts = Counter(point for block in blocks for point in block)
    require(counts == Counter({point: (points - 1) // 4 for point in range(points)}),
            "Incorrect point coverage")
    return f"S{points}: {len(blocks)} blocks, {len(pairs)} pairs, every pair exactly once"


def reconstruct_designs(dimensions):
    from mechanisms import cyclic_five_design

    return [check_blocks(cyclic_five_design(dimension + 1)[0], dimension + 1)
            for dimension in sorted(set(dimensions) & {40, 60})]


def check_record(path, protocol, config, repeat):
    record = load_json(path)
    checksum = record.pop("record_sha256", None)
    require(checksum == digest(record), f"Checksum mismatch: {path}")
    require(record.get("fingerprint") == digest(protocol), f"Protocol fingerprint mismatch: {path}")
    require(canonical(record.get("config")) == canonical(config) and
            type(record.get("repeat")) is int and record["repeat"] == repeat,
            f"Config/repeat mismatch: {path}")
    dimension, total = config["dimension"], config["n_total"]
    seed = (42 + dimension * 1000003 + (total // dimension) * 10007 + repeat * 97) % (2**32 - 1)
    require(type(record.get("seed")) is int and record["seed"] == seed, f"Cell seed mismatch: {path}")
    rows = record["rows"]
    require([row.get("method") for row in rows] == expected_methods(config), f"Method rows mismatch: {path}")
    train_count = int(.8 * total) if config["dataset"] == "synthetic" else total - math.ceil(.2 * total)
    for row in rows:
        expected_seed = int.from_bytes(hashlib.sha256(f"{seed}:{row['method']}".encode()).digest()[:4], "little")
        require(type(row.get("seed")) is int and row["seed"] == expected_seed, f"Method seed mismatch: {path}")
        require(type(row.get("n_train")) is int and type(row.get("n_test")) is int and
                row["n_train"] == train_count and row["n_test"] == total - train_count,
                f"Split counts mismatch: {path}")
        require(row.get("status") in ("success", "failure"), f"Invalid status: {path}")
        if row["status"] == "success":
            value = row.get("mse")
            require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
                    f"Invalid successful MSE: {path}")
        else:
            require(row.get("mse") is None and isinstance(row.get("error"), str) and row["error"],
                    f"Invalid failure: {path}")
    return rows


def audit_directories(directories, allow_missing=False):
    summaries, failures, designs = [], [], set()
    seen = set()
    for directory in directories:
        directory = Path(directory).resolve()
        protocol = load_json(directory / "protocol.json")
        check_protocol(protocol)
        expected = {}
        for config in protocol["configs"]:
            identity = (protocol["mode"], digest(config))
            require(identity not in seen, "Duplicate config across input directories")
            seen.add(identity)
            for repeat in range(protocol["repeats"]):
                expected[f"repeat-{digest(config)[:16]}-{repeat:04d}.json"] = (config, repeat)
        actual = {path.name for path in directory.glob("repeat*.json")}
        require(not actual - expected.keys(), f"Unexpected repeat files: {actual - expected.keys()}")
        missing = expected.keys() - actual
        require(allow_missing or not missing, f"Missing repeats in {directory}: {len(missing)}")
        records = {name: check_record(directory / name, protocol, *expected[name]) for name in sorted(actual)}
        for config in protocol["configs"]:
            designs.add(config["dimension"])
            repeats = protocol["repeats"]
            names = [name for name, (entry, _) in expected.items() if entry == config]
            present = [name for name in names if name in records]
            summary = {"input_dir": str(directory), "protocol_sha256": digest(protocol),
                       "mode": protocol["mode"], **config, "expected_repeats": repeats,
                       "present_repeats": len(present), "missing_repeats": repeats - len(present)}
            for label, method in METHODS.items():
                applicable = method in expected_methods(config)
                rows = [row for name in present for row in records[name] if row["method"] == method]
                values = [row["mse"] for row in rows if row["status"] == "success"]
                failed = [row for row in rows if row["status"] == "failure"]
                complete = applicable and len(values) == repeats
                mean = statistics.mean(values) if values else None
                deviation = statistics.stdev(values) if len(values) > 1 else None
                metrics = {"status": "NA" if not applicable else "COMPLETE" if complete else "INCOMPLETE",
                           "success_count": len(values), "failure_count": len(failed),
                           "missing_count": repeats - len(present) if applicable else 0,
                           "mean_mse": mean if complete else None,
                           "sample_sd_mse": deviation if complete else None,
                           "mean_mse_x1000": mean * 1000 if complete else None,
                           "sample_sd_mse_x1000": deviation * 1000 if complete and deviation is not None else None,
                           "success_only_mean_mse": mean, "success_only_sample_sd_mse": deviation}
                summary.update({f"{label}_{key}": value for key, value in metrics.items()})
                for name in present:
                    for row in records[name]:
                        if row["method"] == method and row["status"] == "failure":
                            failures.append({"file": str(directory / name), "method": method, "error": row["error"]})
            summaries.append(summary)
    return summaries, failures, reconstruct_designs(designs)


def export_report(directories, output, allow_missing=False):
    output = Path(output).resolve()
    inputs = [Path(directory).resolve() for directory in directories]
    require(all(output != directory and directory not in output.parents for directory in inputs),
            "Report directory must be separate from input directories")
    require(not (output / "summary.csv").exists() and not (output / "RESULTS.md").exists(),
            "Refusing to overwrite an existing report")
    summaries, failures, designs = audit_directories(inputs, allow_missing)
    require(summaries, "No inputs")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    lines = ["# Extension Posthoc Results", "", SCOPE, "", "## Design Audit", ""]
    lines += designs or ["No S41/S61 configurations supplied."]
    for dataset in ("synthetic", "d6"):
        lines += ["", f"## {dataset.upper()}", ""]
        subset = [row for row in summaries if row["dataset"] == dataset]
        if not subset:
            lines += ["Not supplied."]
            continue
        for scale, title in ((1, "Raw test MSE"), (1000, "Table test MSE * 1000")):
            lines += [f"### {title} (mean +/- sample SD)", "",
                      "| Mode | p | epsilon | n_total | repeats present/expected | " + " | ".join(METHODS) + " |",
                      "|" + " --- |" * (5 + len(METHODS))]
            for row in subset:
                cells = [str(row[key]) for key in ("mode", "dimension", "epsilon", "n_total")]
                cells += [f"{row['present_repeats']}/{row['expected_repeats']}"]
                for label in METHODS:
                    status = row[f"{label}_status"]
                    if status == "NA":
                        cells.append("NA (unsupported/not requested)")
                    elif status == "INCOMPLETE":
                        cells.append(f"INCOMPLETE (success={row[f'{label}_success_count']}, failure={row[f'{label}_failure_count']}, missing={row[f'{label}_missing_count']})")
                    else:
                        deviation = row[f"{label}_sample_sd_mse"]
                        spread = "NA" if deviation is None else format(deviation * scale, ".10g")
                        cells.append(f"{row[f'{label}_mean_mse'] * scale:.10g} +/- {spread}")
                lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## Provenance", ""]
    lines += [f"- {row['input_dir']}: {row['protocol_sha256']}" for row in summaries]
    lines += ["", "## Retained Failures", "", "```json", json.dumps(failures, indent=2), "```", ""]
    (output / "RESULTS.md").write_text("\n".join(lines))
    return summaries


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-missing", action="store_true", help="Export explicitly incomplete cells")
    args = parser.parse_args(argv)
    try:
        summaries = export_report(args.directories, args.output, args.allow_missing)
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(2, f"Audit rejected: {error}\n")
    print(f"Audited {len(summaries)} configurations; wrote {args.output}/summary.csv and RESULTS.md")


if __name__ == "__main__":
    main()