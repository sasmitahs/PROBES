"""Compare every empirical table cell against available independent saved evidence."""

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

from runtime import ROOT

EXPERIMENTS = ROOT / "experiments"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_record(path):
    record = json.loads(path.read_text())
    if "checksum" in record:
        checksum = record.pop("checksum")
        if digest(record) != checksum:
            raise ValueError(f"Record checksum mismatch: {path}")
    return record


def number(token):
    token = re.sub(r"\\textcolor\{[^{}]*\}", "", token)
    token = re.sub(r"\\(?:textbf|underline|best|second|DIFadd)", "", token)
    token = token.replace("{", "").replace("}", "").replace("$", "").strip()
    if token in ("---", "--"):
        return None
    token = token.replace(r"\times10^", "e")
    return Decimal(token)


def table_rows(text, label=None):
    if label:
        text = text.split(r"\label{" + label + "}", 1)[1]
    body = text.split(r"\midrule", 1)[1].split(r"\bottomrule", 1)[0]
    body = body.replace(r"\midrule", "")
    return [[field.strip() for field in row.split("&")]
            for row in body.split(r"\\") if row.strip()]


def expected_cells():
    paper = (ROOT / "paper/main.tex").read_text()
    cells = []

    def add(table, dataset, p, epsilon, multiplier, method, token):
        value = number(token)
        if value is not None:
            cells.append(dict(table=table, dataset=dataset, p=p, epsilon=epsilon,
                              multiplier=multiplier, method=method,
                              printed=str(value), decimal_places=-value.as_tuple().exponent))

    # The attachment retains the editable numerical source of the real-world image.
    section = paper.split(r"\label{tab:realworld_combined}", 1)[1].split("\n\\fi\n", 1)[0]
    for line in section.splitlines():
        if not re.match(r"D[1-5] &", line):
            continue
        fields = line.removesuffix(r" \\").split(" & ")
        if len(fields) != 12:
            raise ValueError("Unexpected real-world table width")
        dataset, p = fields[0], int(fields[1])
        add("realworld", dataset, p, None, 0, "OLS", fields[2])
        for group, epsilon in enumerate((.5, 1., 10.)):
            for offset, names in ((0, ("Ada-P", "DPrivLib")), (1, ("AdaSSP", "BinAgg"))):
                token = fields[3 + 3 * group + offset]
                content = re.fullmatch(r"\\shortstack\[r\]\{(.*)\}", token)
                if not content:
                    raise ValueError(f"Invalid stacked table cell: {token}")
                values = content[1].split(r"\\")
                if len(values) != 2:
                    raise ValueError("Expected two stacked methods")
                for method, value in zip(names, values):
                    add("realworld", dataset, p, epsilon, 0, method, value)
            add("realworld", dataset, p, epsilon, 0, "Chen", fields[5 + 3 * group])
    for row in table_rows(paper, "tab:synthetic_iid_combined"):
        if len(row) != 16:
            raise ValueError(f"Unexpected low-dimensional IID row width: {len(row)}")
        p = int(row[0])
        for group, multiplier in enumerate((2000, 5000, 10000)):
            for method, token in zip(("Ada-P", "AdaSSP", "DPrivLib", "BinAgg", "Chen"),
                                     row[1 + 5 * group:6 + 5 * group]):
                add("iid_low", "iid", p, 1., multiplier, method, token)
    for filename, table, dataset in (
        ("table7_covertype_horizontal.tex", "covertype", "D6"),
        ("table8_h_horizontal.tex", "correlated", "correlated"),
        ("iid_10000_tmlr.tex", "iid_high", "iid"),
    ):
        rows = table_rows((ROOT / "paper/table_sources" / filename).read_text())
        for row in rows:
            p = int(number(row[0]))
            epsilons = (1.,) if table == "iid_high" else (1., 10.)
            width = 10 if table == "iid_high" else 18
            if len(row) != width:
                raise ValueError(f"Unexpected {table} width: {len(row)}")
            multiplier = 10000 if dataset in ("iid", "correlated") else 0
            add(table, dataset, p, None, multiplier, "OLS", row[1])
            for group, epsilon in enumerate(epsilons):
                for method, token in zip(("Ada-P", "S-P", "DPrivLib", "BinAgg", "AdaSSP",
                                          "Chen", "Naive-L", "Naive-G"),
                                         row[2 + 8 * group:10 + 8 * group]):
                    add(table, dataset, p, epsilon, multiplier, method, token)
    if Counter(cell["table"] for cell in cells)["realworld"] != 480:
        raise ValueError("Real-world table extraction is incomplete")
    return cells


def evidence():
    values = {}
    raw_files = set()

    def save(key, measurements, source, *, raw=True, factor=1., replace=False):
        if key[-1] == "OLS":
            key = (*key[:3], None, *key[4:])
        if len(measurements) != 100 or not all(math.isfinite(value) for value in measurements):
            raise ValueError(f"Expected 100 finite values: {source}, {key}")
        value = statistics.mean(measurements) * factor
        candidate = dict(measured=value, evidence=str(source), count=100,
                         evidence_kind="raw_aggregation" if raw else "historical_summary")
        if replace and key in values:
            candidate["alternate_run_measurement"] = values[key]["measured"]
        elif key in values and not math.isclose(values[key]["measured"], value, rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError(f"Conflicting evidence for {key}")
        values[key] = candidate

    low = EXPERIMENTS / "chen_synthetic_iid_c4_20261107"
    for row in csv.DictReader((low / "summary.csv").open()):
        p, multiplier = int(row["p"]), int(row["n_multiplier"])
        records = sorted((low / "raw" / f"iid-p{p}-m{multiplier}-e1-c4").glob("*.json"))
        if len(records) != 100:
            continue
        measurements = []
        for path in records:
            record = read_record(path)
            raw_files.add(path)
            if record["outcome"]["status"] != "success":
                raise ValueError(f"Failed archived outcome: {path}")
            measurements.append(record["outcome"]["mse"])
        save(("iid_low", "iid", p, 1., multiplier, "Chen"), measurements,
             str(records[0].parent.relative_to(ROOT)), factor=1000)
    high = ROOT / "recorded/sprobes_iid_highp_20261109_v2/raw"
    for folder in sorted(high.glob("p*-m10000")):
        groups = defaultdict(list)
        for path in sorted(folder.glob("*.json")):
            record = read_record(path)
            raw_files.add(path)
            p = record["dimension"]
            for method, result in record["outcomes"].items():
                if result["status"] == "success":
                    groups[method].append(result["mse"])
                elif result["status"] != "unavailable":
                    raise ValueError(f"Failed archived outcome: {path}, {method}")
        for method, measurements in groups.items():
            save(("iid_high", "iid", p, 1., 10000, method), measurements,
                 str(folder.relative_to(ROOT)), factor=1000)
    for path in sorted((ROOT / "recorded/chen_c_sweep_20261106/cells").glob("*-c4.json")):
        record = read_record(path)
        dataset, p, epsilon, constant = record["cell"]
        if dataset not in ("D1", "D2", "D3", "D4", "D5", "D6") or epsilon not in (1, 10) or constant != 4:
            continue
        raw_files.add(path)
        if any(result["status"] != "success" for result in record["outcomes"]):
            raise ValueError(f"Failed archived Chen fit: {path}")
        save(("covertype" if dataset == "D6" else "realworld", dataset, p, float(epsilon), 0, "Chen"),
             [result["rmse"] for result in record["outcomes"]], str(path.relative_to(ROOT)))
    for path in sorted((ROOT / "recorded/chen_epsilon05_c4_20261107/cells").glob("*.json")):
        record = read_record(path)
        dataset, p = record["cell"]
        raw_files.add(path)
        if any(result["status"] != "success" for result in record["outcomes"]):
            raise ValueError(f"Failed archived Chen fit: {path}")
        save(("realworld", dataset, p, .5, 0, "Chen"),
             [result["rmse"] for result in record["outcomes"]], str(path.relative_to(ROOT)))
    for path in sorted((ROOT / "recorded/chen_covertype_missing_c4_20261107/cells").glob("*.json")):
        record = read_record(path)
        p, epsilon = record["cell"]
        if epsilon not in (1., 10.):
            continue
        raw_files.add(path)
        outcomes = [row["outcome"] for row in record["outcomes"]]
        if any(outcome["status"] != "success" for outcome in outcomes):
            raise ValueError(f"Failed archived Chen completion: {path}")
        save(("covertype", "D6", p, float(epsilon), 0, "Chen"),
             [outcome["rmse"] for outcome in outcomes], str(path.relative_to(ROOT)))
    comparison = ROOT / "recorded/chen_sprobes_comparison_c4_c5_20261106/raw"
    for folder in sorted(comparison.glob("*")):
        if not folder.is_dir() or not folder.name.startswith(("correlated-", "d6_archived-")):
            continue
        records = []
        for path in sorted(folder.glob("*.json")):
            record = read_record(path)
            raw_files.add(path)
            if record["outcomes"]["4"]["status"] != "success":
                raise ValueError(f"Failed archived Chen fit: {path}")
            records.append(record)
        if not records:
            continue
        benchmark, p, epsilon = records[0]["cell"]
        table, dataset, multiplier = ("correlated", "correlated", 10000) if benchmark == "correlated" else ("covertype", "D6", 0)
        key = (table, dataset, p, float(epsilon), multiplier, "Chen")
        if key not in values:
            save(key, [record["outcomes"]["4"]["rmse"] for record in records],
                 str(folder.relative_to(ROOT)))
    for path in sorted((EXPERIMENTS / "sprobes_joint_gaussian_tables_20261108/output").glob("*-p*-e*.json")):
        record = read_record(path)
        raw_files.add(path)
        table, dataset, multiplier = ("correlated", "correlated", 10000) if record["benchmark"] == "correlated" else ("covertype", "D6", 0)
        grouped = defaultdict(list)
        for result in record["records"]:
            grouped[result["method"]].append(result["rmse"])
        for method, measurements in grouped.items():
            method = {"laplace": "Naive-L", "gaussian": "Naive-G", "sprobes": "S-P"}[method]
            save((table, dataset, record["dimension"], float(record["epsilon"]), multiplier, method),
                 measurements, str(path.relative_to(ROOT)))
    for folder in sorted((EXPERIMENTS / "chen_correlated_missing_c4_20261107/raw").glob("*")):
        measurements = []
        for path in sorted(folder.glob("*.json")):
            record = read_record(path)
            raw_files.add(path)
            if record["outcome"]["status"] != "success":
                raise ValueError(f"Failed archived Chen fit: {path}")
            p, epsilon = record["cell"]
            measurements.append(record["outcome"]["rmse"])
        if measurements:
            save(("correlated", "correlated", p, float(epsilon), 10000, "Chen"),
                 measurements, str(folder.relative_to(ROOT)))
    # Original supplied Monte Carlo CSVs are separate evidence, not table transcriptions.
    names = {"Ada-PROBES": "Ada-P", "S-PROBES": "S-P", "DiffPrivLib": "DPrivLib"}
    for path in sorted((EXPERIMENTS / "probes_baseline_replication_20261103/artifacts").glob("supplied-iid-p*-100.csv")):
        grouped = defaultdict(list)
        for row in csv.DictReader(path.open()):
            if row["mse"]:
                method = names.get(row["method"], row["method"])
                grouped[int(row["p"]), int(row["mult"]), method].append(float(row["mse"]))
        for (p, multiplier, method), measurements in grouped.items():
            if len(measurements) != 100:
                continue
            save(("iid_low", "iid", p, 1., multiplier, method), measurements,
                 str(path.relative_to(ROOT)), factor=1000)
    for path in sorted((EXPERIMENTS / "covertype_naive_split_20261107/raw").glob("*.json")):
        record = read_record(path)
        raw_files.add(path)
        save(("covertype", "D6", record["p"], float(record["epsilon"]), 0, "Naive-L"),
             [value["rmse"] for value in record["records"]],
             str(path.relative_to(ROOT)), replace=True)
    path = ROOT / "recorded/correlated_naive_original/naive_correlated.json"
    original = json.loads(path.read_text())
    for cell in original["cells"]:
        save(("correlated", "correlated", cell["p"], float(cell["epsilon"]), 10000, "Naive-L"),
             [value["rmse"] for value in cell["records"]], str(path.relative_to(ROOT)),
             replace=True)
    raw_files.add(path)
    grouped = defaultdict(list)
    for path in sorted((EXPERIMENTS / "covertype_eligible_gaps_20261107/raw").glob("*.json")):
        record = json.loads(path.read_text())["record"]
        raw_files.add(path)
        if record["status"] == "success":
            method = {"Ada-PROBES": "Ada-P", "DiffPrivLib-modified-supplied": "DPrivLib",
                      "AdaSSP-supplied": "AdaSSP", "Naive-split-regularized": "Naive-L",
                      "BinAgg-supplied": "BinAgg"}[record["method"]]
            grouped[record["p"], float(record["epsilon"]), method].append(record["rmse"])
    for (p, epsilon, method), measurements in grouped.items():
        # BinAgg was superseded by a later amendment; do not pool or reuse it.
        if len(measurements) == 100 and method != "BinAgg":
            save(("covertype", "D6", p, epsilon, 0, method), measurements,
                 "experiments/covertype_eligible_gaps_20261107/raw", replace=True)
    grouped = defaultdict(list)
    for path in sorted((ROOT / "recorded/covertype_tmlr_dimensions_20261107").rglob("*.json")):
        record = read_record(path)
        if "cell" not in record:
            continue
        p, epsilon, method = record["cell"]
        if record["outcome"]["status"] != "success":
            raise ValueError(f"Failed original Covertype fit: {path}")
        raw_files.add(path)
        grouped[p, float(epsilon), "Chen" if method == "Chen-C4" else "S-P"].append(record["outcome"]["rmse"])
    for (p, epsilon, method), measurements in grouped.items():
        save(("covertype", "D6", p, epsilon, 0, method), measurements,
             "recorded/covertype_tmlr_dimensions_20261107", replace=True)
    for filename, table, dataset, multiplier in (
        ("probes_realworld_large_datasets.csv", "covertype", "D6", 0),
        ("correlated_synthetic_paper_format.csv", "correlated", "correlated", 10000),
    ):
        path = ROOT / "legacy/results" / filename
        for row in csv.DictReader(path.open()):
            if row["protocol"] != "unit_cube" or float(row["epsilon"]) not in (1, 10):
                continue
            method = names.get(row["method"], row["method"])
            key = (table, dataset, int(row["p"]),
                   None if method == "OLS" else float(row["epsilon"]), multiplier, method)
            # Preserve original historical summaries as summaries, not invented raw outcomes.
            if key not in values or (method == "S-P" and
                    "sprobes_joint_gaussian" in values[key]["evidence"]):
                values[key] = dict(measured=float(row["rmse_mean"]),
                                   evidence=str(path.relative_to(ROOT)),
                                   count=int(row.get("n_valid", row.get("n_iters", "100"))),
                                   evidence_kind="historical_summary")
    amendment = EXPERIMENTS / "covertype_eligible_gaps_20261107/execution/binagg_tmlr_amendment_20261107/cells.csv"
    for row in csv.DictReader(amendment.open()):
        if row["method"] != "BinAgg-supplied":
            continue
        if int(row["successes"]) != 100 or int(row["failures"]) != 0:
            raise ValueError("Incomplete BinAgg amended export")
        values[("covertype", "D6", int(row["p"]), float(row["epsilon"]), 0, "BinAgg")] = dict(
            measured=float(row["mean_rmse"]), evidence=str(amendment.relative_to(ROOT)),
            count=100, evidence_kind="historical_summary")
    for path in sorted((ROOT / "datasets").glob("D?.json")):
        record = json.loads(path.read_text())
        dataset = record["id"]
        for cell in record["preprocessing"]:
            values[("covertype" if dataset == "D6" else "realworld",
                    dataset, cell["p"], None, 0, "OLS")] = dict(
                measured=cell["ols_rmse"], evidence=str(path.relative_to(ROOT)),
                count=1, evidence_kind="regenerated_dataset_OLS")
    return values, raw_files


def compare(cells, measurements):
    rows = []
    for cell in cells:
        key = tuple(cell[name] for name in ("table", "dataset", "p", "epsilon", "multiplier", "method"))
        item = measurements.get(key)
        if item is None:
            rows.append(cell | dict(status="missing_independent_evidence"))
            continue
        expected = float(cell["printed"])
        difference = abs(item["measured"] - expected)
        tolerance = .5 * 10 ** -cell["decimal_places"]
        relative = difference / abs(expected) if expected else (0. if difference == 0 else math.inf)
        status = "matches_rounding" if difference <= tolerance + 1e-12 else "within_5_percent" if relative <= .05 else "disagrees_over_5_percent"
        rows.append(cell | item | dict(status=status, relative_error=relative))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-complete", action="store_true",
                        help="Exit nonzero unless every cell has evidence and agrees within 5 percent")
    args = parser.parse_args()
    measurements, files = evidence()
    rows = compare(expected_cells(), measurements)
    output = ROOT / "reports"
    output.mkdir(exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (output / "table_crosscheck.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    counts = dict(Counter(row["status"] for row in rows))
    result = dict(status="incomplete" if any(row["status"] in
                  ("missing_independent_evidence", "disagrees_over_5_percent") or
                  row.get("evidence_kind") == "historical_summary" for row in rows) else "passed",
                  empirical_table_cells=len(rows), records_checked=len(files), cell_status=counts,
                  historical_summary_only_cells=sum(row.get("evidence_kind") == "historical_summary" for row in rows),
                  note="Saved-record aggregation, not a fresh rerun. Paper values were not changed.",
                  per_table={table: dict(Counter(row["status"] for row in rows if row["table"] == table))
                             for table in sorted({row["table"] for row in rows})})
    (output / "crosscheck.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))
    if args.require_complete and result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
