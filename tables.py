"""Generate every paper table or rerun an empirical table from local data."""

import argparse
from collections import defaultdict
import csv
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import statistics
import time
import zipfile

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import benchmark as bench

ROOT = Path(__file__).resolve().parent
EMPIRICAL = {5: "realworld", 6: "iid_low", 7: "covertype", 8: "correlated", 9: "iid_high"}
METHODS = ("OLS", "Ada-P", "S-P", "DPrivLib", "BinAgg", "AdaSSP", "Chen", "Naive-L", "Naive-G")


def settings():
    return json.loads((ROOT / "tables/settings.json").read_text())


def table_cases(number):
    return [case for case in settings()["cases"] if case["table"] == EMPIRICAL[number]]


def checked_record(record, case, repeat, protocol):
    record = dict(record)
    checksum = record.pop("checksum")
    if (bench.digest(record) != checksum or record["case"] != case["index"]
            or record["repeat"] != repeat or record["protocol"] != protocol
            or set(record["outcomes"]) != set(case["methods"])):
        raise ValueError(f"Corrupt record for case {case['index']}, repeat {repeat}")
    for method, outcome in record["outcomes"].items():
        if outcome["seed"] != bench.noise_seed(case, repeat, method):
            raise ValueError("Saved seed differs from the registered seed")
        if outcome["status"] == "success":
            if (not math.isfinite(outcome["mse"]) or outcome["mse"] < 0
                    or not math.isclose(outcome["rmse"]**2, outcome["mse"], rel_tol=1e-12, abs_tol=1e-12)):
                raise ValueError("Invalid saved prediction metric")
        elif outcome["status"] != "failure" or not outcome.get("error"):
            raise ValueError("Invalid saved failure outcome")
    return record


def archived_records(number):
    plan = settings()
    with zipfile.ZipFile(ROOT / f"results/table{number}.zip") as archive:
        for case in table_cases(number):
            records = [checked_record(json.loads(archive.read(
                f"case-{case['index']:03d}/{repeat:03d}.json")), case, repeat,
                plan["original_protocol_sha256"]) for repeat in range(plan["repeats"])]
            yield case, records


def aggregate(case, records, repeats):
    if len(records) != repeats or sorted(row["repeat"] for row in records) != list(range(repeats)):
        raise ValueError("Missing or duplicated repetitions")
    metric = "mse" if case["dataset"] == "iid" else "rmse"
    scale = 1000. if metric == "mse" else 1.
    rows = []
    for method in case["methods"]:
        outcomes = [record["outcomes"][method] for record in records]
        values = [outcome[metric] * scale for outcome in outcomes if outcome["status"] == "success"]
        complete = len(values) == repeats
        rows.append(dict(dataset=case["dataset"], p=case["p"], epsilon=case["epsilon"],
                         multiplier=case["multiplier"], method=method,
                         attempts=repeats, successes=len(values), failures=repeats - len(values),
                         metric="MSE x1000" if metric == "mse" else "RMSE",
                         value=math.fsum(values) / repeats if complete else None,
                         sample_sd=statistics.stdev(values) if complete and repeats > 1 else None,
                         status="complete" if complete else "failed_repetitions"))
    return rows


def write_csv(path, rows):
    if not rows:
        raise ValueError("Cannot write an empty table")
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def latex_escape(value):
    text = str(value)
    for old, new in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"),
                     ("&", r"\&"), ("#", r"\#")):
        text = text.replace(old, new)
    return text


def write_tex(path, title, headers, rows, note=""):
    content = ["\\documentclass{article}", "\\usepackage[margin=1cm,landscape]{geometry}",
               "\\usepackage{booktabs,graphicx,tabularx,array,amsmath}",
               "\\newcommand{\\eps}{\\varepsilon}",
               "\\newcommand{\\yb}{1-y}", "\\newcommand{\\Bcell}[2]{B_{#1;#2}}",
               "\\begin{document}", "\\noindent " + latex_escape(title) + "\\par",
               "\\resizebox{\\linewidth}{!}{\\begin{tabular}{" + "l" * len(headers) + "}",
               "\\toprule", " & ".join(map(latex_escape, headers)) + r" \\", "\\midrule"]
    content += [" & ".join(map(latex_escape, row)) + r" \\" for row in rows]
    content += ["\\bottomrule", "\\end{tabular}}", "\\par " + latex_escape(note), "\\end{document}"]
    path.write_text("\n".join(content) + "\n")


def empirical_output(number, groups, output, repeats):
    rows = []
    for case, records in groups:
        rows.extend(aggregate(case, records, repeats))
    write_csv(output / f"table{number}.csv", rows)
    # One wide row per dataset/dimension, with each budget or sample-size group.
    entries = defaultdict(dict)
    columns = set()
    for row in rows:
        key = (row["dataset"], row["p"])
        if row["method"] == "OLS" and number != 6:
            column = (0., 0, "OLS")
        else:
            column = (float(row["epsilon"]), int(row["multiplier"]), row["method"])
        columns.add(column)
        value = "NA" if row["value"] is None else (
            f"{row['value']:.4f}" if number == 8 else f"{row['value']:.3f}")
        if column in entries[key] and entries[key][column] != value:
            raise ValueError("Shared table cell differs between configurations")
        entries[key][column] = value
    columns = sorted(columns, key=lambda col: (col[0], col[1], METHODS.index(col[2])))
    headers = ["Dataset", "p"] + [
        "OLS" if col[0] == 0 else
        f"{col[2]} (n={col[1]}p)" if number == 6 else f"{col[2]} (eps={col[0]:g})"
        for col in columns]
    body = [[*key, *(entries[key].get(col, "---") for col in columns)] for key in sorted(entries)]
    write_tex(output / f"table{number}.tex", f"Table {number}: {rows[0]['metric']}",
              headers, body, "NA: at least one recorded fit failed; ---: method not in this table setting.")


def variance(p):
    return {"n": Fraction(4 * 3**p), "S_x": Fraction(5 * 3**(p - 1)),
            "S_x2": Fraction(4 * 3**(p - 1)), "S_xx": Fraction(25, 4) * Fraction(3)**(p - 2),
            "S_y": Fraction(2 * 3**p), "S_xy": Fraction(5, 2) * 3**(p - 1)}


def analytical(number, output):
    if number in (10, 12, 14):
        source = ROOT / f"tables/table{number}_symbolic.tex"
        table = source.read_text()
        preamble = (r"\documentclass{article}" "\n"
                    r"\usepackage{booktabs,array,amsmath}" "\n"
                    r"\newcommand{\makecell}[2][c]{\begin{tabular}{#1}#2\end{tabular}}" "\n"
                    r"\newcommand{\eps}{\varepsilon}" "\n"
                    r"\newcommand{\yb}{1-y}" "\n"
                    r"\newcommand{\Bcell}[2]{B_{#1;#2}}" "\n")
        (output / f"table{number}.tex").write_text(preamble + "\\begin{document}\n" + table + "\\end{document}\n")
        return
    if number == 1:
        rows = [dict(p=p, cells=2 * 3**p) for p in range(1, 6)]
    elif number in (2, 11):
        weights = {"n": (1, 1, 1, 1, 1, 1), "S_x2": (1, 1, 0, 0, 0, 0),
                   "S_xy": (1, 0, Fraction(1, 2), 0, 0, 0),
                   "S_x": (1, 1, Fraction(1, 2), Fraction(1, 2), 0, 0),
                   "S_y": (1, 0, 1, 0, 1, 0)}
        rss = dict(n=12, S_x2=Fraction(20, 3), S_xy=Fraction(20, 3),
                   S_x=Fraction(32, 3), S_y=Fraction(32, 3))
        rows = []
        for name, coefficients in weights.items():
            square = sum(value**2 for value in coefficients)
            if number == 2:
                rows.append(dict(statistic=name, DP_RSS=str(rss[name]), PROBES=str(2 * square),
                                 improvement=f"{float(rss[name] / (2 * square)):.2f}"))
            else:
                rows.append(dict(statistic=name, coefficients=str(tuple(map(str, coefficients))),
                                 sum_squared=str(square), epsilon_squared_variance=str(2 * square)))
    elif number == 3:
        rows = []
        for statistic in variance(4):
            row = {"statistic": statistic}
            for p in (4, 6, 8, 10):
                count = (p + 1) * (p + 4) // 2
                row[f"p{p}"] = f"{float(variance(p)[statistic] / (2 * count**2)):.3f}"
            rows.append(row)
    elif number == 4:
        manifest = json.loads((ROOT / "data/manifest.json").read_text())
        raw_dimensions = {"D1": 8, "D2": 8, "D3": 26, "D4": 81, "D5": 90, "D6": 54}
        rows = [dict(ID=name, dataset=info["name"], raw_dimension=raw_dimensions[name],
                     predictors=info["features"], n_train=int(.8 * info["rows"]),
                     n_test=info["rows"] - int(.8 * info["rows"]))
                for name, info in manifest.items()]
    elif number == 13:
        v = variance(6)
        steiner = {"S_xx": Fraction(400), "S_xy": Fraction(400), "S_x2": Fraction(400),
                   "S_x": Fraction(800, 3), "S_y": Fraction(800, 3), "n": Fraction(800, 3)}
        rows = [dict(statistic=name, PROBES=f"{float(v[name]):.2f}",
                     S_PROBES=f"{float(value):.2f}", ratio=f"{float(v[name] / value):.2f}")
                for name, value in steiner.items()]
    else:
        raise ValueError(f"Unknown analytical table: {number}")
    write_csv(output / f"table{number}.csv", rows)
    write_tex(output / f"table{number}.tex", f"Table {number}", list(rows[0]),
              [list(row.values()) for row in rows],
              "Variance coefficients are shown at epsilon=1; scale by 1/epsilon squared.")


def source_hashes():
    sources = [path for path in ROOT.rglob("*.py")
               if path.relative_to(ROOT).parts[0] in ("probes", "utils", "vendor")
               and "build" not in path.parts]
    sources += [ROOT / "benchmark.py", Path(__file__), ROOT / "tables/settings.json", ROOT / "data/manifest.json"]
    return {str(path.relative_to(ROOT)): bench.sha(path) for path in sorted(sources)}


def fresh(number, output, args):
    cases = [case for case in table_cases(number)
             if (args.p is None or case["p"] == args.p)
             and (args.dataset is None or case["dataset"] == args.dataset)
             and (args.epsilon is None or case["epsilon"] == args.epsilon)]
    if not cases:
        raise ValueError("No table setting matches these selectors")
    protocol = dict(table=number, cases=cases, repeats=args.repeats,
                    timeout_seconds=args.timeout, sources=source_hashes(),
                    seed_policy=settings()["seed_policy"])
    path = output / f"table{number}_protocol.json"
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError("Existing run has different settings or source hashes")
    path.write_text(json.dumps(protocol, indent=2) + "\n")
    fingerprint = bench.digest(protocol)
    groups = []
    for case in cases:
        directory = output / f"table{number}_raw" / f"case-{case['index']:03d}"
        directory.mkdir(parents=True, exist_ok=True)
        records = []
        fixed = bench.data(case) if case["dataset"] != "iid" else None
        for repeat in range(args.repeats):
            path = directory / f"{repeat:03d}.json"
            if path.exists():
                records.append(checked_record(json.loads(path.read_text()), case, repeat, fingerprint))
                continue
            train, response, test, truth, info = bench.data(case, repeat) if fixed is None else fixed
            moments = bench.exact_moments(train, response)
            outcomes = {}
            for method in case["methods"]:
                started = time.monotonic()
                seed = bench.noise_seed(case, repeat, method)
                try:
                    with bench.fit_timeout(args.timeout):
                        coefficients = bench.fit(method, train, response, case["epsilon"], seed,
                                                 len(response) + len(truth), moments)
                        if coefficients is None or not np.isfinite(coefficients).all():
                            raise ValueError("Missing or nonfinite coefficients")
                        prediction = info["y_min"] + info["y_scale"] * (coefficients[0] + test @ coefficients[1:])
                        mse = float(np.mean((truth - prediction)**2))
                        if not math.isfinite(mse):
                            raise ValueError("Nonfinite test metric")
                        outcomes[method] = dict(status="success", seed=seed, mse=mse, rmse=math.sqrt(mse),
                                                coefficients=coefficients.tolist())
                except (ValueError, RuntimeError, np.linalg.LinAlgError, FloatingPointError, TimeoutError) as error:
                    outcomes[method] = dict(status="failure", seed=seed, error=f"{type(error).__name__}: {error}")
                    print(f"FAIL {case['dataset']} p={case['p']} eps={case['epsilon']} repeat={repeat} {method}: {error}", flush=True)
                outcomes[method]["seconds"] = time.monotonic() - started
            record = dict(case=case["index"], repeat=repeat, protocol=fingerprint,
                          info=info, outcomes=outcomes)
            record["checksum"] = bench.digest(record)
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(record, allow_nan=False) + "\n")
            temporary.replace(path)
            records.append(record)
            print(f"Table {number}: case {case['index']} repeat {repeat + 1}/{args.repeats}", flush=True)
        groups.append((case, records))
    empirical_output(number, groups, output, args.repeats)
    return any(outcome["status"] == "failure" for _, records in groups
               for record in records for outcome in record["outcomes"].values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", default="all", choices=("all", *map(str, range(1, 15))))
    parser.add_argument("--mode", choices=("recorded", "fresh"), default="recorded")
    parser.add_argument("--out", type=Path, default=ROOT / "output")
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--p", type=int)
    parser.add_argument("--dataset", choices=("D1", "D2", "D3", "D4", "D5", "D6", "iid", "correlated"))
    parser.add_argument("--epsilon", type=float)
    parser.add_argument("--timeout", type=float, default=300.)
    args = parser.parse_args()
    if args.repeats < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("Repetitions and timeout must be positive")
    if args.mode == "recorded" and any(value is not None for value in (args.p, args.dataset, args.epsilon)):
        parser.error("Dataset/dimension/budget selectors apply only to fresh mode")
    args.out.mkdir(parents=True, exist_ok=True)
    failed = False
    for number in (range(1, 15) if args.table == "all" else [int(args.table)]):
        if number not in EMPIRICAL:
            analytical(number, args.out)
        elif args.mode == "recorded":
            empirical_output(number, list(archived_records(number)), args.out, settings()["repeats"])
        else:
            failed |= fresh(number, args.out, args)
        print(f"Wrote table {number} to {args.out}", flush=True)
    if failed:
        raise SystemExit("Some fits failed; failures were recorded and incomplete means are NA.")


if __name__ == "__main__":
    main()
