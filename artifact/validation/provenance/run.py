"""Fresh, fixed-100-repeat cross-check of every empirical manuscript cell."""

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

ROOT = Path(__file__).resolve().parent
ARTIFACT = ROOT.parents[1] / "probes_artifact_2027_2"
sys.path.insert(0, str(ARTIFACT))

import numpy as np
import audit
import reproduce

REPEATS = 100
NAMES = {"Ada-P": "Ada-PROBES", "S-P": "S-PROBES", "AdaSSP": "AdaSSP-supplied",
         "DPrivLib": "DiffPrivLib-modified-supplied", "BinAgg": "BinAgg-supplied"}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def sha(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def specification():
    grouped = defaultdict(list)
    ols = {}
    cells = audit.expected_cells()
    for cell in cells:
        base = (cell["table"], cell["dataset"], cell["p"], cell["multiplier"])
        if cell["method"] == "OLS":
            ols[base] = cell
        else:
            grouped[(*base, cell["epsilon"])].append(cell)
    cases = []
    for key, targets in sorted(grouped.items()):
        table, dataset, dimension, multiplier, epsilon = key
        base = key[:4]
        methods = [cell["method"] for cell in targets]
        if base in ols:
            methods.insert(0, "OLS")
        cases.append(dict(index=len(cases), table=table, dataset=dataset, p=dimension,
                          multiplier=multiplier, epsilon=epsilon, methods=methods, targets=targets))
    order = {"D2": 0, "D1": 1, "D3": 2, "D4": 3, "D5": 4, "iid": 5, "D6": 6, "correlated": 7}
    tasks = []
    for case in sorted(cases, key=lambda case: (order[case["dataset"]], case["p"], case["index"])):
        shards = range(5) if case["p"] >= 15 and "BinAgg" in case["methods"] else (None,)
        for shard in shards:
            tasks.append(dict(case=case["index"], shard=shard))
    sources = [Path(__file__), ARTIFACT / "audit.py", ARTIFACT / "reproduce.py",
               ARTIFACT / "runtime.py", ARTIFACT / "paper/main.tex"]
    sources += sorted((ARTIFACT / "paper/table_sources").glob("*.tex"))
    sources += sorted((ARTIFACT / "experiments/probes_baseline_replication_20261103/supplied/PROBES").rglob("*.py"))
    sources += [ARTIFACT / f"experiments/chen_realworld_20261105/{name}.py" for name in ("engine", "prepare")]
    sources += [ARTIFACT / "experiments/chen_information_weighted_p3_20261104/algorithm.py",
                ARTIFACT / "experiments/probes_baseline_replication_20261103/extension/run_extension.py",
                ARTIFACT / "experiments/probes_baseline_replication_20261103/extension/mechanisms.py",
                ARTIFACT / "experiments/sprobes_joint_gaussian_tables_20261108/mechanism.py"]
    sources += sorted((ARTIFACT / "legacy").glob("*.py"))
    sources += sorted((ARTIFACT / "vendor/binagg/src").rglob("*.py"))
    sources += sorted((ARTIFACT / "vendor/diffprivlib/diffprivlib").rglob("*.py"))
    sources += sorted((ARTIFACT / "datasets").glob("D?.npz"))
    return dict(schema=2, repeats=REPEATS, unique_printed_cells=cells, cases=cases, tasks=tasks,
                sources={str(path): sha(path) for path in sources},
                seed_policy="artifact-validation-v1; first four SHA256 bytes, little-endian; common across epsilon",
                failure_policy="retain all 100 fixed attempts; no success-only mean; 300-second per-fit limit",
                interpretation="Fresh validation, not original-run seed recovery or a privacy certification")


def registered():
    plan = json.loads((ROOT / "plan.json").read_text())
    for filename, expected in plan["sources"].items():
        if sha(Path(filename)) != expected:
            raise ValueError(f"Registered input changed: {filename}")
    return plan


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    os.replace(temporary, path)


def input_data(case, repeat):
    multiplier = case["multiplier"] or 10000
    return reproduce.data(case["dataset"], case["p"], multiplier, repeat)


def noise_seed(case, repeat, method):
    multiplier = case["multiplier"] or 10000
    text = f"artifact-validation-v1|{case['dataset']}|{case['p']}|{multiplier}|{repeat}|{method}"
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "little")


def summarize(records, methods):
    result = {}
    for method in methods:
        outcomes = [row["outcomes"][method] for row in records]
        successes = [row for row in outcomes if row["status"] == "success"]
        complete = len(outcomes) == REPEATS and len(successes) == REPEATS
        result[method] = dict(attempts=len(outcomes), successes=len(successes),
                              failures=len(outcomes) - len(successes),
                              mean_mse=statistics.mean(row["mse"] for row in successes) if complete else None,
                              mean_rmse=statistics.mean(row["rmse"] for row in successes) if complete else None,
                              sd_mse=statistics.stdev(row["mse"] for row in successes) if complete else None,
                              sd_rmse=statistics.stdev(row["rmse"] for row in successes) if complete else None)
    return result


def execute(index, pilot=False, shard=None):
    plan = registered()
    case = plan["cases"][index]
    fingerprint = digest(plan)
    destination = ROOT / ("pilot" if pilot else "raw") / f"case-{index:03d}"
    destination.mkdir(parents=True, exist_ok=True)
    fixed = input_data(case, 0) if case["dataset"] != "iid" else None
    fixed_moments = reproduce.baseline.exact_moments(*fixed[:2]) if fixed is not None else None
    records = []
    repeats = range(1) if pilot else range(REPEATS) if shard is None else range(shard * 20, (shard + 1) * 20)
    for repeat in repeats:
        path = destination / f"{repeat:03d}.json"
        if path.exists():
            previous = json.loads(path.read_text())
            checksum = previous.pop("checksum")
            if (digest(previous) != checksum or previous["protocol"] != fingerprint
                    or previous["case"] != index or previous["repeat"] != repeat
                    or set(previous["outcomes"]) != set(case["methods"])):
                raise ValueError(f"Invalid resume record: {path}")
            records.append(previous)
            continue
        train, response, test, truth, info = fixed if fixed is not None else input_data(case, repeat)
        moments = fixed_moments if fixed_moments is not None else reproduce.baseline.exact_moments(train, response)
        outcomes = {}
        for method in case["methods"]:
            seed = noise_seed(case, repeat, method)
            started = time.monotonic()
            try:
                with reproduce.baseline.method_walllimit(300):
                    if method in NAMES or method == "OLS":
                        coefficients = reproduce.baseline.fit(NAMES.get(method, method), train, response,
                                                              case["epsilon"], seed, moments)
                    else:
                        coefficients, _ = reproduce.fit(method, train, response, case["epsilon"],
                                                        seed, len(response) + len(truth))
                    if coefficients is None or not np.isfinite(coefficients).all():
                        raise ValueError("Missing or nonfinite coefficients from supplied wrapper")
                    prediction = info["y_min"] + info["y_scale"] * (coefficients[0] + test @ coefficients[1:])
                    mse = float(np.mean((truth - prediction) ** 2))
                    if not np.isfinite(mse):
                        raise ValueError("Nonfinite test MSE")
                    outcomes[method] = dict(status="success", seed=seed, mse=mse,
                                             rmse=float(np.sqrt(mse)), coefficients=coefficients.tolist())
            except (ValueError, FloatingPointError, np.linalg.LinAlgError, RuntimeError, TimeoutError) as error:
                outcomes[method] = dict(status="failure", seed=seed,
                                         error=f"{type(error).__name__}: {error}")
                print(f"FAIL case={index} repeat={repeat} {method}: {error}", flush=True)
            outcomes[method]["seconds"] = time.monotonic() - started
        record = dict(case=index, repeat=repeat, protocol=fingerprint, info=info,
                      n_train=len(response), n_test=len(truth), outcomes=outcomes)
        record["checksum"] = digest(record)
        atomic_json(path, record)
        records.append(record)
        if pilot or repeat % 10 == 9:
            print(f"case={index} {case['dataset']} p={case['p']} epsilon={case['epsilon']} "
                  f"repeat={repeat + 1} seconds={sum(row['seconds'] for row in outcomes.values()):.3f}",
                  flush=True)
    if not pilot and shard is None:
        summary = dict(case=case, protocol=fingerprint, methods=summarize(records, case["methods"]))
        atomic_json(destination / "summary.json", summary)
    elif pilot:
        print(json.dumps(records[-1]["outcomes"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--case", type=int)
    parser.add_argument("--task", type=int)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.register:
        plan = specification()
        path = ROOT / "plan.json"
        if path.exists():
            if json.loads(path.read_text()) != plan:
                raise ValueError("Refusing to replace an existing plan")
        else:
            atomic_json(path, plan)
        print(f"Registered {len(plan['cases'])} cases, {len(plan['unique_printed_cells'])} printed cells, "
              f"{len(plan['tasks'])} scheduler tasks")
        return
    if args.task is not None:
        task = registered()["tasks"][args.task]
        execute(task["case"], shard=task["shard"])
        return
    if args.case is None:
        parser.error("Provide --register or --case")
    execute(args.case, args.pilot)


if __name__ == "__main__":
    main()
