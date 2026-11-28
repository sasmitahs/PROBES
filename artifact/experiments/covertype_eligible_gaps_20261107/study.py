"""Complete only eligible, previously unrun archived-size Table 7 settings."""

import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import csv
import fcntl
import hashlib
import importlib.metadata
import io
import json
import math
from pathlib import Path
import sys
import time
from unittest.mock import patch
import warnings

import numpy as np
from scipy import linalg

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
EXTENSION = RESULTS / "probes_baseline_replication_20261103/extension"
NAIVE = RESULTS / "covertype_naive_split_20261107"
sys.path.insert(0, str(EXTENSION))
import run_extension
sys.path.insert(0, str(NAIVE))
import run_study as naive

DIMENSIONS = (8, 15, 20)
EPSILONS = (1, 10)
REPEATS = 100
BASELINES = ("DiffPrivLib-modified-supplied", "BinAgg-supplied",
             "AdaSSP-supplied", "Naive-split-regularized")
ANCHORS = {8: 182.753, 15: 161.074, 20: 149.679}
WORKERS = 12


def methods(count):
    if count not in DIMENSIONS:
        raise ValueError("Only the three missing Table 7 dimensions are allowed")
    return (("Ada-PROBES",) if count == 8 else ()) + BASELINES


def configurations():
    return [(count, epsilon, method) for count in DIMENSIONS
            for epsilon in EPSILONS for method in methods(count)]


def seed_for(count, epsilon, repeat, method):
    if method not in methods(count) or epsilon not in EPSILONS:
        raise ValueError("Unsupported missing setting")
    if not 0 <= repeat < REPEATS:
        raise ValueError("Repeat outside the fixed attempt set")
    base = naive.seed_for(count, epsilon, repeat)
    return base if method == "Naive-split-regularized" else run_extension.method_seed(base, method)


def sha(path):
    return naive.sha(path)


def prepared(count):
    design, response, test, truth, info = naive.prepared(count)
    if abs(info["ols_rmse"] - ANCHORS[count]) > 0.0005:
        raise ValueError("Archived-size OLS anchor mismatch")
    return design, response, test, truth, info


def fit(count, epsilon, repeat, method, data, moments):
    design, response, test, truth, info = data
    gram, cross = moments
    seed = seed_for(count, epsilon, repeat, method)
    started = time.perf_counter()
    record = dict(p=count, epsilon=epsilon, method=method, repeat=repeat,
                  seed=seed, status="failure", mse=None, rmse=None,
                  coefficients=None, warnings=[])
    prediction = np.full(len(truth), np.nan)
    try:
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            if method == "Naive-split-regularized":
                result, noise, prediction = naive.fit(gram, cross, test, truth, info, epsilon, seed)
                record.update(result)
            else:
                with run_extension.method_walllimit(300):
                    coefficients = run_extension.fit(method, design[:, 1:], response,
                                                     epsilon, seed, moments)
                    if np.shape(coefficients) != (count + 1,) or not np.isfinite(coefficients).all():
                        raise ValueError("Missing, nonfinite, or incorrectly shaped coefficients")
                    prediction = info["y_min"] + info["y_scale"] * (test @ coefficients)
                    mse = float(np.mean((prediction - truth) ** 2))
                    if not np.isfinite(prediction).all() or not math.isfinite(mse):
                        raise FloatingPointError("Nonfinite prediction or metric")
                    record.update(status="success", mse=mse, rmse=math.sqrt(mse),
                                  coefficients=coefficients.tolist())
                noise = np.array([])
        record["warnings"] = sorted(set(record["warnings"] + [str(item.message) for item in captured]))
    except Exception as error:
        noise = np.array([])
        record.update(error=f"{type(error).__name__}: {error}")
    record["seconds"] = time.perf_counter() - started
    return record, noise, prediction


def preflight():
    receipt = dict(status="passed", production_attempts=0, configurations=26,
                   preprocessing={}, fits=[])
    for count in DIMENSIONS:
        data = prepared(count)
        design, response, test, truth, info = data
        coefficients = linalg.lstsq(design, response, lapack_driver="gelsd")[0]
        independent_rmse = math.sqrt(math.fsum(float(value) ** 2 for value in
                                    info["y_min"] + info["y_scale"] * (test @ coefficients) - truth) / len(truth))
        np.testing.assert_allclose(independent_rmse, info["ols_rmse"], rtol=1e-12, atol=1e-8)
        receipt["preprocessing"][str(count)] = info
        moments = design.T @ design, design.T @ response
        for epsilon in EPSILONS:
            for method in methods(count):
                record, _, _ = fit(count, epsilon, 0, method, data, moments)
                receipt["fits"].append(record)
                print(f"Preflight p={count} epsilon={epsilon} {method}: "
                      f"{record['status']} {record['seconds']:.3f}s", flush=True)
    assert len(receipt["fits"]) == 26
    if any(item["status"] != "success" for item in receipt["fits"]):
        receipt["status"] = "failed"
    destination = HERE / "preflight.json"
    if destination.exists():
        raise RuntimeError("Preflight receipt already exists; refusing overwrite")
    naive.write_json(destination, receipt)
    assert receipt["status"] == "passed", "At least one eligible fit failed its preflight"
    print("PASS: 26 real-shape preflight fits and three independent OLS anchors", flush=True)


def sources():
    paths = [HERE / name for name in ("study.py", "test_study.py", "DESIGN.md",
                                      "run.sbatch", "pipeline.sh")]
    paths.extend(naive.source_paths())
    paths.extend((EXTENSION / "run_extension.py", EXTENSION / "mechanisms.py",
                  HERE / "preflight.json"))
    supplied = RESULTS / "probes_baseline_replication_20261103/supplied/PROBES"
    paths.extend(supplied.rglob("*.py"))
    for package in ("binagg", "diffprivlib"):
        module = __import__(package)
        paths.extend(Path(module.__file__).parent.rglob("*.py"))
    return sorted(set(paths))


def register():
    preflight_receipt = json.loads((HERE / "preflight.json").read_text())
    assert preflight_receipt["status"] == "passed"
    assert len(preflight_receipt["fits"]) == 26
    protocol = dict(schema=1, configurations=[dict(p=count, epsilon=epsilon, method=method)
                    for count, epsilon, method in configurations()], repeats=REPEATS,
                    workers=WORKERS, production_attempts=2600, n_train=100000, n_test=25000,
                    seed_rule="naive parent SeedSequence, then extension method_seed except regularized split",
                    preprocessing="Pinned D6 snapshot; train-only correlation selection and affine normalization; split seed 42",
                    metric="sqrt(mean test MSE) in original elevation units; success-only fixed attempts; mean RMSE also exported",
                    failure_policy="100 fixed attempts; no replacement/reseeding; preserve errors and 300-second fit timeout",
                    omitted="Ada-P p>=12: exponential tensor resource limit; supplied S-PROBES p1..5: no design",
                    privacy="Existing conditional mechanisms only; train-derived preprocessing and research witnesses are not an end-to-end private release",
                    sources={str(path): sha(path) for path in sources()},
                    runtime=dict(python=sys.version, executable=sys.executable,
                                 packages={package: importlib.metadata.version(package) for package in
                                           ("numpy", "scipy", "scikit-learn", "binagg", "diffprivlib")}),
                    manuscript_at_registration={str(path): sha(path) for path in (
                        naive.REVISION / "manuscript/main.tex", naive.REVISION / "manuscript/main.pdf",
                        naive.REVISION / "REVISION_CHANGE_LEDGER.md")})
    destination = HERE / "protocol.json"
    if destination.exists():
        assert json.loads(destination.read_text()) == protocol, "Registration drift"
    else:
        with destination.open("x") as stream:
            json.dump(protocol, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
    print(f"Registered 26 cells / 2600 fixed fits: {sha(destination)}", flush=True)


def frozen():
    protocol = json.loads((HERE / "protocol.json").read_text())
    for path, digest in protocol["sources"].items():
        assert sha(path) == digest, f"Scientific input changed: {path}"
    assert protocol["production_attempts"] == 2600
    return protocol


def record_path(count, epsilon, repeat, method):
    return HERE / "raw" / f"p{count}-e{epsilon}-{method}-r{repeat:03d}.json"


def execute(worker):
    protocol = frozen()
    assert worker in range(WORKERS)
    directory = HERE / "raw"
    directory.mkdir(exist_ok=True)
    descriptor = (HERE / f"worker-{worker}.lock").open("a")
    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    protocol_digest = sha(HERE / "protocol.json")
    for count in DIMENSIONS:
        data = prepared(count)
        design, response, test, truth, info = data
        moments = design.T @ design, design.T @ response
        for epsilon in EPSILONS:
            for method in methods(count):
                for repeat in range(worker, REPEATS, WORKERS):
                    destination = record_path(count, epsilon, repeat, method)
                    if destination.exists():
                        existing = json.loads(destination.read_text())
                        assert existing["protocol_sha256"] == protocol_digest
                        assert existing["record"]["seed"] == seed_for(count, epsilon, repeat, method)
                        continue
                    record, noise, prediction = fit(count, epsilon, repeat, method, data, moments)
                    value = dict(protocol_sha256=protocol_digest, preprocessing=info,
                                 record=record, noise=noise.tolist(),
                                 prediction_sha256=hashlib.sha256(prediction.tobytes()).hexdigest())
                    naive.write_json(destination, value)
                    print(f"worker={worker} p={count} e={epsilon} {method} repeat={repeat} "
                          f"{record['status']} {record['seconds']:.3f}s", flush=True)
    frozen()


def summarize(records):
    if len(records) != REPEATS or {item["repeat"] for item in records} != set(range(REPEATS)):
        raise ValueError("Missing or duplicate fixed attempts")
    successful = [item for item in records if item["status"] == "success"]
    mean_rmse = math.fsum(item["rmse"] for item in successful) / len(successful) if successful else None
    root_mean_mse = math.sqrt(math.fsum(item["mse"] for item in successful) / len(successful)) if successful else None
    return dict(attempts=REPEATS, successes=len(successful), failures=REPEATS-len(successful),
                mean_rmse=mean_rmse, root_mean_mse=root_mean_mse,
                failure_errors=sorted({item.get("error", item.get("failure_stage", "unknown"))
                                       for item in records if item["status"] != "success"}))


def collect(check=False):
    frozen()
    rows = []
    artifacts = {}
    for count, epsilon, method in configurations():
        records = []
        for repeat in range(REPEATS):
            path = record_path(count, epsilon, repeat, method)
            saved = json.loads(path.read_text())
            assert saved["protocol_sha256"] == sha(HERE / "protocol.json")
            record = saved["record"]
            assert (record["p"], record["epsilon"], record["method"], record["repeat"]) == (count, epsilon, method, repeat)
            assert record["seed"] == seed_for(count, epsilon, repeat, method)
            records.append(record)
            artifacts[str(path.relative_to(HERE))] = sha(path)
        rows.append(dict(p=count, epsilon=epsilon, method=method, **summarize(records)))
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=("p", "epsilon", "method", "attempts", "successes",
                            "failures", "mean_rmse", "root_mean_mse", "failure_errors"))
    writer.writeheader()
    writer.writerows(rows)
    value = dict(status="passed", protocol_sha256=sha(HERE / "protocol.json"), cells=rows,
                 attempts=2600, successes=sum(item["successes"] for item in rows),
                 failures=sum(item["failures"] for item in rows), raw_hashes=artifacts)
    exports = {"cells.csv": stream.getvalue(), "collection.json": json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+"\n"}
    for name, content in exports.items():
        path = HERE / name
        if check:
            assert path.read_text() == content, f"Export drift: {name}"
        else:
            if path.exists():
                assert path.read_text() == content, f"Existing export differs: {name}"
            else:
                with path.open("x") as output:
                    output.write(content)
    print(f"PASS: 2600 fixed attempts, {value['successes']} successes, {value['failures']} failures", flush=True)


def audit(worker):
    frozen()
    assert worker in range(WORKERS)
    checked = 0
    maximum_coefficient_error = 0.0
    maximum_metric_error = 0.0
    for count in DIMENSIONS:
        data = prepared(count)
        design, response, test, truth, info = data
        gram, cross = design.T @ design, design.T @ response
        independent_gram = np.einsum("ni,nj->ij", design, design)
        independent_cross = np.einsum("ni,n->i", design, response)
        np.testing.assert_allclose(gram, independent_gram, rtol=2e-12, atol=1e-8)
        np.testing.assert_allclose(cross, independent_cross, rtol=2e-12, atol=1e-8)
        for epsilon in EPSILONS:
            for method in methods(count):
                for repeat in range(worker, REPEATS, WORKERS):
                    saved = json.loads(record_path(count, epsilon, repeat, method).read_text())
                    assert saved["preprocessing"] == info
                    actual, noise, prediction = fit(count, epsilon, repeat, method, data, (gram, cross))
                    record = saved["record"]
                    for key in actual:
                        if key != "seconds":
                            assert actual[key] == record[key], f"Replay mismatch {method} p{count} e{epsilon} r{repeat}: {key}"
                    assert saved["prediction_sha256"] == hashlib.sha256(prediction.tobytes()).hexdigest()
                    np.testing.assert_array_equal(saved["noise"], noise)
                    if actual["status"] == "success":
                        if method == "Naive-split-regularized":
                            independent_coefficients, _ = naive.independent(gram, cross, noise, epsilon)
                            np.testing.assert_allclose(actual["coefficients"], independent_coefficients, rtol=2e-9, atol=2e-10)
                            maximum_coefficient_error = max(maximum_coefficient_error, float(np.max(np.abs(
                                np.array(actual["coefficients"])-independent_coefficients))))
                        independent_prediction = info["y_min"] + info["y_scale"] * linalg.blas.dgemv(1., test, np.array(actual["coefficients"]))
                        independent_mse = math.fsum(float(value)**2 for value in independent_prediction-truth) / len(truth)
                        np.testing.assert_allclose(actual["mse"], independent_mse, rtol=2e-12, atol=1e-6)
                        maximum_metric_error = max(maximum_metric_error, abs(actual["mse"]-independent_mse))
                    checked += 1
    receipt = dict(status="passed", worker=worker, checked=checked, exact_fit_replays=checked,
                   independent_metric_checks=checked, maximum_coefficient_error=maximum_coefficient_error,
                   maximum_metric_error=maximum_metric_error, protocol_sha256=sha(HERE / "protocol.json"))
    destination = HERE / f"audit-worker-{worker}.json"
    assert not destination.exists(), "Audit receipt already exists"
    naive.write_json(destination, receipt)
    print(f"PASS audit worker {worker}: {checked} exact replays and independent metrics", flush=True)


def complete():
    frozen()
    collect(check=True)
    audits = [json.loads((HERE / f"audit-worker-{worker}.json").read_text()) for worker in range(WORKERS)]
    assert all(item["status"] == "passed" for item in audits)
    assert sum(item["checked"] for item in audits) == 2600
    collection = json.loads((HERE / "collection.json").read_text())
    receipt = dict(status="completed", new_fixed_fits=2600, reused_production_fits=0,
                   successes=collection["successes"], failures=collection["failures"],
                   exact_fit_replays=2600, independent_metric_checks=2600,
                   independently_reconstructed_naive_solves=600,
                   protocol_sha256=sha(HERE / "protocol.json"),
                   exports={name: sha(HERE/name) for name in ("cells.csv", "collection.json")},
                   audit_hashes={f"audit-worker-{worker}.json": sha(HERE/f"audit-worker-{worker}.json") for worker in range(WORKERS)})
    destination = HERE / "COMPLETION.json"
    assert not destination.exists(), "Completion receipt already exists"
    naive.write_json(destination, receipt)
    print("COMPLETED: all new fits, exact replays, independent metrics and exports verified", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "register", "run", "collect", "audit", "complete", "check"))
    parser.add_argument("--worker", type=int)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.action == "preflight":
        preflight()
    elif args.action == "register":
        register()
    elif args.action == "run":
        execute(args.worker)
    elif args.action == "collect":
        collect(args.check)
    elif args.action == "audit":
        audit(args.worker)
    elif args.action == "complete":
        complete()
    else:
        frozen()


if __name__ == "__main__":
    main()