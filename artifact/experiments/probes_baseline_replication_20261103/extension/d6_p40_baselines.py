"""Independent D6 p40 baseline repeats; never change frozen production records."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from run_extension import (
    atomic_json, digest, exact_moments, file_hash, fit, load_d6,
    method_seed, output_lock, prepare_d6, read_repeat, source_manifest,
)
from shard_extension import D6, ROOT


OUTPUT = ROOT / "extension/production_d6_p40_baselines"
METHODS = ("OLS", "Naive-equal-budget", "AdaSSP-supplied",
           "DiffPrivLib-modified-supplied", "BinAgg-supplied")
DATA = ROOT / "extension/data/covtype.data.gz"


def manifest():
    parent = json.loads((D6 / "protocol.json").read_text())
    if parent["mode"] != "production" or parent["repeats"] != 100:
        raise ValueError("D6 parent is not the completed production protocol")
    if source_manifest("d6", DATA) != parent["sources"]:
        raise ValueError("Frozen D6 source or data changed")
    configs = [config for config in parent["configs"] if config["dimension"] == 40]
    if len(configs) != 3 or {config["epsilon"] for config in configs} != {.5, 1, 10}:
        raise ValueError("Unexpected D6 p40 configurations")
    return {"schema": 1, "parent_sha256": digest(parent),
            "worker_sha256": file_hash(__file__), "methods": list(METHODS),
            "configs": configs, "repeats": 100, "method_timeout": None}


def evaluate_unbounded(method, train, target, test, truth, inverse, epsilon, seed, moments):
    started = time.perf_counter()
    result = {"method": method, "seed": seed, "n_train": len(target),
              "n_test": len(truth), "status": "failure", "mse": None}
    try:
        beta = fit(method, train, target, epsilon, seed, moments)
        if beta is None or not np.isfinite(beta).all():
            raise ValueError("Wrapper returned missing/nonfinite coefficients")
        beta = inverse(beta)
        mse = float(np.mean((truth - (beta[0] + test @ beta[1:])) ** 2))
        if not np.isfinite(mse):
            raise ValueError("Nonfinite test MSE")
        result.update(status="success", mse=mse, coefficients=beta.tolist())
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
    result["seconds"] = time.perf_counter() - started
    return result


def run_worker(worker, workers=5):
    if workers != 5 or worker not in range(workers):
        raise ValueError("Expected one of five independent workers")
    registered = manifest()
    if json.loads((OUTPUT / "protocol.json").read_text()) != registered:
        raise ValueError("Follow-up protocol changed")
    features, response = load_d6(DATA)
    prepared = prepare_d6(features, response, 40)
    train, target, test, truth, inverse, metadata = prepared
    moments = exact_moments(train, target)
    for config in registered["configs"]:
        for repeat in range(worker, 100, workers):
            original_path = D6 / f"repeat-{digest(config)[:16]}-{repeat:04d}.json"
            original = read_repeat(original_path, registered["parent_sha256"], config, repeat)
            if original["metadata"] != metadata or len(original["rows"]) != 1 or original["rows"][0]["method"] != "S-PROBES":
                raise ValueError(f"D6 parent record differs: {original_path}")
            destination = OUTPUT / f"p40-e{config['epsilon']:g}-r{repeat:04d}.json"
            with output_lock(OUTPUT / "locks" / f"e{config['epsilon']:g}-r{repeat:04d}"):
                if destination.exists():
                    saved = json.loads(destination.read_text())
                    checksum = saved.pop("record_sha256", None)
                    if (checksum != digest(saved) or saved["original_sha256"] != file_hash(original_path)
                            or saved["manifest_sha256"] != digest(registered) or saved["config"] != config
                            or saved["repeat"] != repeat or saved["seed"] != original["seed"]
                            or [row["method"] for row in saved["rows"]] != list(METHODS)):
                        raise ValueError(f"Existing follow-up record differs: {destination}")
                    continue
                rows = [evaluate_unbounded(method, train, target, test, truth, inverse,
                                           config["epsilon"], method_seed(original["seed"], method), moments)
                        for method in METHODS]
                record = {"manifest_sha256": digest(registered),
                          "original_sha256": file_hash(original_path),
                          "config": config, "repeat": repeat, "seed": original["seed"],
                          "metadata": metadata, "rows": rows}
                record["record_sha256"] = digest(record)
                atomic_json(destination, record)
                print(f"p40 eps={config['epsilon']} repeat={repeat} "
                      f"successes={sum(row['status'] == 'success' for row in rows)}/{len(rows)}", flush=True)
    if manifest() != registered:
        raise ValueError("Follow-up inputs changed during run")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--worker", type=int)
    args = parser.parse_args()
    if args.register and args.worker is None:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        expected = manifest()
        path = OUTPUT / "protocol.json"
        if path.exists():
            if json.loads(path.read_text()) != expected:
                raise ValueError("Existing follow-up protocol differs")
        else:
            atomic_json(path, expected)
    elif not args.register and args.worker is not None:
        run_worker(args.worker)
    else:
        parser.error("Choose --register or --worker 0..4")


if __name__ == "__main__":
    main()