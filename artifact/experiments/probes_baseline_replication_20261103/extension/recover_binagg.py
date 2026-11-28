"""Independent, uncapped BinAgg reruns; never modify frozen benchmark records."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from run_extension import (
    atomic_json, digest, evaluate, exact_moments, file_hash, fit, generate_iid_linear,
    method_seed, methods, output_lock, read_repeat, source_manifest, split_train_test,
)
from shard_extension import ROOT, SYNTHETIC, shard_config


METHOD = "BinAgg-supplied"
OUTPUT = ROOT / "extension/production_binagg_recovery"


def manifest():
    protocol = json.loads((SYNTHETIC / "protocol.json").read_text())
    if protocol["mode"] != "production" or protocol["repeats"] != 100:
        raise ValueError("Not the frozen production protocol")
    if source_manifest("synthetic") != protocol["sources"]:
        raise ValueError("Frozen source hashes changed")
    return {"schema": 1, "parent_sha256": digest(protocol),
            "worker_sha256": file_hash(__file__), "method": METHOD,
            "dimensions": [40, 60], "repeats": 100, "method_timeout": None}


def run(index, repeat, output=OUTPUT):
    if index not in (11, 12) or not 0 <= repeat < 100:
        raise ValueError("Recovery is restricted to p40/p60 production repeats")
    directory, protocol, config = shard_config(index)
    if directory != SYNTHETIC or config["dimension"] not in (40, 60):
        raise ValueError("Unexpected shard configuration")
    expected = manifest()
    output = Path(output)
    if json.loads((output / "protocol.json").read_text()) != expected:
        raise ValueError("Recovery protocol mismatch")
    original_path = directory / f"repeat-{digest(config)[:16]}-{repeat:04d}.json"
    original = read_repeat(original_path, digest(protocol), config, repeat) if original_path.exists() else None
    previous = next((row for row in original["rows"] if row["method"] == METHOD), None) if original else None
    if previous and (previous["status"] != "failure" or not previous["error"].startswith("TimeoutError:")):
        raise ValueError("Original BinAgg row is not a recorded timeout")
    original_sha = file_hash(original_path) if original else None
    destination = output / f"binagg-p{config['dimension']}-{repeat:04d}.json"
    with output_lock(output / f".p{config['dimension']}-{repeat:04d}.lock"):
        if destination.exists():
            saved = json.loads(destination.read_text())
            checksum = saved.pop("record_sha256", None)
            if checksum != digest(saved) or saved["original_sha256"] != original_sha or saved["manifest_sha256"] != digest(expected):
                raise ValueError(f"Existing recovery record mismatch: {destination}")
            return saved
        started = time.perf_counter()
        cell_seed = (42 + config["dimension"] * 1000003 + (config["n_total"] // config["dimension"]) * 10007 + repeat * 97) % (2**32 - 1)
        seed = method_seed(cell_seed, METHOD)
        features, response, _ = generate_iid_linear(config["n_total"], config["dimension"], seed=cell_seed)
        train, target, test, truth = split_train_test(features, response)
        if previous and (cell_seed != original["seed"] or seed != previous["seed"] or len(target) != previous["n_train"] or len(truth) != previous["n_test"]):
            raise ValueError("Original row disagrees with regenerated inputs")
        other_rows = None
        if original is None:
            moments = exact_moments(train, target)
            other_rows = [evaluate(method, train, target, test, truth, config["epsilon"],
                                   method_seed(cell_seed, method), moments)
                          for method in methods(config["dimension"]) if method != METHOD]
        try:
            beta = fit(METHOD, train, target, config["epsilon"], seed)
            if beta is None or not np.isfinite(beta).all():
                raise ValueError("Wrapper returned missing/nonfinite coefficients")
            mse = float(np.mean((truth - (beta[0] + test @ beta[1:])) ** 2))
            if not np.isfinite(mse):
                raise ValueError("Nonfinite test MSE")
            outcome = {"status": "success", "mse": mse, "coefficients": beta.tolist()}
        except Exception as error:
            outcome = {"status": "failure", "mse": None, "error": f"{type(error).__name__}: {error}"}
        record = {"manifest_sha256": digest(expected), "original_sha256": original_sha,
              "original_path": str(original_path) if original else None, "config": config, "repeat": repeat,
              "cell_seed": cell_seed, "seed": seed, "n_train": len(target), "n_test": len(truth),
              "other_rows": other_rows,
                  "seconds": time.perf_counter() - started, **outcome}
        record["record_sha256"] = digest(record)
        atomic_json(destination, record)
        print(f"p={config['dimension']} repeat={repeat} status={outcome['status']} seconds={record['seconds']:.3f}", flush=True)
        return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--index", type=int, choices=(11, 12))
    parser.add_argument("--repeat", type=int)
    parser.add_argument("--worker", type=int)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.register:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        path = OUTPUT / "protocol.json"
        expected = manifest()
        if path.exists() and json.loads(path.read_text()) != expected:
            raise ValueError("Recovery protocol already registered differently")
        if not path.exists():
            atomic_json(path, expected)
    elif args.index is not None and args.repeat is not None:
        run(args.index, args.repeat)
    elif args.worker is not None and 0 <= args.worker < args.workers and args.workers == 5:
        for index in (11, 12):
            for repeat in range(args.worker, 100, args.workers):
                run(index, repeat)
    else:
        parser.error("Choose --register, --index/--repeat, or --worker 0..4")