"""Run explicit fresh experiments; archived measurements are never overwritten."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

from runtime import ROOT, configure

configure()

import engine
import prepare
import run_extension as baseline
from experiments.synthetic_common import _cell_seed
from utils.synthetic import generate_iid_linear, split_train_test


def data(dataset, dimension, multiplier, repeat):
    if dataset == "iid":
        seed = _cell_seed(42, dimension, multiplier, repeat)
        features, target, _ = generate_iid_linear(dimension * multiplier, dimension, seed=seed)
        train, response, test, truth = split_train_test(features, target)
        return train, response, test, truth, dict(y_min=0., y_scale=1., data_seed=seed)
    if dataset == "correlated":
        import probes_correlated_synthetic_eval as correlated
        seed = correlated.data_seed_for_p(42, dimension)
        features, target, _ = correlated.generate_correlated_data(
            dimension * multiplier, dimension, seed=seed)
        from sklearn.model_selection import train_test_split
        from utils.normalization import build_affine_norm
        train, test, response, truth = train_test_split(
            features, target, test_size=.2, random_state=42 + dimension)
        indices = np.arange(dimension)
        affine = build_affine_norm(train, response, indices,
                                   [f"x{index + 1}" for index in indices])
        normalized, response = affine.transform(train, response)
        return (normalized, response, (test - affine.x_min) / affine.x_delta, truth,
                dict(y_min=affine.y_min, y_scale=affine.y_delta, data_seed=seed))
    design, response, test, truth, info = prepare.prepared(*prepare.inputs(dataset), dimension)
    return design[:, 1:], response, test[:, 1:], truth, info


def fit(method, train, response, epsilon, seed, total):
    if method == "Chen":
        config = engine.configuration(len(response), train.shape[1], epsilon, "appendix_c1")
        config["gamma"] *= 4
        result = engine.fit(np.column_stack((np.ones(len(train)), train)), response, seed, config)
        if result["status"] != "success":
            raise RuntimeError(f"Chen {result['failure_stage']}: {result['error']}")
        return np.asarray(result["coefficients"]), config
    if method in ("Naive-L", "Naive-G"):
        import importlib.util
        path = ROOT / "experiments/sprobes_joint_gaussian_tables_20261108/mechanism.py"
        spec = importlib.util.spec_from_file_location("joint_release", path)
        joint = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(joint)
        config = joint.calibration(train.shape[1], total, epsilon)
        generator = np.random.default_rng(seed)
        if method == "Naive-L":
            noise = generator.laplace(0, config["laplace_scale"], config["count"])
            ridge = np.sqrt(2) * config["laplace_scale"]
        else:
            noise = generator.normal(0, config["gaussian_sd"], config["count"])
            ridge = config["gaussian_sd"]
        gram, cross = baseline.exact_moments(train, response)
        gram_noise, cross_noise = joint.unpack(noise, train.shape[1])
        return joint.solve(gram + gram_noise, cross + cross_noise, ridge), config
    names = {"Ada-P": "Ada-PROBES", "S-P": "S-PROBES", "AdaSSP": "AdaSSP-supplied",
             "DPrivLib": "DiffPrivLib-modified-supplied", "BinAgg": "BinAgg-supplied"}
    return baseline.fit(names.get(method, method), train, response, epsilon, seed), {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("iid", "correlated", "D1", "D2", "D3", "D4", "D5", "D6"),
                        required=True)
    parser.add_argument("--p", type=int, required=True)
    parser.add_argument("--multiplier", type=int, default=10000)
    parser.add_argument("--epsilon", type=float, default=1.)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--methods", nargs="+", default=["OLS", "Ada-P", "AdaSSP", "DPrivLib", "BinAgg", "Chen"],
                        choices=("OLS", "Ada-P", "S-P", "AdaSSP", "DPrivLib", "BinAgg", "Chen", "Naive-L", "Naive-G"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.p < 1 or args.multiplier < 10 or not np.isfinite(args.epsilon) or args.epsilon <= 0 or args.repeats < 1:
        parser.error("p/repeats/epsilon must be positive; multiplier must be at least 10")
    if "Ada-P" in args.methods and args.p >= 12:
        parser.error("The submitted tables omit Ada-P at p >= 12; select other methods")
    if "S-P" in args.methods and args.p not in (6, 8, 12, 15, 20, 24):
        parser.error("S-P requires one of the submitted Steiner designs: 6, 8, 12, 15, 20, 24")
    args.output.mkdir(parents=True, exist_ok=False)
    configuration = vars(args) | {"output": str(args.output),
                                 "status": "fresh-validation-not-historical-noise-replay"}
    (args.output / "configuration.json").write_text(json.dumps(configuration, indent=2) + "\n")
    totals = {method: [] for method in args.methods}
    for repeat in range(args.repeats):
        train, response, test, truth, info = data(args.dataset, args.p, args.multiplier, repeat)
        rows = {}
        for method in args.methods:
            seed = int.from_bytes(hashlib.sha256(
                f"artifact-validation-v1|{args.dataset}|{args.p}|{args.multiplier}|{repeat}|{method}".encode()
            ).digest()[:4], "little")
            start = time.monotonic()
            coefficients, calibration = fit(method, train, response, args.epsilon, seed,
                                             len(response) + len(truth))
            if coefficients is None or not np.isfinite(coefficients).all():
                raise RuntimeError(f"{method} returned missing/nonfinite coefficients; run incomplete")
            prediction = info["y_min"] + info["y_scale"] * (coefficients[0] + test @ coefficients[1:])
            mse = float(np.mean((truth - prediction) ** 2))
            if not np.isfinite(mse):
                raise RuntimeError(f"{method} returned nonfinite test MSE")
            rows[method] = dict(seed=seed, mse=mse, rmse=float(np.sqrt(mse)),
                                coefficients=coefficients.tolist(), calibration=calibration,
                                seconds=time.monotonic() - start)
            totals[method].append(mse)
        (args.output / f"{repeat:03d}.json").write_text(json.dumps(
            dict(repeat=repeat, info=info, outcomes=rows), indent=2, allow_nan=False) + "\n")
        print(f"Completed {repeat + 1}/{args.repeats}", flush=True)
    summary = {method: dict(attempts=len(values), mean_mse=float(np.mean(values)),
                            mean_rmse=float(np.mean(np.sqrt(values))),
                            rmse_from_mean_mse=float(np.sqrt(np.mean(values))),
                            sd_mse=float(np.std(values, ddof=1)) if len(values) > 1 else None)
               for method, values in totals.items()}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
