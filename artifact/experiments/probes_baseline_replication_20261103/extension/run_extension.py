"""Isolated extension benchmark; execution is opt-in and sequential."""

import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import hashlib
import json
import argparse
from contextlib import contextmanager
import fcntl
import importlib.metadata
import importlib.util
from pathlib import Path
import random
import signal
import sys
import tempfile
import time
from functools import lru_cache
from functools import partial
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SUPPLIED = ROOT / "supplied" / "PROBES"
sys.path.insert(0, str(SUPPLIED))

from experiments.synthetic_common import _cell_seed
from utils.synthetic import generate_iid_linear, split_train_test
from probes.ada_probes import probes_rho
from probes.adassp import adassp, prepare_adassp_design
from probes.binagg import binagg_linear
from probes.diffprivlib_lr import diffprivlib_linear
import probes.diffprivlib_lr as supplied_diffprivlib
from probes.sprobes import build_sprobes_models
from sklearn.model_selection import train_test_split
from mechanisms import (
    cyclic_five_design, exact_moments, split_noise_moments,
    stabilized_solve, steiner_noise_moments, tensor_noise_moments,
)


@lru_cache(None)
def design(dimension):
    if dimension in (40, 60):
        blocks, _ = cyclic_five_design(dimension + 1)
        diagonal = [tuple(range(start, min(start + 4, dimension)))
                    for start in range(0, dimension, 4)]
        return blocks, diagonal
    model = build_sprobes_models()[dimension]
    return model.steiner_blocks, model.diag_blocks


def methods(dimension, dataset="synthetic"):
    if dataset == "d6":
        return ["S-PROBES"]
    names = ["OLS"]
    if dimension <= 12:
        names += ["PROBES-plain", "Ada-PROBES"]
    if dimension in (6, 8, 12, 15, 20, 24, 40, 60):
        names += ["S-PROBES"]
    return names + ["Naive-equal-budget", "AdaSSP-supplied", "DiffPrivLib-modified-supplied", "BinAgg-supplied"]


def method_seed(seed, method):
    return int.from_bytes(hashlib.sha256(f"{seed}:{method}".encode()).digest()[:4], "little")


def fit(method, features, response, epsilon, seed, moments=None):
    np.random.seed(seed)
    random.seed(seed)
    generator = np.random.RandomState(seed)
    dimension = features.shape[1]
    gram, cross = exact_moments(features, response) if moments is None else moments
    if method == "OLS":
        return np.linalg.lstsq(np.column_stack([np.ones(len(response)), features]), response, rcond=None)[0]
    if method in ("PROBES-plain", "Ada-PROBES"):
        if dimension > 12:
            raise ValueError("Full tensor restricted to p <= 12")
        noise_gram, noise_cross = tensor_noise_moments(
            generator.laplace(0, 1 / epsilon, 2 * 3 ** dimension), dimension)
        if method == "PROBES-plain":
            return np.linalg.solve(gram + noise_gram, cross + noise_cross)
        return stabilized_solve(gram + noise_gram, cross + noise_cross, probes_rho(dimension, epsilon))
    if method == "S-PROBES":
        blocks, diagonal = design(dimension)
        group_count = len(blocks) + len(diagonal)
        cells = sum(2 ** len(block) for block in blocks + diagonal)
        noise_gram, noise_cross = steiner_noise_moments(
            generator.laplace(0, group_count / epsilon, cells), dimension, blocks, diagonal)
        ridge = np.sqrt(2 ** max(map(len, diagonal))) * group_count / epsilon
        return stabilized_solve(gram + noise_gram, cross + noise_cross, ridge)
    if method == "Naive-equal-budget":
        queries = (dimension + 1) * (dimension + 4) // 2
        noise_gram, noise_cross = split_noise_moments(
            generator.laplace(0, queries / epsilon, queries), dimension)
        return np.linalg.solve(gram + noise_gram, cross + noise_cross)
    delta = min(1e-6, 1 / len(response) ** 2)
    if method == "AdaSSP-supplied":
        augmented, bound = prepare_adassp_design(features)
        return adassp(augmented, response, epsilon, delta=delta, BZ=bound, BY=1.,
                      ZTZ_pre=gram, ZTy_pre=cross)
    if method == "DiffPrivLib-modified-supplied":
        seeded_fit = partial(supplied_diffprivlib._diffprivlib_fit, random_state=seed)
        with patch.object(supplied_diffprivlib, "_diffprivlib_fit", seeded_fit):
            return diffprivlib_linear(features, response, epsilon, bounds_X=(0, 1), bounds_y=(0, 1))
    if method == "BinAgg-supplied":
        return binagg_linear(features, response, epsilon, delta=delta)
    raise ValueError(f"Unknown method: {method}")


@contextmanager
def method_walllimit(timeout_seconds):
    if not np.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("Method timeout must be finite and positive")
    previous_timer = signal.getitimer(signal.ITIMER_REAL)
    if any(previous_timer):
        raise RuntimeError("Existing ITIMER_REAL alarm; refusing to replace it")
    previous_handler = signal.getsignal(signal.SIGALRM)
    timed_out = False

    def expired(signum, frame):
        nonlocal timed_out
        timed_out = True
        raise TimeoutError(f"Method exceeded {timeout_seconds:g} second wall limit")

    signal.signal(signal.SIGALRM, expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, timeout_seconds)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        signal.setitimer(signal.ITIMER_REAL, *previous_timer)
        if timed_out:
            raise TimeoutError(f"Method exceeded {timeout_seconds:g} second wall limit")


def evaluate(method, features, response, test_features, test_response, epsilon, seed,
             moments=None, inverse=None, timeout_seconds=300):
    started = time.perf_counter()
    row = {"method": method, "seed": seed, "n_train": len(response),
           "n_test": len(test_response), "status": "failure", "mse": None}
    print(f"method start: method={method} seed={seed} p={features.shape[1]} "
          f"n_train={len(response)} timeout_seconds={timeout_seconds}", flush=True)
    try:
        with method_walllimit(timeout_seconds):
            beta = fit(method, features, response, epsilon, seed, moments)
            if beta is None or not np.isfinite(beta).all():
                raise ValueError("Wrapper returned missing/nonfinite coefficients")
            if inverse is not None:
                beta = inverse(beta)
            predictions = beta[0] + test_features @ beta[1:]
            error = float(np.mean((test_response - predictions) ** 2))
            if not np.isfinite(error):
                raise ValueError("Nonfinite test MSE")
            row.update(status="success", mse=error, coefficients=beta.tolist())
    except Exception as error:
        row["error"] = f"{type(error).__name__}: {error}"
    row["seconds"] = time.perf_counter() - started
    print(f"method end: method={method} seed={seed} status={row['status']} "
          f"seconds={row['seconds']:.6f} error={row.get('error', '')}", flush=True)
    return row


D6_FILE = Path("/home/shsivaba/projects_dpmacadam/2026-07-27_probes/covtype.data.gz")
AUTHOR_LOADER = D6_FILE.parent / "probes_realworld_eval.py"


def load_d6(path, limit=None):
    import pandas as pd
    raw = pd.read_csv(path, header=None, nrows=limit).to_numpy(float)
    if raw.ndim != 2 or raw.shape[1] != 55:
        raise ValueError("D6 raw file must have 55 columns")
    if not np.isfinite(raw).all():
        raise ValueError("D6 contains nonfinite values")
    return raw[:, 1:54].copy(), raw[:, 0].copy()


def prepare_d6(features, response, dimension):
    if not 1 <= dimension <= features.shape[1]:
        raise ValueError("Invalid D6 feature count")
    train, test, target, truth = train_test_split(
        features, response, test_size=.2, random_state=42)
    centered_target = target - target.mean()
    target_sd = centered_target.std()
    if target_sd < 1e-12:
        target_sd = 1.
    centered = train - train.mean(axis=0)
    scale = centered.std(axis=0)
    scale[scale < 1e-12] = 1.
    correlation = np.abs((centered / scale).T @ centered_target / (len(target) * target_sd))
    selected = np.argsort(correlation)[::-1][:dimension]
    selected_train = train[:, selected]
    lower = selected_train.min(axis=0)
    span = np.maximum(selected_train.max(axis=0) - lower, 1e-12)
    target_lower = float(target.min())
    target_span = max(float(target.max()) - target_lower, 1e-12)
    normalized = np.clip((selected_train - lower) / span, 0., 1.)
    normalized_target = np.clip((target - target_lower) / target_span, 0., 1.)

    def inverse(beta):
        slopes = beta[1:] * target_span / span
        return np.r_[target_lower + target_span * beta[0] - slopes @ lower, slopes]

    metadata = {"selected_predictor_indices": selected.tolist(),
                "selected_raw_columns": (selected + 1).tolist(),
                "x_min": lower.tolist(), "x_span": span.tolist(),
                "y_min": target_lower, "y_span": target_span,
                "test_clipped": False, "raw_predictor_count": features.shape[1]}
    return normalized, normalized_target, test[:, selected], truth, inverse, metadata


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_hash(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def source_manifest(dataset, data_path=None):
    paths = [Path(__file__).resolve(), Path(__file__).with_name("mechanisms.py")]
    paths.extend(SUPPLIED.rglob("*.py"))
    for package in ("binagg", "diffprivlib"):
        spec = importlib.util.find_spec(package)
        if spec is None or spec.origin is None:
            raise RuntimeError(f"Missing installed dependency: {package}")
        paths.extend(Path(spec.origin).parent.rglob("*.py"))
    if dataset == "d6":
        paths.extend([AUTHOR_LOADER, Path(data_path)])
    return {"sha256": {str(path.resolve()): file_hash(path) for path in sorted(set(paths))},
            "python": sys.version, "executable": sys.executable,
            "versions": {name: importlib.metadata.version(name) for name in
                         ("numpy", "scipy", "scikit-learn", "pandas", "diffprivlib", "binagg")}}


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(canonical(value) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@contextmanager
def output_lock(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".runner.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another runner holds this output lock") from error
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def ensure_protocol(output, expected, register=False):
    path = Path(output) / "protocol.json"
    if path.exists():
        if json.loads(path.read_text()) != expected:
            raise ValueError("Protocol/config/source mismatch; refusing refresh")
        return digest(expected)
    if not register:
        raise ValueError("Missing protocol: register this exact configuration first")
    if any(Path(output).glob("repeat-*.json")):
        raise ValueError("Refusing registration over orphan repeat records")
    atomic_json(path, expected)
    return digest(expected)


def read_repeat(path, fingerprint, config, repeat):
    record = json.loads(Path(path).read_text())
    checksum = record.pop("record_sha256", None)
    if checksum != digest(record):
        raise ValueError(f"Repeat checksum mismatch: {path}")
    if (record.get("fingerprint") != fingerprint or record.get("config") != config
            or record.get("repeat") != repeat):
        raise ValueError(f"Incompatible repeat record: {path}")
    rows = record.get("rows", [])
    if [row.get("method") for row in rows] != methods(config["dimension"], config["dataset"]):
        raise ValueError(f"Incomplete method rows: {path}")
    for row in rows:
        if row.get("status") not in ("success", "failure"):
            raise ValueError(f"Invalid status: {path}")
        if row["status"] == "success" and (row.get("mse") is None or not np.isfinite(row["mse"])):
            raise ValueError(f"Invalid successful MSE: {path}")
        if row["status"] == "failure" and (row.get("mse") is not None or not row.get("error")):
            raise ValueError(f"Invalid failure record: {path}")
    return record


def run_repeat(config, repeat, fingerprint, prepared=None):
    started = time.perf_counter()
    dimension = config["dimension"]
    total = config["n_total"]
    seed = _cell_seed(42, dimension, total // dimension, repeat)
    if config["dataset"] == "synthetic":
        features, response, _ = generate_iid_linear(total, dimension, seed=seed)
        train, target, test, truth = split_train_test(features, response)
        inverse, metadata = None, {"split": "sequential-80/20", "dataset_seed": seed}
    else:
        train, target, test, truth, inverse, metadata = prepared
    moments = exact_moments(train, target)
    rows = [evaluate(method, train, target, test, truth, config["epsilon"],
                     method_seed(seed, method), moments, inverse)
            for method in methods(dimension, config["dataset"])]
    return {"fingerprint": fingerprint, "config": config, "repeat": repeat,
            "seed": seed, "metadata": metadata, "rows": rows,
            "seconds": time.perf_counter() - started}


def parser():
    arguments = argparse.ArgumentParser(description=__doc__)
    arguments.add_argument("--dataset", choices=("synthetic", "d6"), default="synthetic")
    arguments.add_argument("--dimensions", type=int, nargs="+")
    arguments.add_argument("--epsilon", type=float, nargs="+")
    arguments.add_argument("--repeats", type=int)
    arguments.add_argument("--output", type=Path, required=True)
    arguments.add_argument("--mode", choices=("dry-run", "smoke", "production"), default="dry-run")
    arguments.add_argument("--register", action="store_true", help="Capture protocol only; never fit")
    arguments.add_argument("--smoke-n-total", type=int, default=200)
    arguments.add_argument("--d6-file", type=Path, default=D6_FILE)
    return arguments


def main(argv=None):
    args = parser().parse_args(argv)
    dimensions = args.dimensions or ([40] if args.dataset == "d6" else [12, 40, 60])
    epsilons = args.epsilon or ([.5, 1., 10.] if args.dataset == "d6" else [1.])
    repeats = args.repeats if args.repeats is not None else (1 if args.mode == "smoke" else 100)
    if repeats < 1 or any(not np.isfinite(value) or value <= 0 for value in epsilons):
        raise ValueError("Need positive repeats and finite positive epsilon")
    allowed = {6, 8, 12, 15, 20, 24, 40} if args.dataset == "d6" else set(range(1, 13)) | {15, 20, 24, 40, 60}
    if any(dimension not in allowed for dimension in dimensions):
        raise ValueError("Unsupported dimension/design")
    if len(set(dimensions)) != len(dimensions) or len(set(epsilons)) != len(epsilons):
        raise ValueError("Duplicate configurations")
    if args.smoke_n_total < 5:
        raise ValueError("Smoke sample size must be >= 5")
    configs = [{"dataset": args.dataset, "dimension": dimension, "epsilon": epsilon,
                "n_total": args.smoke_n_total if args.mode == "smoke" else
                (10000 * dimension if args.dataset == "synthetic" else 581012)}
               for dimension in dimensions for epsilon in epsilons]
    plan = {"schema": 1, "mode": args.mode, "configs": configs, "repeats": repeats,
            "seed_policy": "author cell seed; independent SHA256 method seeds; not original sequence RNG",
            "evaluation": "test MSE; D6 original units, no test clipping",
            "method_timeout_seconds": 300,
            "failure_policy": "Retain every failed repeat, including TimeoutError; any failed repeat "
                              "prevents an all-repeat headline for that method/configuration; "
                              "never silently omit failures or substitute another estimator",
            "naive_estimator": "unregularized noisy normal-equation solve; equal epsilon per "
                               "unique moment query; no ridge or pseudoinverse fallback",
            "privacy_scope": "research benchmark; train-derived D6 selection/bounds not privately accounted",
            "threads": 1}
    if args.mode == "dry-run":
        if args.register:
            raise ValueError("Choose smoke or production mode to register")
        print(json.dumps(plan, indent=2))
        return
    with output_lock(args.output):
        plan["sources"] = source_manifest(args.dataset, args.d6_file)
        fingerprint = ensure_protocol(args.output, plan, register=args.register or args.mode == "smoke")
        if args.register:
            print(f"Registered only: {args.output / 'protocol.json'}")
            return
        raw_data = None
        for config in configs:
            paths = [args.output / f"repeat-{digest(config)[:16]}-{repeat:04d}.json"
                     for repeat in range(repeats)]
            missing = []
            for repeat, path in enumerate(paths):
                if path.exists():
                    read_repeat(path, fingerprint, config, repeat)
                else:
                    missing.append((repeat, path))
            if not missing:
                continue
            prepared = None
            if args.dataset == "d6":
                if raw_data is None:
                    raw_data = load_d6(args.d6_file, args.smoke_n_total if args.mode == "smoke" else None)
                if len(raw_data[1]) != config["n_total"]:
                    raise ValueError("D6 row count does not match registered configuration")
                prepared = prepare_d6(*raw_data, config["dimension"])
            for repeat, path in missing:
                record = run_repeat(config, repeat, fingerprint, prepared)
                record["record_sha256"] = digest(record)
                atomic_json(path, record)
                print(f"{args.mode}: p={config['dimension']} eps={config['epsilon']} repeat={repeat} "
                      f"success={sum(row['status'] == 'success' for row in record['rows'])}/{len(record['rows'])}", flush=True)
        if source_manifest(args.dataset, args.d6_file) != plan["sources"]:
            raise RuntimeError("Sources changed during execution; results require review")


if __name__ == "__main__":
    main()