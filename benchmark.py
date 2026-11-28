"""Portable data preparation and the unchanged benchmark estimators."""

from contextlib import contextmanager
from functools import lru_cache, partial
import hashlib
import json
import math
from pathlib import Path
import random
import signal
from unittest.mock import patch

import numpy as np
from sklearn.model_selection import train_test_split

from probes import chen, diffprivlib_lr, joint
from probes.ada_probes import probes_rho
from probes.adassp import adassp, prepare_adassp_design
from probes.binagg import binagg_linear
from probes.moments import exact_moments, stabilized_solve, steiner_noise_moments, tensor_noise_moments
from probes.sprobes import build_sprobes_models
from utils.correlated import data_seed_for_p, generate_correlated_data
from utils.normalization import build_affine_norm, select_top_p_by_correlation
from utils.synthetic import generate_iid_linear, split_train_test

ROOT = Path(__file__).resolve().parent


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def sha(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


@lru_cache(maxsize=1)
def load_dataset(identifier):
    manifest = json.loads((ROOT / "data/manifest.json").read_text())
    if identifier not in manifest:
        raise ValueError(f"Unknown dataset: {identifier}")
    path = ROOT / "data" / f"{identifier}.npz"
    info = manifest[identifier]
    if sha(path) != info["snapshot_sha256"]:
        raise ValueError(f"Dataset checksum mismatch: {identifier}")
    with np.load(path, allow_pickle=False) as archive:
        features, target, names = archive["features"], archive["target"], archive["names"].tolist()
    if features.shape != (info["rows"], info["features"]) or target.shape != (info["rows"],):
        raise ValueError(f"Dataset shape mismatch: {identifier}")
    return features, target, names


def iid_seed(p, multiplier, repeat):
    return int((42 + p * 1_000_003 + multiplier * 10_007 + repeat * 97) % (2**32 - 1))


def noise_seed(case, repeat, method):
    text = (f"artifact-validation-v1|{case['dataset']}|{case['p']}|"
            f"{case['multiplier'] or 10000}|{repeat}|{method}")
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "little")


def data(case, repeat=0):
    dataset, p = case["dataset"], case["p"]
    if dataset == "iid":
        seed = iid_seed(p, case["multiplier"], repeat)
        features, response, _ = generate_iid_linear(p * case["multiplier"], p, seed=seed)
        train, response, test, truth = split_train_test(features, response)
        return train, response, test, truth, dict(y_min=0., y_scale=1., data_seed=seed)
    if dataset == "correlated":
        seed = data_seed_for_p(42, p)
        features, target, _ = generate_correlated_data(p * case["multiplier"], p, seed=seed)
        names = [f"x{index + 1}" for index in range(p)]
        split_seed = 42 + p
    else:
        features, target, names = load_dataset(dataset)
        split_seed = 42
    train, test, response, truth = train_test_split(features, target, test_size=.2, random_state=split_seed)
    selected = np.arange(p) if dataset == "correlated" else select_top_p_by_correlation(train, response, p)
    if len(selected) != p:
        raise ValueError("Requested dimension exceeds available predictors")
    affine = build_affine_norm(train, response, selected, names)
    normalized, normalized_response = affine.transform(train[:, selected], response)
    test_normalized = (test[:, selected] - affine.x_min) / affine.x_delta
    return normalized, normalized_response, test_normalized, truth, dict(
        y_min=affine.y_min, y_scale=affine.y_delta, n_train=len(response), n_test=len(truth),
        selected_indices=selected.tolist(), selected_names=affine.feature_names)


@lru_cache(maxsize=1)
def models():
    return build_sprobes_models()


def fit(method, train, response, epsilon, seed, total, moments=None):
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    np.random.seed(seed)
    random.seed(seed)
    p = train.shape[1]
    gram, cross = exact_moments(train, response) if moments is None else moments
    generator = np.random.RandomState(seed)
    if method == "OLS":
        return np.linalg.lstsq(np.column_stack((np.ones(len(response)), train)), response, rcond=None)[0]
    if method == "Ada-P":
        if p >= 12:
            raise ValueError("The table protocol omits Ada-P at p >= 12")
        gram_noise, cross_noise = tensor_noise_moments(generator.laplace(0, 1 / epsilon, 2 * 3**p), p)
        return stabilized_solve(gram + gram_noise, cross + cross_noise, probes_rho(p, epsilon))
    if method == "S-P":
        if p not in models():
            raise ValueError(f"No supplied Steiner design for p={p}")
        model = models()[p]
        blocks, diagonal = model.steiner_blocks, model.diag_blocks
        count = len(blocks) + len(diagonal)
        cells = sum(2**len(block) for block in blocks + diagonal)
        gram_noise, cross_noise = steiner_noise_moments(
            generator.laplace(0, count / epsilon, cells), p, blocks, diagonal)
        ridge = np.sqrt(2 ** max(map(len, diagonal))) * count / epsilon
        return stabilized_solve(gram + gram_noise, cross + cross_noise, ridge)
    if method == "Chen":
        config = chen.configuration(len(response), p, epsilon, "appendix_c1")
        config["gamma"] *= 4
        result = chen.fit(np.column_stack((np.ones(len(response)), train)), response, seed, config)
        if result["status"] != "success":
            raise RuntimeError(f"Chen {result['failure_stage']}: {result['error']}")
        return np.asarray(result["coefficients"])
    if method in ("Naive-L", "Naive-G"):
        config = joint.calibration(p, total, epsilon)
        rng = np.random.default_rng(seed)
        if method == "Naive-L":
            noise = rng.laplace(0, config["laplace_scale"], config["count"])
            ridge = np.sqrt(2) * config["laplace_scale"]
        else:
            noise = rng.normal(0, config["gaussian_sd"], config["count"])
            ridge = config["gaussian_sd"]
        gram_noise, cross_noise = joint.unpack(noise, p)
        return joint.solve(gram + gram_noise, cross + cross_noise, ridge)
    delta = min(1e-6, 1 / len(response)**2)
    if method == "AdaSSP":
        design, bound = prepare_adassp_design(train)
        return adassp(design, response, epsilon, delta=delta, BZ=bound, BY=1., ZTZ_pre=gram, ZTy_pre=cross)
    if method == "DPrivLib":
        seeded = partial(diffprivlib_lr._diffprivlib_fit, random_state=seed)
        with patch.object(diffprivlib_lr, "_diffprivlib_fit", seeded):
            return diffprivlib_lr.diffprivlib_linear(train, response, epsilon, bounds_X=(0, 1), bounds_y=(0, 1))
    if method == "BinAgg":
        return binagg_linear(train, response, epsilon, delta=delta)
    raise ValueError(f"Unknown method: {method}")


@contextmanager
def fit_timeout(seconds):
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Timeout must be finite and positive")
    if any(signal.getitimer(signal.ITIMER_REAL)):
        raise RuntimeError("Refusing to replace an existing process timer")
    previous = signal.getsignal(signal.SIGALRM)
    expired = False

    def handler(signum, frame):
        nonlocal expired
        expired = True
        raise TimeoutError(f"Fit exceeded {seconds:g} seconds")

    signal.signal(signal.SIGALRM, handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        if expired:
            raise TimeoutError(f"Fit exceeded {seconds:g} seconds")
