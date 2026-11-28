"""
Correlated half-half synthetic regression benchmark for PROBES.

Reuses ``probes_realworld_eval.evaluate_sprobes_config`` with ``use_all_features=True``:
  - p grid: CORRELATED_P_VALUES = [4,5,6,8,12,15,20,24]  (p ≥ 4 only)
  - Fresh (n, p) dataset per p (independent seed per dimension)
  - All p generated columns used as-is — no top-p feature selection
  - S-PROBES when p ∈ SPROBES_STEINER_P; Ada-PROBES when 3^p·2 ≤ 200k
  - 100 MC iterations (fixed data per config, varying DP noise)
  - unit-cube protocol (all methods on train-only [0,1] normalisation)

Data generation (half-half correlated, on [0,1]^{p+1}):
  - first floor(p/2) features: minmax_cols(Z @ A), Z,A ~ N(0,1)
  - remaining features: Uniform(0,1)
  - y = clip(0.2 + (0.6/p) sum(x) + N(0, 0.03^2), 0, 1)
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

_BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)

from probes_realworld_eval import (  # noqa: E402
    SPROBES_P_VALUES,
    SPROBES_STEINER_P,
    build_sprobes_models,
    evaluate_sprobes_config,
)

# Same MC count as probes_realworld_large_datasets.ipynb
DEFAULT_N_ITERS = 100

# Real-world high-p grid, starting at p=4 (skip p=1,2,3)
CORRELATED_P_VALUES = [p for p in SPROBES_P_VALUES if p >= 4]


def data_seed_for_p(base_seed: int, p: int) -> int:
    """Independent RNG seed per p so each dimension gets its own dataset draw."""
    return int(base_seed) + int(p) * 10_000


def generate_correlated_data(
    n: int,
    p: int,
    *,
    intercept: float = 0.2,
    noise_sd: float = 0.03,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Half-half correlated synthetic data on [0,1]^p × [0,1].

    First k = floor(p/2) columns: X_corr = minmax_cols(Z @ A), Z,A ~ N(0,1).
    Remaining p - k columns: i.i.d. Uniform(0,1).
    """
    rng = np.random.RandomState(seed)
    k = p // 2
    parts: List[np.ndarray] = []

    if k > 0:
        z = rng.standard_normal((n, k))
        a = rng.standard_normal((k, k))
        x_corr = z @ a
        lo = x_corr.min(axis=0, keepdims=True)
        hi = x_corr.max(axis=0, keepdims=True)
        x_corr = (x_corr - lo) / np.maximum(hi - lo, 1e-12)
        parts.append(x_corr)

    if p - k > 0:
        parts.append(rng.uniform(0.0, 1.0, (n, p - k)))

    X = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=1)
    slopes = np.full(p, 0.6 / p)
    y = intercept + X @ slopes + noise_sd * rng.randn(n)
    X = np.clip(X, 0.0, 1.0)
    y = np.clip(y, 0.0, 1.0)
    true_beta = np.concatenate([[intercept], slopes])
    return X, y, true_beta


def sprobes_model_for_p(p: int, models: Optional[Dict[int, object]] = None):
    """Same rule as real-world notebooks: S-PROBES only for Steiner p values."""
    if models is None:
        models = build_sprobes_models()
    return models.get(p) if p in SPROBES_STEINER_P else None


def run_correlated_config(
    p: int,
    n: int,
    epsilon: float,
    *,
    n_iters: int = DEFAULT_N_ITERS,
    data_seed: int = 42,
    split_seed: int = 42,
    n_threads: Optional[int] = None,
    models: Optional[Dict[int, object]] = None,
    verbose: bool = True,
) -> Tuple[pd.DataFrame, Dict]:
    """
    One (p, n, ε) cell using the real-world evaluation pipeline.

    Methods per p (identical to ``evaluate_sprobes_config``):
      - OLS always
      - Ada-PROBES if 3^p·2 ≤ 200_000  (p ≤ 10)
      - S-PROBES if p ∈ {6, 8, 12, 15, 20, 24}
      - AdaSSP, DiffPrivLib, BinAgg always
    """
    X, y, _true_beta = generate_correlated_data(n, p, seed=data_seed)
    if X.shape[1] != p:
        raise ValueError(f"Expected X with {p} columns, got {X.shape[1]}")
    feature_names = [f"x{j + 1}" for j in range(p)]
    model = sprobes_model_for_p(p, models)

    df, info = evaluate_sprobes_config(
        X,
        y,
        feature_names,
        p=p,
        model=model,
        epsilon=epsilon,
        n_iters=n_iters,
        test_size=0.2,
        random_state=split_seed + p,
        verbose=verbose,
        n_threads=n_threads,
        unit_cube_baselines=True,
        use_all_features=True,
    )

    df["n"] = n
    df["n_correlated"] = p // 2
    df["n_independent"] = p - p // 2
    df["data_seed"] = data_seed
    df["n_iters"] = n_iters
    df["run_sprobes"] = model is not None
    df["run_adaprobes"] = (3 ** p) * 2 <= 200_000

    if verbose:
        label = f"p={p}  n={n:,}  ε={epsilon}  ({info.get('elapsed_sec', 0):.1f}s)"
        print(f"\n{'═' * 72}\n  {label}\n{'═' * 72}")
        for _, r in df.iterrows():
            if r.n_valid == 0:
                print(f"  {r.method:<16} (skipped)")
            else:
                print(
                    f"  {r.method:<16} MSE={r.mse_mean:.6e}  RMSE={r.rmse_mean:.6e}  "
                    f"(valid {int(r.n_valid)}/{n_iters})"
                )

    return df, info


def run_correlated_sweep(
    p_values: Optional[List[int]] = None,
    eps_values: Optional[List[float]] = None,
    *,
    n_mult: int = 10_000,
    n_iters: int = DEFAULT_N_ITERS,
    data_seed: int = 42,
    split_seed: int = 42,
    n_threads: Optional[int] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Full grid: default p = CORRELATED_P_VALUES (p ≥ 4), n = n_mult * p, 100 MC iters.
    Each p gets a fresh dataset (seed = data_seed_for_p(base, p)).
    """
    if p_values is None:
        p_values = list(CORRELATED_P_VALUES)
    if eps_values is None:
        eps_values = [0.1, 1.0, 10.0]

    models = build_sprobes_models()
    frames = []
    for p in p_values:
        n = n_mult * p
        p_seed = data_seed_for_p(data_seed, p)
        for eps in eps_values:
            df, _ = run_correlated_config(
                p,
                n,
                eps,
                n_iters=n_iters,
                data_seed=p_seed,
                split_seed=split_seed,
                n_threads=n_threads,
                models=models,
                verbose=verbose,
            )
            frames.append(df)
    return pd.concat(frames, ignore_index=True)
