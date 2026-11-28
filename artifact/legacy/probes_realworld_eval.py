"""
Helpers for real-world PROBES evaluation (imported by the notebook).
"""

from __future__ import annotations

import gc
import inspect
import importlib
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from math import sqrt
from typing import Any, Callable, Dict, List, Optional, Tuple, TypeVar

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

_BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)

for _binagg_name in ("BinAgg-main 2", "BinAgg-main"):
    _binagg_src = os.path.join(_BENCH_DIR, _binagg_name, "src")
    if os.path.isdir(os.path.join(_binagg_src, "binagg")) and _binagg_src not in sys.path:
        sys.path.insert(0, _binagg_src)
        break

# Reload so notebook kernels pick up adassp(ZTZ_pre=...) after file edits.
import sprobes_benchmark_p6_p8_p12 as _bench_mod  # noqa: E402
importlib.reload(_bench_mod)

from sprobes_benchmark_p6_p8_p12 import (  # noqa: E402
    ProbesCache,
    _refresh_binagg_import,
    adaprobes_cached,
    adassp,
    binagg_linear,
    diffprivlib,
    mu_from_eps_delta,
    ols,
    prepare_adassp_design,
    probes_rho,
)

_refresh_binagg_import()
_BINAGG_AVAILABLE = _bench_mod._BINAGG_AVAILABLE
_ADASSP_ACCEPTS_PRECOMPUTE = "ZTZ_pre" in inspect.signature(adassp).parameters
if _BINAGG_AVAILABLE:
    from binagg import dp_linear_regression  # noqa: E402


@dataclass
class AffineNorm:
    """Train-only min–max for selected features (length p, not full dimension)."""

    x_min: np.ndarray
    x_max: np.ndarray
    y_min: float
    y_max: float
    feature_names: List[str]
    selected_idx: np.ndarray

    @property
    def x_delta(self) -> np.ndarray:
        return np.maximum(self.x_max - self.x_min, 1e-12)

    @property
    def y_delta(self) -> float:
        return max(self.y_max - self.y_min, 1e-12)

    def transform(self, X_sel: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        Xn = (X_sel - self.x_min) / self.x_delta
        yn = (y - self.y_min) / self.y_delta
        return np.clip(Xn, 0.0, 1.0), np.clip(yn, 0.0, 1.0)

    def inverse_coef(self, beta_norm: np.ndarray) -> Tuple[float, np.ndarray]:
        """β' on [0,1] scale → intercept and slopes on original scale."""
        b0, slopes_n = float(beta_norm[0]), np.asarray(beta_norm[1:], float)
        slopes_orig = slopes_n * (self.y_delta / self.x_delta)
        intercept_orig = (
            self.y_min
            + self.y_delta * b0
            - float(np.sum(slopes_orig * self.x_min))
        )
        return intercept_orig, slopes_orig

    def predict_orig(self, X_full: np.ndarray, beta_norm: np.ndarray) -> np.ndarray:
        b0, slopes = self.inverse_coef(beta_norm)
        return b0 + X_full[:, self.selected_idx] @ slopes


def predict_orig_beta(
    X_full: np.ndarray, selected_idx: np.ndarray, beta: np.ndarray,
) -> np.ndarray:
    """Predict with β = [intercept, slopes] already in original units."""
    return float(beta[0]) + X_full[:, selected_idx] @ np.asarray(beta[1:], float)


def select_top_p_by_correlation(
    X: np.ndarray, y: np.ndarray, p: int,
) -> np.ndarray:
    yc = y - y.mean()
    ys = yc.std()
    if ys < 1e-12:
        ys = 1.0
    Xc = X - X.mean(axis=0)
    xs = Xc.std(axis=0)
    xs[xs < 1e-12] = 1.0
    corr = np.abs((Xc / xs).T @ yc / (len(y) * ys))
    p = min(p, X.shape[1])
    return np.argsort(corr)[::-1][:p]


def build_affine_norm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    selected_idx: np.ndarray,
    feature_names: Optional[List[str]] = None,
) -> AffineNorm:
    names = (
        [feature_names[i] for i in selected_idx]
        if feature_names is not None
        else [f"x{i}" for i in selected_idx]
    )
    Xs = X_train[:, selected_idx]
    return AffineNorm(
        x_min=Xs.min(axis=0),
        x_max=Xs.max(axis=0),
        y_min=float(y_train.min()),
        y_max=float(y_train.max()),
        feature_names=names,
        selected_idx=np.asarray(selected_idx, int),
    )


METHODS = ["OLS", "Ada-PROBES", "AdaSSP", "DiffPrivLib", "BinAgg"]
METHODS_SPROBES = ["OLS", "Ada-PROBES", "S-PROBES", "AdaSSP", "DiffPrivLib", "BinAgg"]
CELL_LIMIT = 200_000
SPROBES_P_VALUES = [1, 2, 3, 4, 5, 6, 8, 12, 15, 20, 24]
SPROBES_STEINER_P = [6, 8, 12, 15, 20, 24]  # Steiner-design S-PROBES models exist only for these p

# Max p for the p=1…5 (+6) real-world section (notebook cell 1–12)
LOW_P_VALUES = [1, 2, 3, 4, 5, 6]
DATASETS_P_MAX: Dict[str, int] = {
    "California": 6,
    "Carbon": 5,
    "NYC-Taxi": 6,
    "Appliances": 24,
    "Superconductivity": 24,
    "YearMSD": 24,
    "YearPredictionMSD": 24,
    "Buzz": 24,
    "Covertype": 24,
}

_HIGH_P_DATASETS = frozenset({
    "YearMSD",
    "YearPredictionMSD",
    "Appliances",
    "Superconductivity",
    "Buzz",
    "Covertype",
})


def p_values_for_dataset(dataset_name: str, n_features: int) -> List[int]:
    """
    Allowed p values for a dataset, capped by feature count and DATASETS_P_MAX.

    Small datasets use LOW_P_VALUES (1…6). YearMSD uses SPROBES_P_VALUES (1…24).
    """
    cap = min(int(DATASETS_P_MAX.get(dataset_name, 5)), int(n_features))
    if cap < 1:
        return []
    if dataset_name in _HIGH_P_DATASETS:
        return [p for p in SPROBES_P_VALUES if p <= cap]
    return [p for p in LOW_P_VALUES if p <= cap]


def _parse_positive_int(name: str) -> Optional[int]:
    raw = os.environ.get(name)
    if raw is None:
        return None
    try:
        return max(1, int(raw))
    except ValueError:
        return None


def available_cpu_count() -> int:
    """CPUs this process may use (respects cgroup/affinity limits)."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 4)


def configure_max_parallelism(*, pin_blas: bool = True, split_mc: bool = True) -> int:
    """
    Set env vars so benchmarks use all affinity-visible CPUs.

    Call **before** importing or reloading this module in notebooks.
    """
    n = available_cpu_count()
    os.environ["PROBES_N_THREADS"] = str(n)
    os.environ["PROBES_CONFIG_WORKERS"] = str(n)
    os.environ.pop("PROBES_TOTAL_THREADS", None)
    os.environ["PROBES_SPLIT_MC_THREADS"] = "1" if split_mc else "0"
    if pin_blas:
        for var in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        ):
            os.environ[var] = "1"
    return n


def default_n_threads() -> int:
    """
    MC thread count per config.

    Override with ``PROBES_N_THREADS`` (any positive integer; no artificial cap).
    Default: ``available_cpu_count()``.
    """
    env = _parse_positive_int("PROBES_N_THREADS")
    if env is not None:
        return env
    return available_cpu_count()


DEFAULT_N_THREADS = default_n_threads()


def default_config_workers() -> int:
    """
    Concurrent (dataset × p × ε × protocol) jobs.

    Override with ``PROBES_CONFIG_WORKERS`` (any positive integer; no artificial cap).
    Default: ``available_cpu_count()``.
    """
    env = _parse_positive_int("PROBES_CONFIG_WORKERS")
    if env is not None:
        return env
    return available_cpu_count()


DEFAULT_CONFIG_WORKERS = default_config_workers()

_CONFIG_PRINT_LOCK = threading.Lock()
_JobT = TypeVar("_JobT")


def resolve_parallelism(
    n_config_jobs: int = 1,
    n_iters: int = 100,
    *,
    config_workers: Optional[int] = None,
    n_threads: Optional[int] = None,
) -> Tuple[int, int]:
    """
    Choose (config_workers, mc_threads_per_config) for a benchmark run.

    Environment knobs (all optional, any positive integer):

    - ``PROBES_CONFIG_WORKERS``: concurrent config jobs
    - ``PROBES_N_THREADS``: MC threads per config (when not splitting)
    - ``PROBES_TOTAL_THREADS``: hard cap on *effective* threads
      (``config_workers × mc_threads_per_config``)
    - ``PROBES_SPLIT_MC_THREADS=0``: keep full ``PROBES_N_THREADS`` per config even
      when multiple configs run at once (may oversubscribe CPU)
    """
    cfg_w = config_workers if config_workers is not None else DEFAULT_CONFIG_WORKERS
    mc_base = n_threads if n_threads is not None else DEFAULT_N_THREADS
    cfg_w = max(1, min(int(cfg_w), max(1, int(n_config_jobs))))

    total_budget = _parse_positive_int("PROBES_TOTAL_THREADS")
    split_mc = os.environ.get("PROBES_SPLIT_MC_THREADS", "1").strip().lower()
    split_mc = split_mc not in ("0", "false", "no", "off")

    cpu_budget = available_cpu_count()
    if total_budget is not None:
        mc_per = max(1, min(total_budget, cpu_budget) // cfg_w)
    elif cfg_w > 1 and split_mc:
        mc_per = max(1, min(mc_base, cpu_budget) // cfg_w)
    else:
        mc_per = mc_base

    mc_per = max(1, min(int(mc_per), max(1, int(n_iters))))
    while cfg_w > 1 and cfg_w * mc_per > cpu_budget and mc_per > 1:
        mc_per -= 1
    return cfg_w, mc_per


def mc_threads_for_pool(
    config_workers: Optional[int] = None,
    base_threads: Optional[int] = None,
    n_iters: int = 100,
) -> int:
    """
    MC threads per config when multiple configs run at once.

    Prefer :func:`resolve_parallelism` for new code; this helper keeps the
    notebook API stable and delegates to the same budget logic.
    """
    _, mc_per = resolve_parallelism(
        n_config_jobs=max(1, int(config_workers or 1)),
        n_iters=n_iters,
        config_workers=config_workers,
        n_threads=base_threads,
    )
    return mc_per


def run_config_jobs(
    jobs: List[_JobT],
    worker_fn: Callable[[_JobT], Tuple[pd.DataFrame, Dict]],
    *,
    config_workers: Optional[int] = None,
    progress_every: int = 10,
    label_fn: Optional[Callable[[_JobT], str]] = None,
    verbose_start: bool = False,
) -> Tuple[List[pd.DataFrame], List[Dict]]:
    """
    Run queued evaluation configs, optionally in parallel across configs.

    Each job is passed to worker_fn(job) -> (result_df, info_dict).
    Results are returned in the same order as jobs.
    """
    n_jobs = len(jobs)
    if n_jobs == 0:
        return [], []

    workers = config_workers if config_workers is not None else DEFAULT_CONFIG_WORKERS
    workers = max(1, min(workers, n_jobs))

    if workers == 1:
        dfs: List[pd.DataFrame] = []
        logs: List[Dict] = []
        for i, job in enumerate(jobs, start=1):
            if verbose_start and label_fn is not None:
                print(label_fn(job), flush=True)
            df, info = worker_fn(job)
            dfs.append(df)
            logs.append(info)
            if i == 1 or i == n_jobs or i % progress_every == 0:
                print(f"  progress {i}/{n_jobs}", flush=True)
        return dfs, logs

    results: List[Optional[Tuple[pd.DataFrame, Dict]]] = [None] * n_jobs
    done_count = 0
    done_lock = threading.Lock()

    def _run(idx: int, job: _JobT) -> None:
        nonlocal done_count
        if verbose_start and label_fn is not None:
            with _CONFIG_PRINT_LOCK:
                print(label_fn(job), flush=True)
        df, info = worker_fn(job)
        results[idx] = (df, info)
        with done_lock:
            done_count += 1
            count = done_count
        if count == 1 or count == n_jobs or count % progress_every == 0:
            print(f"  progress {count}/{n_jobs}", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_run, i, job) for i, job in enumerate(jobs)]
        for fut in as_completed(futures):
            fut.result()

    dfs = [pair[0] for pair in results]  # type: ignore[index]
    logs = [pair[1] for pair in results]  # type: ignore[index]
    return dfs, logs


_SPROBES_MODELS: Optional[Dict[int, object]] = None


def _delta(n: int) -> float:
    return min(1e-6, 1.0 / (n ** 2))


def _train_bounds(X: np.ndarray, y: np.ndarray) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[float, float]]:
    return (X.min(axis=0), X.max(axis=0)), (float(y.min()), float(y.max()))


def binagg_linear_bounds(
    X: np.ndarray,
    y: np.ndarray,
    epsilon: float,
    x_bounds: List[Tuple[float, float]],
    y_bounds: Tuple[float, float],
    delta: Optional[float] = None,
) -> Optional[np.ndarray]:
    if not _bench_mod._BINAGG_AVAILABLE:
        _refresh_binagg_import()
    if not _bench_mod._BINAGG_AVAILABLE:
        return None
    n, p = X.shape
    if delta is None:
        delta = _delta(n)
    try:
        mu = mu_from_eps_delta(epsilon, delta)
    except (ValueError, RuntimeError):
        return None
    oc = np.ones(n) + np.random.uniform(-1e-4, 1e-4, n)
    try:
        res = dp_linear_regression(
            np.column_stack([oc, X]), y,
            x_bounds=[(0.999, 1.001)] + list(x_bounds),
            y_bounds=y_bounds,
            mu=mu,
        )
        c = res.coefficients
        return np.concatenate([[float(c[0])], np.ravel(c[1:])])
    except Exception:
        return None


def adassp_row_bound(Z: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Data-dependent row bounds for AdaSSP on original-scale design."""
    BZ = float(np.max(np.linalg.norm(Z, axis=1)))
    BY = float(np.max(np.abs(y)))
    return max(BZ, 1e-12), max(BY, 1e-12)


def fit_method(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    epsilon: float,
    *,
    probes_cache: Optional[ProbesCache] = None,
    Z_adassp: Optional[np.ndarray] = None,
    BZ: Optional[float] = None,
    BY: Optional[float] = None,
    ZTZ_pre: Optional[np.ndarray] = None,
    ZTy_pre: Optional[np.ndarray] = None,
    bounds_X: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    bounds_y: Optional[Tuple[float, float]] = None,
    binagg_x_bounds: Optional[List[Tuple[float, float]]] = None,
) -> Optional[np.ndarray]:
    if name == "OLS":
        return ols(X, y)
    if name == "Ada-PROBES":
        if probes_cache is None:
            return None
        return adaprobes_cached(probes_cache, epsilon)
    if name == "AdaSSP":
        if Z_adassp is None:
            Z_adassp, _ = prepare_adassp_design(X)
        if BZ is None or BY is None:
            BZ, BY = adassp_row_bound(Z_adassp, y)
        kw = dict(delta=_delta(len(y)), BZ=BZ, BY=BY)
        if _ADASSP_ACCEPTS_PRECOMPUTE and ZTZ_pre is not None and ZTy_pre is not None:
            kw["ZTZ_pre"] = ZTZ_pre
            kw["ZTy_pre"] = ZTy_pre
        return adassp(Z_adassp, y, epsilon, **kw)
    if name == "DiffPrivLib":
        if bounds_X is None or bounds_y is None:
            bounds_X, bounds_y = _train_bounds(X, y)
        return diffprivlib(X, y, epsilon, bounds_X=bounds_X, bounds_y=bounds_y)
    if name == "BinAgg":
        if binagg_x_bounds is None or bounds_y is None:
            bx, bounds_y = _train_bounds(X, y)
            binagg_x_bounds = [(float(lo), float(hi)) for lo, hi in zip(bx[0], bx[1])]
        return binagg_linear_bounds(
            X, y, epsilon, binagg_x_bounds, bounds_y, delta=_delta(len(y)),
        )
    raise ValueError(name)


def split_report(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str],
    p: int,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict:
    """Train/test sizes and selected feature names (no model fitting)."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state,
    )
    idx = select_top_p_by_correlation(X_train, y_train, p)
    aff = build_affine_norm(X_train, y_train, idx, feature_names)
    Xn, yn = aff.transform(X_train[:, idx], y_train)
    return {
        "n_train": len(y_train),
        "n_test": len(y_test),
        "p": p,
        "features": aff.feature_names,
        "selected_idx": idx.tolist(),
        "train_x_range": [(float(aff.x_min[i]), float(aff.x_max[i])) for i in range(p)],
        "train_y_range": (aff.y_min, aff.y_max),
        "probes_train_x_in_01": (float(Xn.min()), float(Xn.max())),
        "probes_train_y_in_01": (float(yn.min()), float(yn.max())),
    }


def _error_summary_row(
    method: str,
    rmses: List[float],
    ols_rmse: float,
    **extra,
) -> dict:
    if not rmses:
        return dict(
            method=method,
            n_valid=0,
            mse_mean=np.nan,
            rmse_mean=np.nan,
            rel_rmse_pct=np.nan,
            **extra,
        )
    m = float(np.mean(rmses))
    return dict(
        method=method,
        n_valid=len(rmses),
        mse_mean=m * m,
        rmse_mean=m,
        rel_rmse_pct=(m / ols_rmse - 1.0) * 100.0 if ols_rmse > 0 else np.nan,
        **extra,
    )


def print_error_metric_tables(
    results: pd.DataFrame,
    eps_values: List[float],
    methods: Optional[List[str]] = None,
) -> None:
    """Print MSE, RMSE, and relative RMSE (%) tables per dataset × ε × protocol."""
    if results.empty:
        print("No results to display.")
        return
    methods = methods or methods_present_in_results(results)
    protocol_labels = {
        "mixed": "mixed — baselines on original scale; Ada-PROBES on train [0,1] → original test RMSE",
        "unit_cube": "unit_cube — all methods on train [0,1] → β mapped back → original test RMSE",
    }
    for protocol in sorted(results["protocol"].unique()):
        print(f"\n{'=' * 78}")
        print(f"Protocol: {protocol_labels.get(protocol, protocol)}")
        print(f"{'=' * 78}")
        sub_proto = results[results["protocol"] == protocol]
        for ds in sub_proto["dataset"].unique():
            for eps in eps_values:
                sub = sub_proto[
                    (sub_proto["dataset"] == ds) & (sub_proto["epsilon"] == eps)
                ]
                if sub.empty:
                    continue
                print(f"\n{ds}  ε={eps}  (test errors on original scale)")
                for label, col in (
                    ("MSE mean", "mse_mean"),
                    ("RMSE mean", "rmse_mean"),
                    ("Rel. RMSE mean (%)", "rel_rmse_pct"),
                ):
                    pivot = sub.pivot_table(
                        index="p", columns="method", values=col, aggfunc="mean",
                    )
                    cols = [m for m in methods if m in pivot.columns]
                    pivot = pivot.reindex(columns=cols)
                    print(f"  {label}:")
                    print(pivot.round(4 if col != "rel_rmse_pct" else 2).to_string())


PRIVATE_METHODS = [m for m in METHODS if m != "OLS"]
PRIVATE_METHODS_SPROBES = [m for m in METHODS_SPROBES if m != "OLS"]


def methods_present_in_results(results: pd.DataFrame) -> List[str]:
    """Column order for result tables; includes S-PROBES when present."""
    if "S-PROBES" in results["method"].unique():
        return [m for m in METHODS_SPROBES if m in results["method"].unique()]
    return [m for m in METHODS if m in results["method"].unique()]

PLOT_STYLE: Dict[str, dict] = {
    "Ada-PROBES": {"color": "#d95f02", "marker": "o", "ls": "-", "lw": 1.8},
    "AdaSSP": {"color": "#1b9e77", "marker": "s", "ls": "-", "lw": 1.8},
    "DiffPrivLib": {"color": "#e7298a", "marker": "^", "ls": "-", "lw": 1.8},
    "BinAgg": {"color": "#7570b3", "marker": "D", "ls": "-", "lw": 1.8},
    "S-PROBES": {"color": "#66a61e", "marker": "v", "ls": "-", "lw": 1.8},
}


def _results_pivot(
    results: pd.DataFrame,
    dataset: str,
    epsilon: float,
    protocol: str,
    value_col: str = "rmse_mean",
    methods: Optional[List[str]] = None,
) -> pd.DataFrame:
    methods = methods or PRIVATE_METHODS
    sub = results[
        (results["dataset"] == dataset)
        & (results["epsilon"] == epsilon)
        & (results["protocol"] == protocol)
        & (results["method"].isin(methods))
    ]
    if sub.empty:
        return pd.DataFrame()
    pivot = sub.pivot_table(
        index="p", columns="method", values=value_col, aggfunc="mean",
    )
    cols = [m for m in methods if m in pivot.columns]
    return pivot.reindex(columns=cols).sort_index()


def display_results_by_dataset(
    results: pd.DataFrame,
    eps_values: List[float],
    methods: Optional[List[str]] = None,
    protocols: Optional[List[str]] = None,
) -> None:
    """Show RMSE tables grouped by protocol, then dataset (all results at once)."""
    try:
        from IPython.display import display
    except ImportError:
        display = print  # type: ignore[assignment]

    methods = methods or methods_present_in_results(results)
    protocols = protocols or sorted(results["protocol"].unique())
    protocol_labels = {
        "mixed": "Mixed protocol (baselines on original scale)",
        "unit_cube": "Unit-cube protocol (all methods on [0,1], test RMSE on original scale)",
    }

    for protocol in protocols:
        print(f"\n{'=' * 80}")
        print(protocol_labels.get(protocol, protocol))
        print(f"{'=' * 80}")
        ds_order = list(dict.fromkeys(results["dataset"].unique()))
        for ds in ds_order:
            print(f"\n### {ds}")
            for eps in eps_values:
                pivot = _results_pivot(
                    results, ds, eps, protocol, "rmse_mean", methods,
                )
                if pivot.empty:
                    continue
                print(f"\nε = {eps}  —  RMSE mean (original test scale)")
                display(pivot.round(4))


def plot_rmse_curves(
    results: pd.DataFrame,
    dataset_names: List[str],
    eps_values: List[float],
    *,
    protocol: str = "unit_cube",
    methods: Optional[List[str]] = None,
    out_dir: Optional[str] = None,
    figsize_per_panel: Tuple[float, float] = (3.6, 2.8),
    dpi: int = 300,
    show: bool = True,
) -> List[str]:
    """
    Publication-style RMSE vs p curves (private methods only, no OLS).

    One figure per ε: rows = 1, columns = datasets. Saves PNG + PDF when out_dir set.
    """
    import matplotlib.pyplot as plt

    methods = methods or [m for m in PRIVATE_METHODS if m in results["method"].unique()]
    n_eps = len(eps_values)
    n_ds = max(len(dataset_names), 1)
    fig_w = figsize_per_panel[0] * n_ds
    fig_h = figsize_per_panel[1] * n_eps

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "legend.fontsize": 8,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.dpi": dpi,
        "savefig.dpi": dpi,
        "savefig.bbox": "tight",
    })

    saved: List[str] = []
    for i, eps in enumerate(eps_values):
        fig, axes = plt.subplots(
            1, n_ds,
            figsize=(fig_w, fig_h / n_eps),
            squeeze=False,
        )
        row_axes = axes[0]

        for j, ds in enumerate(dataset_names):
            ax = row_axes[j]
            sub = results[
                (results["dataset"] == ds)
                & (results["epsilon"] == eps)
                & (results["protocol"] == protocol)
                & (results["method"].isin(methods))
            ]
            plot_vals: List[float] = []
            for method in methods:
                msub = (
                    sub[sub["method"] == method]
                    .groupby("p", as_index=False)["rmse_mean"]
                    .mean()
                    .sort_values("p")
                )
                if msub.empty:
                    continue
                style = PLOT_STYLE.get(method, {})
                ax.plot(
                    msub["p"], msub["rmse_mean"],
                    label=method,
                    color=style.get("color"),
                    marker=style.get("marker", "o"),
                    ls=style.get("ls", "-"),
                    lw=style.get("lw", 1.8),
                    markersize=5,
                )
                plot_vals.extend(msub["rmse_mean"].dropna().tolist())

            ax.set_title(f"{ds}")
            ax.set_xlabel("$p$")
            if j == 0:
                ax.set_ylabel("RMSE")
            ax.grid(True, alpha=0.25, linewidth=0.6)

            pos = [v for v in plot_vals if np.isfinite(v) and v > 0]
            if pos:
                vmin, vmax = min(pos), max(pos)
                if vmax / vmin > 12:
                    ax.set_yscale("log")
                    ax.set_ylim(vmin * 0.85, vmax * 1.15)
                else:
                    pad = (vmax - vmin) * 0.08 or vmax * 0.05
                    ax.set_ylim(max(0.0, vmin - pad), vmax + pad)

            p_vals = sub["p"].dropna().unique()
            if len(p_vals):
                ax.set_xticks(sorted(p_vals))

        handles, labels = row_axes[-1].get_legend_handles_labels()
        if handles:
            fig.legend(
                handles, labels,
                loc="lower center",
                ncol=min(len(methods), 4),
                bbox_to_anchor=(0.5, -0.02),
                frameon=False,
            )

        fig.suptitle(
            f"Test RMSE vs $p$  ($\\varepsilon={eps:g}$)",
            y=1.02,
            fontsize=11,
        )
        fig.tight_layout(rect=[0, 0.06, 1, 1])

        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            base = os.path.join(
                out_dir,
                f"rmse_{protocol}_eps{int(eps) if eps == int(eps) else eps}",
            )
            for ext in ("png", "pdf"):
                path = f"{base}.{ext}"
                fig.savefig(path)
                saved.append(path)

        if show:
            plt.show()
        else:
            plt.close(fig)

    return saved


def evaluate_config(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str],
    p: int,
    epsilon: float,
    n_iters: int = 100,
    test_size: float = 0.2,
    random_state: int = 42,
    verbose: bool = False,
    n_threads: Optional[int] = None,
    unit_cube_baselines: bool = False,
) -> Tuple[pd.DataFrame, Dict]:
    """
    Low-p real-world configs (METHODS without S-PROBES).

    Set unit_cube_baselines=True to fit AdaSSP, DiffPrivLib, and BinAgg on the
    same train-only [0,1] cube as Ada-PROBES, with public bounds (0,1), then map
    β back to original units for test RMSE (consistent with Ada-PROBES).
    """
    t_config = time.perf_counter()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state,
    )
    idx = select_top_p_by_correlation(X_train, y_train, p)
    aff = build_affine_norm(X_train, y_train, idx, feature_names)

    X_tr = X_train[:, idx]
    X_tr_01, y_tr_01 = aff.transform(X_tr, y_train)

    if unit_cube_baselines:
        bounds_X, bounds_y, binagg_x_bounds = _public_unit_bounds(p)
        Z_ad, BZ_ad = prepare_adassp_design(X_tr_01)
        BY_ad = 1.0
        ZTZ_pre = Z_ad.T @ Z_ad
        ZTy_pre = Z_ad.T @ y_tr_01
        ols_beta = ols(X_tr_01, y_tr_01)
        ols_rmse = float(np.sqrt(np.mean((aff.predict_orig(X_test, ols_beta) - y_test) ** 2)))
    else:
        bounds_X, bounds_y = _train_bounds(X_tr, y_train)
        binagg_x_bounds = [(float(lo), float(hi)) for lo, hi in zip(bounds_X[0], bounds_X[1])]
        Z_ad, BZ_ad = prepare_adassp_design(X_tr)
        BZ_ad, BY_ad = adassp_row_bound(Z_ad, y_train)
        ZTZ_pre = Z_ad.T @ Z_ad
        ZTy_pre = Z_ad.T @ y_train
        ols_beta = ols(X_tr, y_train)
        ols_rmse = float(np.sqrt(np.mean((predict_orig_beta(X_test, idx, ols_beta) - y_test) ** 2)))

    run_probes = (3 ** p) * 2 <= CELL_LIMIT
    probes_cache = ProbesCache(X_tr_01, y_tr_01) if run_probes else None

    workers = n_threads if n_threads is not None else DEFAULT_N_THREADS
    workers = max(1, min(workers, n_iters))

    if verbose:
        print(f"    train={len(y_train):,}  test={len(y_test):,}  features={aff.feature_names}")
        print(f"    MC threads={workers}  (baselines parallel)")
        proto = (
            "all methods on [0,1] → original test RMSE"
            if unit_cube_baselines
            else "Ada-PROBES on [0,1]; baselines on original scale"
        )
        print(f"    Protocol: {proto}")
        print(f"    Train [0,1]: X∈[{X_tr_01.min():.4f},{X_tr_01.max():.4f}]  "
              f"y∈[{y_tr_01.min():.4f},{y_tr_01.max():.4f}]")

    parallel_methods = [
        m for m in METHODS
        if m != "OLS" and not (m == "Ada-PROBES" and not run_probes)
    ]
    store: Dict[str, np.ndarray] = {m: np.full(n_iters, np.nan) for m in parallel_methods}
    mc_kw = dict(
        seed_base=random_state,
        p=p,
        epsilon=epsilon,
        run_adaprobes=run_probes,
        X_tr=X_tr,
        y_train=y_train,
        X_tr_01=X_tr_01,
        y_tr_01=y_tr_01,
        X_test=X_test,
        y_test=y_test,
        idx=idx,
        aff=aff,
        probes_cache=probes_cache,
        Z_ad=Z_ad,
        BZ_ad=BZ_ad,
        BY_ad=BY_ad,
        ZTZ_pre=ZTZ_pre,
        ZTy_pre=ZTy_pre,
        bounds_X=bounds_X,
        bounds_y=bounds_y,
        binagg_x_bounds=binagg_x_bounds,
        unit_cube_baselines=unit_cube_baselines,
    )

    if workers == 1:
        for it in range(n_iters):
            res, _ = _sprobes_realworld_mc_one(it, **mc_kw)
            for m in parallel_methods:
                store[m][it] = res.get(m, np.nan)
    else:
        chunk_size = (n_iters + workers - 1) // workers
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = []
            for w in range(workers):
                it0 = w * chunk_size
                it1 = min(n_iters, it0 + chunk_size)
                if it0 >= it1:
                    continue
                futures.append(pool.submit(_sprobes_realworld_mc_chunk, it0, it1, **mc_kw))
            for fut in as_completed(futures):
                for it, res, _ in fut.result():
                    for m in parallel_methods:
                        store[m][it] = res.get(m, np.nan)

    rows = []
    for method in METHODS:
        if method == "OLS":
            rows.append(_error_summary_row(method, [ols_rmse] * n_iters, ols_rmse))
        elif method == "Ada-PROBES" and not run_probes:
            rows.append(_error_summary_row(method, [], ols_rmse))
        else:
            vals = store.get(method)
            rmses = [float(v) for v in vals if np.isfinite(v)] if vals is not None else []
            rows.append(_error_summary_row(method, rmses, ols_rmse))

    elapsed_sec = time.perf_counter() - t_config
    if verbose:
        print(f"    elapsed={elapsed_sec:.1f}s  (config wall time)")

    out = pd.DataFrame(rows)
    out["p"] = p
    out["epsilon"] = epsilon
    out["ols_rmse"] = ols_rmse
    out["protocol"] = "unit_cube" if unit_cube_baselines else "mixed"

    info = {
        "n_train": len(y_train),
        "n_test": len(y_test),
        "features": aff.feature_names,
        "selected_idx": idx.tolist(),
        "ols_rmse": ols_rmse,
        "probes_train_x_in_01": (float(X_tr_01.min()), float(X_tr_01.max())),
        "probes_train_y_in_01": (float(y_tr_01.min()), float(y_tr_01.max())),
        "unit_cube_baselines": unit_cube_baselines,
        "elapsed_sec": elapsed_sec,
        "n_threads": workers,
    }
    return out, info


def build_sprobes_models() -> Dict[int, object]:
    """Pre-built SProbesGeneral models for p ∈ {6, 8, 12, 15, 20, 24}."""
    global _SPROBES_MODELS
    if _SPROBES_MODELS is not None:
        return _SPROBES_MODELS

    from sprobes_large_p import (  # noqa: E402
        SProbesGeneral,
        build_ag24,
        build_mols_bibd_prime,
        build_pg24,
    )
    from sprobes_benchmark_p6_p8_p12 import (  # noqa: E402
        AG23_BLOCKS_P8,
        DIAG_BLOCKS_P6,
        DIAG_BLOCKS_P8,
        DIAG_BLOCKS_P12,
        FANO_BLOCKS_P6,
        STS13_BLOCKS_P12,
    )

    ag24 = build_ag24()
    pg24 = build_pg24()
    s2525 = build_mols_bibd_prime(5)
    diag_p15 = [(0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11), (12, 13, 14)]
    diag_p20 = [
        (0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11),
        (12, 13, 14, 15), (16, 17, 18, 19),
    ]
    diag_p24 = [
        (0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11),
        (12, 13, 14, 15), (16, 17, 18, 19), (20, 21, 22, 23),
    ]

    _SPROBES_MODELS = {
        6: SProbesGeneral(6, FANO_BLOCKS_P6, DIAG_BLOCKS_P6),
        8: SProbesGeneral(8, AG23_BLOCKS_P8, DIAG_BLOCKS_P8),
        12: SProbesGeneral(12, STS13_BLOCKS_P12, DIAG_BLOCKS_P12),
        15: SProbesGeneral(15, ag24, diag_p15),
        20: SProbesGeneral(20, pg24, diag_p20),
        24: SProbesGeneral(24, s2525, diag_p24),
    }
    return _SPROBES_MODELS


def sprobes_mc_batch_betas(model, phi_exact: np.ndarray, epsilon: float, n_iters: int) -> np.ndarray:
    """
    Vectorised S-PROBES MC on training [0,1] data.
    Ridge ρ = model.rho_ridge(ε)  (noise std of Ŝ_{x_j²}).
    Returns beta array of shape (n_iters, p+1); non-finite rows stay NaN.
    """
    n_iters = int(n_iters)
    N, D = model.N, model.D_DIM
    scale = float(model.M) / epsilon
    rho = model.rho_ridge(epsilon)
    T_flat = model.T_A_flat
    T_b = model.T_b

    noise = np.random.laplace(0.0, scale, size=(n_iters, N))
    phi_b = phi_exact[None, :] + noise
    ZZ_b = (T_flat @ phi_b.T).T.reshape(n_iters, D, D)
    Zy_b = phi_b @ T_b.T

    lam_b = np.minimum(np.linalg.eigvalsh(ZZ_b)[:, 0], 0.0)
    eye = np.eye(D, dtype=np.float64)
    A_b = ZZ_b + (rho - lam_b)[:, None, None] * eye[None, :, :]

    try:
        beta_b = np.linalg.solve(A_b, Zy_b[:, :, None])[:, :, 0]
    except Exception:
        beta_b = np.stack([np.linalg.solve(A_b[i], Zy_b[i]) for i in range(n_iters)])

    beta_b = np.asarray(beta_b, dtype=np.float64)
    beta_b[~np.isfinite(beta_b).all(axis=1)] = np.nan
    return beta_b


def _test_rmse(pred: Optional[np.ndarray], y_test: np.ndarray) -> float:
    if pred is None or not np.isfinite(pred).all():
        return np.nan
    return float(np.sqrt(np.mean((pred - y_test) ** 2)))


def _public_unit_bounds(p: int) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[float, float], List[Tuple[float, float]]]:
    """Public [0,1] bounds for fair baseline comparison (CPU benchmark protocol)."""
    bounds_X = (np.zeros(p, dtype=float), np.ones(p, dtype=float))
    bounds_y = (0.0, 1.0)
    binagg_x_bounds = [(0.0, 1.0)] * p
    return bounds_X, bounds_y, binagg_x_bounds


def _sprobes_realworld_mc_one(
    it: int,
    *,
    seed_base: int,
    p: int,
    epsilon: float,
    run_adaprobes: bool,
    X_tr: np.ndarray,
    y_train: np.ndarray,
    X_tr_01: np.ndarray,
    y_tr_01: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    idx: np.ndarray,
    aff: AffineNorm,
    probes_cache: Optional[ProbesCache],
    Z_ad: np.ndarray,
    BZ_ad: float,
    BY_ad: float,
    ZTZ_pre: np.ndarray,
    ZTy_pre: np.ndarray,
    bounds_X: Tuple[np.ndarray, np.ndarray],
    bounds_y: Tuple[float, float],
    binagg_x_bounds: List[Tuple[float, float]],
    unit_cube_baselines: bool = False,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """One private MC draw for Ada-PROBES and baselines (thread-safe with per-iter seed)."""
    np.random.seed(seed_base + 10_000 * p + it + 1)
    out: Dict[str, float] = {}
    timings: Dict[str, float] = {}
    if run_adaprobes:
        t0 = time.perf_counter()
        beta = fit_method(
            "Ada-PROBES", X_tr_01, y_tr_01, epsilon, probes_cache=probes_cache,
        )
        pred = aff.predict_orig(X_test, beta) if beta is not None else None
        out["Ada-PROBES"] = _test_rmse(pred, y_test)
        timings["Ada-PROBES"] = time.perf_counter() - t0
    for name in ("AdaSSP", "DiffPrivLib", "BinAgg"):
        t0 = time.perf_counter()
        if unit_cube_baselines:
            beta = fit_method(
                name, X_tr_01, y_tr_01, epsilon,
                Z_adassp=Z_ad, BZ=BZ_ad, BY=BY_ad,
                ZTZ_pre=ZTZ_pre, ZTy_pre=ZTy_pre,
                bounds_X=bounds_X, bounds_y=bounds_y,
                binagg_x_bounds=binagg_x_bounds,
            )
            pred = aff.predict_orig(X_test, beta) if beta is not None else None
        else:
            beta = fit_method(
                name, X_tr, y_train, epsilon,
                Z_adassp=Z_ad, BZ=BZ_ad, BY=BY_ad,
                ZTZ_pre=ZTZ_pre, ZTy_pre=ZTy_pre,
                bounds_X=bounds_X, bounds_y=bounds_y,
                binagg_x_bounds=binagg_x_bounds,
            )
            pred = predict_orig_beta(X_test, idx, beta) if beta is not None else None
        out[name] = _test_rmse(pred, y_test)
        timings[name] = time.perf_counter() - t0
    return out, timings


def _sprobes_realworld_mc_chunk(
    it_start: int,
    it_end: int,
    **kwargs,
) -> List[Tuple[int, Dict[str, float], Dict[str, float]]]:
    return [
        (it, *_sprobes_realworld_mc_one(it, **kwargs))
        for it in range(it_start, it_end)
    ]


def _aggregate_rmse_rows(
    methods: List[str],
    store: Dict[str, np.ndarray],
    *,
    run_adaprobes: bool,
    ols_rmse: float,
    rho_sprobes: float,
    rho_probes: float,
    n_iters: int,
    beta_batch: Optional[np.ndarray] = None,
    X_test: Optional[np.ndarray] = None,
    y_test: Optional[np.ndarray] = None,
    aff: Optional[AffineNorm] = None,
    mean_iter_sec: Optional[Dict[str, float]] = None,
    elapsed_sec: float = np.nan,
) -> List[dict]:
    def _method_rho(method: str) -> float:
        if method == "S-PROBES":
            return rho_sprobes
        if method == "Ada-PROBES":
            return rho_probes
        return np.nan

    rows = []
    for method in methods:
        mit = (mean_iter_sec or {}).get(method, np.nan)

        if method == "Ada-PROBES" and not run_adaprobes:
            rows.append(dict(
                method=method, n_valid=0, mse_mean=np.nan, rmse_mean=np.nan,
                rel_rmse_pct=np.nan,
                rho=np.nan, rho_sprobes=rho_sprobes, rho_probes=rho_probes,
                mean_iter_sec=mit, elapsed_sec=elapsed_sec,
            ))
            continue

        rmses: List[float] = []
        if method == "OLS":
            rmses = [ols_rmse] * n_iters
        elif method == "S-PROBES":
            assert beta_batch is not None and aff is not None
            for it in range(n_iters):
                beta = beta_batch[it]
                if not np.isfinite(beta).all():
                    continue
                pred = aff.predict_orig(X_test, beta)
                rmse = _test_rmse(pred, y_test)
                if np.isfinite(rmse):
                    rmses.append(rmse)
        else:
            vals = store.get(method)
            if vals is not None:
                rmses = [float(v) for v in vals if np.isfinite(v)]

        if not rmses:
            rows.append(dict(
                method=method, n_valid=0, mse_mean=np.nan, rmse_mean=np.nan,
                rel_rmse_pct=np.nan,
                rho=_method_rho(method), rho_sprobes=rho_sprobes, rho_probes=rho_probes,
                mean_iter_sec=mit, elapsed_sec=elapsed_sec,
            ))
        else:
            m = float(np.mean(rmses))
            rows.append(dict(
                method=method,
                n_valid=len(rmses),
                mse_mean=m * m,
                rmse_mean=m,
                rel_rmse_pct=(m / ols_rmse - 1.0) * 100.0 if ols_rmse > 0 else np.nan,
                rho=_method_rho(method),
                rho_sprobes=rho_sprobes,
                rho_probes=rho_probes,
                mean_iter_sec=mit,
                elapsed_sec=elapsed_sec,
            ))
    return rows


def evaluate_sprobes_config(
    X: Optional[np.ndarray],
    y: Optional[np.ndarray],
    feature_names: List[str],
    p: int,
    model=None,
    epsilon: float = 10.0,
    n_iters: int = 100,
    test_size: float = 0.2,
    random_state: int = 42,
    verbose: bool = False,
    n_threads: Optional[int] = None,
    X_train: Optional[np.ndarray] = None,
    X_test: Optional[np.ndarray] = None,
    y_train: Optional[np.ndarray] = None,
    y_test: Optional[np.ndarray] = None,
    unit_cube_baselines: bool = False,
    use_all_features: bool = False,
) -> Tuple[pd.DataFrame, Dict]:
    """
    Real-world evaluation: Ada-PROBES + baselines on all p; S-PROBES when model is set.

    For p ∈ {1,…,5} pass model=None (no Steiner design). For p ∈ {6,8,12,15,20,24}
    pass a model from build_sprobes_models().

    Set use_all_features=True when X already has exactly p columns in fixed order
    (synthetic benchmarks). Skips top-p correlation feature selection.

    S-PROBES and Ada-PROBES always fit on train-only [0,1] (min–max) features.
    By default AdaSSP, DiffPrivLib, and BinAgg fit on original-scale selected features.
    Set unit_cube_baselines=True to fit those baselines on the same [0,1] cube with
    public bounds (0,1), then map β back to original units for test RMSE (fair compare).

    Result rows include elapsed_sec and mean_iter_sec (per method).
    """
    t_config = time.perf_counter()
    use_sprobes = model is not None
    methods = ["OLS", "AdaSSP", "DiffPrivLib", "BinAgg"]
    if use_sprobes:
        methods.insert(1, "S-PROBES")
    run_adaprobes = (3 ** p) * 2 <= CELL_LIMIT
    if run_adaprobes:
        methods.insert(1, "Ada-PROBES")

    rho_sprobes = float(model.rho_ridge(epsilon)) if use_sprobes else np.nan
    rho_probes = float(probes_rho(p, epsilon)) if run_adaprobes else np.nan

    if X_train is not None:
        if X_test is None or y_train is None or y_test is None:
            raise ValueError("X_train requires X_test, y_train, and y_test")
        X_train = np.asarray(X_train, float)
        X_test = np.asarray(X_test, float)
        y_train = np.asarray(y_train, float).ravel()
        y_test = np.asarray(y_test, float).ravel()
    else:
        if X is None or y is None:
            raise ValueError("X and y required when pre-split arrays are not provided")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state,
        )
    if use_all_features:
        if X_train.shape[1] != p:
            raise ValueError(
                f"use_all_features requires X with exactly p={p} columns, "
                f"got {X_train.shape[1]}"
            )
        idx = np.arange(p, dtype=int)
    else:
        idx = select_top_p_by_correlation(X_train, y_train, p)
    aff = build_affine_norm(X_train, y_train, idx, feature_names)

    X_tr = X_train[:, idx]
    X_tr_01, y_tr_01 = aff.transform(X_tr, y_train)
    if unit_cube_baselines:
        bounds_X, bounds_y, binagg_x_bounds = _public_unit_bounds(p)
        Z_ad, BZ_ad = prepare_adassp_design(X_tr_01)
        BY_ad = 1.0
        ZTZ_pre = Z_ad.T @ Z_ad
        ZTy_pre = Z_ad.T @ y_tr_01
    else:
        bounds_X, bounds_y = _train_bounds(X_tr, y_train)
        binagg_x_bounds = [(float(lo), float(hi)) for lo, hi in zip(bounds_X[0], bounds_X[1])]
        Z_ad, BZ_ad = prepare_adassp_design(X_tr)
        BZ_ad, BY_ad = adassp_row_bound(Z_ad, y_train)
        ZTZ_pre = Z_ad.T @ Z_ad
        ZTy_pre = Z_ad.T @ y_train

    t0 = time.perf_counter()
    if unit_cube_baselines:
        ols_beta = ols(X_tr_01, y_tr_01)
        ols_rmse = float(np.sqrt(np.mean((aff.predict_orig(X_test, ols_beta) - y_test) ** 2)))
    else:
        ols_beta = ols(X_tr, y_train)
        ols_rmse = float(np.sqrt(np.mean((predict_orig_beta(X_test, idx, ols_beta) - y_test) ** 2)))
    t_ols = time.perf_counter() - t0
    probes_cache = ProbesCache(X_tr_01, y_tr_01) if run_adaprobes else None

    workers = n_threads if n_threads is not None else DEFAULT_N_THREADS
    workers = max(1, min(workers, n_iters))

    if verbose:
        print(f"    train={len(y_train):,}  test={len(y_test):,}  features={aff.feature_names}")
        if use_sprobes:
            print(f"    ρ_S-PROBES={rho_sprobes:.4f}  (max_k 2^(k_d/2)·M/ε, k_d_max={max(model.k_d_list)})")
        if run_adaprobes:
            print(f"    ρ_Ada-PROBES={rho_probes:.4f}  ((2/ε)·3^((p-1)/2))")
        mc_note = "S-PROBES batched; baselines parallel" if use_sprobes else "baselines parallel"
        print(f"    MC threads={workers}  ({mc_note})")
        proto = "all methods on [0,1] → original test RMSE" if unit_cube_baselines else (
            "PROBES/S-PROBES on [0,1]; baselines on original scale"
        )
        print(f"    Protocol: {proto}")
        print(f"    Train [0,1] ranges: X∈[{X_tr_01.min():.4f},{X_tr_01.max():.4f}]  "
              f"y∈[{y_tr_01.min():.4f},{y_tr_01.max():.4f}]")
        if unit_cube_baselines:
            print(f"    AdaSSP bounds: BZ={BZ_ad:.4f}  BY={BY_ad:.1f}  (public unit cube)")

    beta_batch = None
    t_sprobes_fit = 0.0
    t_sprobes_predict = 0.0
    if use_sprobes:
        t0 = time.perf_counter()
        phi = model.compute_cells(X_tr_01, y_tr_01)
        beta_batch = sprobes_mc_batch_betas(model, phi, epsilon, n_iters)
        t_sprobes_fit = time.perf_counter() - t0
    else:
        phi = None

    parallel_methods = [m for m in methods if m not in ("OLS", "S-PROBES")]
    store: Dict[str, np.ndarray] = {m: np.full(n_iters, np.nan) for m in parallel_methods}
    time_store: Dict[str, np.ndarray] = {m: np.full(n_iters, np.nan) for m in parallel_methods}
    mc_kw = dict(
        seed_base=random_state,
        p=p,
        epsilon=epsilon,
        run_adaprobes=run_adaprobes,
        X_tr=X_tr,
        y_train=y_train,
        X_tr_01=X_tr_01,
        y_tr_01=y_tr_01,
        X_test=X_test,
        y_test=y_test,
        idx=idx,
        aff=aff,
        probes_cache=probes_cache,
        Z_ad=Z_ad,
        BZ_ad=BZ_ad,
        BY_ad=BY_ad,
        ZTZ_pre=ZTZ_pre,
        ZTy_pre=ZTy_pre,
        bounds_X=bounds_X,
        bounds_y=bounds_y,
        binagg_x_bounds=binagg_x_bounds,
        unit_cube_baselines=unit_cube_baselines,
    )

    if workers == 1:
        for it in range(n_iters):
            res, timings = _sprobes_realworld_mc_one(it, **mc_kw)
            for m in parallel_methods:
                store[m][it] = res.get(m, np.nan)
                time_store[m][it] = timings.get(m, np.nan)
    else:
        chunk_size = (n_iters + workers - 1) // workers
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = []
            for w in range(workers):
                it0 = w * chunk_size
                it1 = min(n_iters, it0 + chunk_size)
                if it0 >= it1:
                    continue
                futures.append(pool.submit(_sprobes_realworld_mc_chunk, it0, it1, **mc_kw))
            for fut in as_completed(futures):
                for it, res, timings in fut.result():
                    for m in parallel_methods:
                        store[m][it] = res.get(m, np.nan)
                        time_store[m][it] = timings.get(m, np.nan)

    if use_sprobes and beta_batch is not None:
        t0 = time.perf_counter()
        for it in range(n_iters):
            beta = beta_batch[it]
            if np.isfinite(beta).all():
                aff.predict_orig(X_test, beta)
        t_sprobes_predict = time.perf_counter() - t0

    mean_iter_sec: Dict[str, float] = {"OLS": t_ols / max(1, n_iters)}
    if use_sprobes:
        mean_iter_sec["S-PROBES"] = (t_sprobes_fit + t_sprobes_predict) / max(1, n_iters)
    for m in parallel_methods:
        tv = time_store[m]
        v = tv[np.isfinite(tv)]
        mean_iter_sec[m] = float(np.mean(v)) if len(v) else np.nan

    elapsed_sec = time.perf_counter() - t_config

    rows = _aggregate_rmse_rows(
        methods,
        store,
        run_adaprobes=run_adaprobes,
        ols_rmse=ols_rmse,
        rho_sprobes=rho_sprobes,
        rho_probes=rho_probes,
        n_iters=n_iters,
        beta_batch=beta_batch,
        X_test=X_test,
        y_test=y_test,
        aff=aff,
        mean_iter_sec=mean_iter_sec,
        elapsed_sec=elapsed_sec,
    )

    if verbose:
        print(f"    elapsed={elapsed_sec:.1f}s  (config wall time)")
        for method in methods:
            mit = mean_iter_sec.get(method, np.nan)
            if np.isfinite(mit):
                print(f"      {method}: mean_iter={mit:.3f}s")

    out = pd.DataFrame(rows)
    out["p"] = p
    out["epsilon"] = epsilon
    out["ols_rmse"] = ols_rmse
    out["protocol"] = "unit_cube" if unit_cube_baselines else "mixed"

    info = {
        "n_train": len(y_train),
        "n_test": len(y_test),
        "features": aff.feature_names,
        "selected_idx": idx.tolist(),
        "ols_rmse": ols_rmse,
        "rho_sprobes": rho_sprobes,
        "rho_probes": rho_probes,
        "probes_train_x_in_01": (float(X_tr_01.min()), float(X_tr_01.max())),
        "probes_train_y_in_01": (float(y_tr_01.min()), float(y_tr_01.max())),
        "unit_cube_baselines": unit_cube_baselines,
        "elapsed_sec": elapsed_sec,
        "mean_iter_sec": mean_iter_sec,
    }

    del (
        X_train, X_test, y_train, idx, aff, X_tr, X_tr_01, y_tr_01,
        bounds_X, bounds_y, binagg_x_bounds, Z_ad, BZ_ad, BY_ad,
        ZTZ_pre, ZTy_pre, ols_beta, probes_cache, phi, beta_batch, store, time_store,
        model,
    )
    gc.collect()

    return out, info


def load_california(csv_path: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    if csv_path and os.path.isfile(csv_path):
        df = pd.read_csv(csv_path)
        y = df["MedHouseVal"].to_numpy(float)
        X = df.drop(columns=["MedHouseVal"]).to_numpy(float)
        names = [c for c in df.columns if c != "MedHouseVal"]
        return X, y, names
    try:
        from sklearn.datasets import fetch_california_housing

        data = fetch_california_housing()
        return data.data, data.target, list(data.feature_names)
    except Exception:
        from sklearn.datasets import fetch_openml
        df = fetch_openml(data_id=42165, as_frame=True, parser="auto").frame
        y = df["medianHouseValue"].to_numpy(float)
        cols = df.drop(columns=["medianHouseValue"]).select_dtypes(include=[np.number])
        return cols.to_numpy(float), y, list(cols.columns)


def load_carbon_nanotubes() -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """UCI Carbon Nanotubes (655) — compressive strength target."""
    url = "https://archive.ics.uci.edu/static/public/655/data.csv"
    try:
        df = pd.read_csv(url)
    except Exception:
        from sklearn.datasets import fetch_openml
        df = fetch_openml(data_id=655, as_frame=True, parser="auto").frame
    df = df.dropna(axis=0)
    # Drop non-numeric / id columns if present
    for col in list(df.columns):
        if df[col].dtype == object:
            df = df.drop(columns=[col])
    if df.shape[1] < 2:
        raise RuntimeError("Carbon nanotubes: not enough numeric columns")
    y = df.iloc[:, -1].to_numpy(float)
    X = df.iloc[:, :-1].to_numpy(float)
    names = [str(c) for c in df.columns[:-1]]
    return X, y, names


def _resolve_local_csv(
    csv_path: Optional[str],
    env_var: str,
    local_names: Tuple[str, ...],
) -> Optional[str]:
    """Return first existing path from explicit path, env, Downloads, or data/."""
    candidates: List[str] = []
    if csv_path:
        candidates.append(os.path.expanduser(csv_path))
    env = os.environ.get(env_var)
    if env:
        candidates.append(os.path.expanduser(env))
    home_dl = os.path.join(os.path.expanduser("~"), "Downloads")
    for name in local_names:
        candidates.append(os.path.join(home_dl, name))
        candidates.append(os.path.join(_BENCH_DIR, name))
        candidates.append(os.path.join(_BENCH_DIR, "data", name))
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return None


def _fetch_remote_csv(urls: Tuple[str, ...], timeout: int = 180) -> pd.DataFrame:
    last_err: Optional[Exception] = None
    for url in urls:
        try:
            with _msd_urlopen(url, timeout=timeout) as resp:
                return pd.read_csv(resp)
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"remote CSV download failed ({last_err})")


def _load_openml_regression(
    data_id: int,
    target: Optional[str] = None,
) -> pd.DataFrame:
    from sklearn.datasets import fetch_openml

    bunch = fetch_openml(data_id=data_id, as_frame=True, parser="auto")
    df = bunch.frame.copy()
    target_name = target or (bunch.target_names[0] if bunch.target_names else None)
    if target_name and target_name not in df.columns:
        raise RuntimeError(
            f"OpenML {data_id}: target {target_name!r} not in columns {list(df.columns)}"
        )
    return df


_APPLIANCES_TARGET = "Appliances"
_APPLIANCES_DROP_DEFAULT = ("date", "rv1", "rv2")
_APPLIANCES_LOCAL_NAMES = (
    "energydata_complete.csv",
    "appliances_energy.csv",
)
_APPLIANCES_UCI_URLS = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00374/energydata_complete.csv",
    "https://archive.ics.uci.edu/static/public/374/data.csv",
)
_APPLIANCES_MIRROR_URLS = (
    "https://raw.githubusercontent.com/LuisM78/Appliances-energy-prediction-data/master/energydata_complete.csv",
)
_APPLIANCES_OPENML_ID = 46283


def load_appliances_energy(
    csv_path: Optional[str] = None,
    drop_random: bool = True,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    UCI Appliances Energy Prediction (374).

    Target: ``Appliances`` (Wh). By default drops ``date`` and noise columns ``rv1``/``rv2``,
    leaving 26 sensor/weather predictors.
    """
    path = _resolve_local_csv(csv_path, "PROBES_APPLIANCES_CSV", _APPLIANCES_LOCAL_NAMES)
    if path:
        print(f"  Appliances: loaded local file {path}", flush=True)
        df = pd.read_csv(path)
    else:
        print("  Appliances: downloading …", flush=True)
        try:
            df = _fetch_remote_csv(_APPLIANCES_UCI_URLS + _APPLIANCES_MIRROR_URLS)
        except Exception as uci_err:
            try:
                df = _load_openml_regression(_APPLIANCES_OPENML_ID, _APPLIANCES_TARGET)
                print(f"  Appliances: loaded via OpenML {_APPLIANCES_OPENML_ID}", flush=True)
            except Exception as oml_err:
                raise RuntimeError(
                    "Appliances energy data not found. Download energydata_complete.csv from "
                    "https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction "
                    "and save as ~/Downloads/energydata_complete.csv, or set PROBES_APPLIANCES_CSV.\n"
                    f"UCI/mirror error: {uci_err}\nOpenML error: {oml_err}"
                ) from oml_err

    if _APPLIANCES_TARGET not in df.columns:
        raise RuntimeError(
            f"Appliances energy: expected target column {_APPLIANCES_TARGET!r}, "
            f"got {list(df.columns)}"
        )

    drop_cols = list(_APPLIANCES_DROP_DEFAULT if drop_random else ("date",))
    drop_cols = [c for c in drop_cols if c in df.columns]
    feat_df = df.drop(columns=[_APPLIANCES_TARGET] + drop_cols)
    feat_df = feat_df.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan).dropna(axis=0)
    y = df.loc[feat_df.index, _APPLIANCES_TARGET].to_numpy(float)
    names = [str(c) for c in feat_df.columns]
    X = feat_df.to_numpy(float)
    if X.shape[1] < 1:
        raise RuntimeError("Appliances energy: no numeric predictors after preprocessing")
    print(
        f"  Appliances: n={X.shape[0]:,}  d={X.shape[1]}  "
        f"(dropped {drop_cols or ['none']})",
        flush=True,
    )
    return X, y, names


_SUPERCONDUCTIVITY_TARGET = "critical_temp"
_SUPERCONDUCTIVITY_LOCAL_NAMES = (
    "train.csv",
    "superconductivity_train.csv",
)
_SUPERCONDUCTIVITY_LOCAL_DIRS = (
    "superconductivty+data",
    "superconductivty_data",
    "Superconductivity",
    "superconductivity-data",
)
_SUPERCONDUCTIVITY_UCI_URLS = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00464/train.csv",
    "https://archive.ics.uci.edu/static/public/464/data.csv",
)
_SUPERCONDUCTIVITY_OPENML_ID = 44964
_SUPERCONDUCTIVITY_UCI_ID = 464


def _resolve_superconductivity_csv(csv_path: Optional[str]) -> Optional[str]:
    """Local train.csv: explicit path, env, Downloads, or UCI unzip folder."""
    path = _resolve_local_csv(
        csv_path, "PROBES_SUPERCONDUCTIVITY_CSV", _SUPERCONDUCTIVITY_LOCAL_NAMES,
    )
    if path:
        return path
    search_roots = [
        os.path.join(os.path.expanduser("~"), "Downloads"),
        os.path.join(_BENCH_DIR, "data"),
    ]
    for root in search_roots:
        for dirname in _SUPERCONDUCTIVITY_LOCAL_DIRS:
            for fname in ("train.csv", "data.csv"):
                candidate = os.path.join(root, dirname, fname)
                if os.path.isfile(candidate):
                    return candidate
    return None


def _parse_superconductivity_frame(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    target_col = (
        _SUPERCONDUCTIVITY_TARGET
        if _SUPERCONDUCTIVITY_TARGET in df.columns
        else df.columns[-1]
    )
    feat_df = df.drop(columns=[target_col])
    feat_df = feat_df.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan).dropna(axis=0)
    y = df.loc[feat_df.index, target_col].to_numpy(float)
    names = [str(c) for c in feat_df.columns]
    X = feat_df.to_numpy(float)
    if X.shape[1] < 25:
        raise RuntimeError(
            f"Superconductivity: expected ≥ 25 features, got {X.shape[1]}"
        )
    return X, y, names


def _load_superconductivity_from_ucimlrepo() -> Tuple[np.ndarray, np.ndarray, List[str]]:
    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError as exc:
        raise ImportError(
            "Install ucimlrepo for automatic Superconductivity download: "
            "pip install ucimlrepo certifi"
        ) from exc

    repo = fetch_ucirepo(id=_SUPERCONDUCTIVITY_UCI_ID)
    original = repo.data.original
    if original is not None and original.shape[1] >= 82:
        return _parse_superconductivity_frame(original)

    X_df = repo.data.features
    y_df = repo.data.targets
    if X_df is None or y_df is None or X_df.shape[1] < 25 or y_df.shape[1] < 1:
        raise RuntimeError(
            "ucimlrepo Superconductivity: expected 81 features and critical_temp target"
        )
    feat_df = X_df.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan).dropna(axis=0)
    y_series = y_df.iloc[:, 0]
    y = y_series.loc[feat_df.index].to_numpy(float)
    names = [str(c) for c in feat_df.columns]
    X = feat_df.to_numpy(float)
    if X.shape[1] < 25:
        raise RuntimeError(
            f"Superconductivity: expected ≥ 25 features, got {X.shape[1]}"
        )
    return X, y, names


def load_superconductivity(
    csv_path: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    UCI Superconductivity Data (464) — ``train.csv``.

    Target: critical temperature (K). 81 numeric material/composition features.

    Load order: local file (incl. ``~/Downloads/superconductivty+data/train.csv``),
    ``ucimlrepo.fetch_ucirepo(id=464)``, then UCI/OpenML URLs.
    """
    path = _resolve_superconductivity_csv(csv_path)
    if path:
        print(f"  Superconductivity: loaded local file {path}", flush=True)
        X, y, names = _parse_superconductivity_frame(pd.read_csv(path))
    else:
        print("  Superconductivity: fetching via ucimlrepo (id=464) …", flush=True)
        try:
            X, y, names = _load_superconductivity_from_ucimlrepo()
            print("  Superconductivity: loaded via ucimlrepo", flush=True)
        except Exception as repo_err:
            print("  Superconductivity: ucimlrepo failed, trying UCI/OpenML …", flush=True)
            try:
                df = _fetch_remote_csv(_SUPERCONDUCTIVITY_UCI_URLS)
                X, y, names = _parse_superconductivity_frame(df)
            except Exception as uci_err:
                try:
                    df = _load_openml_regression(
                        _SUPERCONDUCTIVITY_OPENML_ID, _SUPERCONDUCTIVITY_TARGET,
                    )
                    print(
                        f"  Superconductivity: loaded via OpenML {_SUPERCONDUCTIVITY_OPENML_ID}",
                        flush=True,
                    )
                    X, y, names = _parse_superconductivity_frame(df)
                except Exception as oml_err:
                    raise RuntimeError(
                        "Superconductivity data not found. Options:\n"
                        "  1. pip install ucimlrepo certifi  (auto-download via fetch_ucirepo(id=464))\n"
                        "  2. Download train.csv from "
                        "https://archive.ics.uci.edu/dataset/464/superconductivty+data\n"
                        "     and save as ~/Downloads/superconductivty+data/train.csv\n"
                        "  3. Set PROBES_SUPERCONDUCTIVITY_CSV=/path/to/train.csv\n"
                        f"ucimlrepo error: {repo_err}\n"
                        f"UCI error: {uci_err}\n"
                        f"OpenML error: {oml_err}"
                    ) from oml_err

    print(f"  Superconductivity: n={X.shape[0]:,}  d={X.shape[1]}", flush=True)
    return X, y, names


# Official UCI / OpenML YearPredictionMSD partition sizes
_MSD_OFFICIAL_TRAIN = 463_715
_MSD_OFFICIAL_TEST = 51_630
_MSD_MIN_TRAIN = 20_000
_MSD_LOCAL_CANDIDATES = (
    "yearpredictionmsd.zip",
    "YearPredictionMSD.zip",
    "YearPredictionMSD.txt",
    "YearPredictionMSD.txt.bz2",
    "YearPredictionMSD.txt.zip",
    "year_prediction_msd.txt",
)
_MSD_MIN_FILE_BYTES = 1_000_000  # reject stub/error downloads (e.g. 9-byte bz2)
_MSD_CACHE_REL = os.path.join("data", "YearPredictionMSD.txt.bz2")
_MSD_DOWNLOAD_URLS = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00203/YearPredictionMSD.txt.bz2",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00203/YearPredictionMSD.txt.zip",
    "https://archive.ics.uci.edu/static/public/203/year-prediction-msd.zip",
)


def _msd_default_cache_path() -> str:
    return os.path.join(_BENCH_DIR, _MSD_CACHE_REL)


def _msd_ssl_context():
    import ssl
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _msd_urlopen(url: str, timeout: int = 180):
    import urllib.request
    req = urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0 (probes-realworld-eval)"},
    )
    return urllib.request.urlopen(req, timeout=timeout, context=_msd_ssl_context())


def _parse_msd_raw_array(raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    if raw.shape[1] < 91:
        raise RuntimeError(
            f"expected ≥ 91 columns (year + 90 features), got {raw.shape[1]}"
        )
    y_all = raw[:, 0]
    X_all = raw[:, 1:91]
    names = [f"timbre_{i}" for i in range(X_all.shape[1])]
    return X_all, y_all, names


def _read_msd_bytes(payload: bytes, url_hint: str = "") -> Tuple[np.ndarray, np.ndarray, List[str]]:
    import bz2
    import io
    import zipfile

    hint = url_hint.lower()
    if hint.endswith(".bz2"):
        text = bz2.decompress(payload)
        raw = pd.read_csv(io.BytesIO(text), header=None).to_numpy(float)
    elif hint.endswith(".zip"):
        zf = zipfile.ZipFile(io.BytesIO(payload))
        txt_name = next(
            (n for n in zf.namelist() if n.lower().endswith(".txt")),
            zf.namelist()[0],
        )
        raw = pd.read_csv(zf.open(txt_name), header=None).to_numpy(float)
    else:
        raw = pd.read_csv(io.BytesIO(payload), header=None).to_numpy(float)
    return _parse_msd_raw_array(raw)


def download_year_prediction_msd(
    dest_path: Optional[str] = None,
    verbose: bool = True,
) -> str:
    """
    Download YearPredictionMSD to ``dest_path`` (default: data/YearPredictionMSD.txt.bz2).

    Tries curl, wget, then urllib. Returns path to the cached file.
    """
    import shutil
    import subprocess

    dest_path = dest_path or _msd_default_cache_path()
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    if os.path.isfile(dest_path) and os.path.getsize(dest_path) > 1_000_000:
        if verbose:
            print(f"  MSD cache already exists: {dest_path}", flush=True)
        return dest_path

    custom = os.environ.get("PROBES_MSD_URL")
    urls = ([custom] if custom else []) + list(_MSD_DOWNLOAD_URLS)
    errors: List[str] = []

    for url in urls:
        if not url:
            continue
        if verbose:
            print(f"  MSD download: {url}", flush=True)
        for tool, cmd in (
            ("curl", ["curl", "-L", "-f", "--retry", "3", "-o", dest_path, url]),
            ("wget", ["wget", "-O", dest_path, url]),
        ):
            if shutil.which(tool):
                try:
                    subprocess.run(cmd, check=True, timeout=3600)
                    if os.path.isfile(dest_path) and os.path.getsize(dest_path) > 1_000_000:
                        if verbose:
                            print(f"  MSD downloaded via {tool} → {dest_path}", flush=True)
                        return dest_path
                except Exception as exc:
                    errors.append(f"{tool} ({url}): {exc}")
        try:
            with _msd_urlopen(url, timeout=360) as resp:
                payload = resp.read()
            X_all, y_all, _ = _read_msd_bytes(payload, url)
            # Persist as bz2-compressed csv for fast reload.
            import bz2
            buf = np.column_stack([y_all, X_all])
            with bz2.open(dest_path, "wt") as fh:
                np.savetxt(fh, buf, delimiter=",", fmt="%.8g")
            if verbose:
                print(f"  MSD downloaded via urllib → {dest_path}", flush=True)
            return dest_path
        except Exception as exc:
            errors.append(f"urllib ({url}): {exc}")

    raise RuntimeError(
        "Automatic MSD download failed. Run in a terminal:\n"
        "  curl -L -o ~/Downloads/YearPredictionMSD.txt.bz2 \\\n"
        "    'https://archive.ics.uci.edu/ml/machine-learning-databases/00203/YearPredictionMSD.txt.bz2'\n"
        "Then:  export PROBES_MSD_CSV=~/Downloads/YearPredictionMSD.txt.bz2\n"
        + "\n".join(f"  - {e}" for e in errors)
    )


def _resolve_msd_local_path(csv_path: Optional[str]) -> Optional[str]:
    """Return first existing local MSD file path, or None."""
    candidates: List[str] = []
    if csv_path:
        candidates.append(csv_path)
    env_path = os.environ.get("PROBES_MSD_CSV")
    if env_path:
        candidates.append(env_path)
    bench = _BENCH_DIR
    home = os.path.expanduser("~")
    cache = _msd_default_cache_path()
    if os.path.isfile(cache):
        candidates.append(cache)
    for name in _MSD_LOCAL_CANDIDATES:
        candidates.extend([
            os.path.join(bench, name),
            os.path.join(bench, "data", name),
            os.path.join(home, "Downloads", name),
        ])
    seen = set()
    for path in candidates:
        if not path or path in seen:
            continue
        seen.add(path)
        if os.path.isfile(path) and os.path.getsize(path) >= _MSD_MIN_FILE_BYTES:
            return path
    return None


def _read_msd_table(path: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Parse YearPredictionMSD file (year first, then 90 features; no header)."""
    import bz2
    import io
    import zipfile

    lower = path.lower()
    if lower.endswith(".bz2"):
        with bz2.open(path, "rt") as fh:
            raw = pd.read_csv(fh, header=None).to_numpy(float)
    elif lower.endswith(".zip"):
        with zipfile.ZipFile(path) as zf:
            txt_name = next(
                (n for n in zf.namelist() if n.lower().endswith(".txt")),
                zf.namelist()[0],
            )
            raw = pd.read_csv(zf.open(txt_name), header=None).to_numpy(float)
    else:
        raw = pd.read_csv(path, header=None).to_numpy(float)
    return _parse_msd_raw_array(raw)


def _load_msd_from_ucimlrepo() -> Tuple[np.ndarray, np.ndarray, List[str]]:
    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError as exc:
        raise ImportError(
            "Install ucimlrepo for automatic MSD download: pip install ucimlrepo certifi"
        ) from exc

    repo = fetch_ucirepo(id=203)
    original = repo.data.original
    if original is not None and original.shape[1] >= 91:
        y_all = original.iloc[:, 0].to_numpy(float)
        X_all = original.iloc[:, 1:91].to_numpy(float)
        names = [str(c) for c in original.columns[1:91]]
        return X_all, y_all, names

    X_df = repo.data.features
    y_df = repo.data.targets
    if X_df is None or y_df is None or X_df.shape[1] < 90 or y_df.shape[1] < 1:
        raise RuntimeError(
            "ucimlrepo MSD: dataset not available as CSV (use manual .txt.bz2 download)"
        )
    X_all = X_df.iloc[:, :90].to_numpy(float)
    y_all = y_df.iloc[:, 0].to_numpy(float)
    names = [str(c) for c in X_df.columns[:90]]
    return X_all, y_all, names


def _load_msd_from_uci_api() -> Tuple[np.ndarray, np.ndarray, List[str]]:
    import json

    with _msd_urlopen("https://archive.ics.uci.edu/api/dataset?id=203", timeout=60) as resp:
        payload = json.load(resp)
    if payload.get("status") != 200:
        raise RuntimeError(f"UCI API error: {payload.get('message', payload)}")
    meta = payload["data"]
    data_url = meta.get("data_url")
    if not data_url:
        raise RuntimeError("UCI API: MSD has no CSV data_url (use .txt.bz2 download)")
    df = pd.read_csv(data_url)
    if df.shape[1] < 91:
        raise RuntimeError(f"UCI CSV unexpected shape: {df.shape}")
    y_all = df.iloc[:, 0].to_numpy(float)
    X_all = df.iloc[:, 1:91].to_numpy(float)
    names = [str(c) for c in df.columns[1:91]]
    return X_all, y_all, names


def _load_msd_from_openml() -> Tuple[np.ndarray, np.ndarray, List[str]]:
    from sklearn.datasets import fetch_openml

    last_err: Optional[Exception] = None
    for kwargs in (
        dict(name="year_prediction_msd", version=1),
        dict(name="YearPredictionMSD", version=1),
    ):
        try:
            bunch = fetch_openml(as_frame=True, parser="auto", **kwargs)
            frame = bunch.frame
            target_col = (
                bunch.target_names[0]
                if bunch.target_names
                else frame.columns[-1]
            )
            y_all = frame[target_col].to_numpy(float)
            feat_cols = [c for c in frame.columns if c != target_col]
            X_all = frame[feat_cols].select_dtypes(include=[np.number]).to_numpy(float)
            if X_all.shape[1] > 90:
                X_all = X_all[:, :90]
            names = [str(c) for c in feat_cols[: X_all.shape[1]]]
            if len(y_all) < _MSD_OFFICIAL_TRAIN + _MSD_OFFICIAL_TEST:
                raise RuntimeError(f"OpenML MSD too small: {len(y_all):,} rows")
            return X_all, y_all, names
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"OpenML MSD fetch failed: {last_err}") from last_err


def _load_msd_from_uci_urls() -> Tuple[np.ndarray, np.ndarray, List[str]]:
    custom = os.environ.get("PROBES_MSD_URL")
    urls = ([custom] if custom else []) + list(_MSD_DOWNLOAD_URLS)
    last_err: Optional[Exception] = None
    for url in urls:
        if not url:
            continue
        try:
            with _msd_urlopen(url, timeout=360) as resp:
                payload = resp.read()
            return _read_msd_bytes(payload, url)
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"UCI MSD download failed: {last_err}") from last_err


def assert_msd_file_available(csv_path: Optional[str] = None) -> str:
    """
    Return resolved path to a local MSD file or raise FileNotFoundError with
    browser-download instructions (UCI often blocks curl/urllib with 403).
    """
    path = _resolve_msd_local_path(csv_path)
    if path:
        return path
    hint_zip = os.path.expanduser("~/Downloads/yearpredictionmsd.zip")
    hint_bz2 = os.path.expanduser("~/Downloads/YearPredictionMSD.txt.bz2")
    cache = _msd_default_cache_path()
    raise FileNotFoundError(
        f"YearPredictionMSD file not found (or file too small — need ≥ {_MSD_MIN_FILE_BYTES // 1_000_000} MB).\n\n"
        f"Expected one of:\n"
        f"  {hint_zip}\n"
        f"  {hint_bz2}\n"
        f"  {cache}\n"
        f"  (or set PROBES_MSD_CSV=/full/path/to/YearPredictionMSD.txt.bz2)\n\n"
        "Download in your browser (UCI blocks many automated tools):\n"
        "  1. Open https://archive.ics.uci.edu/dataset/203/yearpredictionmsd\n"
        "  2. Click the Download button (~200 MB)\n"
        "  3. Save/extract to YearPredictionMSD.txt or .txt.bz2\n"
        "  4. Re-run this cell after setting MSD_CSV below.\n"
    )


def load_year_prediction_msd(
    csv_path: Optional[str] = None,
    n_train: Optional[int] = None,
    n_test: Optional[int] = None,
    random_state: int = 42,
    local_only: bool = False,
    test_size: float = 0.2,
    return_full: bool = False,
) -> Tuple:
    """
    UCI Year Prediction MSD — 90 timbre features, target = song year.

    **Train/test split**: random 80/20 (``test_size=0.2``, same protocol as other
    datasets in the notebook), *not* the UCI producer-effect partition.

    Optional ``n_train`` / ``n_test`` subsample each fold after the split (without
    replacement). Example: ``n_train=40_000``, ``n_test=10_000``.

    Set ``PROBES_MSD_CSV`` to a local ``yearpredictionmsd.zip`` or ``.txt.bz2``.
    Use ``local_only=True`` (recommended) to skip network attempts.

    Returns
      - ``return_full=False``: (X_train, X_test, y_train, y_test, feature_names)
      - ``return_full=True``:  (X, y, feature_names)  — for evaluate_config
    """
    csv_path = csv_path or os.environ.get("PROBES_MSD_CSV")
    if local_only or os.environ.get("PROBES_MSD_LOCAL_ONLY", "").lower() in ("1", "true", "yes"):
        local_only = True
    if test_size <= 0 or test_size >= 1:
        raise ValueError(f"test_size must be in (0, 1), got {test_size}")
    if n_train is None and os.environ.get("PROBES_MSD_N_TRAIN"):
        n_train = int(os.environ["PROBES_MSD_N_TRAIN"])
    if n_test is None and os.environ.get("PROBES_MSD_N_TEST"):
        n_test = int(os.environ["PROBES_MSD_N_TEST"])
    if n_train is not None:
        n_train = int(n_train)
        if n_train < _MSD_MIN_TRAIN:
            raise ValueError(f"n_train must be ≥ {_MSD_MIN_TRAIN:,}, got {n_train}")
    if n_test is not None:
        n_test = int(n_test)
        if n_test < 1_000:
            raise ValueError(f"n_test must be ≥ 1,000, got {n_test}")

    local_path = _resolve_msd_local_path(csv_path)
    errors: List[str] = []

    if local_path:
        try:
            X_all, y_all, names = _read_msd_table(local_path)
            print(f"  MSD: loaded local file {local_path}", flush=True)
        except Exception as exc:
            errors.append(f"local ({local_path}): {exc}")
            X_all = y_all = names = None  # type: ignore
    else:
        X_all = y_all = names = None  # type: ignore

    if X_all is None and not local_only:
        if not local_path:
            try:
                cache_path = download_year_prediction_msd(verbose=True)
                X_all, y_all, names = _read_msd_table(cache_path)
                print(f"  MSD: loaded from cache {cache_path}", flush=True)
            except Exception as exc:
                errors.append(f"download/cache: {exc}")

    if X_all is None and not local_only:
        for label, loader in (
            ("UCI API", _load_msd_from_uci_api),
            ("ucimlrepo", _load_msd_from_ucimlrepo),
            ("OpenML", _load_msd_from_openml),
            ("UCI URL", _load_msd_from_uci_urls),
        ):
            try:
                print(f"  MSD: trying {label} …", flush=True)
                X_all, y_all, names = loader()
                print(f"  MSD: loaded via {label}  n={len(y_all):,}", flush=True)
                break
            except Exception as exc:
                errors.append(f"{label}: {exc}")
        else:
            cache_hint = _msd_default_cache_path()
            raise RuntimeError(
                "Could not load YearPredictionMSD.\n\n"
                "Manual download (recommended — ~200 MB compressed):\n"
                "  curl -L -o ~/Downloads/YearPredictionMSD.txt.bz2 \\\n"
                "    'https://archive.ics.uci.edu/ml/machine-learning-databases/00203/YearPredictionMSD.txt.bz2'\n\n"
                "Then in Python or your shell:\n"
                "  export PROBES_MSD_CSV=~/Downloads/YearPredictionMSD.txt.bz2\n\n"
                f"Or place the file at: {cache_hint}\n\n"
                "Attempts:\n  - " + "\n  - ".join(errors)
            ) from None

    if X_all is None:
        if errors:
            raise RuntimeError(
                "YearPredictionMSD file found but could not be read:\n  - "
                + "\n  - ".join(errors)
                + "\n\nIf you have yearpredictionmsd.zip from UCI, set:\n"
                "  MSD_CSV = '~/Downloads/yearpredictionmsd.zip'\n"
                "Remove tiny corrupt files (e.g. 9-byte .bz2 from failed curl)."
            ) from None
        assert_msd_file_available(csv_path)  # FileNotFoundError with browser instructions

    n_total = len(y_all)
    min_rows = int(np.ceil(_MSD_MIN_TRAIN / (1.0 - test_size)))
    if n_total < min_rows:
        raise RuntimeError(
            f"YearPredictionMSD: need ≥ {min_rows:,} rows for 80/20 with "
            f"≥ {_MSD_MIN_TRAIN:,} train, got {n_total:,}"
        )

    if return_full:
        n_train_cap = n_train
        if n_train_cap is not None:
            X_all, y_all = subsample_rows_for_train_size(
                X_all, y_all, n_train_cap, test_size=test_size, random_state=random_state,
            )
            print(
                f"  MSD: subsampled to n={len(y_all):,} for ~{n_train_cap:,} train after "
                f"{1-test_size:.0%}/{test_size:.0%} split  d={X_all.shape[1]}",
                flush=True,
            )
        else:
            print(
                f"  MSD: full table n={n_total:,}  d={X_all.shape[1]}  "
                f"(evaluate_config will apply {1-test_size:.0%}/{test_size:.0%} split)",
                flush=True,
            )
        return X_all, y_all, names

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_all, y_all, test_size=test_size, random_state=random_state,
    )
    n_train_split = len(y_tr)
    n_test_split = len(y_te)

    rng_train = np.random.RandomState(random_state)
    rng_test = np.random.RandomState(random_state + 1)

    if n_train is not None and n_train < n_train_split:
        sub = rng_train.choice(n_train_split, size=n_train, replace=False)
        X_tr = X_tr[sub]
        y_tr = y_tr[sub]
    if n_test is not None and n_test < n_test_split:
        sub = rng_test.choice(n_test_split, size=n_test, replace=False)
        X_te = X_te[sub]
        y_te = y_te[sub]

    parts = [
        f"  MSD: 80/20 split → train={n_train_split:,}  test={n_test_split:,}  "
        f"({n_train_split/n_total:.1%} / {n_test_split/n_total:.1%} of n={n_total:,})",
    ]
    if n_train is not None and len(y_tr) < n_train_split:
        parts.append(f"subsampled train → {len(y_tr):,}")
    if n_test is not None and len(y_te) < n_test_split:
        parts.append(f"subsampled test → {len(y_te):,}")
    print("; ".join(parts), flush=True)

    if len(y_tr) < _MSD_MIN_TRAIN:
        raise RuntimeError(f"MSD train size {len(y_tr):,} < {_MSD_MIN_TRAIN:,}")

    return X_tr, X_te, y_tr, y_te, names


def _require_parquet_engine() -> None:
    try:
        import pyarrow  # noqa: F401
        return
    except ImportError:
        pass
    try:
        import fastparquet  # noqa: F401
        return
    except ImportError:
        raise ImportError(
            "Reading parquet requires pyarrow or fastparquet. "
            "In the notebook pip cell run:  python -m pip install pyarrow"
        ) from None


def _parquet_engine_available() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        pass
    try:
        import fastparquet  # noqa: F401
        return True
    except ImportError:
        return False


def _resolve_taxi_path(csv_path: Optional[str]) -> Optional[str]:
    """Pick first existing local taxi file from env or common Downloads names."""
    explicit: List[str] = []
    if csv_path:
        explicit.append(os.path.expanduser(csv_path))
    env = os.environ.get("PROBES_TAXI_CSV")
    if env:
        explicit.append(os.path.expanduser(env))
    for path in explicit:
        if path and os.path.isfile(path):
            return path

    home = os.path.expanduser("~/Downloads")
    csv_candidates = [
        os.path.join(home, "yellow_tripdata_2022-01.csv"),
    ]
    parquet_candidates = [
        os.path.join(home, "yellow_tripdata_2022-01.parquet"),
        os.path.join(home, "yellow_tripdata_2022-01 (1).parquet"),
    ]
    # Prefer CSV when parquet engine is missing (common in fresh Jupyter kernels).
    order = (
        csv_candidates + parquet_candidates
        if not _parquet_engine_available()
        else parquet_candidates + csv_candidates
    )
    for path in order:
        if os.path.isfile(path):
            return path
    return csv_path or env


def subsample_rows_for_train_size(
    X: np.ndarray,
    y: np.ndarray,
    n_train: int,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Subsample (X, y) so a subsequent train/test split yields ~n_train training rows.

    Used when evaluate_config applies its own 80/20 split on the returned table.
    """
    if test_size <= 0 or test_size >= 1:
        raise ValueError(f"test_size must be in (0, 1), got {test_size}")
    n_train = int(n_train)
    n_target = int(np.ceil(n_train / (1.0 - test_size)))
    if len(y) <= n_target:
        return X, y
    rng = np.random.RandomState(random_state)
    idx = rng.choice(len(y), size=n_target, replace=False)
    return X[idx], y[idx]


def load_nyc_taxi(
    n_max: Optional[int] = 100_000,
    n_train: Optional[int] = None,
    test_size: float = 0.2,
    csv_path: Optional[str] = None,
    random_state: int = 0,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    csv_path = _resolve_taxi_path(csv_path)
    url = os.environ.get(
        "PROBES_TAXI_URL",
        "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2022-01.parquet",
    )
    cols = [
        "trip_distance", "passenger_count", "fare_amount",
        "extra", "mta_tax", "tip_amount", "tolls_amount",
        "improvement_surcharge", "total_amount",
    ]
    if csv_path and os.path.isfile(csv_path):
        if csv_path.endswith(".parquet"):
            if not _parquet_engine_available():
                csv_alt = os.path.splitext(csv_path)[0] + ".csv"
                if os.path.isfile(csv_alt):
                    print(f"  Taxi: pyarrow missing — using CSV fallback {csv_alt}", flush=True)
                    df = pd.read_csv(csv_alt, usecols=lambda c: c in cols)
                else:
                    _require_parquet_engine()
                    df = pd.read_parquet(csv_path)
            else:
                df = pd.read_parquet(csv_path)
        else:
            df = pd.read_csv(csv_path)
    else:
        _require_parquet_engine()
        df = pd.read_parquet(url, columns=cols)

    use = [c for c in cols if c in df.columns]
    df = df[use].replace([np.inf, -np.inf], np.nan).dropna()
    # Keep standard paid trips (stabilises original-scale baselines)
    if "total_amount" in df.columns:
        df = df[(df["total_amount"] > 0) & (df["total_amount"] < 500)]
    if n_train is not None:
        n_max = int(np.ceil(int(n_train) / (1.0 - test_size)))
    if n_max is not None and len(df) > n_max:
        df = df.sample(n=n_max, random_state=random_state)
    y = df["total_amount"].to_numpy(float)
    pred_cols = [c for c in use if c != "total_amount"]
    X = df[pred_cols].to_numpy(float)
    if n_train is not None:
        print(
            f"  Taxi: capped for ~{n_train:,} train after {1-test_size:.0%}/{test_size:.0%} split "
            f"(n={len(y):,})",
            flush=True,
        )
    return X, y, pred_cols


def _subsample_xy(
    X: np.ndarray,
    y: np.ndarray,
    n_train: Optional[int],
    test_size: float,
    random_state: int,
    label: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Optional row cap so ~n_train rows land in the train fold after an 80/20 split."""
    if n_train is None:
        return X, y
    if test_size <= 0 or test_size >= 1:
        raise ValueError(f"test_size must be in (0, 1), got {test_size}")
    n_target = int(np.ceil(int(n_train) / (1.0 - test_size)))
    if len(y) <= n_target:
        return X, y
    rng = np.random.RandomState(random_state)
    idx = rng.choice(len(y), size=n_target, replace=False)
    print(
        f"  {label}: subsampled to {n_target:,} rows "
        f"(~{n_train:,} train after {1-test_size:.0%}/{test_size:.0%} split)",
        flush=True,
    )
    return X[idx], y[idx]


_BUZZ_LOCAL_NAMES = ("buzz.csv", "BuzzDataset_buzz.csv")
_BUZZ_UCI_URLS = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00237/BuzzDataset/buzz.csv",
    "https://archive.ics.uci.edu/static/public/237/data.csv",
)
_BUZZ_OPENML_ID = 37466


def load_buzz_social_media(
    csv_path: Optional[str] = None,
    n_train: Optional[int] = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    UCI Buzz in Social Media (237) — 583,250 × 77 numeric predictors.

    Target: discussion-volume fraction for the entity (last column). Optional
    ``n_train`` subsamples rows before the notebook's train/test split.
    """
    path = _resolve_local_csv(csv_path, "PROBES_BUZZ_CSV", _BUZZ_LOCAL_NAMES)
    df: Optional[pd.DataFrame] = None
    if path:
        df = pd.read_csv(path, header=None)
        print(f"  Buzz: loaded local file {path}", flush=True)
    if df is None:
        try:
            df = _fetch_remote_csv(_BUZZ_UCI_URLS)
            print("  Buzz: loaded from UCI URL", flush=True)
        except Exception as uci_err:
            try:
                from sklearn.datasets import fetch_openml

                bunch = fetch_openml(
                    data_id=_BUZZ_OPENML_ID, as_frame=True, parser="auto",
                )
                df = bunch.frame.copy()
                print(f"  Buzz: loaded via OpenML {_BUZZ_OPENML_ID}", flush=True)
            except Exception as oml_err:
                raise RuntimeError(
                    "Could not load Buzz in Social Media.\n"
                    f"  UCI: {uci_err}\n"
                    f"  OpenML: {oml_err}\n"
                    "Place buzz.csv in ~/Downloads or set PROBES_BUZZ_CSV."
                ) from oml_err

    if df.shape[1] < 28:
        raise RuntimeError(f"Buzz: expected ≥28 columns, got {df.shape[1]}")

    df = df.apply(pd.to_numeric, errors="coerce").dropna(axis=0)
    y = df.iloc[:, -1].to_numpy(float)
    X = df.iloc[:, :-1].to_numpy(float)
    names = [f"f{i}" for i in range(X.shape[1])]

    if len(y) < 100_000:
        raise RuntimeError(f"Buzz: need ≥100,000 rows, got {len(y):,}")
    if X.shape[1] <= 25:
        raise RuntimeError(f"Buzz: need >25 features, got {X.shape[1]}")

    X, y = _subsample_xy(X, y, n_train, test_size, random_state, "Buzz")
    return X, y, names


_COVERTYPE_FEATURE_NAMES = [
    "Elevation",
    "Aspect",
    "Slope",
    "Horizontal_Distance_To_Hydrology",
    "Vertical_Distance_To_Hydrology",
    "Horizontal_Distance_To_Roadways",
    "Hillshade_9am",
    "Hillshade_Noon",
    "Hillshade_3pm",
    "Horizontal_Distance_To_Fire_Points",
    *(f"Wilderness_Area_{i}" for i in range(1, 5)),
    *(f"Soil_Type_{i}" for i in range(1, 41)),
]
_COVERTYPE_LOCAL_NAMES = ("covtype.data.gz", "covtype.data", "covtype.csv")
_COVERTYPE_UCI_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/covtype/covtype.data.gz"
_COVERTYPE_OPENML_ID = 7592


def _covertype_elevation_from_matrix(
    raw: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """UCI/sklearn matrix → (X, y, names) with elevation as regression target."""
    mat = np.asarray(raw, float)
    if mat.shape[1] == 55:
        mat = mat[:, :-1]  # drop Cover_Type classification label
    if mat.shape[1] != 54:
        raise RuntimeError(
            f"Covertype: expected 54 or 55 columns, got {mat.shape[1]}"
        )
    y = mat[:, 0].copy()
    X = mat[:, 1:].copy()
    names = list(_COVERTYPE_FEATURE_NAMES[1:])
    return X, y, names


def _read_covertype_file(path: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    import gzip

    if path.endswith(".gz"):
        with gzip.open(path, "rt") as fh:
            raw = pd.read_csv(fh, header=None).to_numpy(float)
    else:
        raw = pd.read_csv(path, header=None).to_numpy(float)
    return _covertype_elevation_from_matrix(raw)


def _load_covertype_from_openml() -> Tuple[np.ndarray, np.ndarray, List[str]]:
    from sklearn.datasets import fetch_openml

    bunch = fetch_openml(data_id=_COVERTYPE_OPENML_ID, as_frame=True, parser="auto")
    df = bunch.frame.copy()
    if "Elevation" not in df.columns:
        raise RuntimeError("OpenML Covertype: Elevation column missing")
    y = df["Elevation"].to_numpy(float)
    X = df.drop(columns=["Elevation", "Cover_Type"], errors="ignore")
    X = X.select_dtypes(include=[np.number]).to_numpy(float)
    names = [str(c) for c in df.drop(columns=["Elevation", "Cover_Type"], errors="ignore").select_dtypes(include=[np.number]).columns]
    if X.shape[1] <= 25:
        raise RuntimeError(f"OpenML Covertype: need >25 features, got {X.shape[1]}")
    return X, y, names


def _load_covertype_from_uci_url() -> Tuple[np.ndarray, np.ndarray, List[str]]:
    import gzip
    import io

    with _msd_urlopen(_COVERTYPE_UCI_URL) as resp:
        payload = resp.read()
    with gzip.GzipFile(fileobj=io.BytesIO(payload)) as gz:
        raw = pd.read_csv(gz, header=None).to_numpy(float)
    return _covertype_elevation_from_matrix(raw)


def load_covertype_elevation(
    csv_path: Optional[str] = None,
    n_train: Optional[int] = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Covertype elevation regression — 581,012 × 53 terrain features.

    Predict ``Elevation`` (m) from aspect, slope, hillshade, soil/wilderness
    indicators. Loads from (in order): local ``covtype.data.gz``, sklearn cache,
    OpenML, UCI mirror, then sklearn download.

    Set ``PROBES_COVTYPE_CSV`` or pass ``csv_path`` for offline use.
    """
    path = _resolve_local_csv(csv_path, "PROBES_COVTYPE_CSV", _COVERTYPE_LOCAL_NAMES)
    errors: List[str] = []
    X: Optional[np.ndarray] = None
    y: Optional[np.ndarray] = None
    names: Optional[List[str]] = None

    if path:
        try:
            X, y, names = _read_covertype_file(path)
            print(f"  Covertype: loaded local file {path}", flush=True)
        except Exception as exc:
            errors.append(f"local ({path}): {exc}")

    if X is None:
        try:
            from sklearn.datasets import fetch_covtype

            data = fetch_covtype(download_if_missing=False)
            y = np.asarray(data.data[:, 0], float)
            X = np.asarray(data.data[:, 1:], float)
            names = list(_COVERTYPE_FEATURE_NAMES[1:])
            print("  Covertype: loaded from sklearn cache", flush=True)
        except Exception as exc:
            errors.append(f"sklearn cache: {exc}")

    if X is None:
        for label, loader in (
            ("OpenML", _load_covertype_from_openml),
            ("UCI", _load_covertype_from_uci_url),
        ):
            try:
                print(f"  Covertype: trying {label} …", flush=True)
                X, y, names = loader()
                print(f"  Covertype: loaded via {label}  n={len(y):,}", flush=True)
                break
            except Exception as exc:
                errors.append(f"{label}: {exc}")

    if X is None:
        try:
            from sklearn.datasets import fetch_covtype

            data = fetch_covtype()
            y = data.data[:, 0].copy()
            X = data.data[:, 1:].copy()
            names = list(_COVERTYPE_FEATURE_NAMES[1:])
            print("  Covertype: downloaded via sklearn", flush=True)
        except Exception as exc:
            errors.append(f"sklearn download: {exc}")
            raise RuntimeError(
                "Could not load Covertype.\n\n"
                "Manual download (recommended if automated fetch is blocked):\n"
                "  curl -L -o ~/Downloads/covtype.data.gz \\\n"
                "    'https://archive.ics.uci.edu/ml/machine-learning-databases/covtype/covtype.data.gz'\n\n"
                "Then set PROBES_COVTYPE_CSV=~/Downloads/covtype.data.gz\n\n"
                + "\n".join(errors)
            ) from exc

    if len(y) < 100_000:
        raise RuntimeError(f"Covertype: need ≥100,000 rows, got {len(y):,}")
    if X.shape[1] <= 25:
        raise RuntimeError(f"Covertype: need >25 features, got {X.shape[1]}")

    print(
        f"  Covertype: {len(y):,} rows × {X.shape[1]} features (target=Elevation)",
        flush=True,
    )
    X, y = _subsample_xy(X, y, n_train, test_size, random_state, "Covertype")
    return X, y, names
