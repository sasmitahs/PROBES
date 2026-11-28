#!/usr/bin/env python3
"""Run Covertype (D6) high-p benchmark with full config-level parallelism."""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_DIR = os.path.expanduser("~/Downloads")
if EVAL_DIR not in sys.path:
    sys.path.insert(0, EVAL_DIR)

import probes_realworld_eval as rw  # noqa: E402

P_GRID = [8, 15, 20]
EPS_GRID = [0.5, 1.0, 10.0]
SEED = 42


@dataclass(frozen=True)
class Job:
    p: int
    epsilon: float


def _worker(job: Job) -> tuple[pd.DataFrame, dict]:
    X = _WORKER_STATE["X"]
    y = _WORKER_STATE["y"]
    names = _WORKER_STATE["names"]
    model = _WORKER_STATE["models"][job.p]
    n_train = len(_WORKER_STATE["y_train"])
    _, mc_threads = rw.resolve_parallelism(
        n_config_jobs=_WORKER_STATE["n_jobs"],
        n_iters=_WORKER_STATE["n_iters"],
    )
    # Full Covertype train (~465k rows): skip Ada-PROBES when n·3^p is too large.
    orig_limit = rw.CELL_LIMIT
    if n_train * (3 ** job.p) > 30_000_000:
        rw.CELL_LIMIT = 0
    try:
        df, info = rw.evaluate_sprobes_config(
            X,
            y,
            names,
            job.p,
            model,
            epsilon=job.epsilon,
            n_iters=_WORKER_STATE["n_iters"],
            random_state=SEED,
            verbose=False,
            n_threads=mc_threads,
            unit_cube_baselines=True,
            X_train=_WORKER_STATE["X_train"],
            X_test=_WORKER_STATE["X_test"],
            y_train=_WORKER_STATE["y_train"],
            y_test=_WORKER_STATE["y_test"],
        )
    finally:
        rw.CELL_LIMIT = orig_limit
    df["dataset"] = "Covertype"
    df["p"] = job.p
    df["epsilon"] = job.epsilon
    df["protocol"] = "unit_cube"
    return df, info


_WORKER_STATE: dict = {}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Parallel Covertype high-p benchmark")
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--p", type=int, nargs="+", default=P_GRID)
    parser.add_argument("--eps", type=float, nargs="+", default=EPS_GRID)
    parser.add_argument(
        "--out",
        default=os.path.join(ROOT, "results", "covertype_highp.csv"),
    )
    args = parser.parse_args()

    cov_path = os.environ.get(
        "PROBES_COVTYPE_CSV",
        os.path.expanduser("~/Downloads/covtype.data.gz"),
    )
    cpus = os.cpu_count() or 4
    config_workers = int(os.environ.get("PROBES_CONFIG_WORKERS", min(3, cpus)))

    jobs = [Job(p=p, epsilon=eps) for p in args.p for eps in args.eps]
    print(
        f"Covertype: {len(jobs)} configs, {args.iters} iters, "
        f"config_workers={config_workers}",
        flush=True,
    )

    t0 = time.time()
    X, y, names = rw.load_covertype_elevation(csv_path=cov_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED,
    )
    models = rw.build_sprobes_models()

    global _WORKER_STATE
    _WORKER_STATE = {
        "X": X,
        "y": y,
        "names": names,
        "models": models,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "n_iters": args.iters,
        "n_jobs": len(jobs),
    }

    dfs: list[pd.DataFrame] = []
    for i, job in enumerate(jobs, start=1):
        print(f"[{i}/{len(jobs)}] p={job.p} eps={job.epsilon}", flush=True)
        df, info = _worker(job)
        dfs.append(df)
        partial = pd.concat(dfs, ignore_index=True)
        partial.to_csv(args.out, index=False)
        print(
            f"  elapsed={time.time() - t0:.1f}s  saved checkpoint ({len(partial)} rows)",
            flush=True,
        )

    out_df = pd.concat(dfs, ignore_index=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out_df.to_csv(args.out, index=False)
    print(f"\nSaved {args.out} ({time.time() - t0:.1f}s)", flush=True)

    pivot = out_df.pivot_table(
        index=["p", "epsilon"], columns="method", values="rmse_mean",
    )
    print(pivot.round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
