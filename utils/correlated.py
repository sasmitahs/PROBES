"""Original correlated benchmark generator, preserving its matrix orientation."""
from typing import List, Tuple
import numpy as np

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
