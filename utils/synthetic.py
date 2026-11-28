"""Original deterministic IID generation and split."""
import numpy as np
TRAIN_FRAC = 0.8

def split_train_test(
    X: np.ndarray,
    y: np.ndarray,
    train_frac: float = TRAIN_FRAC,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Sequential 80/20 train/test split.

    Matches ``exp_linear_d1.py``: first ``train_frac`` of rows for training,
    remainder held out for test MSE on ``y``.
    """
    n = len(y)
    n_train = int(train_frac * n)
    if n_train <= 0 or n_train >= n:
        raise ValueError(f"invalid split: n={n}, train_frac={train_frac}")
    return X[:n_train], y[:n_train], X[n_train:], y[n_train:]


def generate_iid_linear(
    n: int,
    p: int,
    intercept: float = 0.2,
    noise_sd: float = 0.03,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    i.i.d. Uniform features with clipped linear response in [0,1].

    Returns X, y, true_beta where true_beta = [intercept, slopes...].
    """
    rng = np.random.RandomState(seed)
    slopes = np.full(p, 0.6 / p)
    X_raw = rng.uniform(0, 1, (n, p))
    y_raw = intercept + X_raw @ slopes + noise_sd * rng.randn(n)
    X = np.clip(X_raw, 0.0, 1.0)
    y = np.clip(y_raw, 0.0, 1.0)
    return X, y, np.concatenate([[intercept], slopes])
