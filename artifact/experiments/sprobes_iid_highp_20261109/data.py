"""Matched high-dimensional iid inputs for the three PoPETs sample sizes."""

from pathlib import Path
import sys

import numpy as np

BASELINE = Path(__file__).resolve().parents[1] / 'probes_baseline_replication_20261103'
sys.path.insert(0, str(BASELINE / 'supplied' / 'PROBES'))

from experiments.synthetic_common import _cell_seed
from utils.synthetic import generate_iid_linear, split_train_test


def prepared(dimension, multiplier, repeat):
    if dimension not in (6, 8, 12, 15, 20, 24) or multiplier not in (2000, 5000, 10000):
        raise ValueError('Unregistered iid setting')
    if not 0 <= repeat < 100:
        raise ValueError('Unregistered repeat')
    total = dimension * multiplier
    seed = _cell_seed(42, dimension, multiplier, repeat)
    features, target, _ = generate_iid_linear(total, dimension, seed=seed)
    train, response, test, truth = split_train_test(features, target)
    if (len(train), len(test)) != (4 * total // 5, total // 5):
        raise ValueError('Unexpected train/test split')
    if not (np.isfinite(features).all() and np.isfinite(target).all()
            and features.min() >= 0 and features.max() <= 1
            and target.min() >= 0 and target.max() <= 1):
        raise ValueError('Synthetic data outside the unit cube')
    return (np.column_stack((np.ones(len(train)), train)), response,
            np.column_stack((np.ones(len(test)), test)), truth, seed)