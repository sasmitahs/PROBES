"""Sufficient-statistic evaluation of the supplied stabilized S-PROBES model."""

from collections import Counter
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
SUPPLIED = ROOT.parent / 'probes_baseline_replication_20261103/supplied/PROBES'
sys.path.insert(0, str(SUPPLIED))
from probes.sprobes import build_sprobes_models


def validate_design(model):
    coverage = Counter(pair for block in model.steiner_blocks
                       for pair in combinations(sorted(block), 2))
    expected = Counter({pair: 1 for pair in combinations(range(model.p + 1), 2)})
    if coverage != expected:
        raise ValueError('Supplied design does not cover every pair exactly once')
    if Counter(index for block in model.diag_blocks for index in block) != Counter(range(model.p)):
        raise ValueError('Diagonal blocks do not partition predictors')
    return dict(p=model.p, block_size=model.k_s, blocks=model.steiner_blocks,
                diagonal_blocks=model.diag_blocks, M=model.M, cells=model.N)


def recovered(model, design, response, epsilon, seed, moments=None):
    noise = np.random.RandomState(seed).laplace(0., model.M / epsilon, model.N)
    gram_noise, cross_noise = model.gram_from_cells(noise)
    exact_gram, exact_cross = (design.T @ design, design.T @ response) if moments is None else moments
    gram = exact_gram + gram_noise
    cross = exact_cross + cross_noise
    return noise, gram, cross, model.ridge_solve(gram, cross, epsilon)