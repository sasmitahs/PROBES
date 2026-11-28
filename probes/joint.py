"""Joint bounded sufficient-statistic release under add/remove adjacency."""

import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import log_ndtr


def ss_count(dimension):
    return (dimension + 1) * (dimension + 4) // 2


def gaussian_delta(epsilon, ratio):
    first = log_ndtr(ratio / 2 - epsilon / ratio)
    second = epsilon + log_ndtr(-ratio / 2 - epsilon / ratio)
    return float(np.exp(first) * -np.expm1(min(0., second - first)))


def calibration(dimension, total, epsilon):
    count = ss_count(dimension)
    delta = 1. / total ** 2
    ratio = brentq(lambda value: gaussian_delta(epsilon, value) - delta,
                   1e-5, 100., xtol=1e-14)
    return dict(count=count, delta=delta, laplace_scale=count / epsilon,
                gaussian_sd=math.sqrt(count) / ratio,
                gaussian_ratio=ratio,
                classical_variance=2 * count * math.log(1.25 / delta) / epsilon ** 2
                if epsilon <= 1 else None)


def unpack(noise, dimension):
    size = dimension + 1
    indices = np.triu_indices(size)
    gram = np.zeros((size, size))
    gram[indices] = noise[:len(indices[0])]
    gram[(indices[1], indices[0])] = gram[indices]
    return gram, np.asarray(noise[len(indices[0]):])


def solve(gram, cross, ridge):
    shift = ridge + max(0., -float(np.linalg.eigvalsh(gram)[0]))
    return np.linalg.solve(gram + shift * np.eye(len(cross)), cross)