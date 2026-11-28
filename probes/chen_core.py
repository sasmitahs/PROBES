"""Explicit instantiation of Algorithms 4--5, arXiv:2502.13115v2."""

from dataclasses import asdict, dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Settings:
    samples: int = 24000
    dimension: int = 4
    bound: float = 2.0
    alpha: float = 1.0
    beta: float = 1.0 / (24000 ** 2)
    confidence_delta: float = 0.05
    epochs: int = 4
    gamma_constant: float = 1.0

    @property
    def regularization(self):
        return 1.0 / math.sqrt(self.samples)

    @property
    def gamma(self):
        logarithm = math.log(self.epochs / self.confidence_delta)
        scale = channel_sigma(self.alpha, self.beta)
        return (self.gamma_constant * self.bound * self.epochs
                * (scale * math.sqrt(self.dimension + logarithm) + logarithm)
                / (self.samples * self.regularization))

    def record(self):
        return dict(asdict(self), regularization=self.regularization,
                    gamma=self.gamma, spectral_sigma=channel_sigma(self.alpha, self.beta))


def channel_sigma(alpha, beta):
    if not (0 < alpha <= 1 and 0 < beta <= 1):
        raise ValueError("Gaussian channel requires alpha,beta in (0,1]")
    return 4.0 * math.sqrt(math.log(2.5 / beta)) / alpha


def positive_sqrt(matrix):
    symmetric = (matrix + matrix.T) / 2.0
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    if not np.isfinite(eigenvalues).all() or eigenvalues.min() <= 0:
        raise ValueError("Non-positive matrix: no clipping or restart substituted")
    return (eigenvectors * np.sqrt(eigenvalues)) @ eigenvectors.T


def symmetric_noise(generator, dimension, scale):
    upper = np.zeros((dimension, dimension))
    indices = np.triu_indices(dimension)
    upper[indices] = generator.normal(0.0, scale, len(indices[0]))
    return upper + upper.T - np.diag(np.diag(upper))


def spectral_step(design, weight, gamma, regularization, noise):
    root = positive_sqrt(weight)
    denominators = 1.0 + gamma * np.linalg.norm(design @ weight, axis=1)
    transformed = design @ root
    moment = transformed.T @ (transformed / denominators[:, None]) / len(design)
    private_moment = moment + noise
    update = root @ private_moment @ root + regularization * weight
    positive_sqrt(update)
    next_weight = positive_sqrt(weight @ np.linalg.solve(update, weight))
    return next_weight, moment, update


def regression_moments(design, response, weight, gamma):
    weighted = design @ weight
    weighted = weighted / (1.0 + gamma * np.linalg.norm(weighted, axis=1))[:, None]
    return weighted.T @ response / len(design), weighted.T @ design / len(design)


def fit(design, response, generator, settings, composed=True):
    design = np.asarray(design, dtype=np.float64)
    response = np.asarray(response, dtype=np.float64)
    if design.shape != (settings.samples, settings.dimension) or response.shape != (settings.samples,):
        raise ValueError("Input shape differs from fixed settings")
    if (not np.isfinite(design).all() or not np.isfinite(response).all()
            or np.max(np.linalg.norm(design, axis=1)) > settings.bound + 1e-12
            or np.max(np.abs(response)) > 1):
        raise ValueError("Inputs violate the public bounded domain")
    half = settings.samples // 2
    if settings.samples % 2 or half % settings.epochs:
        raise ValueError("This instantiation uses exact equal disjoint splits")
    batch = half // settings.epochs
    gamma = settings.gamma
    regularization = settings.regularization
    weight = np.eye(settings.dimension)
    spectral_sd = channel_sigma(settings.alpha, settings.beta) * settings.bound / (gamma * batch)
    steps = []
    for epoch in range(settings.epochs):
        noise = symmetric_noise(generator, settings.dimension, spectral_sd)
        selected = design[epoch * batch:(epoch + 1) * batch]
        previous = weight
        weight, moment, update = spectral_step(selected, previous, gamma, regularization, noise)
        steps.append({"epoch": epoch, "noise": noise.tolist(),
                      "weight_before": previous.tolist(), "moment": moment.tolist(),
                      "update": update.tolist(), "weight_after": weight.tolist()})
    vector, matrix = regression_moments(design[half:], response[half:], weight, gamma)
    release_alpha = settings.alpha / 2.0 if composed else settings.alpha
    regression_sigma = channel_sigma(release_alpha, settings.beta)
    vector_sd = regression_sigma * 2.0 / (gamma * settings.samples)
    matrix_sd = regression_sigma * 2.0 * settings.bound / (gamma * settings.samples)
    vector_noise = generator.normal(0.0, vector_sd, settings.dimension)
    matrix_noise = generator.normal(0.0, matrix_sd, (settings.dimension, settings.dimension))
    system = matrix + matrix_noise + regularization * np.eye(settings.dimension)
    coefficients = np.linalg.solve(system, vector + vector_noise)
    if not np.isfinite(coefficients).all():
        raise ValueError("Nonfinite coefficients")
    return coefficients, {"steps": steps, "weight": weight.tolist(),
                          "vector": vector.tolist(), "matrix": matrix.tolist(),
                          "vector_noise": vector_noise.tolist(), "matrix_noise": matrix_noise.tolist(),
                          "spectral_sd": spectral_sd, "vector_sd": vector_sd,
                          "matrix_sd": matrix_sd, "system_condition": float(np.linalg.cond(system))}