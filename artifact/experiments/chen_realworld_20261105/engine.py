"""Chen matrix equations with explicit partitions and checked Gaussian scales."""

import math
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq
from scipy.special import log_ndtr

PARENT = Path(__file__).resolve().parents[1] / 'chen_information_weighted_p3_20261104'
sys.path.insert(0, str(PARENT))
import algorithm as original

RULES = ('appendix_c1', 'theorem_leading')


def gaussian_delta(epsilon, sigma):
    mu = math.sqrt(8) / sigma
    log_first = float(log_ndtr(mu/2 - epsilon/mu))
    log_second = epsilon + float(log_ndtr(-mu/2 - epsilon/mu))
    return math.exp(log_first) * (-math.expm1(min(0.0, log_second-log_first)))


def calibrated_sigma(epsilon, beta):
    if epsilon <= 0 or not 0 < beta <= 1:
        raise ValueError('Invalid privacy parameters')
    printed = 4*math.sqrt(math.log(2.5/beta))/epsilon
    if gaussian_delta(epsilon, printed) <= beta/2:
        return printed, False
    upper = printed
    while gaussian_delta(epsilon, upper) > beta/2:
        upper *= 2
    required = brentq(lambda sigma: gaussian_delta(epsilon, sigma)-beta/2,
                      printed, upper, xtol=1e-14)
    return required*(1+1e-12), True


def configuration(samples, features, epsilon, rule):
    if rule not in RULES or samples < 8:
        raise ValueError('Invalid rule or sample count')
    dimension = features+1
    beta = min(1e-6, 1/samples**2)
    sigma, corrected = calibrated_sigma(epsilon, beta)
    bound = math.sqrt(dimension)
    regularization = 1/math.sqrt(samples)
    confidence = .05
    epochs = 4
    logarithm = math.log(epochs/confidence)
    if rule == 'appendix_c1':
        gamma = bound*epochs*(sigma*math.sqrt(dimension+logarithm)+logarithm)/(samples*regularization)
    else:
        gamma = bound*sigma*(math.sqrt(dimension)+math.log(1/confidence))/samples
    half = samples//2
    return dict(samples=samples, features=features, dimension=dimension, epsilon=epsilon,
                beta=beta, sigma=sigma, analytic_extension=corrected, bound=bound,
                regularization=regularization, confidence_delta=confidence, epochs=epochs,
                rule=rule, gamma=gamma, first_half=half, spectral_batch=half//epochs,
                regression_samples=samples-half, unused_first_half=half % epochs)


def fit(design, target, seed, config):
    dimension = config['dimension']
    if design.shape != (config['samples'], dimension) or target.shape != (config['samples'],):
        raise ValueError('Unexpected design shape')
    if (not np.isfinite(design).all() or not np.isfinite(target).all()
            or np.max(np.linalg.norm(design, axis=1)) > config['bound']+1e-12
            or np.max(np.abs(target)) > 1+1e-12):
        raise ValueError('Public normalized domain violated')
    generator = np.random.default_rng(seed)
    weight = np.eye(dimension)
    gamma = config['gamma']
    batch = config['spectral_batch']
    spectral_sd = config['sigma']*config['bound']/(gamma*batch)
    steps = []
    for epoch in range(config['epochs']):
        noise = original.symmetric_noise(generator, dimension, spectral_sd)
        selected = design[epoch*batch:(epoch+1)*batch]
        previous = weight
        root = original.positive_sqrt(previous)
        transformed = selected @ root
        denominator = 1+gamma*np.linalg.norm(selected @ previous, axis=1)
        moment = transformed.T @ (transformed/denominator[:, None])/batch
        update = root @ (moment+noise) @ root + config['regularization']*previous
        step = dict(epoch=epoch, noise=noise.tolist(), weight_before=previous.tolist(),
                    moment=moment.tolist(), update=update.tolist(),
                    eigenvalues=np.linalg.eigvalsh((update+update.T)/2).tolist())
        steps.append(step)
        try:
            original.positive_sqrt(update)
            weight = original.positive_sqrt(previous @ np.linalg.solve(update, previous))
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
            return dict(status='failure', coefficients=None, error=f'{type(error).__name__}: {error}',
                        failure_stage=f'spectral_{epoch}', steps=steps, spectral_sd=spectral_sd)
        step['weight_after'] = weight.tolist()
    vector, matrix = original.regression_moments(design[config['first_half']:],
                                                target[config['first_half']:], weight, gamma)
    vector_sd = config['sigma']/(gamma*config['regression_samples'])
    matrix_sd = vector_sd*config['bound']
    vector_noise = generator.normal(0, vector_sd, dimension)
    matrix_noise = generator.normal(0, matrix_sd, (dimension, dimension))
    result = dict(steps=steps, spectral_sd=spectral_sd, weight=weight.tolist(),
                  vector=vector.tolist(), matrix=matrix.tolist(),
                  vector_sd=vector_sd, matrix_sd=matrix_sd,
                  vector_noise=vector_noise.tolist(), matrix_noise=matrix_noise.tolist())
    try:
        coefficients = np.linalg.solve(matrix+matrix_noise+config['regularization']*np.eye(dimension),
                                       vector+vector_noise)
        if not np.isfinite(coefficients).all():
            raise ValueError('Nonfinite coefficients')
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
        result.update(status='failure', coefficients=None, error=f'{type(error).__name__}: {error}',
                      failure_stage='regression')
        return result
    result.update(status='success', coefficients=coefficients.tolist())
    return result