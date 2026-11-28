from collections import Counter
from itertools import combinations
import numpy as np

def exact_moments(features, response):
    count, dimension = features.shape
    gram = np.empty((dimension + 1, dimension + 1))
    gram[0, 0] = count
    gram[0, 1:] = gram[1:, 0] = features.sum(axis=0)
    gram[1:, 1:] = features.T @ features
    cross = np.r_[response.sum(), features.T @ response]
    return gram, cross


def tensor_noise_moments(noise, dimension):
    first, second = np.asarray(noise).reshape(2, *([3] * dimension))
    joint = first + second
    gram = np.empty((dimension + 1, dimension + 1))
    cross = np.empty(dimension + 1)
    gram[0, 0], cross[0] = joint.sum(), first.sum()
    weights = np.array([0., .5, 1.])
    for coordinate in range(dimension):
        other_axes = tuple(index for index in range(dimension) if index != coordinate)
        marginal = joint.sum(axis=other_axes) if other_axes else joint
        gram[0, coordinate + 1] = gram[coordinate + 1, 0] = marginal @ weights
        gram[coordinate + 1, coordinate + 1] = marginal[2]
        response_marginal = first.sum(axis=other_axes) if other_axes else first
        cross[coordinate + 1] = response_marginal @ weights
        for partner in range(coordinate + 1, dimension):
            remaining = tuple(index for index in range(dimension) if index not in (coordinate, partner))
            pair_marginal = joint.sum(axis=remaining) if remaining else joint
            gram[coordinate + 1, partner + 1] = gram[partner + 1, coordinate + 1] = weights @ pair_marginal @ weights
    return gram, cross


def steiner_noise_moments(noise, dimension, blocks, diagonal):
    gram = np.zeros((dimension + 1, dimension + 1))
    cross = np.zeros(dimension + 1)
    counts = Counter(point for block in blocks for point in block)
    first_moments = np.zeros(dimension + 1)
    offset = 0
    for block in blocks:
        width = len(block)
        size = 2 ** width
        values = noise[offset:offset + size]
        bits = ((np.arange(size)[:, None] >> np.arange(width - 1, -1, -1)) & 1).astype(bool)
        for position, coordinate in enumerate(block):
            first_moments[coordinate] += values[bits[:, position]].sum() / counts[coordinate]
        for first_pos, second_pos in combinations(range(width), 2):
            first_coord, second_coord = sorted((block[first_pos], block[second_pos]))
            value = values[bits[:, first_pos] & bits[:, second_pos]].sum()
            if second_coord == dimension:
                cross[first_coord + 1] = value
            else:
                gram[first_coord + 1, second_coord + 1] = gram[second_coord + 1, first_coord + 1] = value
        offset += size
    gram[0, 1:] = gram[1:, 0] = first_moments[:dimension]
    cross[0] = first_moments[dimension]
    for group in diagonal:
        width = len(group)
        size = 2 ** width
        values = noise[offset:offset + size]
        bits = ((np.arange(size)[:, None] >> np.arange(width - 1, -1, -1)) & 1).astype(bool)
        gram[0, 0] += values.sum() / len(diagonal)
        for position, coordinate in enumerate(group):
            gram[coordinate + 1, coordinate + 1] = values[bits[:, position]].sum()
        offset += size
    assert offset == len(noise)
    return gram, cross


def stabilized_solve(gram, cross, ridge):
    shift = ridge + max(0., -float(np.linalg.eigvalsh(gram)[0]))
    return np.linalg.solve(gram + shift * np.eye(len(cross)), cross)
