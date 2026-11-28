from itertools import combinations, product
from math import ceil, comb

import numpy as np
from scipy import sparse


def steiner_design(p):
    if p == 6:
        blocks = [(0, 1, 3), (1, 2, 4), (2, 3, 5), (3, 4, 6),
                  (0, 4, 5), (1, 5, 6), (0, 2, 6)]
    elif p == 12:
        blocks = sorted({tuple(sorted((point + shift) % 13 for point in base))
                         for base in ((0, 1, 4), (0, 2, 7))
                         for shift in range(13)})
    elif p in (8, 24):
        order = 3 if p == 8 else 5
        blocks = [tuple(order * fixed + second for second in range(order))
                  for fixed in range(order)]
        blocks += [tuple(sorted(order * first + (slope * first + offset) % order
                                for first in range(order)))
                   for slope in range(order) for offset in range(order)]
    else:
        raise ValueError('Implemented Steiner dimensions are 6, 8, 12, 24')
    return blocks


def validate_data(features, response):
    features = np.asarray(features, dtype=np.float64)
    response = np.asarray(response, dtype=np.float64)
    if features.ndim != 2 or response.shape != (features.shape[0],):
        raise ValueError('Expected an n by p matrix and an n-vector')
    if not np.isfinite(features).all() or not np.isfinite(response).all():
        raise ValueError('Inputs must be finite')
    if np.any((features < 0) | (features > 1)) or np.any((response < 0) | (response > 1)):
        raise ValueError('All feature and response values must lie in [0,1]')
    return features, response


class SteinerRelease:
    def __init__(self, p, blocks=None, diagonal_size=2):
        self.p = p
        self.blocks = steiner_design(p) if blocks is None else list(blocks)
        if not isinstance(diagonal_size, int) or not 1 <= diagonal_size <= 4:
            raise ValueError('Diagonal block size must be an integer from 1 to 4')
        pairs = {}
        sizes = {len(block) for block in self.blocks}
        if len(sizes) != 1 or next(iter(sizes)) not in (3, 4, 5):
            raise ValueError('Steiner blocks must have a common size in {3,4,5}')
        for index, block in enumerate(self.blocks):
            if len(set(block)) != len(block) or any(point < 0 or point > p for point in block):
                raise ValueError('Invalid block point')
            for pair in combinations(sorted(block), 2):
                if pair in pairs:
                    raise ValueError('Each pair must occur exactly once')
                pairs[pair] = index
        if set(pairs) != set(combinations(range(p + 1), 2)):
            raise ValueError('Steiner design is missing a pair')
        self.diagonal_blocks = [tuple(range(start, min(start + diagonal_size, p)))
                                for start in range(0, p, diagonal_size)]
        self.all_blocks = self.blocks + self.diagonal_blocks
        self.offsets = np.cumsum([0] + [2 ** len(block) for block in self.all_blocks])
        self.cells = int(self.offsets[-1])
        self.mass = len(self.all_blocks)
        self.dimension = p + 1
        gram = sparse.lil_matrix((self.dimension ** 2, self.cells), dtype=np.float64)
        cross = sparse.lil_matrix((self.dimension, self.cells), dtype=np.float64)
        occurrences = [[index for index, block in enumerate(self.blocks) if point in block]
                       for point in range(p + 1)]

        def indices(block_index, selected):
            block = self.all_blocks[block_index]
            positions = [block.index(point) for point in selected]
            return [int(self.offsets[block_index]) + cell for cell in range(2 ** len(block))
                    if all((cell >> (len(block) - 1 - position)) & 1 for position in positions)]

        for block_index in range(len(self.blocks), len(self.all_blocks)):
            gram[0, self.offsets[block_index]:self.offsets[block_index + 1]] = 1 / len(self.diagonal_blocks)
            for point in self.all_blocks[block_index]:
                gram[(point + 1) * self.dimension + point + 1, indices(block_index, [point])] = 1
        for point in range(p + 1):
            for block_index in occurrences[point]:
                selected = indices(block_index, [point])
                if point == p:
                    cross[0, selected] = 1 / len(occurrences[point])
                else:
                    gram[point + 1, selected] = 1 / len(occurrences[point])
                    gram[(point + 1) * self.dimension, selected] = 1 / len(occurrences[point])
        for (first, second), block_index in pairs.items():
            selected = indices(block_index, [first, second])
            if second == p:
                cross[first + 1, selected] = 1
            else:
                gram[(first + 1) * self.dimension + second + 1, selected] = 1
                gram[(second + 1) * self.dimension + first + 1, selected] = 1
        self.gram_map = gram.tocsr()
        self.cross_map = cross.tocsr()

    def encode(self, features, response, chunk_size=4096):
        features, response = validate_data(features, response)
        if features.shape[1] != self.p:
            raise ValueError('Wrong number of features')
        result = np.zeros(self.cells)
        values = np.column_stack((features, response))
        for start in range(0, len(response), chunk_size):
            chunk = values[start:start + chunk_size]
            for block_index, block in enumerate(self.all_blocks):
                selected = chunk[:, block]
                if block_index >= len(self.blocks):
                    selected = selected ** 2
                cell_values = np.ones((len(chunk), 1))
                for position in range(len(block)):
                    coordinate = selected[:, position:position + 1]
                    cell_values = np.stack((cell_values * (1 - coordinate),
                                            cell_values * coordinate), axis=2).reshape(len(chunk), -1)
                result[self.offsets[block_index]:self.offsets[block_index + 1]] += cell_values.sum(axis=0)
        return result

    def recover(self, cells):
        return ((self.gram_map @ cells).reshape(self.dimension, self.dimension),
                self.cross_map @ cells)

    def scale(self, epsilon, adjacency='add_remove'):
        if not np.isfinite(epsilon) or epsilon <= 0:
            raise ValueError('epsilon must be finite and positive')
        if adjacency not in ('add_remove', 'replace_one'):
            raise ValueError('Unknown adjacency')
        return self.mass * (2 if adjacency == 'replace_one' else 1) / epsilon

    def release(self, cells, epsilon, rng, adjacency='add_remove'):
        return cells + rng.laplace(scale=self.scale(epsilon, adjacency), size=self.cells)

    def rho(self, epsilon):
        return max(2 ** (len(block) / 2) for block in self.diagonal_blocks) * self.scale(epsilon)

    def covariance(self, epsilon):
        workload = sparse.vstack((self.gram_map, self.cross_map)).tocsr()
        return (2 * self.scale(epsilon) ** 2 * (workload @ workload.T)).toarray()

    def variance_summary(self, epsilon):
        block_size = len(self.blocks[0])
        replication = self.p // (block_size - 1)
        scale = self.scale(epsilon)
        return {'p': self.p, 'steiner_blocks': len(self.blocks),
                'diagonal_blocks': len(self.diagonal_blocks), 'mass': self.mass,
                'cells': self.cells, 'pair_variance': 2 ** (block_size - 1) * scale ** 2,
                'first_variance': 2 ** block_size * scale ** 2 / replication,
                'square_variance_max': max(2 ** len(block) for block in self.diagonal_blocks) * scale ** 2,
                'count_variance': 2 * scale ** 2 * sum(2 ** len(block) for block in self.diagonal_blocks)
                                  / len(self.diagonal_blocks) ** 2}


class TensorRelease:
    def __init__(self, p, max_cells=200000):
        self.p = p
        self.cells = 2 * 3 ** p
        if self.cells > max_cells:
            raise ValueError(f'Full tensor needs {self.cells} cells; declared limit is {max_cells}')
        self.dimension = p + 1
        multi_indices = np.array(list(product(range(3), repeat=p)), dtype=int)
        self.multi_indices = multi_indices
        weights = np.array([0., .5, 1.])[multi_indices]
        square_weights = (multi_indices == 2).astype(float)
        gram = np.ones((self.dimension, self.dimension, len(multi_indices)))
        for first in range(p):
            gram[0, first + 1] = gram[first + 1, 0] = weights[:, first]
            gram[first + 1, first + 1] = square_weights[:, first]
            for second in range(first):
                gram[first + 1, second + 1] = gram[second + 1, first + 1] = weights[:, first] * weights[:, second]
        self.gram_map = np.repeat(gram.reshape(self.dimension ** 2, -1), 2, axis=1)
        cross = np.vstack((np.ones(len(multi_indices)), weights.T))
        self.cross_map = np.zeros((self.dimension, self.cells))
        self.cross_map[:, 1::2] = cross

    def encode(self, features, response, chunk_size=128):
        features, response = validate_data(features, response)
        if features.shape[1] != self.p:
            raise ValueError('Wrong number of features')
        result = np.zeros(self.cells)
        for start in range(0, len(response), chunk_size):
            chunk = features[start:start + chunk_size]
            cells = np.ones((len(chunk), 1))
            for position in range(self.p):
                coordinate = chunk[:, position:position + 1]
                basis = np.concatenate(((1 - coordinate) ** 2,
                                        2 * coordinate * (1 - coordinate), coordinate ** 2), axis=1)
                cells = (cells[:, :, None] * basis[:, None, :]).reshape(len(chunk), -1)
            target = response[start:start + chunk_size, None]
            result += np.stack((cells * (1 - target), cells * target), axis=2).reshape(len(chunk), -1).sum(axis=0)
        return result

    def recover(self, cells):
        return ((self.gram_map @ cells).reshape(self.dimension, self.dimension), self.cross_map @ cells)

    def release(self, cells, epsilon, rng):
        if not np.isfinite(epsilon) or epsilon <= 0:
            raise ValueError('epsilon must be finite and positive')
        return cells + rng.laplace(scale=1 / epsilon, size=self.cells)

    def rho(self, epsilon):
        return 2 * 3 ** ((self.p - 1) / 2) / epsilon


def ridge_solve(gram, cross, rho):
    if rho <= 0:
        raise ValueError('rho must be positive')
    shift = rho + max(0., -np.linalg.eigvalsh(gram)[0])
    return np.linalg.solve(gram + shift * np.eye(len(cross)), cross)


def coefficient_bound(gram, cross, gram_error, cross_error, rho):
    minimum = np.linalg.eigvalsh(gram)[0]
    theta = np.linalg.solve(gram, cross)
    shift = rho + max(0., -np.linalg.eigvalsh(gram + gram_error)[0])
    denominator = minimum + shift - np.linalg.norm(gram_error, 2)
    if denominator <= 0:
        return np.inf
    return (np.linalg.norm(cross_error - gram_error @ theta) + shift * np.linalg.norm(theta)) / denominator