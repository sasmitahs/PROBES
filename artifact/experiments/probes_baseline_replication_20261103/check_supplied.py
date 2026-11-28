import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'supplied' / 'PROBES'))

from probes import ProbesCache, ProbesRelease, adassp_linear, binagg_linear
from probes import build_sprobes_models, diffprivlib_linear, ols
from probes.ada_probes import ada_probes
from utils.synthetic import generate_iid_linear


def main():
    result = {'scope': 'supplied-code correctness and execution checks, not paper-table replication',
              'tensor_checks': [], 'steiner_checks': [], 'fits': []}
    for features in (1, 2, 4, 6):
        design, response, _ = generate_iid_linear(31, features, seed=21903)
        cache = ProbesCache(design, response)
        release = ProbesRelease(cache.A_c, cache.B_c, cache.p, cache.order)
        gram, cross = cache.assemble_gram(release)
        augmented = np.column_stack((np.ones(len(response)), design))
        np.testing.assert_allclose(gram, augmented.T @ augmented, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(cross, augmented.T @ response, atol=1e-12, rtol=1e-12)
        result['tensor_checks'].append(features)
    models = build_sprobes_models()
    for features, model in models.items():
        pairs = Counter(pair for block in model.steiner_blocks
                        for pair in combinations(sorted(block), 2))
        assert len(pairs) == features * (features + 1) // 2
        assert set(pairs.values()) == {1}
        diagonal = [coordinate for block in model.diag_blocks for coordinate in block]
        assert sorted(diagonal) == list(range(features))
        design, response, _ = generate_iid_linear(31, features, seed=21903)
        augmented = np.column_stack((np.ones(len(response)), design))
        cells = model.compute_cells(design, response)
        gram, cross = model.gram_from_cells(cells)
        np.testing.assert_allclose(gram, augmented.T @ augmented, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(cross, augmented.T @ response, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(cells.sum(), len(response) * model.M)
        result['steiner_checks'].append({'p': features, 'blocks': model.M, 'cells': model.N})
    design, response, _ = generate_iid_linear(1200, 6, seed=21903)

    def base_probes():
        cache = ProbesCache(design, response)
        gram, cross = cache.assemble_gram(cache.release(1.0))
        return np.linalg.solve(gram, cross)

    methods = {
        'OLS': lambda: ols(design, response),
        'PROBES': base_probes,
        'Ada-PROBES': lambda: ada_probes(design, response, 1.0),
        'S-PROBES': lambda: models[6].fit(design, response, 1.0),
        'AdaSSP-supplied': lambda: adassp_linear(design, response, 1.0),
        'DiffPrivLib-modified-supplied': lambda: diffprivlib_linear(design, response, 1.0),
        'BinAgg-supplied-intercept-wrapper': lambda: binagg_linear(design, response, 1.0),
    }
    for name, fit in methods.items():
        np.random.seed(21903)
        started = perf_counter()
        coefficients = fit()
        assert coefficients is not None, f'{name} returned None'
        assert coefficients.shape == (7,) and np.isfinite(coefficients).all(), name
        prediction = coefficients[0] + design @ coefficients[1:]
        result['fits'].append({'method': name, 'coefficients': coefficients.tolist(),
                              'training_mse': float(np.mean((prediction - response) ** 2)),
                              'seconds': perf_counter() - started})
        print(name, result['fits'][-1]['training_mse'], flush=True)
    result['status'] = 'passed'
    (ROOT / 'artifacts' / 'supplied-checks.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()