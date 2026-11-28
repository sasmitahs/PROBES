import argparse
import csv
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.special import ndtr

from mechanism import SteinerRelease, TensorRelease, ridge_solve, validate_data


ROOT = Path(__file__).resolve().parent
LEGACY_PATH = Path('/home/shsivaba/projects_dpmacadam/2026-07-27_probes/sprobes_large_p.py')
APPLIANCES = ROOT / 'inputs' / 'energydata_complete.csv'
METHODS = ('OLS', 'PROBES', 'Ada-PROBES', 'S-PROBES', 'Split-Laplace',
           'AdaSSP-legacy', 'DiffPrivLib-corrected-legacy', 'BinAgg')
DIMENSIONS = (6, 12, 24)
EPSILONS = (.5, 1., 10.)
DATA_SEEDS = (21901, 21902)
NOISE_REPEATS = 3


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    temporary.replace(path)


def load_legacy():
    specification = importlib.util.spec_from_file_location('probes_pinned_legacy', LEGACY_PATH)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def register():
    import binagg
    import binagg.binning
    import binagg.regression
    import diffprivlib.models.linear_regression
    inputs = [ROOT / 'mechanism.py', ROOT / 'evaluate.py', ROOT / 'test_mechanism.py',
              ROOT / 'test_evaluate.py', LEGACY_PATH, APPLIANCES,
              Path(binagg.binning.__file__), Path(binagg.regression.__file__),
              Path(diffprivlib.models.linear_regression.__file__)]
    protocol = {
        'version': 1, 'data_seeds': DATA_SEEDS, 'noise_repeats': NOISE_REPEATS,
        'dimensions': DIMENSIONS, 'epsilon': EPSILONS, 'methods': METHODS,
        'synthetic_n_train': '10000*p', 'synthetic_n_test': 10000,
        'real_split': '80/20 seeded permutation of all 19735 rows',
        'datasets': ['synthetic_iid', 'synthetic_correlated', 'Appliances'],
        'full_tensor_cell_limit': 200000, 'steiner_diagonal_size': 2,
        'correlation': 'Gaussian copula, latent common factor variance 0.8',
        'synthetic_response': 'clip(0.2 + sum_j(0.6/p)*x_j + N(0,0.03^2),0,1)',
        'appliances_features': appliance_features(), 'appliances_bounds': appliance_bounds(),
        'appliances_response_bounds': [0., 2000.],
        'baseline_delta': 1e-8,
        'baseline_caveat': 'Legacy AdaSSP and corrected DiffPrivLib wrappers; not a new independent privacy certification of those implementations.',
        'binagg': {'preserve_sample_size': False, 'intercept': 'explicit ones column with fixed [0,1] bounds',
                   'budget_ratios': [1, 3, 3, 3], 'theta': 0., 'min_count': 2},
        'privacy_scope': 'Individual S-PROBES/tensor/split fits add-remove DP; this seeded research bundle of models, raw data summaries, and repeated releases is NOT a jointly private release.',
        'primary_metric': 'unclipped test RMSE in fixed normalized response units',
        'secondary_metrics': ['coefficient L2 error relative to same-training OLS', 'clipped_prediction_RMSE'],
        'failure_policy': 'Retain all failures; incomplete cells have no ranked mean.',
        'source_hashes': {str(path): sha(path) for path in inputs},
        'versions': {package: importlib.metadata.version(package)
                     for package in ('numpy', 'scipy', 'pandas', 'scikit-learn', 'diffprivlib', 'binagg')},
    }
    destination = ROOT / 'protocol.json'
    if destination.exists():
        if json.loads(destination.read_text()) != json.loads(json.dumps(protocol)):
            raise RuntimeError('Registered protocol or source has changed')
    else:
        save_json(destination, protocol)
    return sha(destination)


def appliance_features():
    return ([name for index in range(1, 10) for name in (f'T{index}', f'RH_{index}')]
            + ['T_out', 'Press_mm_hg', 'RH_out', 'Windspeed', 'Visibility', 'Tdewpoint'])
    

def appliance_bounds():
    return [[-50., 60.], [0., 100.]] * 9 + [
        [-50., 60.], [700., 1100.], [0., 100.], [0., 100.], [0., 100.], [-50., 60.]]


def dataset(name, p, seed, small=False):
    rng = np.random.default_rng(seed)
    if name.startswith('synthetic_'):
        train_count = 64 if small else 10000 * p
        test_count = 64 if small else 10000
        count = train_count + test_count
        if name == 'synthetic_iid':
            features = rng.uniform(size=(count, p))
        elif name == 'synthetic_correlated':
            features = ndtr(np.sqrt(.8) * rng.normal(size=(count, 1)) + np.sqrt(.2) * rng.normal(size=(count, p)))
        else:
            raise ValueError('Unknown synthetic dataset')
        response = np.clip(.2 + features @ np.full(p, .6 / p) + rng.normal(scale=.03, size=count), 0., 1.)
        return features[:train_count], response[:train_count], features[train_count:], response[train_count:]
    if name != 'Appliances':
        raise ValueError('Unknown dataset')
    frame = pd.read_csv(APPLIANCES)
    columns = appliance_features()
    bounds = np.array(appliance_bounds())
    values = frame[columns].to_numpy(dtype=float)
    features = np.clip((values - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0]), 0., 1.)[:, :p]
    response = np.clip(frame['Appliances'].to_numpy(dtype=float) / 2000., 0., 1.)
    indices = rng.permutation(len(frame))
    cutoff = int(.8 * len(frame))
    train, test = indices[:cutoff], indices[cutoff:]
    return features[train], response[train], features[test], response[test]


def split_laplace(gram, cross, epsilon, rng):
    dimension = len(cross)
    upper = np.triu_indices(dimension)
    count = len(upper[0]) + dimension
    noisy_gram = gram.copy()
    noisy_gram[upper] += rng.laplace(scale=count / epsilon, size=len(upper[0]))
    noisy_gram[(upper[1], upper[0])] = noisy_gram[upper]
    noisy_cross = cross + rng.laplace(scale=count / epsilon, size=dimension)
    return ridge_solve(noisy_gram, noisy_cross, np.sqrt(2) * count / epsilon)


def baseline(method, features, response, epsilon, seed, legacy, gram, cross):
    from binagg import dp_linear_regression
    from binagg.privacy import mu_from_eps_delta
    design = np.column_stack((np.ones(len(response)), features))
    delta = 1e-8
    np.random.seed(seed)
    if method == 'AdaSSP-legacy':
        return legacy.adassp(design, response, epsilon, delta, np.sqrt(design.shape[1]),
                             ZTZ_pre=gram, ZTy_pre=cross)
    if method == 'DiffPrivLib-corrected-legacy':
        return legacy.diffprivlib_fn(features, response, epsilon)
    if method == 'BinAgg':
        mu = mu_from_eps_delta(epsilon, delta)
        result = dp_linear_regression(design, response,
                                       x_bounds=[(0., 1.)] * design.shape[1], y_bounds=(0., 1.),
                                       mu=mu, preserve_sample_size=False, random_state=seed)
        return result.coefficients
    raise ValueError('Unknown baseline')


def evaluate_cell(name, p, data_seed, protocol_hash, small=False):
    legacy = load_legacy()
    features, response, test_features, test_response = dataset(name, p, data_seed, small)
    validate_data(features, response)
    design = np.column_stack((np.ones(len(response)), features))
    test_design = np.column_stack((np.ones(len(test_response)), test_features))
    gram, cross = design.T @ design, design.T @ response
    exact = np.linalg.lstsq(design, response, rcond=None)[0]
    steiner = SteinerRelease(p)
    steiner_cells = steiner.encode(features, response)
    recovered_gram, recovered_cross = steiner.recover(steiner_cells)
    np.testing.assert_allclose(recovered_gram, gram, rtol=2e-12, atol=1e-9)
    np.testing.assert_allclose(recovered_cross, cross, rtol=2e-12, atol=1e-9)
    tensor = TensorRelease(p) if 2 * 3 ** p <= 200000 else None
    tensor_cells = tensor.encode(features, response) if tensor is not None else None
    rows = []
    for epsilon in ((1.,) if small else EPSILONS):
        for repeat in range(1 if small else NOISE_REPEATS):
            for method_index, method in enumerate(METHODS):
                seed = int(np.random.SeedSequence([219, data_seed, p, int(epsilon * 100), repeat, method_index]).generate_state(1)[0])
                rng = np.random.default_rng(seed)
                row = {'dataset': name, 'p': p, 'n_train': len(response), 'n_test': len(test_response),
                       'data_seed': data_seed, 'noise_repeat': repeat, 'epsilon': epsilon,
                       'method': method, 'noise_seed': seed, 'protocol_hash': protocol_hash,
                       'minimum_gram_eigenvalue_per_n': float(np.linalg.eigvalsh(gram)[0] / len(response)),
                       'status': 'ok', 'warnings': []}
                start = time.perf_counter()
                try:
                    with warnings.catch_warnings(record=True) as captured:
                        warnings.simplefilter('always')
                        if method == 'OLS':
                            estimate = exact
                        elif method in ('PROBES', 'Ada-PROBES'):
                            if tensor is None:
                                row['status'] = 'not_run_tensor_resource_limit'
                                row['required_cells'] = 2 * 3 ** p
                                rows.append(row)
                                continue
                            noisy_gram, noisy_cross = tensor.recover(tensor.release(tensor_cells, epsilon, rng))
                            estimate = (np.linalg.solve(noisy_gram, noisy_cross) if method == 'PROBES'
                                        else ridge_solve(noisy_gram, noisy_cross, tensor.rho(epsilon)))
                        elif method == 'S-PROBES':
                            noisy_gram, noisy_cross = steiner.recover(steiner.release(steiner_cells, epsilon, rng))
                            estimate = ridge_solve(noisy_gram, noisy_cross, steiner.rho(epsilon))
                        elif method == 'Split-Laplace':
                            estimate = split_laplace(gram, cross, epsilon, rng)
                        else:
                            estimate = baseline(method, features, response, epsilon, seed, legacy, gram, cross)
                        row['warnings'] = sorted({str(warning.message) for warning in captured})
                    estimate = np.asarray(estimate, dtype=float)
                    if estimate.shape != (p + 1,) or not np.isfinite(estimate).all():
                        raise ValueError('Estimator returned invalid coefficients')
                    predictions = test_design @ estimate
                    row['coefficients'] = estimate.tolist()
                    row['rmse'] = float(np.sqrt(np.mean((predictions - test_response) ** 2)))
                    row['clipped_rmse'] = float(np.sqrt(np.mean((np.clip(predictions, 0, 1) - test_response) ** 2)))
                    row['coefficient_error_ols'] = float(np.linalg.norm(estimate - exact))
                except Exception as error:
                    row['status'] = 'failed'
                    row['error'] = f'{type(error).__name__}: {error}'
                row['seconds'] = time.perf_counter() - start
                rows.append(row)
    return {'protocol_hash': protocol_hash, 'dataset_hash': hashlib.sha256(
        features.tobytes() + response.tobytes() + test_features.tobytes() + test_response.tobytes()).hexdigest(),
            'steiner_design': steiner.variance_summary(1.), 'rows': rows}


def run():
    protocol_hash = register()
    output = ROOT / 'raw'
    output.mkdir(exist_ok=True)
    for name in ('synthetic_iid', 'synthetic_correlated', 'Appliances'):
        for dimension in DIMENSIONS:
            for seed in DATA_SEEDS:
                destination = output / f'{name}_p{dimension}_seed{seed}.json'
                if destination.exists():
                    if json.loads(destination.read_text())['protocol_hash'] != protocol_hash:
                        raise RuntimeError('Existing raw output has another protocol')
                    continue
                print(f'START {name} p={dimension} seed={seed}', flush=True)
                value = evaluate_cell(name, dimension, seed, protocol_hash)
                save_json(destination, value)
                failures = sum(row['status'] == 'failed' for row in value['rows'])
                print(f'DONE {destination.name} rows={len(value["rows"])} failures={failures}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['smoke', 'register', 'run'])
    options = parser.parse_args()
    if options.action == 'smoke':
        result = evaluate_cell('synthetic_iid', 6, 21900, 'unregistered_smoke', small=True)
        for entry in result['rows']:
            print(entry['method'], entry['status'], entry.get('rmse'), entry.get('error'))
        if any(entry['status'] == 'failed' for entry in result['rows']):
            sys.exit(1)
    elif options.action == 'register':
        print(register())
    else:
        run()