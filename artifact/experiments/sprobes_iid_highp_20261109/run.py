"""Run matched iid S-PROBES comparisons; one dimension/size per worker."""

import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np

import data

ROOT = Path(__file__).resolve().parent
STORAGE = Path('/scratch/shsivaba/sprobes_iid_highp_20261109_v2')
PARENT = ROOT.parent
BASELINE = data.BASELINE
sys.path.insert(0, str(BASELINE / 'extension'))
DIMENSIONS = (6, 8, 12, 15, 20, 24)
MULTIPLIERS = (2000, 5000, 10000)
REPEATS = 100
METHODS = ('OLS', 'Ada-P', 'S-P', 'DPrivLib', 'BinAgg', 'AdaSSP',
           'Chen', 'Naive-L', 'Naive-G')


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


EXTENSION = load('iid_highp_extension', BASELINE / 'extension/run_extension.py')
JOINT = load('iid_highp_joint', PARENT / 'sprobes_joint_gaussian_tables_20261108/mechanism.py')
ENGINE = load('iid_highp_chen', PARENT / 'chen_realworld_20261105/engine.py')


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def digest(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True, allow_nan=False).encode()).hexdigest()


def seed(dimension, multiplier, repeat, method):
    text = f'iid-highp-20261109|{dimension}|{multiplier}|{repeat}|{method}'
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], 'little')


def sources():
    paths = (ROOT / 'data.py', ROOT / 'run.py',
             BASELINE / 'extension/run_extension.py', BASELINE / 'extension/mechanisms.py',
             *sorted((BASELINE / 'supplied/PROBES/probes').glob('*.py')),
             *sorted((BASELINE / 'supplied/PROBES/utils').glob('*.py')),
             *sorted((BASELINE / 'supplied/PROBES/experiments').glob('*.py')),
             PARENT / 'sprobes_joint_gaussian_tables_20261108/mechanism.py',
             PARENT / 'chen_realworld_20261105/engine.py',
             PARENT / 'chen_information_weighted_p3_20261104/algorithm.py')
    return {str(path): sha(path) for path in paths}


def protocol():
    return dict(schema=1, sources=sources(), dimensions=list(DIMENSIONS),
                multipliers=list(MULTIPLIERS), repeats=REPEATS, epsilon=1,
                methods=list(METHODS), seed='author cell seed per p/n/repeat; SHA256 noise per method',
                data='supplied iid generator; sequential 80/20 split; bounded unit cube',
                metric='mean of per-repeat held-out test MSE in units 1e-3',
                gaussian='one analytic joint release; delta=1/(n_total)^2',
                chen='Appendix C.1, constant 4; delta as in Chen comparison',
                failure='retain errors; mean only for 100/100 successes',
                privacy='public unit-cube bounds assumed; approximate DP for Gaussian/Chen/AdaSSP/BinAgg')


def register():
    path = STORAGE / 'protocol.json'
    expected = protocol()
    if path.exists():
        if json.loads(path.read_text()) != expected:
            raise ValueError('Frozen protocol/source mismatch')
    else:
        STORAGE.mkdir(parents=True, exist_ok=True)
        with path.open('x') as stream:
            json.dump(expected, stream, indent=2)
    return digest(expected)


def checked_protocol():
    saved = json.loads((STORAGE / 'protocol.json').read_text())
    if saved != protocol():
        raise ValueError('Frozen protocol/source mismatch')
    return digest(saved)


def fit(method, design, response, dimension, multiplier, repeat, moments):
    method_seed = seed(dimension, multiplier, repeat, method)
    if method == 'Chen':
        configuration = ENGINE.configuration(len(response), dimension, 1, 'appendix_c1')
        configuration['gamma'] *= 4
        outcome = ENGINE.fit(design, response, method_seed, configuration)
        if outcome['status'] != 'success':
            raise ValueError(f"Chen {outcome['failure_stage']}: {outcome['error']}")
        return np.asarray(outcome['coefficients'])
    if method in ('Naive-G', 'Naive-L'):
        settings = JOINT.calibration(dimension, dimension * multiplier, 1)
        generator = np.random.default_rng(method_seed)
        if method == 'Naive-G':
            noise = generator.normal(0, settings['gaussian_sd'], settings['count'])
            ridge = settings['gaussian_sd']
        else:
            noise = generator.laplace(0, settings['laplace_scale'], settings['count'])
            ridge = np.sqrt(2) * settings['laplace_scale']
        gram_noise, cross_noise = JOINT.unpack(noise, dimension)
        return JOINT.solve(moments[0] + gram_noise, moments[1] + cross_noise, ridge)
    names = {'Ada-P': 'Ada-PROBES', 'S-P': 'S-PROBES',
             'DPrivLib': 'DiffPrivLib-modified-supplied', 'BinAgg': 'BinAgg-supplied',
             'AdaSSP': 'AdaSSP-supplied'}
    return EXTENSION.fit(names.get(method, method), design[:, 1:], response, 1,
                         method_seed, moments)


def attempt(dimension, multiplier, repeat):
    design, response, test, truth, data_seed = data.prepared(dimension, multiplier, repeat)
    moments = (design.T @ design, design.T @ response)
    outcomes = {}
    for method in METHODS:
        if method == 'Ada-P' and dimension > 12:
            outcomes[method] = dict(status='unavailable', reason='full tensor restricted to p<=12')
            continue
        try:
            coefficients = fit(method, design, response, dimension, multiplier, repeat, moments)
            if coefficients is None or not np.isfinite(coefficients).all():
                raise ValueError('Missing or nonfinite coefficients')
            mse = float(np.mean((truth - test @ coefficients) ** 2))
            if not np.isfinite(mse):
                raise ValueError('Nonfinite test MSE')
            outcomes[method] = dict(status='success', mse=mse,
                                    coefficients=np.asarray(coefficients).tolist())
        except Exception as error:
            outcomes[method] = dict(status='failure', error=f'{type(error).__name__}: {error}')
    return dict(dimension=dimension, multiplier=multiplier, repeat=repeat,
                data_seed=data_seed, n_train=len(response), n_test=len(truth),
                outcomes=outcomes)


def record_path(dimension, multiplier, repeat):
    return STORAGE / 'raw' / f'p{dimension}-m{multiplier}' / f'{repeat:03d}.json'


def checked_record(path, dimension, multiplier, repeat, frozen):
    record = json.loads(path.read_text())
    checksum = record.pop('checksum')
    if (checksum != digest(record) or record.pop('protocol') != frozen
            or (record['dimension'], record['multiplier'], record['repeat']) !=
            (dimension, multiplier, repeat)
            or set(record['outcomes']) != set(METHODS)):
        raise ValueError(f'Corrupt or mismatched repeat: {path}')
    return record


def run_cell(dimension, multiplier, repeats):
    frozen = checked_protocol()
    for repeat in range(repeats):
        path = record_path(dimension, multiplier, repeat)
        if path.exists():
            checked_record(path, dimension, multiplier, repeat, frozen)
            continue
        record = attempt(dimension, multiplier, repeat)
        record['protocol'] = frozen
        record['checksum'] = digest(record)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x') as stream:
            json.dump(record, stream, allow_nan=False)
        print(f'p={dimension} n={multiplier} repeat={repeat} '
              f'success={sum(row["status"] == "success" for row in record["outcomes"].values())}', flush=True)
    checked_protocol()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--register', action='store_true')
    parser.add_argument('--dimension', type=int, choices=DIMENSIONS)
    parser.add_argument('--multiplier', type=int, choices=MULTIPLIERS)
    parser.add_argument('--repeats', type=int, default=REPEATS)
    args = parser.parse_args()
    if args.register:
        print('Registered', register())
        return
    if args.dimension is None or args.multiplier is None or not 1 <= args.repeats <= REPEATS:
        parser.error('Choose dimension, multiplier and 1..100 repeats')
    run_cell(args.dimension, args.multiplier, args.repeats)


if __name__ == '__main__':
    main()