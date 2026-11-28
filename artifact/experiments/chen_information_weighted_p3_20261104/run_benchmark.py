"""Registered p=3, n=30000 benchmark, with complete per-repeat witnesses."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from algorithm import Settings, fit


ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent / 'probes_baseline_replication_20261103'
SUPPLIED = PARENT / 'supplied/PROBES'
sys.path.insert(0, str(SUPPLIED))
from utils.synthetic import generate_iid_linear, split_train_test

SETTINGS = Settings()
METHODS = ('Chen-composed-eps1', 'Chen-literal-alpha1')
REPEATS = 100


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def array_hash(values):
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def atomic_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    os.replace(temporary, path)


def data_seed(repeat):
    return (42 + 3 * 1_000_003 + 10000 * 10_007 + repeat * 97) % (2**32 - 1)


def noise_seed(seed):
    return int.from_bytes(hashlib.sha256(f'chen-alg5-v2|{seed}'.encode()).digest()[:4], 'big')


def data(repeat):
    features, response, _ = generate_iid_linear(30000, 3, seed=data_seed(repeat))
    train, target, test, truth = split_train_test(features, response)
    return np.column_stack((np.ones(len(train)), train)), target, np.column_stack((np.ones(len(test)), test)), truth


def archive_rows():
    path = PARENT / 'artifacts/supplied-iid-p3-100.csv'
    rows = [row for row in csv.DictReader(path.open())
            if row['p'] == '3' and row['n'] == '30000' and float(row['epsilon']) == 1
            and row['method'] != 'S-PROBES']
    expected = {(repeat, method) for repeat in range(REPEATS)
                for method in ('Ada-PROBES', 'AdaSSP', 'DiffPrivLib', 'BinAgg')}
    if len(rows) != 400 or {(int(row['iter']), row['method']) for row in rows} != expected:
        raise ValueError('Archived baseline coverage differs')
    if not all(np.isfinite(float(row['mse'])) and float(row['mse']) >= 0 for row in rows):
        raise ValueError('Archived baseline contains invalid results')
    return rows


def manifest():
    paths = [ROOT / 'algorithm.py', ROOT / 'run_benchmark.py', ROOT / 'test_algorithm.py',
             ROOT / 'DESIGN.md', ROOT / 'paper_v2.pdf',
             SUPPLIED / 'utils/synthetic.py', SUPPLIED / 'experiments/synthetic_common.py',
             PARENT / 'artifacts/supplied-iid-p3-100.csv']
    return {'schema': 1, 'p': 3, 'n_total': 30000, 'n_train': 24000, 'n_test': 6000,
            'repeats': REPEATS, 'settings': SETTINGS.record(), 'methods': list(METHODS),
            'sources': {str(path.relative_to(ROOT.parent)): sha(path) for path in paths},
            'numpy_version': np.__version__, 'python_version': sys.version,
            'model': 'uniform features, clipped response 0.2+0.2*sum(x)+N(0,0.03^2)',
            'privacy_scope': 'replace-one approximate DP; not matched pure add/remove epsilon',
            'gamma_constant_status': 'public C=1 instantiation; theorem sufficient constant unknown'}


def checked_protocol():
    path = ROOT / 'protocol.json'
    current = manifest()
    if path.exists():
        if json.loads(path.read_text()) != current:
            raise ValueError('Frozen inputs changed')
    else:
        with path.open('x') as stream:
            stream.write(json.dumps(current, indent=2, sort_keys=True) + '\n')
    return current


def run():
    import fcntl
    with (ROOT / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = checked_protocol()
        archive_rows()
        output = ROOT / 'raw'
        output.mkdir(exist_ok=True)
        for repeat in range(REPEATS):
            path = output / f'repeat-{repeat:03d}.json'
            if path.exists():
                saved = json.loads(path.read_text())
                checksum = saved.pop('record_sha256')
                if checksum != digest(saved) or saved['protocol_sha256'] != digest(protocol):
                    raise ValueError(f'Corrupt existing record: {path}')
                continue
            train, target, test, truth = data(repeat)
            coefficients = np.linalg.lstsq(train, target, rcond=None)[0]
            rows = [{'method': 'OLS', 'status': 'success', 'coefficients': coefficients.tolist(),
                     'mse': float(np.mean((test @ coefficients - truth)**2))}]
            for method in METHODS:
                started = time.perf_counter()
                try:
                    coefficients, witness = fit(train, target, np.random.default_rng(noise_seed(data_seed(repeat))),
                                                SETTINGS, composed=(method == METHODS[0]))
                    prediction = test @ coefficients
                    mse = float(np.mean((prediction - truth)**2))
                    if not np.isfinite(mse):
                        raise ValueError('Nonfinite test MSE')
                    row = {'method': method, 'status': 'success', 'mse': mse,
                           'coefficients': coefficients.tolist(), 'witness': witness,
                           'prediction_sha256': array_hash(prediction)}
                except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
                    row = {'method': method, 'status': 'failure', 'mse': None,
                           'error': f'{type(error).__name__}: {error}'}
                row['seconds'] = time.perf_counter() - started
                rows.append(row)
            record = {'repeat': repeat, 'data_seed': data_seed(repeat),
                      'noise_seed': noise_seed(data_seed(repeat)), 'protocol_sha256': digest(protocol),
                      'data_sha256': [array_hash(values) for values in (train, target, test, truth)],
                      'rows': rows}
            record['record_sha256'] = digest(record)
            atomic_json(path, record)
            if repeat % 10 == 0 or repeat == 99:
                print(f'repeat={repeat + 1}/100 statuses={[row["status"] for row in rows]}', flush=True)
        if manifest() != protocol:
            raise ValueError('Inputs changed during execution')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--register', action='store_true')
    arguments = parser.parse_args()
    if arguments.register:
        checked_protocol()
        print('Protocol registered; no experiment fits executed')
    else:
        run()