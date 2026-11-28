"""Run 100 fixed-seed attempts at epsilon 0.1 for C=4 and C=5."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import hashlib
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))
import engine
import prepare

spec = importlib.util.spec_from_file_location('chen_realworld_parent_run', HERE.parent/'run.py')
parent_run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent_run)

EPSILON = 0.1
CONSTANTS = (4, 5)
REPEATS = 100
DATA = Path('/scratch/shsivaba/chen_epsilon01_c4_c5_20261106')


def cells():
    return [(dataset, count, constant) for dataset in prepare.DATASETS
            for count in range(1, 7) for constant in CONSTANTS]


def name(cell):
    dataset, count, constant = cell
    return f'{dataset}-p{count}-e0.1-c{constant}'


def configuration(cell):
    dataset, count, constant = cell
    receipt = json.loads((HERE.parent/'data'/f'{dataset}.json').read_text())
    samples = receipt['preprocessing'][count-1]['n_train']
    config = engine.configuration(samples, count, EPSILON, 'appendix_c1')
    config['gamma'] *= constant
    return config


def manifest():
    parent = parent_run.registered()
    paths = [HERE/'run.py', HERE/'test_run.py', HERE/'verify.py', HERE/'run.sbatch']
    return dict(parent_protocol=prepare.digest(parent),
                parent_audit_sha256=prepare.sha(HERE.parent/'audit.json'),
                sources={str(path): prepare.sha(path) for path in paths},
                cells=[list(cell) for cell in cells()], epsilon=EPSILON,
                constants=list(CONSTANTS), repeats=REPEATS, output=str(DATA),
                seed_rule='chen-real-v1, shared across C and epsilon',
                selection='100/100 successes, then minimum mean test RMSE; tie smaller C',
                privacy='nominal per fit; train-derived preprocessing not end-to-end private')


def registered(create=False):
    record = manifest()
    path = HERE/'protocol.json'
    if path.exists():
        if json.loads(path.read_text()) != record:
            raise ValueError('Frozen epsilon 0.1 input drift')
    elif create:
        with path.open('x') as stream:
            stream.write(json.dumps(record, sort_keys=True, indent=2)+'\n')
    else:
        raise ValueError('Register before execution')
    return record


def read_record(path, cell, protocol_hash):
    saved = json.loads(path.read_text())
    checksum = saved.pop('checksum')
    if (checksum != prepare.digest(saved) or saved['cell'] != list(cell)
            or saved['protocol'] != protocol_hash or len(saved['outcomes']) != REPEATS):
        raise ValueError(f'Corrupt or incomplete cell {path}')
    saved['checksum'] = checksum
    return saved


def execute(cell):
    protocol_hash = prepare.digest(json.loads((HERE/'protocol.json').read_text()))
    path = DATA/'cells'/f'{name(cell)}.json'
    if path.exists():
        read_record(path, cell, protocol_hash)
        return
    dataset, count, unused_constant = cell
    features, target, names = prepare.inputs(dataset)
    design, response, test, truth, info = prepare.prepared(features, target, names, count)
    config = configuration(cell)
    outcomes = []
    for repeat in range(REPEATS):
        outcome = engine.fit(design, response, parent_run.seed(dataset, count, repeat), config)
        if outcome['status'] == 'success':
            prediction = info['y_min'] + info['y_scale']*(test @ np.asarray(outcome['coefficients']))
            metric = float(np.sqrt(np.mean((prediction-truth)**2)))
            if not np.isfinite(metric):
                raise ValueError('Nonfinite test RMSE')
            outcomes.append(dict(status='success', rmse=metric,
                                 coefficients=outcome['coefficients'],
                                 prediction_sha256=hashlib.sha256(prediction.tobytes()).hexdigest()))
        else:
            outcomes.append(dict(status='failure', stage=outcome['failure_stage'],
                                 min_eigenvalue=min(outcome['steps'][-1]['eigenvalues'])
                                 if outcome['failure_stage'].startswith('spectral_') else None))
    saved = dict(cell=list(cell), protocol=protocol_hash, outcomes=outcomes)
    saved['checksum'] = prepare.digest(saved)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    with temporary.open('x') as stream:
        json.dump(saved, stream, sort_keys=True, allow_nan=False, separators=(',', ':'))
    os.replace(temporary, path)
    print(f'{name(cell)} {sum(row["status"] == "success" for row in outcomes)}/100', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--register', action='store_true')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    registered(create=args.register)
    if args.register:
        print(f'Registered {len(cells())} cells')
        return
    DATA.mkdir(parents=True, exist_ok=True)
    with (DATA/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            list(pool.map(execute, cells()))
        registered()


if __name__ == '__main__':
    main()