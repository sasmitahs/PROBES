"""Run C=5 at epsilon 1 and 10 using the frozen Chen real-data inputs."""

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
PARENT = HERE.parent
PRIOR = PARENT/'c_sweep_20261106'
DATA = Path('/scratch/shsivaba/chen_epsilon1_10_c5_20261106')
REPEATS = 100
sys.path.append(str(PARENT))
import engine
import prepare

spec = importlib.util.spec_from_file_location('chen_realworld_parent_run', PARENT/'run.py')
parent_run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent_run)


def cells():
    return [(dataset, count, epsilon, 5) for dataset in prepare.DATASETS
            for count in range(1, 7) for epsilon in (1, 10)]


def name(cell):
    dataset, count, epsilon, constant = cell
    return f'{dataset}-p{count}-e{epsilon}-c{constant}'


def configuration(cell, frozen):
    dataset, count, epsilon, constant = cell
    config = dict(frozen['settings'][parent_run.key((dataset, count, epsilon, 'appendix_c1'))])
    config['gamma'] *= constant
    return config


def manifest():
    frozen = parent_run.registered()
    paths = [HERE/name for name in ('run.py', 'verify.py', 'test_run.py', 'run.sbatch', 'DESIGN.md')]
    return dict(parent_protocol=prepare.digest(frozen),
                prior_protocol_sha256=prepare.sha(PRIOR/'protocol.json'),
                prior_audit_sha256=prepare.sha(PRIOR/'audit.json'),
                prior_cells_sha256=prepare.sha(PRIOR/'cells.csv'),
                sources={str(path): prepare.sha(path) for path in paths},
                cells=[list(cell) for cell in cells()], repeats=REPEATS,
                reused_constant=4, new_constant=5, output=str(DATA),
                seed_rule='chen-real-v1, same seeds across C and epsilon',
                selection='100/100 successes, then lowest mean test RMSE; tie smaller C',
                privacy='nominal per fit; train-derived preprocessing not end-to-end private')


def registered(create=False):
    current = manifest()
    path = HERE/'protocol.json'
    if path.exists():
        if json.loads(path.read_text()) != current:
            raise ValueError('Frozen C=5 input drift')
    elif create:
        with path.open('x') as stream:
            stream.write(json.dumps(current, sort_keys=True, indent=2)+'\n')
    else:
        raise ValueError('Register before execution')
    return current


def load_saved(path, cell, protocol_hash):
    saved = json.loads(path.read_text())
    checksum = saved.pop('checksum')
    if (checksum != prepare.digest(saved) or saved['protocol'] != protocol_hash
            or saved['cell'] != list(cell) or len(saved['outcomes']) != REPEATS):
        raise ValueError(f'Corrupt or incomplete cell {path}')
    saved['checksum'] = checksum
    return saved


def execute(cell):
    protocol_hash = prepare.digest(json.loads((HERE/'protocol.json').read_text()))
    path = DATA/'cells'/f'{name(cell)}.json'
    if path.exists():
        load_saved(path, cell, protocol_hash)
        return
    dataset, count, unused_epsilon, unused_constant = cell
    frozen = json.loads((PARENT/'protocol.json').read_text())
    config = configuration(cell, frozen)
    features, target, names = prepare.inputs(dataset)
    design, response, test, truth, info = prepare.prepared(features, target, names, count)
    outcomes = []
    for repeat in range(REPEATS):
        outcome = engine.fit(design, response, parent_run.seed(dataset, count, repeat), config)
        if outcome['status'] == 'success':
            prediction = info['y_min'] + info['y_scale']*(test @ np.asarray(outcome['coefficients']))
            rmse = float(np.sqrt(np.mean((prediction-truth)**2)))
            if not np.isfinite(rmse):
                raise ValueError('Nonfinite test RMSE')
            outcomes.append(dict(status='success', rmse=rmse, coefficients=outcome['coefficients'],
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
        print(f'Registered {len(cells())} new C=5 cells')
        return
    DATA.mkdir(parents=True, exist_ok=True)
    with (DATA/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ProcessPoolExecutor(max_workers=args.workers,
                                 mp_context=multiprocessing.get_context('spawn')) as pool:
            list(pool.map(execute, cells()))
        registered()


if __name__ == '__main__':
    main()