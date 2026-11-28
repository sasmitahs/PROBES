"""Fixed-grid, 100-attempt C sweep of the frozen Chen real-data experiment."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import fcntl
import hashlib
import io
import json
import multiprocessing
import os
from pathlib import Path
from statistics import mean, stdev
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))
import engine
import prepare
import run as original

DATA = Path('/scratch/shsivaba/chen_c_sweep_20261106')
CONSTANTS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
REPEATS = 100


def cells():
    return [(identifier, count, epsilon, constant)
            for identifier in prepare.DATASETS for count in range(1, 7)
            for epsilon in (1, 10) for constant in CONSTANTS]


def name(cell):
    identifier, count, epsilon, constant = cell
    return f'{identifier}-p{count}-e{epsilon}-c{constant}'


def manifest():
    frozen = original.registered()
    paths = [HERE/'sweep.py', HERE/'test_sweep.py', HERE/'verify.py',
             HERE/'test_verify.py', HERE/'run.sbatch', HERE/'DESIGN.md']
    return dict(parent_protocol=prepare.digest(frozen),
                parent_audit=prepare.sha(HERE.parent/'audit.json'),
                sources={str(path): prepare.sha(path) for path in paths},
                cells=[list(cell) for cell in cells()], repeats=REPEATS,
                seed_rule='original chen-real-v1 seed shared across C and epsilon',
                selection='among 100/100 successes, minimum mean test RMSE; tie smaller C',
                output=str(DATA), privacy='single-fit nominal epsilon; preprocessing not private; test selection exploratory')


def registered(create=False):
    record = manifest()
    path = HERE/'protocol.json'
    if path.exists():
        if json.loads(path.read_text()) != record:
            raise ValueError('Frozen sweep input drift')
    elif create:
        with path.open('x') as stream:
            stream.write(json.dumps(record, sort_keys=True, indent=2)+'\n')
    else:
        raise ValueError('Register before execution')
    return record


def configuration(cell, frozen):
    identifier, count, epsilon, constant = cell
    config = dict(frozen['settings'][original.key((identifier, count, epsilon, 'appendix_c1'))])
    config['gamma'] *= constant
    return config


def compact(outcome, metric, prediction_hash):
    if outcome['status'] == 'success':
        if metric is None or not np.isfinite(metric) or not prediction_hash:
            raise ValueError('Missing successful prediction')
        return dict(status='success', rmse=metric, coefficients=outcome['coefficients'],
                    prediction_sha256=prediction_hash)
    if outcome['status'] != 'failure' or outcome['coefficients'] is not None or metric is not None:
        raise ValueError('Unexpected failure record')
    return dict(status='failure', stage=outcome['failure_stage'],
                min_eigenvalue=min(outcome['steps'][-1]['eigenvalues'])
                if outcome['failure_stage'].startswith('spectral_') else None)


def record(cell, results, protocol_hash, source):
    if len(results) != REPEATS or any(row['status'] not in ('success', 'failure') for row in results):
        raise ValueError('Incomplete attempt sequence')
    core = dict(cell=list(cell), protocol=protocol_hash, source=source, outcomes=results)
    core['checksum'] = prepare.digest(core)
    return core


def load_saved(path, cell, protocol_hash):
    saved = json.loads(path.read_text())
    checksum = saved.pop('checksum')
    if checksum != prepare.digest(saved) or saved['protocol'] != protocol_hash or saved['cell'] != list(cell):
        raise ValueError('Corrupt or misidentified sweep result')
    if len(saved['outcomes']) != REPEATS:
        raise ValueError('Missing attempts')
    saved['checksum'] = checksum
    return saved


def execute(cell):
    protocol_hash = prepare.digest(json.loads((HERE/'protocol.json').read_text()))
    path = DATA/'cells'/f'{name(cell)}.json'
    if path.exists():
        load_saved(path, cell, protocol_hash)
        return
    identifier, count, epsilon, constant = cell
    frozen = json.loads((HERE.parent/'protocol.json').read_text())
    config = configuration(cell, frozen)
    features, target, names = prepare.inputs(identifier)
    design, response, test, truth, info = prepare.prepared(features, target, names, count)
    outcomes = []
    if constant == 1:
        audit = json.loads((HERE.parent/'audit.json').read_text())
        for repeat in range(REPEATS):
            parent_cell = (identifier, count, epsilon, 'appendix_c1')
            parent_path = HERE.parent/'raw'/original.key(parent_cell)/f'{repeat:03d}.json'
            if prepare.sha(parent_path) != audit['raw_hashes'][str(parent_path.relative_to(HERE.parent))]:
                raise ValueError('Original C=1 witness drift')
            parent_record = original.read_record(parent_path, parent_cell, repeat, prepare.digest(frozen))
            outcome = parent_record['outcome']
            outcomes.append(compact(outcome, outcome['rmse'], outcome.get('prediction_sha256')))
        source = 'verified_original_attempts'
    else:
        for repeat in range(REPEATS):
            outcome = engine.fit(design, response, original.seed(identifier, count, repeat), config)
            metric, prediction_hash = None, None
            if outcome['status'] == 'success':
                prediction = info['y_min']+info['y_scale']*(test @ np.asarray(outcome['coefficients']))
                metric = float(np.sqrt(np.mean((prediction-truth)**2)))
                prediction_hash = hashlib.sha256(prediction.tobytes()).hexdigest()
            outcomes.append(compact(outcome, metric, prediction_hash))
        source = 'new_100_attempts'
    value = record(cell, outcomes, protocol_hash, source)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    with temporary.open('x') as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False, separators=(',', ':'))
    os.replace(temporary, path)
    print(f'{name(cell)} {sum(outcome["status"] == "success" for outcome in outcomes)}/100', flush=True)


def select(rows):
    eligible = [row for row in rows if row['successes'] == REPEATS]
    return min(eligible, key=lambda row: (row['mean_rmse'], row['constant'])) if eligible else None


def summarize(cell, outcomes):
    values = [row['rmse'] for row in outcomes if row['status'] == 'success']
    return dict(dataset=cell[0], p=cell[1], epsilon=cell[2], constant=cell[3],
                successes=len(values), failures=REPEATS-len(values),
                mean_rmse=mean(values) if len(values) == REPEATS else None,
                sample_sd=stdev(values) if len(values) == REPEATS else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--register', action='store_true')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    registered(create=args.register)
    if args.register:
        print(f'Registered {len(cells())} cells; no new fits')
        return
    DATA.mkdir(parents=True, exist_ok=True)
    with (DATA/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            list(pool.map(execute, cells()))
        registered()


if __name__ == '__main__':
    main()