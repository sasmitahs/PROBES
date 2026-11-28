"""Frozen 144-cell real-data Chen benchmark with independent cell workers."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import hashlib
import json
import multiprocessing
from pathlib import Path
import sys

import numpy as np
import scipy
import sklearn

import engine
import prepare

ROOT = prepare.ROOT
REPEATS = 100


def cells():
    return [(identifier, count, epsilon, rule) for identifier in prepare.DATASETS
            for count in range(1, 7) for epsilon in (1, 10) for rule in engine.RULES]


def key(cell):
    identifier, count, epsilon, rule = cell
    return f'{identifier}-p{count}-e{epsilon}-{rule}'


def seed(identifier, count, repeat):
    text = f'chen-real-v1|{identifier}|{count}|{repeat}|42'
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], 'big')


def manifest():
    paths = [ROOT / name for name in ('engine.py', 'prepare.py', 'run.py', 'verify.py',
                                     'test_engine.py', 'test_prepare.py', 'test_run.py', 'DESIGN.md', 'run.sbatch')]
    paths += [engine.PARENT / 'algorithm.py', prepare.EXTERNAL,
              prepare.SUPPLIED / 'utils/normalization.py', prepare.SUPPLIED / 'utils/datasets.py']
    paths += [ROOT / 'data' / f'{identifier}.{suffix}' for identifier in prepare.DATASETS for suffix in ('npz', 'json')]
    return dict(cells=[list(cell) for cell in cells()], repeats=REPEATS,
                sources={str(path): prepare.sha(path) for path in paths},
                runtime=dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__),
                privacy='conditional on fixed train-derived preprocessing, not end-to-end DP',
                settings={key(cell): engine.configuration(json.loads((ROOT/'data'/f'{cell[0]}.json').read_text())['preprocessing'][cell[1]-1]['n_train'],
                          cell[1], cell[2], cell[3]) for cell in cells()})


def registered(create=False):
    current = manifest()
    path = ROOT / 'protocol.json'
    if path.exists():
        if json.loads(path.read_text()) != current:
            raise ValueError('Frozen input drift')
    elif create:
        with path.open('x') as stream:
            stream.write(json.dumps(current, sort_keys=True, indent=2)+'\n')
    else:
        raise ValueError('Register before execution')
    return current


def read_record(path, cell, repeat, protocol_hash):
    result = json.loads(path.read_text())
    checksum = result.pop('checksum')
    if (checksum != prepare.digest(result) or result['cell'] != list(cell)
            or result['repeat'] != repeat or result['protocol'] != protocol_hash
            or result['seed'] != seed(cell[0], cell[1], repeat)):
        raise ValueError('Corrupt or misidentified result')
    return result


def execute(cell):
    frozen = json.loads((ROOT/'protocol.json').read_text())
    protocol_hash = prepare.digest(frozen)
    identifier, count, _, _ = cell
    features, target, names = prepare.inputs(identifier)
    design, response, test, truth, info = prepare.prepared(features, target, names, count)
    config = frozen['settings'][key(cell)]
    directory = ROOT/'raw'/key(cell)
    directory.mkdir(parents=True, exist_ok=True)
    for repeat in range(REPEATS):
        path = directory/f'{repeat:03d}.json'
        if path.exists():
            read_record(path, cell, repeat, protocol_hash)
            continue
        outcome = engine.fit(design, response, seed(identifier, count, repeat), config)
        if outcome['status'] == 'success':
            prediction = info['y_min'] + info['y_scale']*(test @ np.array(outcome['coefficients']))
            rmse = float(np.sqrt(np.mean((prediction-truth)**2)))
            if not np.isfinite(rmse):
                raise ValueError('Nonfinite test metric')
            outcome['rmse'] = rmse
            outcome['prediction_sha256'] = hashlib.sha256(prediction.tobytes()).hexdigest()
        else:
            outcome['rmse'] = None
        record = dict(cell=list(cell), repeat=repeat, seed=seed(identifier, count, repeat),
                      protocol=protocol_hash, outcome=outcome)
        record['checksum'] = prepare.digest(record)
        prepare.atomic_json(path, record)
    print(f'Completed {key(cell)}: {REPEATS} outcomes', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--register', action='store_true')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if args.register:
        registered(create=True)
        print('Registered 144 cells; no fits executed')
        return
    with (ROOT/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        registered()
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            list(pool.map(execute, cells()))
        registered()


if __name__ == '__main__':
    main()