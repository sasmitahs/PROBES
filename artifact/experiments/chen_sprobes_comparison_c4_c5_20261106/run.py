"""Fixed C4/C5 Chen comparisons on the requested S-PROBES benchmark grid."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import fcntl
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import scipy
import sklearn

import data

ROOT = Path(__file__).resolve().parent
STORAGE = data.STORAGE
ENGINE = data.load_module('chen_sprobes_frozen_engine', data.PARENT / 'engine.py')
sys.path.insert(0, str(ROOT))
DIMENSIONS = (6, 8, 12, 15, 20, 24)
CONSTANTS = (4, 5)
REPEATS = 100
EPSILONS = dict(correlated=(1, 10), iid=(1,), d6_archived=(10,), d6_full=(.5, 1, 10))
REUSED = {
    4: (Path('/scratch/shsivaba/chen_c_sweep_20261106/cells/D6-p6-e10-c4.json'),
        data.PARENT / 'c_sweep_20261106'),
    5: (Path('/scratch/shsivaba/chen_epsilon1_10_c5_20261106/cells/D6-p6-e10-c5.json'),
        data.PARENT / 'epsilon1_10_c4_c5_20261106'),
}


def cells():
    return [(benchmark, count, epsilon) for benchmark, epsilons in EPSILONS.items()
            for count in DIMENSIONS for epsilon in epsilons]


def cases():
    return [(*cell, constant) for cell in cells() for constant in CONSTANTS]


def name(cell):
    return f'{cell[0]}-p{cell[1]}-e{cell[2]:g}'


def case_name(case):
    return name(case[:3]) + f'-c{case[3]}'


def seed(cell, repeat):
    if cell[0] == 'd6_archived':
        text = f'chen-real-v1|D6|{cell[1]}|{repeat}|42'
    else:
        text = f'chen-sprobes-c4c5-v1|{cell[0]}|{cell[1]}|{repeat}|42'
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], 'big')


def configuration(case):
    benchmark, count, epsilon, constant = case
    samples = (100000 if benchmark == 'd6_archived' else
               464809 if benchmark == 'd6_full' else 8000 * count)
    config = ENGINE.configuration(samples, count, epsilon, 'appendix_c1')
    config['gamma'] *= constant
    config['constant'] = constant
    return config


def manifest():
    parent = json.loads((data.PARENT / 'protocol.json').read_text())
    paths = [ROOT / filename for filename in
             ('data.py', 'run.py', 'test_data.py', 'test_run.py', 'DESIGN.md', 'run.sbatch')]
    paths += [data.PARENT / filename for filename in ('engine.py', 'prepare.py', 'verify.py', 'protocol.json')]
    paths += [ENGINE.PARENT / 'algorithm.py',
              data.prepare.SUPPLIED / 'utils/synthetic.py',
              data.prepare.SUPPLIED / 'utils/normalization.py',
              data.prepare.SUPPLIED / 'experiments/synthetic_common.py',
              data.EXTERNAL / 'probes_correlated_synthetic_eval.py',
              data.EXTERNAL / 'probes_realworld_eval.py',
              data.BASELINE / 'extension/run_extension.py',
              data.BASELINE / 'extension/mechanisms.py',
              data.BASELINE / 'extension/consolidated_report_20261103/summary.csv',
              data.EXTERNAL / 'results/correlated_synthetic_paper_format.csv',
              data.EXTERNAL / 'results/probes_realworld_large_datasets.csv',
              data.PARENT / 'data/D6.npz', data.PARENT / 'data/D6.json',
              STORAGE / 'inputs/d6_full.npz', STORAGE / 'inputs/d6_full.json',
              data.FULL_SOURCE]
    for filename in ('engine.py', 'prepare.py'):
        path = data.PARENT / filename
        if data.prepare.sha(path) != parent['sources'][str(path)]:
            raise ValueError('Frozen parent algorithm/preprocessing drift')
    for path, prior in REUSED.values():
        if json.loads((prior / 'audit.json').read_text())['status'] != 'passed':
            raise ValueError('Prior reuse audit is not passed')
        paths += [path, prior / 'protocol.json', prior / 'audit.json']
    return dict(schema=1, cases=[list(case) for case in cases()], repeats=REPEATS,
                sources={str(path): data.prepare.sha(path) for path in paths},
                settings={case_name(case): configuration(case) for case in cases()},
                storage=str(STORAGE), constants=list(CONSTANTS),
                reused_cases=[['d6_archived', 6, 10, constant] for constant in CONSTANTS],
                seeds='fixed dataset and noise seeds; common Chen noise across C and epsilon',
                failures='100 fixed attempts; retain failures; no success-only headline or retry',
                privacy='nominal approximate replace-one per fit; preprocessing not end-to-end private',
                runtime=dict(python=sys.version, executable=sys.executable,
                             numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__))


def registered(create=False):
    current = manifest()
    path = ROOT / 'protocol.json'
    if path.exists():
        if json.loads(path.read_text()) != current:
            raise ValueError('Frozen comparison input drift; refusing refresh')
    elif create:
        with path.open('x') as stream:
            json.dump(current, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write('\n')
    else:
        raise ValueError('Register before running')
    return current


def fingerprint(prepared_data):
    hasher = hashlib.sha256()
    for array in prepared_data[:4]:
        hasher.update(str((array.shape, array.dtype.str)).encode())
        hasher.update(np.ascontiguousarray(array).tobytes())
    hasher.update(json.dumps(prepared_data[-1], sort_keys=True).encode())
    return hasher.hexdigest()


@lru_cache(maxsize=1)
def fixed_data(benchmark, count):
    prepared_data = data.prepared(benchmark, count)
    return prepared_data, fingerprint(prepared_data), data.ols_rmse(prepared_data)


def inputs(cell, repeat):
    if cell[0] == 'iid':
        prepared_data = data.prepared(cell[0], cell[1], repeat)
        return prepared_data, fingerprint(prepared_data), data.ols_rmse(prepared_data)
    return fixed_data(cell[0], cell[1])


def compact(outcome, prepared_data):
    if outcome['status'] == 'failure':
        return dict(status='failure', stage=outcome['failure_stage'],
                    min_eigenvalue=min(outcome['steps'][-1]['eigenvalues'])
                    if outcome['failure_stage'].startswith('spectral_') else None)
    unused_design, unused_response, test, truth, info = prepared_data
    prediction = info['y_min'] + info['y_scale'] * (test @ np.asarray(outcome['coefficients']))
    rmse = float(np.sqrt(np.mean((prediction - truth) ** 2)))
    if not np.isfinite(rmse):
        raise ValueError('Nonfinite successful test metric')
    return dict(status='success', rmse=rmse, coefficients=outcome['coefficients'],
                prediction_sha256=hashlib.sha256(prediction.tobytes()).hexdigest())


@lru_cache(maxsize=2)
def prior_outcomes(constant):
    path, directory = REUSED[constant]
    saved = json.loads(path.read_text())
    checksum = saved.pop('checksum')
    if (checksum != data.prepare.digest(saved)
            or saved['protocol'] != data.prepare.digest(json.loads((directory / 'protocol.json').read_text()))
            or saved['cell'] != ['D6', 6, 10, constant]
            or len(saved['outcomes']) != REPEATS):
        raise ValueError('Invalid reused D6 cell')
    return saved['outcomes']


def read_record(path, cell, repeat, protocol_hash):
    saved = json.loads(path.read_text())
    checksum = saved.pop('checksum')
    if (checksum != data.prepare.digest(saved) or saved['cell'] != list(cell)
            or saved['repeat'] != repeat or saved['protocol'] != protocol_hash
            or saved['seed'] != seed(cell, repeat)
            or set(saved['outcomes']) != {'4', '5'}):
        raise ValueError(f'Corrupt or misidentified repeat: {path}')
    return saved


def execute(cell):
    frozen = json.loads((ROOT / 'protocol.json').read_text())
    protocol_hash = data.prepare.digest(frozen)
    directory = STORAGE / 'raw' / name(cell)
    directory.mkdir(parents=True, exist_ok=True)
    counts = {constant: 0 for constant in CONSTANTS}
    for repeat in range(REPEATS):
        path = directory / f'{repeat:03d}.json'
        if path.exists():
            record = read_record(path, cell, repeat, protocol_hash)
        else:
            prepared_data, data_hash, ols = inputs(cell, repeat)
            outcomes, sources = {}, {}
            for constant in CONSTANTS:
                if cell == ('d6_archived', 6, 10):
                    outcome = prior_outcomes(constant)[repeat]
                    sources[str(constant)] = 'reused audited archived-D6 cell'
                else:
                    config = frozen['settings'][case_name((*cell, constant))]
                    full = ENGINE.fit(prepared_data[0], prepared_data[1], seed(cell, repeat), config)
                    outcome = compact(full, prepared_data)
                    sources[str(constant)] = 'new Chen fit'
                outcomes[str(constant)] = outcome
            record = dict(cell=list(cell), repeat=repeat, seed=seed(cell, repeat),
                          protocol=protocol_hash, data_sha256=data_hash,
                          ols_rmse=ols, info=prepared_data[-1],
                          outcomes=outcomes, sources=sources)
            record['checksum'] = data.prepare.digest(record)
            data.prepare.atomic_json(path, record)
        for constant in CONSTANTS:
            counts[constant] += record['outcomes'][str(constant)]['status'] == 'success'
    print(f'{name(cell)} completed; successes C4={counts[4]}/100 C5={counts[5]}/100', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--register', action='store_true')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if args.register:
        data.ensure_full_snapshot()
    frozen = registered(create=args.register)
    if args.register or args.check:
        print(f'Checked {len(cases())} C4/C5 cases; protocol {data.prepare.digest(frozen)}', flush=True)
        return
    if args.workers < 1:
        raise ValueError('Workers must be positive')
    STORAGE.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(STORAGE).free < 2 * 1024 ** 3:
        raise ValueError('Scratch free-space reserve is below 2 GiB')
    started = time.monotonic()
    with (STORAGE / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ProcessPoolExecutor(max_workers=args.workers,
                                 mp_context=multiprocessing.get_context('spawn')) as pool:
            list(pool.map(execute, cells()))
        registered()
    print(f'All {len(cases()) * REPEATS} fixed attempts saved in {time.monotonic() - started:.1f}s', flush=True)


if __name__ == '__main__':
    main()