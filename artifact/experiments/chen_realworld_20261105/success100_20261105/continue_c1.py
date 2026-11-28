"""Continue the frozen C=1 seed streams until 100 successful fits per cell."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import gzip
import hashlib
import json
import multiprocessing
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import engine
import prepare
import run as parent

TARGET = 100
CHUNK = 100


def cells():
    return [cell for cell in parent.cells() if cell[3] == 'appendix_c1']


def advance(attempts, successes, record, target=TARGET):
    if successes >= target or record['repeat'] != attempts:
        raise ValueError('Attempt gap, duplicate, or record after target')
    status = record['outcome']['status']
    if status not in ('success', 'failure'):
        raise ValueError('Unknown outcome')
    return attempts+1, successes+(status == 'success')


def collect_chunk(attempts, successes, produce, target=TARGET, limit=CHUNK):
    records = []
    while successes < target and len(records) < limit:
        record = produce(attempts)
        attempts, successes = advance(attempts, successes, record, target)
        records.append(record)
    return records, attempts, successes


def registered(create=False):
    frozen = parent.registered()
    names = ('continue_c1.py', 'test_continue_c1.py', 'audit_success.py',
             'test_audit_success.py', 'DESIGN.md', 'run.sbatch')
    current = dict(parent_protocol=prepare.digest(frozen),
                   parent_audit_sha256=prepare.sha(ROOT.parent/'audit.json'),
                   sources={name: prepare.sha(ROOT/name) for name in names},
                   cells=[list(cell) for cell in cells()], target=TARGET, chunk=CHUNK,
                   stopping='first 100 successes, including original attempts 0..99',
                   estimand='test RMSE conditional on successful fit; not unconditional performance',
                   privacy='adaptive retries are NOT certified at the nominal single-attempt epsilon')
    path = ROOT/'protocol.json'
    if path.exists():
        if json.loads(path.read_text()) != current:
            raise ValueError('Continuation input drift')
    elif create:
        with path.open('x') as stream:
            stream.write(json.dumps(current, sort_keys=True, indent=2)+'\n')
    else:
        raise ValueError('Register continuation before execution')
    return current, frozen


def validate(record, cell, repeat, protocol):
    result = dict(record)
    checksum = result.pop('checksum')
    if (checksum != prepare.digest(result) or result['cell'] != list(cell)
            or result['repeat'] != repeat or result['protocol'] != protocol
            or result['seed'] != parent.seed(cell[0], cell[1], repeat)):
        raise ValueError('Invalid continuation record')
    return result


def parent_records(cell, frozen, audit):
    protocol = prepare.digest(frozen)
    for repeat in range(parent.REPEATS):
        path = ROOT.parent/'raw'/parent.key(cell)/f'{repeat:03d}.json'
        if prepare.sha(path) != audit['raw_hashes'][str(path.relative_to(ROOT.parent))]:
            raise ValueError('Parent attempt changed')
        yield parent.read_record(path, cell, repeat, protocol)


def extra_records(cell, protocol):
    expected = parent.REPEATS
    for path in sorted((ROOT/'raw'/parent.key(cell)).glob('*.json.gz')):
        if path.name != f'{expected:012d}.json.gz':
            raise ValueError('Journal gap')
        with gzip.open(path, 'rt') as stream:
            records = json.load(stream)
        if not 1 <= len(records) <= CHUNK:
            raise ValueError('Invalid chunk size')
        for record in records:
            yield validate(record, cell, expected, protocol)
            expected += 1


def write_chunk(path, records):
    if path.exists():
        raise ValueError('Refuse to replace saved attempts')
    if shutil.disk_usage(ROOT).free < 2*1024**3:
        raise RuntimeError('Less than 2 GiB free; preserve progress and stop')
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        with gzip.GzipFile(fileobj=stream, mode='wb', mtime=0) as compressed:
            compressed.write(json.dumps(records, sort_keys=True, allow_nan=False).encode())
    temporary.replace(path)


def execute(cell):
    protocol = json.loads((ROOT/'protocol.json').read_text())
    frozen = json.loads((ROOT.parent/'protocol.json').read_text())
    audit = json.loads((ROOT.parent/'audit.json').read_text())
    protocol_hash = prepare.digest(protocol)
    attempts, successes = 0, 0
    for record in parent_records(cell, frozen, audit):
        attempts, successes = advance(attempts, successes, record)
    for record in extra_records(cell, protocol_hash):
        attempts, successes = advance(attempts, successes, record)
    if successes == TARGET:
        print(f'Complete {parent.key(cell)}: {successes}/{attempts}', flush=True)
        return
    features, target, names = prepare.inputs(cell[0])
    design, response, test, truth, info = prepare.prepared(features, target, names, cell[1])
    config = frozen['settings'][parent.key(cell)]
    directory = ROOT/'raw'/parent.key(cell)
    directory.mkdir(parents=True, exist_ok=True)

    def produce(repeat):
        seed = parent.seed(cell[0], cell[1], repeat)
        outcome = engine.fit(design, response, seed, config)
        if outcome['status'] == 'success':
            prediction = info['y_min']+info['y_scale']*(test @ np.array(outcome['coefficients']))
            outcome['rmse'] = float(np.sqrt(np.mean((prediction-truth)**2)))
            if not np.isfinite(outcome['rmse']):
                raise ValueError('Nonfinite metric')
            outcome['prediction_sha256'] = hashlib.sha256(prediction.tobytes()).hexdigest()
        else:
            outcome['rmse'] = None
        record = dict(cell=list(cell), repeat=repeat, seed=seed, protocol=protocol_hash, outcome=outcome)
        record['checksum'] = prepare.digest(record)
        return record

    while successes < TARGET:
        start = attempts
        records, attempts, successes = collect_chunk(attempts, successes, produce)
        write_chunk(directory/f'{start:012d}.json.gz', records)
        prepare.atomic_json(ROOT/'progress'/f'{parent.key(cell)}.json',
                            dict(cell=list(cell), attempts=attempts, successes=successes,
                                 complete=successes == TARGET))
        if successes == TARGET or attempts % 10000 == 0:
            print(f'Progress {parent.key(cell)}: {successes}/{attempts}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--register', action='store_true')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    registered(create=args.register)
    if args.register:
        print('Registered 72 C=1 cells, target 100 successes each', flush=True)
        return
    (ROOT/'progress').mkdir(exist_ok=True)
    with (ROOT/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            list(pool.map(execute, cells()))
        registered()


if __name__ == '__main__':
    main()