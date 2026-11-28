"""Complete the twelve absent archived-size Covertype Chen C4 cells."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import fcntl
import hashlib
import io
import json
import math
import multiprocessing
import os
from pathlib import Path
import shutil
from statistics import mean, stdev
import sys

import numpy as np
import scipy
import sklearn

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / 'chen_realworld_20261105'
STORAGE = Path('/scratch/shsivaba/chen_covertype_missing_c4_20261107')
sys.path.insert(0, str(PARENT))
import engine
import prepare
import run as parent_run
import verify as parent_verify

REPEATS = 100
CELLS = [(count, 0.5) for count in range(1, 7)] + [
    (count, epsilon) for count in (12, 24) for epsilon in (0.1, 0.5, 1.0)]


def name(cell):
    return f'D6-p{cell[0]}-e{cell[1]:g}-c4'


def configuration(cell):
    result = engine.configuration(100000, cell[0], cell[1], 'appendix_c1')
    result['gamma'] *= 4
    return result


def fingerprint(prepared_data):
    hasher = hashlib.sha256()
    for array in prepared_data[:4]:
        hasher.update(str((array.shape, array.dtype.str)).encode())
        hasher.update(np.ascontiguousarray(array).tobytes())
    hasher.update(json.dumps(prepared_data[-1], sort_keys=True).encode())
    return hasher.hexdigest()


def manifest():
    parent = parent_run.registered()
    paths = [HERE / filename for filename in
             ('run_missing.py', 'test_missing.py', 'DESIGN.md', 'run.sbatch')]
    paths += [PARENT / filename for filename in
              ('engine.py', 'prepare.py', 'run.py', 'verify.py', 'protocol.json')]
    paths += [PARENT / 'data/D6.npz', PARENT / 'data/D6.json',
              engine.PARENT / 'algorithm.py',
              prepare.SUPPLIED / 'utils/normalization.py']
    return dict(schema=1, parent_protocol=prepare.digest(parent),
                cells=[list(cell) for cell in CELLS], repeats=REPEATS, constant=4,
                settings={name(cell): configuration(cell) for cell in CELLS},
                sources={str(path): prepare.sha(path) for path in paths},
                output=str(STORAGE), n_train=100000, n_test=25000,
                seed_rule='chen-real-v1|D6|p|repeat|42; repeat=0..99',
                failures='Fixed attempts; retain all failures; no retry or success-only mean.',
                metric='Mean per-fit RMSE for p<=6; sqrt(mean test MSE) for p=12,24.',
                privacy='Approximate replace-one per fit, conditional on fixed train-derived preprocessing.',
                runtime=dict(python=sys.version, executable=sys.executable,
                             numpy=np.__version__, scipy=scipy.__version__,
                             sklearn=sklearn.__version__))


def registered(create=False):
    current = manifest()
    path = HERE / 'protocol.json'
    if path.exists():
        assert json.loads(path.read_text()) == current, 'Frozen completion input drift'
    elif create:
        with path.open('x') as stream:
            json.dump(current, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write('\n')
    else:
        raise ValueError('Register before production')
    return current


def prepared(count):
    result = prepare.prepared(*prepare.inputs('D6'), count)
    assert result[0].shape == (100000, count + 1)
    assert result[2].shape == (25000, count + 1)
    return result


def outcome(prepared_data, cell, repeat):
    design, response, test, truth, info = prepared_data
    result = engine.fit(design, response, parent_run.seed('D6', cell[0], repeat),
                        configuration(cell))
    if result['status'] == 'success':
        prediction = info['y_min'] + info['y_scale'] * (test @ np.asarray(result['coefficients']))
        result['rmse'] = float(np.sqrt(np.mean((prediction - truth) ** 2)))
        assert np.isfinite(result['rmse'])
        result['prediction_sha256'] = hashlib.sha256(prediction.tobytes()).hexdigest()
    else:
        result['rmse'] = None
    return result


def read_record(path, cell, protocol):
    saved = json.loads(path.read_text())
    checksum = saved.pop('checksum')
    assert checksum == prepare.digest(saved), 'Raw checksum mismatch'
    assert saved['cell'] == list(cell) and saved['protocol'] == prepare.digest(protocol)
    assert len(saved['outcomes']) == REPEATS
    assert [record['repeat'] for record in saved['outcomes']] == list(range(REPEATS))
    assert [record['seed'] for record in saved['outcomes']] == [
        parent_run.seed('D6', cell[0], repeat) for repeat in range(REPEATS)]
    return saved


def execute(cell):
    protocol = json.loads((HERE / 'protocol.json').read_text())
    path = STORAGE / 'cells' / (name(cell) + '.json')
    if path.exists():
        read_record(path, cell, protocol)
    else:
        prepared_data = prepared(cell[0])
        records = [dict(repeat=repeat, seed=parent_run.seed('D6', cell[0], repeat),
                        outcome=outcome(prepared_data, cell, repeat))
                   for repeat in range(REPEATS)]
        saved = dict(cell=list(cell), protocol=prepare.digest(protocol),
                     data_sha256=fingerprint(prepared_data), preprocessing=prepared_data[-1],
                     outcomes=records)
        saved['checksum'] = prepare.digest(saved)
        prepare.atomic_json(path, saved)
    print('Completed ' + name(cell), flush=True)


def summary(cell, records):
    values = [record['outcome']['rmse'] for record in records
              if record['outcome']['status'] == 'success']
    failures = Counter(record['outcome']['failure_stage'] for record in records
                       if record['outcome']['status'] == 'failure')
    complete = len(values) == REPEATS
    return dict(dataset='D6', p=cell[0], epsilon=cell[1], constant=4,
                n_train=100000, n_test=25000, attempts=len(records),
                successes=len(values), failures=sum(failures.values()),
                mean_rmse=mean(values) if complete else None,
                root_mean_mse=math.sqrt(mean(value ** 2 for value in values)) if complete else None,
                sample_sd=stdev(values) if complete else None,
                failure_stages=dict(failures))


def verify(cell):
    protocol = json.loads((HERE / 'protocol.json').read_text())
    path = STORAGE / 'cells' / (name(cell) + '.json')
    saved = read_record(path, cell, protocol)
    prepared_data = prepared(cell[0])
    assert saved['data_sha256'] == fingerprint(prepared_data)
    assert saved['preprocessing'] == prepared_data[-1]
    design, response, test, truth, info = prepared_data
    for record in saved['outcomes']:
        actual = record['outcome']
        assert outcome(prepared_data, cell, record['repeat']) == actual
        coefficients = parent_verify.replay(design, response, configuration(cell),
                                             record['seed'], actual)
        if coefficients is None:
            assert actual['rmse'] is None
        else:
            prediction = info['y_min'] + info['y_scale'] * (test @ np.asarray(actual['coefficients']))
            assert hashlib.sha256(prediction.tobytes()).hexdigest() == actual['prediction_sha256']
            assert float(np.sqrt(np.mean((prediction - truth) ** 2))) == actual['rmse']
            independent = info['y_min'] + info['y_scale'] * (test @ coefficients)
            parent_verify.close(actual['rmse'], np.sqrt(np.mean((independent - truth) ** 2)))
    result = summary(cell, saved['outcomes'])
    result['raw_sha256'] = prepare.sha(path)
    print(f"Verified {name(cell)}: {result['successes']}/100", flush=True)
    return result


def preflight():
    current = manifest()
    assert len(CELLS) == len(set(CELLS)) == 12
    prepared_cache = {count: prepared(count) for count in sorted({cell[0] for cell in CELLS})}
    for cell in CELLS:
        config = configuration(cell)
        base = engine.configuration(100000, cell[0], cell[1], 'appendix_c1')
        assert config['gamma'] == 4 * base['gamma']
        assert engine.gaussian_delta(cell[1], config['sigma']) <= config['beta'] / 2
        result = outcome(prepared_cache[cell[0]], cell, 0)
        parent_verify.replay(*prepared_cache[cell[0]][:2], config,
                             parent_run.seed('D6', cell[0], 0), result)
    for count in (6, 12, 24):
        path = Path('/scratch/shsivaba/chen_sprobes_comparison_c4_c5_20261106/raw') / f'd6_archived-p{count}-e10/000.json'
        saved = json.loads(path.read_text())
        checksum = saved.pop('checksum')
        assert checksum == prepare.digest(saved)
        actual = outcome(prepared_cache[count], (count, 10.0), 0)
        prior = saved['outcomes']['4']
        assert actual['coefficients'] == prior['coefficients']
        assert actual['rmse'] == prior['rmse']
        assert actual['prediction_sha256'] == prior['prediction_sha256']
    record = dict(status='passed', cells=12, independent_replays=12,
                  existing_archived_cell_anchors=3,
                  manifest_digest=prepare.digest(current),
                  preprocessing={str(count): info[-1] for count, info in prepared_cache.items()})
    prepare.atomic_json(HERE / 'preflight.json', record)
    print('PASS: twelve real-shape preflights and three exact prior archived-size anchors', flush=True)


def export(rows, protocol, check):
    fields = ['dataset', 'p', 'epsilon', 'constant', 'n_train', 'n_test', 'attempts',
              'successes', 'failures', 'mean_rmse', 'root_mean_mse', 'sample_sd']
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows({field: row[field] for field in fields} for row in rows)
    audit = dict(status='passed', protocol_digest=prepare.digest(protocol),
                 attempts=sum(row['attempts'] for row in rows),
                 successful_replays=sum(row['successes'] for row in rows),
                 reproduced_failures=sum(row['failures'] for row in rows), cells=rows)
    lines = ['# Missing Covertype Chen C4 Results', '',
             '100 fixed attempts per cell; archived-size 100000/25000 seed-42 split.',
             'Every saved outcome regenerated exactly and independently replayed with SciPy.',
             'Both RMSE aggregations exported; no success-only mean, retries, tuning, or baseline refits.', '',
             '| p | Epsilon | Successes | Mean RMSE | Root Mean MSE |',
             '| ---: | ---: | ---: | ---: | ---: |']
    for row in rows:
        values = [f"{row[field]:.6f}" if row[field] is not None else 'N/A'
                  for field in ('mean_rmse', 'root_mean_mse')]
        lines.append(f"| {row['p']} | {row['epsilon']:g} | {row['successes']}/100 | {' | '.join(values)} |")
    lines += ['', 'C4 is fixed from the previous exploratory choice, not a newly optimized setting.',
              'Chen uses approximate replace-one privacy conditional on train-derived preprocessing,',
              'not end-to-end pure add/remove privacy or certified unspecified theorem constants.',
              'Existing experiments and manuscript values are not overwritten.', '']
    contents = {'cells.csv': stream.getvalue(), 'RESULTS.md': '\n'.join(lines),
                'audit.json': json.dumps(audit, sort_keys=True, indent=2) + '\n'}
    for filename, content in contents.items():
        path = HERE / filename
        if check:
            assert path.read_text() == content, 'Export drift: ' + filename
        else:
            path.write_text(content)
    print(f"PASS: {audit['attempts']} audited attempts; {audit['reproduced_failures']} failures", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--register', action='store_true')
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    assert all(os.environ.get(name) == '1' for name in
               ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'))
    if args.preflight:
        preflight()
        return
    protocol = registered(create=args.register)
    if args.register:
        print('Registered twelve missing C4 cells; no production fits executed', flush=True)
        return
    assert 1 <= args.workers <= 8
    (STORAGE / 'cells').mkdir(parents=True, exist_ok=True)
    assert shutil.disk_usage(STORAGE).free > 2 * 1024 ** 3
    with (STORAGE / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ProcessPoolExecutor(max_workers=args.workers,
                                 mp_context=multiprocessing.get_context('spawn')) as pool:
            if not args.check:
                list(pool.map(execute, CELLS))
            rows = list(pool.map(verify, CELLS))
        assert registered() == protocol
        export(rows, protocol, args.check)


if __name__ == '__main__':
    main()