"""Fixed-attempt Chen C=4 completion for the missing Option A cells."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import fcntl
import hashlib
import io
import json
import multiprocessing
from pathlib import Path
from statistics import mean, stdev
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
DATA = Path('/scratch/shsivaba/chen_epsilon05_c4_20261107')
sys.path.insert(0, str(PARENT))
import engine
import prepare
import run as parent_run

REPEATS = 100
CELLS = [(dataset, count) for dataset in ('D1', 'D2', 'D3', 'D4', 'D5')
         for count in range(1, 7)]


def name(cell):
    return f'{cell[0]}-p{cell[1]}-e0.5-c4'


def configuration(cell):
    receipt = json.loads((PARENT / 'data' / f'{cell[0]}.json').read_text())
    samples = receipt['preprocessing'][cell[1] - 1]['n_train']
    config = engine.configuration(samples, cell[1], 0.5, 'appendix_c1')
    config['gamma'] *= 4
    return config


def registered(create=False):
    parent = parent_run.registered()
    current = dict(parent_protocol=prepare.digest(parent), repeats=REPEATS,
                   epsilon=0.5, constant=4, cells=[list(cell) for cell in CELLS],
                   settings={name(cell): configuration(cell) for cell in CELLS},
                   sources={filename: prepare.sha(HERE / filename)
                            for filename in ('run_missing.py', 'run.sbatch', 'DESIGN.md')},
                   output=str(DATA), seed_rule='parent chen-real-v1; fixed attempts 0..99')
    path = HERE / 'protocol.json'
    if path.exists():
        assert json.loads(path.read_text()) == current, 'Frozen protocol drift'
    elif create:
        with path.open('x') as stream:
            json.dump(current, stream, sort_keys=True, indent=2)
    else:
        raise ValueError('Register before execution')
    return current


def outcomes(cell):
    features, target, names = prepare.inputs(cell[0])
    design, response, test, truth, info = prepare.prepared(features, target, names, cell[1])
    config = configuration(cell)
    assert design.shape[0] == config['samples']
    records = []
    for repeat in range(REPEATS):
        seed = parent_run.seed(cell[0], cell[1], repeat)
        outcome = engine.fit(design, response, seed, config)
        if outcome['status'] == 'success':
            prediction = info['y_min'] + info['y_scale'] * (test @ np.asarray(outcome['coefficients']))
            rmse = float(np.sqrt(np.mean((prediction - truth) ** 2)))
            assert np.isfinite(rmse)
            records.append(dict(repeat=repeat, seed=seed, status='success', rmse=rmse,
                                coefficients=outcome['coefficients'],
                                prediction_sha256=hashlib.sha256(prediction.tobytes()).hexdigest()))
        else:
            records.append(dict(repeat=repeat, seed=seed, status='failure',
                                stage=outcome['failure_stage'], error=outcome['error']))
    return records


def execute(cell):
    protocol = json.loads((HERE / 'protocol.json').read_text())
    path = DATA / 'cells' / f'{name(cell)}.json'
    if path.exists():
        saved = json.loads(path.read_text())
        checksum = saved.pop('checksum')
        assert checksum == prepare.digest(saved)
        assert saved['cell'] == list(cell) and saved['protocol'] == prepare.digest(protocol)
        assert len(saved['outcomes']) == REPEATS
    else:
        saved = dict(cell=list(cell), protocol=prepare.digest(protocol), outcomes=outcomes(cell))
        saved['checksum'] = prepare.digest(saved)
        prepare.atomic_json(path, saved)
    print(f'Completed {name(cell)}', flush=True)


def verify(cell):
    path = DATA / 'cells' / f'{name(cell)}.json'
    saved = json.loads(path.read_text())
    checksum = saved.pop('checksum')
    assert checksum == prepare.digest(saved)
    assert saved['cell'] == list(cell)
    assert saved['protocol'] == prepare.digest(json.loads((HERE / 'protocol.json').read_text()))
    replayed = outcomes(cell)
    assert replayed == saved['outcomes'], f'Replay mismatch: {name(cell)}'
    values = [record['rmse'] for record in replayed if record['status'] == 'success']
    failures = Counter(record['stage'] for record in replayed if record['status'] == 'failure')
    print(f'Verified {name(cell)}: {len(values)}/100', flush=True)
    return dict(dataset=cell[0], p=cell[1], epsilon=0.5, constant=4,
                successes=len(values), failures=REPEATS - len(values),
                mean_rmse=mean(values) if len(values) == REPEATS else None,
                sample_sd=stdev(values) if len(values) == REPEATS else None,
                failure_stages=dict(failures), raw_sha256=prepare.sha(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--register', action='store_true')
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    protocol = registered(create=args.register)
    assert len(CELLS) == len(set(CELLS)) == 30
    for cell in CELLS:
        config = configuration(cell)
        base = engine.configuration(config['samples'], cell[1], 0.5, 'appendix_c1')
        assert config['gamma'] == 4 * base['gamma']
        assert engine.gaussian_delta(0.5, config['sigma']) <= config['beta'] / 2
        assert len({parent_run.seed(cell[0], cell[1], repeat) for repeat in range(REPEATS)}) == REPEATS
    if args.register or args.preflight:
        print('PASS: 30 cells, C=4, epsilon=0.5, 100 fixed seeds, parent hashes and calibration checked')
        return
    (DATA / 'cells').mkdir(parents=True, exist_ok=True)
    with (DATA / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ProcessPoolExecutor(max_workers=args.workers,
                                 mp_context=multiprocessing.get_context('spawn')) as pool:
            if not args.check:
                list(pool.map(execute, CELLS))
            rows = list(pool.map(verify, CELLS))
        assert registered() == protocol
        stream = io.StringIO()
        fields = ['dataset', 'p', 'epsilon', 'constant', 'successes', 'failures', 'mean_rmse', 'sample_sd']
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows({field: row[field] for field in fields} for row in rows)
        audit = dict(status='passed', protocol_digest=prepare.digest(protocol), attempts=3000,
                     failures=sum(row['failures'] for row in rows), cells=rows)
        lines = ['# Chen C=4, epsilon=0.5: Missing Option A Cells', '',
                 '100 fixed attempts per setting; original-unit mean test RMSE and sample SD.',
                 'All outcomes replayed using the same engine; coefficients and prediction hashes checked.',
                 'Failed settings have no success-conditioned mean. No tuning or retries.', '',
                 '| Dataset | p | Successes | Mean RMSE | Sample SD |',
                 '| --- | ---: | ---: | ---: | ---: |']
        for row in rows:
            metric = f"{row['mean_rmse']:.6f}" if row['mean_rmse'] is not None else 'N/A'
            spread = f"{row['sample_sd']:.6f}" if row['sample_sd'] is not None else 'N/A'
            lines.append(f"| {row['dataset']} | {row['p']} | {row['successes']}/100 | {metric} | {spread} |")
        lines += ['', 'C=4 was selected in earlier exploratory comparisons; this run fixes it in advance.',
                  'Train-derived feature selection and normalization are not end-to-end private.',
                  'Chen uses approximate replace-one privacy; PROBES uses pure add/remove privacy.',
                  'This calibration does not certify the paper\'s unspecified theorem constants.', '']
        exports = {'cells.csv': stream.getvalue(), 'RESULTS.md': '\n'.join(lines),
                   'audit.json': json.dumps(audit, sort_keys=True, indent=2) + '\n'}
        for filename, content in exports.items():
            path = HERE / filename
            if args.check:
                assert path.read_text() == content, f'Export drift: {filename}'
            else:
                path.write_text(content)
        print(f"PASS: {audit['attempts']} replayed attempts; {audit['failures']} failures", flush=True)


if __name__ == '__main__':
    main()