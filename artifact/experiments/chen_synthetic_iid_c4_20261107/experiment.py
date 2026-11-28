"""Fixed Chen C4 additions for the retained eighteen-cell IID MSE table."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import fcntl
import hashlib
import importlib.util
import io
import json
import math
import multiprocessing
import os
from pathlib import Path
from statistics import mean, stdev
import sys
import time

import numpy as np
import scipy
import sklearn

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent / 'chen_realworld_20261105'
PRIOR = ROOT.parent / 'chen_sprobes_comparison_c4_c5_20261106'
PRIOR_RAW = Path('/scratch/shsivaba/chen_sprobes_comparison_c4_c5_20261106/raw/iid-p6-e1')
sys.path.insert(0, str(PARENT))
import engine
import prepare

from experiments.synthetic_common import _cell_seed
from utils.synthetic import generate_iid_linear, split_train_test

REPEATS = 100
MULTIPLIERS = (2000, 5000, 10000)
REUSED_CELL = (6, 10000)


def cells():
    return [(count, multiplier) for count in range(1, 7) for multiplier in MULTIPLIERS]


def key(cell):
    return f'iid-p{cell[0]}-m{cell[1]}-e1-c4'


def noise_seed(cell, repeat):
    text = f'chen-sprobes-c4c5-v1|iid|{cell[0]}|{repeat}|42'
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], 'big')


def configuration(cell):
    config = engine.configuration(4 * cell[0] * cell[1] // 5, cell[0], 1, 'appendix_c1')
    config['gamma'] *= 4
    config['constant'] = 4
    return config


def prepared(cell, repeat):
    count, multiplier = cell
    seed = _cell_seed(42, count, multiplier, repeat)
    features, target, unused_truth = generate_iid_linear(count * multiplier, count, seed=seed)
    train, response, test, truth = split_train_test(features, target)
    return (np.column_stack((np.ones(len(train)), train)), response,
            np.column_stack((np.ones(len(test)), test)), truth,
            dict(y_min=0., y_scale=1., n_train=len(train), n_test=len(test),
                 data_seed=seed, selected_indices=list(range(count))))


def fingerprint(prepared_data):
    hasher = hashlib.sha256()
    for array in prepared_data[:4]:
        hasher.update(str((array.shape, array.dtype.str)).encode())
        hasher.update(np.ascontiguousarray(array).tobytes())
    hasher.update(json.dumps(prepared_data[-1], sort_keys=True).encode())
    return hasher.hexdigest()


def metrics(outcome, prepared_data):
    if outcome['status'] == 'failure':
        return dict(mse=None, rmse=None, prediction_sha256=None)
    prediction = prepared_data[2] @ np.asarray(outcome['coefficients'])
    mse = float(np.mean((prediction - prepared_data[3]) ** 2))
    if not math.isfinite(mse):
        raise ValueError('Nonfinite successful prediction metric')
    return dict(mse=mse, rmse=math.sqrt(mse),
                prediction_sha256=hashlib.sha256(prediction.tobytes()).hexdigest())


def prior_record(repeat):
    path = PRIOR_RAW / f'{repeat:03d}.json'
    saved = json.loads(path.read_text())
    checksum = saved.pop('checksum')
    prior = json.loads((PRIOR / 'protocol.json').read_text())
    if (checksum != prepare.digest(saved) or saved['cell'] != ['iid', 6, 1]
            or saved['repeat'] != repeat or saved['protocol'] != prepare.digest(prior)
            or saved['seed'] != noise_seed(REUSED_CELL, repeat)
            or prior['settings']['iid-p6-e1-c4'] != configuration(REUSED_CELL)
            or json.loads((PRIOR / 'audit.json').read_text())['status'] != 'passed'):
        raise ValueError('Invalid prior IID reuse record')
    return path, saved


def manifest():
    paths = [ROOT / name for name in ('experiment.py', 'test_experiment.py', 'DESIGN.md', 'run.sbatch')]
    paths += [PARENT / name for name in ('engine.py', 'prepare.py', 'verify.py', 'run.py', 'protocol.json')]
    paths += [engine.PARENT / 'algorithm.py', prepare.SUPPLIED / 'utils/synthetic.py',
              prepare.SUPPLIED / 'experiments/synthetic_common.py',
              prepare.SUPPLIED / 'utils/normalization.py', PRIOR / 'protocol.json',
              PRIOR / 'audit.json', PRIOR / 'summary.csv']
    paths += [PRIOR_RAW / f'{repeat:03d}.json' for repeat in range(REPEATS)]
    parent = json.loads((PARENT / 'protocol.json').read_text())
    for filename in ('engine.py', 'prepare.py'):
        path = PARENT / filename
        if prepare.sha(path) != parent['sources'][str(path)]:
            raise ValueError('Frozen Chen engine/preprocessing drift')
    if json.loads((PRIOR / 'audit.json').read_text())['status'] != 'passed':
        raise ValueError('Prior reuse audit has not passed')
    return dict(schema=1, cases=[list(cell) for cell in cells()], repeats=REPEATS,
                sources={str(path): prepare.sha(path) for path in paths},
                settings={key(cell): configuration(cell) for cell in cells()},
                reused_cell=list(REUSED_CELL), new_production_attempts=1700,
                reused_attempts=100, constant=4, epsilon=1,
                data='supplied IID generator; _cell_seed(42,p,multiplier,repeat); sequential 80/20',
                noise='unchanged earlier IID SHA256 seed; common noise across sample sizes',
                metric='mean per-fit test MSE, displayed times 1000; no RMSE substitution',
                failures='100 fixed attempts; no replacement, PSD repair or success-only mean',
                privacy='nominal approximate replace-one per fit; not pure add/remove',
                runtime=dict(python=sys.version, executable=sys.executable,
                             numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__))


def registered(create=False):
    current = manifest()
    path = ROOT / 'protocol.json'
    if path.exists():
        if json.loads(path.read_text()) != current:
            raise ValueError('Frozen IID input drift; refusing refresh')
    elif create:
        with path.open('x') as stream:
            stream.write(json.dumps(current, indent=2, sort_keys=True, allow_nan=False) + '\n')
    else:
        raise ValueError('Register before production')
    return current


def read_record(path, cell, repeat, protocol):
    record = json.loads(path.read_text())
    checksum = record.pop('checksum')
    if (checksum != prepare.digest(record) or record['cell'] != list(cell)
            or record['repeat'] != repeat or record['protocol'] != protocol
            or record['noise_seed'] != noise_seed(cell, repeat)):
        raise ValueError('Corrupt or misidentified IID outcome')
    return record


def execute(cell):
    frozen = json.loads((ROOT / 'protocol.json').read_text())
    digest = prepare.digest(frozen)
    directory = ROOT / 'raw' / key(cell)
    directory.mkdir(parents=True, exist_ok=True)
    successes = 0
    with (directory / 'cell.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for repeat in range(REPEATS):
            path = directory / f'{repeat:03d}.json'
            if path.exists():
                record = read_record(path, cell, repeat, digest)
            else:
                dataset = prepared(cell, repeat)
                data_hash = fingerprint(dataset)
                if cell == REUSED_CELL:
                    prior_path, prior = prior_record(repeat)
                    if prior['data_sha256'] != data_hash or prior['info'] != dataset[-1]:
                        raise ValueError('Reused IID data fingerprint does not match')
                    outcome = dict(prior['outcomes']['4'])
                    measured = metrics(outcome, dataset)
                    if (outcome.get('rmse') != measured['rmse']
                            or outcome.get('prediction_sha256') != measured['prediction_sha256']):
                        raise ValueError('Reused IID metric/prediction drift')
                    outcome.update(measured)
                    source = str(prior_path)
                else:
                    outcome = engine.fit(dataset[0], dataset[1], noise_seed(cell, repeat),
                                         frozen['settings'][key(cell)])
                    outcome.update(metrics(outcome, dataset))
                    source = 'new fixed Chen C4 fit'
                record = dict(cell=list(cell), repeat=repeat, protocol=digest,
                              noise_seed=noise_seed(cell, repeat), data_sha256=data_hash,
                              info=dataset[-1], outcome=outcome, source=source)
                record['checksum'] = prepare.digest(record)
                prepare.atomic_json(path, record)
            successes += record['outcome']['status'] == 'success'
    print(f'{key(cell)} complete: {successes}/100 successes', flush=True)


def summarize(cell, records):
    outcomes = [record['outcome'] for record in records]
    values = [outcome['mse'] for outcome in outcomes if outcome['status'] == 'success']
    complete = len(records) == REPEATS and len(values) == REPEATS
    mse = mean(values) if complete else None
    return dict(p=cell[0], n_multiplier=cell[1], n_total=cell[0] * cell[1],
                n_train=4 * cell[0] * cell[1] // 5, n_test=cell[0] * cell[1] // 5,
                epsilon=1, constant=4, attempts=len(records), successes=len(values),
                failures=len(records) - len(values), reused=cell == REUSED_CELL,
                mean_test_mse=mse, mse_times_1000=1000 * mse if complete else None,
                sample_sd_mse=stdev(values) if complete else None,
                mean_rmse=mean(outcome['rmse'] for outcome in outcomes) if complete else None,
                rmse_from_mean_mse=math.sqrt(mse) if complete else None)


def replay_module():
    sys.path.insert(0, str(PARENT))
    spec = importlib.util.spec_from_file_location('chen_iid_independent_replay', PARENT / 'verify.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_cell(cell):
    frozen = json.loads((ROOT / 'protocol.json').read_text())
    digest = prepare.digest(frozen)
    config = frozen['settings'][key(cell)]
    independent = replay_module()
    records, hashes = [], {}
    directory = ROOT / 'raw' / key(cell)
    if {path.name for path in directory.glob('*.json')} != {f'{repeat:03d}.json' for repeat in range(REPEATS)}:
        raise ValueError('Incomplete IID production cell')
    for repeat in range(REPEATS):
        path = directory / f'{repeat:03d}.json'
        record = read_record(path, cell, repeat, digest)
        dataset = prepared(cell, repeat)
        if record['data_sha256'] != fingerprint(dataset) or record['info'] != dataset[-1]:
            raise ValueError('IID generator or split mismatch')
        outcome = record['outcome']
        if cell == REUSED_CELL:
            prior_path, prior = prior_record(repeat)
            expected = dict(prior['outcomes']['4'])
            expected.update(metrics(expected, dataset))
            if record['source'] != str(prior_path) or outcome != expected:
                raise ValueError('IID reuse witness changed')
            witness = engine.fit(dataset[0], dataset[1], record['noise_seed'], config)
            compact = {name: witness[name] for name in ('status', 'coefficients')}
            compact.update(metrics(witness, dataset))
            for name in compact:
                if compact[name] != outcome[name]:
                    raise ValueError('Prior fit did not replay exactly')
        else:
            witness = outcome
            if record['source'] != 'new fixed Chen C4 fit':
                raise ValueError('Unknown outcome source')
        coefficients = independent.replay(dataset[0], dataset[1], config,
                                          record['noise_seed'], witness)
        measured = metrics(outcome, dataset)
        for name in measured:
            if measured[name] != outcome[name]:
                raise ValueError('Saved MSE or prediction hash changed')
        if coefficients is not None:
            predicted = dataset[2] @ coefficients
            independent.close(predicted, dataset[2] @ np.asarray(outcome['coefficients']))
            independent.close(np.mean((predicted - dataset[3]) ** 2), outcome['mse'])
        elif outcome['mse'] is not None:
            raise ValueError('Failed fit has a numerical table metric')
        hashes[str(path.relative_to(ROOT))] = prepare.sha(path)
        records.append(record)
    return dict(summary=summarize(cell, records), raw_hashes=hashes)


def render(rows):
    lines = ['# Chen C4: Retained IID Table', '',
             'p=1..6; total n=2000p,5000p,10000p; epsilon=1; 100 fixed attempts/cell.',
             'Mean per-fit test MSE times 1000, not RMSE. Existing baseline cells are not refit.',
             'C4 remains exploratory and unranked. No replacement or PSD repair.', '',
             '| p | n=2000p | n=5000p | n=10000p |',
             '| ---: | ---: | ---: | ---: |']
    selected = {(row['p'], row['n_multiplier']): row for row in rows}
    for count in range(1, 7):
        values = []
        for multiplier in MULTIPLIERS:
            row = selected[count, multiplier]
            values.append(f"{row['mse_times_1000']:.3f}" if row['successes'] == REPEATS
                          else f"N/A ({row['successes']}/100)")
        lines.append(f'| {count} | ' + ' | '.join(values) + ' |')
    lines += ['', '1,700 new production fits plus 100 unchanged reused IID p6/n60000 fits.',
              'Every outcome, dataset fingerprint and split is checked; numerical replay uses',
              'the frozen independent SciPy verifier. Failed attempts remain in raw records.',
              'The supplied public [0,1] data recipe is used without an additional train-min/max',
              'transformation, matching the supplied IID runner rather than refitting baselines.',
              'Chen uses approximate replace-one privacy with delta=min(1e-6,n_train^-2);',
              'PROBES uses pure add/remove privacy. Fixed research seeds/witnesses are not DP releases.',
              'C4 does not certify unspecified theorem constants or a held-out tuning rule.', '',
              'See [DESIGN.md](DESIGN.md), [summary.csv](summary.csv), [audit.json](audit.json)',
              'and [protocol.json](protocol.json).', '']
    return '\n'.join(lines)


def verify(workers, check):
    frozen = registered()
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        checked = list(pool.map(verify_cell, cells()))
    rows = [item['summary'] for item in checked]
    raw_hashes = {name: value for item in checked for name, value in item['raw_hashes'].items()}
    registered()
    audit = dict(status='passed', protocol_digest=prepare.digest(frozen), cases=18,
                 fixed_attempts=1800, new_production_attempts=1700, reused_attempts=100,
                 successful_replays=sum(row['successes'] for row in rows),
                 reproduced_failures=sum(row['failures'] for row in rows),
                 rows=rows, raw_hashes=raw_hashes)
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    exports = {'summary.csv': stream.getvalue(), 'RESULTS.md': render(rows),
               'audit.json': json.dumps(audit, indent=2, sort_keys=True, allow_nan=False) + '\n'}
    for filename, content in exports.items():
        path = ROOT / filename
        if check:
            if path.read_text() != content:
                raise ValueError('IID export drift: ' + filename)
        else:
            path.write_text(content)
    print(f"PASS: {audit['successful_replays']} independent successful replays, "
          f"{audit['reproduced_failures']} reproduced failures", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('register', 'check', 'preflight', 'run', 'verify'))
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--check-exports', action='store_true')
    args = parser.parse_args()
    if args.workers < 1:
        raise ValueError('Positive worker count required')
    frozen = registered(create=args.action == 'register')
    if args.action in ('register', 'check'):
        print(f'PASS: fixed eighteen-cell protocol {prepare.digest(frozen)}', flush=True)
    elif args.action == 'preflight':
        rows = []
        for cell in cells():
            dataset = prepared(cell, 0)
            outcome = engine.fit(dataset[0], dataset[1], noise_seed(cell, 0), configuration(cell))
            replay_module().replay(dataset[0], dataset[1], configuration(cell), noise_seed(cell, 0), outcome)
            if outcome['status'] != 'success':
                raise ValueError('Real-shape preflight failed: ' + key(cell))
            rows.append(dict(cell=list(cell), data_sha256=fingerprint(dataset), status='passed'))
        registered()
        prepare.atomic_json(ROOT / 'preflight.json', dict(status='passed', cells=rows))
        print('PASS: eighteen real-shape preflights and independent replays', flush=True)
    elif args.action == 'verify':
        verify(args.workers, args.check_exports)
    else:
        started = time.monotonic()
        with (ROOT / 'run.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with ProcessPoolExecutor(max_workers=args.workers,
                                     mp_context=multiprocessing.get_context('spawn')) as pool:
                list(pool.map(execute, cells()))
            registered()
        print(f'All fixed production records saved in {time.monotonic() - started:.1f}s', flush=True)


if __name__ == '__main__':
    main()