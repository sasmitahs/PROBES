"""Four missing C4 fits groups for the historical correlated RMSE rows."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import fcntl
from functools import lru_cache
import hashlib
import importlib.util
import io
import json
import math
import multiprocessing
from pathlib import Path
from statistics import mean, stdev
import sys

import numpy as np
import scipy
import sklearn

ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / 'chen_sprobes_comparison_c4_c5_20261106'
PARENT = ROOT.parent / 'chen_realworld_20261105'
sys.path.insert(0, str(PARENT))
import engine
import prepare


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


DATA = load_module('chen_correlated_completion_data', PRIOR / 'data.py')
REPEATS = 100
DIMENSIONS = (4, 5)


def cells():
    return [(count, epsilon) for count in DIMENSIONS for epsilon in (1, 10)]


def key(cell):
    return f'correlated-p{cell[0]}-e{cell[1]}-c4'


def noise_seed(cell, repeat):
    text = f'chen-sprobes-c4c5-v1|correlated|{cell[0]}|{repeat}|42'
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], 'big')


def configuration(cell):
    config = engine.configuration(8000 * cell[0], cell[0], cell[1], 'appendix_c1')
    config['gamma'] *= 4
    config['constant'] = 4
    return config


@lru_cache(maxsize=2)
def prepared(count):
    return DATA.prepared('correlated', count)


def fingerprint(dataset):
    hasher = hashlib.sha256()
    for array in dataset[:4]:
        hasher.update(str((array.shape, array.dtype.str)).encode())
        hasher.update(np.ascontiguousarray(array).tobytes())
    hasher.update(json.dumps(dataset[-1], sort_keys=True).encode())
    return hasher.hexdigest()


def metrics(outcome, dataset):
    if outcome['status'] != 'success':
        return dict(mse=None, rmse=None, prediction_sha256=None)
    prediction = dataset[-1]['y_min'] + dataset[-1]['y_scale'] * (dataset[2] @ np.asarray(outcome['coefficients']))
    mse = float(np.mean((prediction - dataset[3]) ** 2))
    if not math.isfinite(mse):
        raise ValueError('Nonfinite successful test metric')
    return dict(mse=mse, rmse=math.sqrt(mse),
                prediction_sha256=hashlib.sha256(prediction.tobytes()).hexdigest())


def manifest():
    paths = [ROOT / filename for filename in ('experiment.py', 'test_experiment.py', 'DESIGN.md', 'run.sbatch')]
    paths += [PARENT / filename for filename in ('engine.py', 'prepare.py', 'verify.py', 'run.py', 'protocol.json')]
    paths += [engine.PARENT / 'algorithm.py', PRIOR / 'data.py', PRIOR / 'protocol.json',
              DATA.EXTERNAL / 'probes_correlated_synthetic_eval.py',
              DATA.EXTERNAL / 'probes_realworld_eval.py',
              DATA.EXTERNAL / 'results/correlated_synthetic_paper_format.csv',
              prepare.SUPPLIED / 'utils/normalization.py',
              prepare.SUPPLIED / 'utils/synthetic.py',
              prepare.SUPPLIED / 'experiments/synthetic_common.py']
    parent = json.loads((PARENT / 'protocol.json').read_text())
    for filename in ('engine.py', 'prepare.py'):
        path = PARENT / filename
        if prepare.sha(path) != parent['sources'][str(path)]:
            raise ValueError('Frozen Chen dependency drift')
    return dict(schema=1, cells=[list(cell) for cell in cells()], repeats=100, constant=4,
                settings={key(cell): configuration(cell) for cell in cells()},
                sources={str(path): prepare.sha(path) for path in paths},
                data='fixed per p; total n10000p; source seed42+10000p; split seed42+p; train-only affine normalization',
                noise='unchanged prior correlated SHA256 seed, common across epsilon',
                metric='mean per-fit RMSE in original target units; separate sqrt(meanMSE)',
                failures='retain all 100 attempts; no retry, reseeding, PSD repair or success-only mean',
                privacy='nominal approximate replace-one; empirical preprocessing not end-to-end private; epsilon10 extension',
                runtime=dict(python=sys.version, executable=sys.executable, numpy=np.__version__,
                             scipy=scipy.__version__, sklearn=sklearn.__version__))


def registered(create=False):
    current = manifest()
    path = ROOT / 'protocol.json'
    if path.exists():
        if json.loads(path.read_text()) != current:
            raise ValueError('Frozen correlated input drift; refusing refresh')
    elif create:
        with path.open('x') as stream:
            stream.write(json.dumps(current, indent=2, sort_keys=True, allow_nan=False) + '\n')
    else:
        raise ValueError('Register before production')
    return current


def read_record(path, cell, repeat, protocol):
    saved = json.loads(path.read_text())
    checksum = saved.pop('checksum')
    if (checksum != prepare.digest(saved) or saved['cell'] != list(cell)
            or saved['repeat'] != repeat or saved['protocol'] != protocol
            or saved['noise_seed'] != noise_seed(cell, repeat)):
        raise ValueError('Corrupt or misidentified correlated record')
    return saved


def execute(cell):
    frozen = json.loads((ROOT / 'protocol.json').read_text())
    digest = prepare.digest(frozen)
    dataset = prepared(cell[0])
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
                outcome = engine.fit(dataset[0], dataset[1], noise_seed(cell, repeat),
                                     frozen['settings'][key(cell)])
                outcome.update(metrics(outcome, dataset))
                record = dict(cell=list(cell), repeat=repeat, noise_seed=noise_seed(cell, repeat),
                              protocol=digest, data_sha256=fingerprint(dataset),
                              info=dataset[-1], outcome=outcome)
                record['checksum'] = prepare.digest(record)
                prepare.atomic_json(path, record)
            successes += record['outcome']['status'] == 'success'
    print(f'{key(cell)} complete: {successes}/100 successes', flush=True)


def summary(cell, records):
    values = [record['outcome']['rmse'] for record in records if record['outcome']['status'] == 'success']
    mse = [record['outcome']['mse'] for record in records if record['outcome']['status'] == 'success']
    complete = len(records) == len(values) == 100
    return dict(p=cell[0], epsilon=cell[1], constant=4, n_train=8000 * cell[0],
                n_test=2000 * cell[0], attempts=len(records), successes=len(values),
                failures=len(records) - len(values), mean_rmse=mean(values) if complete else None,
                sample_sd_rmse=stdev(values) if complete else None,
                mean_mse=mean(mse) if complete else None,
                root_mean_mse=math.sqrt(mean(mse)) if complete else None)


def independent_verifier():
    sys.path.insert(0, str(PARENT))
    return load_module('chen_correlated_completion_independent', PARENT / 'verify.py')


def verify_cell(cell):
    frozen = json.loads((ROOT / 'protocol.json').read_text())
    digest = prepare.digest(frozen)
    config = frozen['settings'][key(cell)]
    dataset = prepared(cell[0])
    verifier = independent_verifier()
    directory = ROOT / 'raw' / key(cell)
    assert {path.name for path in directory.glob('*.json')} == {f'{repeat:03d}.json' for repeat in range(100)}
    records, hashes = [], {}
    for repeat in range(100):
        path = directory / f'{repeat:03d}.json'
        record = read_record(path, cell, repeat, digest)
        if record['data_sha256'] != fingerprint(dataset) or record['info'] != dataset[-1]:
            raise ValueError('Correlated data/split changed')
        outcome = record['outcome']
        coefficients = verifier.replay(dataset[0], dataset[1], config, record['noise_seed'], outcome)
        for name, value in metrics(outcome, dataset).items():
            if outcome[name] != value:
                raise ValueError('Saved prediction/metric drift')
        if coefficients is not None:
            independent = dataset[-1]['y_min'] + dataset[-1]['y_scale'] * (dataset[2] @ coefficients)
            verifier.close(np.sqrt(np.mean((independent - dataset[3]) ** 2)), outcome['rmse'])
        records.append(record)
        hashes[str(path.relative_to(ROOT))] = prepare.sha(path)
    return dict(summary=summary(cell, records), raw_hashes=hashes)


def verify(workers, check):
    frozen = registered()
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        results = list(pool.map(verify_cell, cells()))
    registered()
    rows = [result['summary'] for result in results]
    audit = dict(status='passed', protocol_digest=prepare.digest(frozen), fixed_attempts=400,
                 successful_replays=sum(row['successes'] for row in rows),
                 reproduced_failures=sum(row['failures'] for row in rows), rows=rows,
                 raw_hashes={name: value for result in results for name, value in result['raw_hashes'].items()})
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    lines = ['# Four Missing Correlated Chen C4 Settings', '',
             'Mean per-fit RMSE, not sqrt(mean test MSE). Existing baselines are not refit.',
             'Exactly 100 fixed attempts per setting; no retries or success-only mean.', '',
             '| p | epsilon | mean RMSE | successes |', '| ---: | ---: | ---: | ---: |']
    for row in rows:
        value = f"{row['mean_rmse']:.6f}" if row['successes'] == 100 else 'N/A'
        lines.append(f"| {row['p']} | {row['epsilon']} | {value} | {row['successes']}/100 |")
    lines += ['', 'C4 is exploratory and unranked. Empirical normalization is not end-to-end private.',
              'The epsilon10 Gaussian calibration extends beyond the stated alpha<=1 analysis.',
              'See [DESIGN.md](DESIGN.md), [summary.csv](summary.csv), [audit.json](audit.json).', '']
    exports = {'summary.csv': stream.getvalue(), 'RESULTS.md': '\n'.join(lines),
               'audit.json': json.dumps(audit, indent=2, sort_keys=True, allow_nan=False) + '\n'}
    for filename, content in exports.items():
        path = ROOT / filename
        if check:
            if path.read_text() != content:
                raise ValueError('Correlated export changed: ' + filename)
        else:
            path.write_text(content)
    print(f"PASS: {audit['successful_replays']} independently replayed fits; {audit['reproduced_failures']} failures", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('register', 'check', 'preflight', 'run', 'verify'))
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--check-exports', action='store_true')
    args = parser.parse_args()
    if args.workers < 1:
        raise ValueError('Positive workers required')
    frozen = registered(create=args.action == 'register')
    if args.action in ('register', 'check'):
        print('PASS: frozen correlated protocol ' + prepare.digest(frozen), flush=True)
    elif args.action == 'preflight':
        for cell in cells():
            dataset = prepared(cell[0])
            outcome = engine.fit(dataset[0], dataset[1], noise_seed(cell, 0), configuration(cell))
            independent_verifier().replay(dataset[0], dataset[1], configuration(cell), noise_seed(cell, 0), outcome)
            if outcome['status'] != 'success':
                raise ValueError('Real-shape preflight failed')
        registered()
        prepare.atomic_json(ROOT / 'preflight.json', dict(status='passed', cells=4, protocol_digest=prepare.digest(frozen)))
        print('PASS: four real-shape preflights and independent replays', flush=True)
    elif args.action == 'verify':
        verify(args.workers, args.check_exports)
    else:
        with (ROOT / 'run.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
                list(pool.map(execute, cells()))
            registered()


if __name__ == '__main__':
    main()