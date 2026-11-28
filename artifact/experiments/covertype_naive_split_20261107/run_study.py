"""Isolated archived-population Covertype scalar-workload split experiment."""

import argparse
from collections import Counter
import csv
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import warnings

import numpy as np
import scipy
from scipy import linalg
import sklearn

HERE = Path(__file__).resolve().parent
REVISION = HERE.parent / 'probes_popets_revision_20261102'
PARENT = HERE.parent / 'chen_realworld_20261105'
sys.path.insert(0, str(REVISION))
import evaluate
sys.path.insert(0, str(PARENT))
import prepare

DIMENSIONS = (1, 2, 3, 4, 5, 6, 12, 24)
EPSILONS = (1, 10)
REPEATS = 100
ANCHORS = {6: 187.495616, 12: 171.574998, 24: 141.179723}


def sha(path):
    return prepare.sha(path)


def write_json(path, value):
    prepare.atomic_json(path, value)


def seed_for(count, epsilon, repeat):
    return int(np.random.SeedSequence(
        [219, 42, count, int(epsilon * 100), repeat, 4]).generate_state(1)[0])


def label(count, epsilon):
    return f'p{count}-e{epsilon}'


def prepared(count):
    result = prepare.prepared(*prepare.inputs('D6'), count)
    design, response, test, truth, info = result
    assert design.shape == (100000, count + 1)
    assert test.shape == (25000, count + 1)
    evaluate.validate_data(design[:, 1:], response)
    assert np.isfinite(test).all() and np.isfinite(truth).all()
    if count in ANCHORS:
        assert abs(info['ols_rmse'] - ANCHORS[count]) < 0.0000005
    return result


class NoiseRecorder:
    def __init__(self, seed):
        self.generator = np.random.default_rng(seed)
        self.draws = []

    def laplace(self, **kwargs):
        values = self.generator.laplace(**kwargs)
        self.draws.append(values.copy())
        return values


def fit(gram, cross, test, truth, info, epsilon, seed):
    recorder = NoiseRecorder(seed)
    result = dict(status='failure', failure_stage=None, error=None,
                  coefficients=None, mse=None, rmse=None, warnings=[])
    prediction = np.full(len(truth), np.nan)
    stage = 'solve'
    try:
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter('always')
            coefficients = evaluate.split_laplace(gram, cross, epsilon, recorder)
            stage = 'coefficients_nonfinite'
            if not np.isfinite(coefficients).all():
                raise FloatingPointError('Nonfinite coefficients')
            stage = 'prediction_nonfinite'
            prediction = info['y_min'] + info['y_scale'] * (test @ coefficients)
            if not np.isfinite(prediction).all():
                raise FloatingPointError('Nonfinite prediction')
            stage = 'metric_nonfinite'
            mse = float(np.mean((prediction - truth) ** 2))
            if not math.isfinite(mse):
                raise FloatingPointError('Nonfinite MSE')
            result.update(status='success', coefficients=coefficients.tolist(),
                          mse=mse, rmse=math.sqrt(mse))
        result['warnings'] = [str(item.message) for item in captured]
    except (ValueError, FloatingPointError, np.linalg.LinAlgError, OverflowError) as error:
        result.update(failure_stage=stage, error=f'{type(error).__name__}: {error}')
    noise = np.concatenate(recorder.draws) if recorder.draws else np.array([])
    return result, noise, prediction


def independent(gram, cross, noise, epsilon):
    dimension = len(cross)
    query_count = dimension * (dimension + 1) // 2 + dimension
    assert noise.shape == (query_count,)
    noisy_gram = gram.copy()
    offset = 0
    for row in range(dimension):
        for column in range(row, dimension):
            noisy_gram[row, column] += noise[offset]
            noisy_gram[column, row] = noisy_gram[row, column]
            offset += 1
    noisy_cross = cross + noise[offset:]
    minimum = float(linalg.eigh(noisy_gram, eigvals_only=True, driver='evr')[0])
    shift = math.sqrt(2) * query_count / epsilon + max(0.0, -minimum)
    coefficients = linalg.solve(noisy_gram + np.eye(dimension) * shift,
                                noisy_cross, assume_a='pos')
    return coefficients, shift


def summarize(records, count, epsilon):
    successful = [item for item in records if item['status'] == 'success']
    failures = Counter(item['failure_stage'] for item in records if item['status'] != 'success')
    mean_rmse = math.fsum(item['rmse'] for item in successful) / len(successful) if successful else None
    root_mean_mse = math.sqrt(math.fsum(item['mse'] for item in successful) / len(successful)) if successful else None
    metric = 'mean_rmse' if count <= 6 else 'root_mean_mse'
    return dict(p=count, epsilon=epsilon, n_train=100000, n_test=25000,
                attempts=len(records), successes=len(successful), failures=len(records)-len(successful),
                failure_stages=dict(failures), mean_rmse=mean_rmse, root_mean_mse=root_mean_mse,
                table_metric=metric, table_value=mean_rmse if count <= 6 else root_mean_mse,
                aggregation_scope='successful fixed attempts only; no replacement draws')


def source_paths():
    return [HERE / name for name in ('run_study.py', 'test_study.py', 'DESIGN.md', 'run.sbatch', 'worker.sh')] + [
        REVISION / 'evaluate.py', REVISION / 'mechanism.py',
        PARENT / 'prepare.py', PARENT / 'data/D6.npz', PARENT / 'data/D6.json',
        PARENT / 'protocol.json', prepare.SUPPLIED / 'utils/normalization.py',
        prepare.SUPPLIED / 'utils/datasets.py']


def protected_paths():
    return [REVISION / 'manuscript/main.tex', REVISION / 'manuscript/main.pdf',
            REVISION / 'REVISION_CHANGE_LEDGER.md', REVISION / 'protocol.json',
            HERE.parent / 'chen_covertype_missing_c4_20261107/protocol.json',
            HERE.parent / 'chen_sprobes_comparison_c4_c5_20261106/protocol.json']


def register():
    receipt = json.loads((PARENT / 'data/D6.json').read_text())
    assert sha(PARENT / 'data/D6.npz') == receipt['snapshot_sha256']
    assert receipt['loader_kwargs']['n_train'] == 100000
    protocol = dict(schema=1, dimensions=list(DIMENSIONS), epsilons=list(EPSILONS), repeats=REPEATS,
                    n_train=100000, n_test=25000, data_split_seed=42,
                    method='revision evaluate.split_laplace; NOT extension unregularized Naive-equal-budget',
                    query_count='K=(p+1)*(p+4)/2; count occurs once as Gram[0,0]',
                    noise='independent Laplace(0,K/epsilon), upper triangle row order then Xty',
                    solve='shift=sqrt(2)*K/epsilon+max(0,-lambda_min(noisy Gram)); solve shifted system',
                    seed_rule='SeedSequence([219,42,p,int(epsilon*100),repeat,4]).generate_state(1)[0]; default_rng',
                    seeds={label(count, epsilon): [seed_for(count, epsilon, repeat) for repeat in range(REPEATS)]
                           for count in DIMENSIONS for epsilon in EPSILONS},
                    metrics='Unclipped original elevation units. Both mean RMSE and sqrt(mean MSE), conditional on success.',
                    failures='Exactly 100 attempts; retain failures, no retries or substituted draws; null if zero successes.',
                    privacy='Conditional add/remove scalar-workload mechanism; training-derived selection/normalization not privatized. Research witnesses are NOT a private release.',
                    sources={str(path): sha(path) for path in source_paths()},
                    protected={str(path): sha(path) for path in protected_paths()},
                    runtime=dict(python=sys.version, executable=sys.executable,
                                 numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__))
    destination = HERE / 'protocol.json'
    if destination.exists():
        assert json.loads(destination.read_text()) == protocol, 'Registration drift'
    else:
        with destination.open('x') as stream:
            json.dump(protocol, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write('\n')
    return protocol


def frozen():
    protocol = json.loads((HERE / 'protocol.json').read_text())
    for path, digest in protocol['sources'].items():
        assert sha(path) == digest, f'Frozen input changed: {path}'
    return protocol


def preflight():
    information = {}
    for count in DIMENSIONS:
        design, response, test, truth, info = prepared(count)
        coefficient = linalg.lstsq(design, response, lapack_driver='gelsd')[0]
        independent_ols = np.sqrt(np.mean((info['y_min'] + info['y_scale'] * (test @ coefficient) - truth)**2))
        np.testing.assert_allclose(independent_ols, info['ols_rmse'], rtol=1e-12, atol=1e-9)
        information[str(count)] = info
    write_json(HERE / 'preflight.json', dict(status='passed', anchors=ANCHORS,
                                           independent_ols_checks=8, preprocessing=information))
    print('PASS: all eight loaders and independent OLS checks; three archived anchors', flush=True)


def execute():
    protocol = frozen()
    assert json.loads((HERE / 'preflight.json').read_text())['status'] == 'passed'
    directory = HERE / 'raw'
    directory.mkdir(exist_ok=True)
    for count in DIMENSIONS:
        design, response, test, truth, info = prepared(count)
        gram, cross = design.T @ design, design.T @ response
        data_path = directory / f'p{count}-data.npz'
        if not data_path.exists():
            np.savez_compressed(data_path, gram=gram, cross=cross, test=test, truth=truth)
        for epsilon in EPSILONS:
            name = label(count, epsilon)
            destination = directory / f'{name}.json'
            if destination.exists():
                raise RuntimeError(f'Existing production cell; refusing implicit rerun: {name}')
            records, noises, predictions = [], [], []
            for repeat in range(REPEATS):
                seed = protocol['seeds'][name][repeat]
                record, noise, prediction = fit(gram, cross, test, truth, info, epsilon, seed)
                record.update(repeat=repeat, seed=seed)
                records.append(record)
                noises.append(noise)
                predictions.append(prediction)
            witness = directory / f'{name}-witness.npz'
            np.savez_compressed(witness, noise=np.stack(noises), prediction=np.stack(predictions))
            write_json(destination, dict(protocol_sha256=sha(HERE / 'protocol.json'),
                                         data_sha256=sha(data_path), witness_sha256=sha(witness),
                                         preprocessing=info, p=count, epsilon=epsilon, records=records))
            print(f'Completed {name}: {sum(item["status"] == "success" for item in records)}/100', flush=True)
    frozen()


def audit(check=False):
    protocol = frozen()
    rows = []
    max_coefficient_error = 0.0
    max_prediction_error = 0.0
    artifacts = {}
    for count in DIMENSIONS:
        design, response, test, truth, info = prepared(count)
        dimension = count + 1
        independent_gram = np.empty((dimension, dimension))
        for row in range(dimension):
            for column in range(dimension):
                independent_gram[row, column] = np.einsum('i,i->', design[:, row], design[:, column])
        independent_cross = np.einsum('ij,i->j', design, response)
        data_path = HERE / 'raw' / f'p{count}-data.npz'
        artifacts[str(data_path.relative_to(HERE))] = sha(data_path)
        with np.load(data_path, allow_pickle=False) as data:
            gram, cross = data['gram'], data['cross']
            np.testing.assert_allclose(gram, independent_gram, rtol=2e-12, atol=1e-8)
            np.testing.assert_allclose(cross, independent_cross, rtol=2e-12, atol=1e-8)
            np.testing.assert_array_equal(data['test'], test)
            np.testing.assert_array_equal(data['truth'], truth)
        for epsilon in EPSILONS:
            name = label(count, epsilon)
            raw_path = HERE / 'raw' / f'{name}.json'
            witness_path = HERE / 'raw' / f'{name}-witness.npz'
            saved = json.loads(raw_path.read_text())
            assert saved['protocol_sha256'] == sha(HERE / 'protocol.json')
            assert saved['data_sha256'] == sha(data_path)
            assert saved['witness_sha256'] == sha(witness_path)
            assert saved['preprocessing'] == info
            assert saved['p'] == count and saved['epsilon'] == epsilon
            assert len(saved['records']) == REPEATS
            with np.load(witness_path, allow_pickle=False) as witness:
                assert witness['prediction'].shape == (REPEATS, 25000)
                for repeat, record in enumerate(saved['records']):
                    assert record['repeat'] == repeat
                    assert record['seed'] == seed_for(count, epsilon, repeat) == protocol['seeds'][name][repeat]
                    query_count = dimension * (dimension + 3) // 2
                    noise = np.random.default_rng(record['seed']).laplace(scale=query_count/epsilon, size=query_count)
                    np.testing.assert_array_equal(witness['noise'][repeat], noise)
                    try:
                        coefficient, shift = independent(gram, cross, noise, epsilon)
                        prediction = info['y_min'] + info['y_scale'] * linalg.blas.dgemv(1., test, coefficient)
                        mse = math.fsum(float(value)**2 for value in prediction-truth) / len(truth)
                        assert np.isfinite(coefficient).all() and np.isfinite(prediction).all() and math.isfinite(mse)
                    except (ValueError, np.linalg.LinAlgError, OverflowError, AssertionError):
                        assert record['status'] == 'failure' and record['failure_stage'] and record['error']
                        assert record['mse'] is None and record['rmse'] is None
                        continue
                    assert record['status'] == 'success', 'Saved failure not reproduced independently'
                    np.testing.assert_allclose(record['coefficients'], coefficient, rtol=2e-9, atol=2e-10)
                    np.testing.assert_allclose(witness['prediction'][repeat], prediction, rtol=2e-9, atol=2e-6)
                    np.testing.assert_allclose(record['mse'], mse, rtol=2e-9, atol=1e-7)
                    np.testing.assert_allclose(record['rmse'], math.sqrt(mse), rtol=1e-9, atol=1e-8)
                    max_coefficient_error = max(max_coefficient_error, float(np.max(np.abs(coefficient-record['coefficients']))))
                    max_prediction_error = max(max_prediction_error, float(np.max(np.abs(prediction-witness['prediction'][repeat]))))
            row = summarize(saved['records'], count, epsilon)
            row['ols_rmse'] = info['ols_rmse']
            rows.append(row)
            for path in (raw_path, witness_path):
                artifacts[str(path.relative_to(HERE))] = sha(path)
            print(f'Audited {name}: {row["successes"]}/100', flush=True)
    preserved = {path: sha(path) == digest for path, digest in protocol['protected'].items()}
    result = dict(status='passed', protocol_sha256=sha(HERE / 'protocol.json'), cells=rows,
                  attempts=sum(row['attempts'] for row in rows), independent_replays=1600,
                  prediction_values_checked=sum(row['successes'] * 25000 for row in rows),
                  max_coefficient_absolute_error=max_coefficient_error,
                  max_prediction_absolute_error=max_prediction_error,
                  protected_unchanged=preserved, artifacts=artifacts)
    fields = ['p', 'epsilon', 'n_train', 'n_test', 'attempts', 'successes', 'failures',
              'mean_rmse', 'root_mean_mse', 'table_metric', 'table_value', 'ols_rmse']
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows({field: row[field] for field in fields} for row in rows)
    lines = ['# Covertype Naive Equal-Budget Split Results', '',
             'Completed 16 cells, 100 fixed attempts per cell, archived 100000/25000 population.',
             'Existing revision Split-Laplace spectral-regularized solver, not the unregularized extension variant.',
             'Unclipped RMSE in original elevation units. Both aggregates are conditional on success;',
             'failed draws remain counted and are never replaced. Zero successes yields null.', '',
             '| p | epsilon | Successes/attempts | Mean RMSE | sqrt(mean MSE) | Table value |',
             '| ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in rows:
        values = ['N/A' if row[field] is None else format(row[field], '.9f')
                  for field in ('mean_rmse', 'root_mean_mse', 'table_value')]
        lines.append(f'| {row["p"]} | {row["epsilon"]} | {row["successes"]}/{row["attempts"]} | ' + ' | '.join(values) + ' |')
    lines += ['', 'Table value uses mean per-fit RMSE for p<=6, sqrt(mean MSE) for p=12,24.',
              'All sufficient statistics independently rebuilt with einsum; saved noise regenerated exactly;',
              'all solves replayed with SciPy eigendecomposition/positive-definite solve and BLAS predictions.',
              f'Maximum coefficient difference: {max_coefficient_error:.12g}; prediction difference: {max_prediction_error:.12g}.',
              f'Protected manuscript/ledger/protocol hashes unchanged: {all(preserved.values())}.',
              'Training-based preprocessing is not privatized. Raw statistics, fixed seeds and predictions are',
              'research witnesses, not a jointly differentially private release. No new data downloads.',
              'No inference across datasets or new hyperparameter selection is claimed.', '']
    outputs = {'cells.csv': stream.getvalue(), 'RESULTS.md': '\n'.join(lines),
               'audit.json': json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+'\n'}
    for filename, content in outputs.items():
        path = HERE / filename
        if check:
            assert path.read_text() == content, f'Export drift: {filename}'
        else:
            path.write_text(content)
    print('PASS: independent audit and exports' + (' byte-exact' if check else ''), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('preflight', 'register', 'run', 'audit', 'check'))
    args = parser.parse_args()
    assert all(os.environ.get(name) == '1' for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'))
    with (HERE / 'study.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == 'preflight':
            preflight()
        elif args.action == 'register':
            register()
        elif args.action == 'run':
            execute()
        else:
            audit(check=args.action == 'check')


if __name__ == '__main__':
    main()