"""Independent SciPy reconstruction, including every failed spectral update."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import io
import json
import math
import multiprocessing
from statistics import mean, stdev

import numpy as np
from scipy.linalg import sqrtm
from scipy.special import ndtr

import run
import prepare


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=2e-8, atol=2e-10)


def replay(design, target, config, seed, outcome):
    generator = np.random.default_rng(seed)
    dimension = config['dimension']
    weight = np.eye(dimension)
    batch = config['spectral_batch']
    gamma = config['gamma']
    regularization = config['regularization']
    sd = config['sigma']*config['bound']/(gamma*batch)
    close(outcome['spectral_sd'], sd)
    for epoch in range(4):
        step = outcome['steps'][epoch]
        noise = np.zeros((dimension, dimension))
        for first in range(dimension):
            for second in range(first, dimension):
                noise[first, second] = noise[second, first] = generator.normal(0, sd)
        np.testing.assert_array_equal(step['noise'], noise)
        close(step['weight_before'], weight)
        selected = design[epoch*batch:(epoch+1)*batch]
        root = sqrtm(weight)
        denominator = 1+gamma*np.linalg.norm(selected @ weight, axis=1)
        gram = np.einsum('ni,nj,n->ij', selected, selected, 1/denominator)/batch
        moment = root @ gram @ root
        update = root @ (moment+noise) @ root + regularization*weight
        close(step['moment'], moment)
        close(step['update'], update)
        eigenvalues = np.linalg.eigvalsh((update+update.T)/2)
        close(step['eigenvalues'], eigenvalues)
        if eigenvalues.min() <= 0:
            if outcome['status'] != 'failure' or outcome['failure_stage'] != f'spectral_{epoch}' or len(outcome['steps']) != epoch+1:
                raise ValueError('Failure stage mismatch')
            return None
        inverse_root = np.linalg.inv(sqrtm(update))
        product = inverse_root @ weight
        weight = sqrtm(product.T @ product)
        close(step['weight_after'], weight)
    if len(outcome['steps']) != 4:
        raise ValueError('Unexpected step count')
    selected = design[config['first_half']:]
    denominator = 1+gamma*np.linalg.norm(selected @ weight, axis=1)
    vector = weight @ (selected.T @ (target[config['first_half']:]/denominator))/len(selected)
    matrix = weight @ (selected.T @ (selected/denominator[:, None]))/len(selected)
    vector_sd = config['sigma']/(gamma*len(selected))
    vector_noise = generator.normal(0, vector_sd, dimension)
    matrix_noise = generator.normal(0, vector_sd*config['bound'], (dimension, dimension))
    for field, value in dict(weight=weight, vector=vector, matrix=matrix, vector_sd=vector_sd,
                             matrix_sd=vector_sd*config['bound'], vector_noise=vector_noise, matrix_noise=matrix_noise).items():
        close(outcome[field], value)
    coefficients = np.linalg.solve(matrix+matrix_noise+regularization*np.eye(dimension), vector+vector_noise)
    if outcome['status'] != 'success':
        raise ValueError('Unreproduced regression failure')
    close(outcome['coefficients'], coefficients)
    return coefficients


def verify_cell(cell):
    frozen = json.loads((run.ROOT/'protocol.json').read_text())
    config = frozen['settings'][run.key(cell)]
    epsilon, sigma = config['epsilon'], config['sigma']
    mu = math.sqrt(8)/sigma
    analytic_delta = ndtr(mu/2-epsilon/mu)-math.exp(epsilon)*ndtr(-mu/2-epsilon/mu)
    if analytic_delta > config['beta']/2*(1+1e-8):
        raise ValueError('Gaussian calibration failed independent check')
    features, target, names = prepare.inputs(cell[0])
    design, response, test, truth, info = prepare.prepared(features, target, names, cell[1])
    saved_info = json.loads((run.ROOT/'data'/f'{cell[0]}.json').read_text())['preprocessing'][cell[1]-1]
    for name in info:
        if isinstance(info[name], (int, float)):
            close(info[name], saved_info[name])
        elif info[name] != saved_info[name]:
            raise ValueError('Preprocessing changed')
    directory = run.ROOT/'raw'/run.key(cell)
    if {path.name for path in directory.glob('*.json')} != {f'{repeat:03d}.json' for repeat in range(run.REPEATS)}:
        raise ValueError('Incomplete cell')
    values, failures, hashes = [], [], {}
    for repeat in range(run.REPEATS):
        path = directory/f'{repeat:03d}.json'
        record = run.read_record(path, cell, repeat, prepare.digest(frozen))
        outcome = record['outcome']
        coefficients = replay(design, response, config, record['seed'], outcome)
        if coefficients is None:
            if outcome['rmse'] is not None:
                raise ValueError('Failed run has a metric')
            failures.append(outcome['failure_stage'])
        else:
            prediction = info['y_min']+info['y_scale']*(test @ np.array(outcome['coefficients']))
            if hashlib.sha256(prediction.tobytes()).hexdigest() != outcome['prediction_sha256']:
                raise ValueError('Prediction hash mismatch')
            rmse = float(np.sqrt(np.mean((prediction-truth)**2)))
            if rmse != outcome['rmse']:
                raise ValueError('Metric not exactly reproducible')
            independent = info['y_min']+info['y_scale']*(test @ coefficients)
            close(rmse, np.sqrt(np.mean((independent-truth)**2)))
            values.append(rmse)
        hashes[str(path.relative_to(run.ROOT))] = prepare.sha(path)
    complete = len(values) == run.REPEATS
    return dict(dataset=cell[0], p=cell[1], epsilon=cell[2], rule=cell[3],
                successes=len(values), failures=len(failures), ols_rmse=info['ols_rmse'],
                mean_rmse=mean(values) if complete else None, sample_sd=stdev(values) if complete else None,
                gamma=config['gamma'], sigma=config['sigma'], beta=config['beta'],
                analytic_extension=config['analytic_extension'], hashes=hashes,
                failure_stages={stage: failures.count(stage) for stage in sorted(set(failures))})


def render(rows):
    lines = ['# Chen Real-World RMSE: D1-D6', '',
             'p=1..6; epsilon=1,10; 100 noise repeats on a fixed seed-42 80/20 split.',
             'Original target units. Mean +/- sample SD only when all 100 fits succeed.',
             'Appendix uses C=1; leading uses the chosen Theorem5.3 leading expression.',
             'Neither gamma choice is certified to meet the unspecified theorem constants.', '',
             'Privacy is conditional on fixed train-derived feature selection and bounds, NOT',
             'end-to-end privacy of preprocessing. Epsilon10 uses a checked analytic Gaussian',
             'extension when the printed alpha<=1 formula is insufficient. No prediction',
             'clipping, PSD repair, reseeding, or success-only averaging is used.', '']
    for identifier, details in prepare.DATASETS.items():
        lines += [f'## {identifier}: {details[0]}', '',
                  '| p | OLS | Appendix eps1 | Appendix eps10 | Leading eps1 | Leading eps10 |',
                  '| ---: | ---: | ---: | ---: | ---: | ---: |']
        for count in range(1, 7):
            selected = {(row['rule'], row['epsilon']): row for row in rows if row['dataset']==identifier and row['p']==count}
            fields = []
            for rule in run.engine.RULES:
                for epsilon in (1, 10):
                    row = selected[rule, epsilon]
                    fields.append(f"{row['mean_rmse']:.6f} +/- {row['sample_sd']:.6f}" if row['successes']==100
                                  else f"N/A ({row['successes']}/100 succeeded)")
            lines.append(f"| {count} | {selected['appendix_c1', 1]['ols_rmse']:.6f} | "+' | '.join(fields)+' |')
        lines.append('')
    lines += ['## Provenance and Limits', '',
              'Table3 counts are preserved. Supplied loaders yield 25 Appliances predictors and',
              '53 Covertype predictors (the classification label is excluded), versus 26/54 in Table3.',
              'Taxi sample seed42 reproduces the six Table4 OLS entries; the initial seed0 snapshot',
              'is preserved under data/pre_registration_taxi_seed0 and is NOT used for fitting.',
              'Appliances p6 OLS=95.636487 and Superconductivity p6 OLS=21.687487 differ from',
              'the printed 95.637 and 21.688 by about 0.00051; all differences are retained.',
              'D6 p1 OLS=220.415115 rounds to the supplied 220.42. Baselines were not refit.',
              'Research seeds, witnesses and failure diagnostics are not DP releases.',
              'This implements equations with explicit assumptions, not author-code replication.',
              'No manuscript or earlier study was modified.', '',
              'See [DESIGN.md](DESIGN.md), [summary.csv](summary.csv), [audit.json](audit.json),',
              'and [protocol.json](protocol.json).', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    frozen = run.registered()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        rows = list(pool.map(verify_cell, run.cells()))
    hashes = {}
    for row in rows:
        hashes.update(row.pop('hashes'))
    run.registered()
    result = dict(status='passed', protocol_digest=prepare.digest(frozen), raw_hashes=hashes,
                  successful_replays=sum(row['successes'] for row in rows),
                  reproduced_failures=sum(row['failures'] for row in rows), cells=rows)
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=[name for name in rows[0] if name != 'failure_stages'], lineterminator='\n')
    writer.writeheader()
    writer.writerows({name:value for name,value in row.items() if name!='failure_stages'} for row in rows)
    for name, content in {'summary.csv':stream.getvalue(), 'RESULTS.md':render(rows),
                          'audit.json':json.dumps(result, indent=2, sort_keys=True)+'\n'}.items():
        path = run.ROOT/name
        if args.check:
            if path.read_text()!=content:
                raise ValueError('Export drift: '+name)
        else:
            path.write_text(content)
    print({name:result[name] for name in ('status','successful_replays','reproduced_failures')}, flush=True)


if __name__ == '__main__':
    main()