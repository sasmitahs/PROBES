"""Replay every attempt and report first-100-success conditional RMSE."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import io
import itertools
import json
import multiprocessing
from statistics import mean, stdev

import numpy as np

import continue_c1 as continuation
import prepare
import run as parent
import verify as original_verify


def summarize(cell, values, attempts, failures, ols):
    if len(values) != continuation.TARGET or attempts != len(values)+sum(failures.values()):
        raise ValueError('Incomplete success target or wrong attempt count')
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite successful RMSE')
    return dict(dataset=cell[0], p=cell[1], epsilon=cell[2], rule=cell[3],
                successes=len(values), attempts=attempts, failures=sum(failures.values()),
                success_rate=len(values)/attempts, mean_rmse=mean(values), sample_sd=stdev(values),
                ols_rmse=ols, failure_stages=dict(sorted(failures.items())))


def verify_cell(cell):
    root = continuation.ROOT
    protocol = json.loads((root/'protocol.json').read_text())
    frozen = json.loads((root.parent/'protocol.json').read_text())
    parent_audit = json.loads((root.parent/'audit.json').read_text())
    config = frozen['settings'][parent.key(cell)]
    features, target, names = prepare.inputs(cell[0])
    design, response, test, truth, info = prepare.prepared(features, target, names, cell[1])
    saved_info = json.loads((root.parent/'data'/f'{cell[0]}.json').read_text())['preprocessing'][cell[1]-1]
    if info != saved_info:
        raise ValueError('Preprocessing changed')
    records = itertools.chain(continuation.parent_records(cell, frozen, parent_audit),
                              continuation.extra_records(cell, prepare.digest(protocol)))
    attempts, successes = 0, 0
    values, accepted = [], []
    failures = Counter()
    for record in records:
        attempts, successes = continuation.advance(attempts, successes, record)
        outcome = record['outcome']
        coefficients = original_verify.replay(design, response, config, record['seed'], outcome)
        if coefficients is None:
            if outcome['rmse'] is not None:
                raise ValueError('Failure has RMSE')
            failures[outcome['failure_stage']] += 1
        else:
            prediction = info['y_min']+info['y_scale']*(test @ np.array(outcome['coefficients']))
            if hashlib.sha256(prediction.tobytes()).hexdigest() != outcome['prediction_sha256']:
                raise ValueError('Prediction mismatch')
            rmse = float(np.sqrt(np.mean((prediction-truth)**2)))
            if rmse != outcome['rmse']:
                raise ValueError('Saved RMSE mismatch')
            independent = info['y_min']+info['y_scale']*(test @ coefficients)
            original_verify.close(rmse, np.sqrt(np.mean((independent-truth)**2)))
            values.append(rmse)
            accepted.append(record['repeat'])
    result = summarize(cell, values, attempts, failures, info['ols_rmse'])
    paths = sorted((root/'raw'/parent.key(cell)).glob('*.json.gz'))
    result['chunk_hashes'] = {str(path.relative_to(root)): prepare.sha(path) for path in paths}
    result['accepted_attempt_indices'] = accepted
    print(f'Verified {parent.key(cell)}: {successes}/{attempts}', flush=True)
    return result


def render(rows):
    lines = ['# Chen C=1: First 100 Successful Fits', '',
             'Mean +/- sample SD of original-unit test RMSE, CONDITIONAL ON FIT SUCCESS.',
             'Exactly the first 100 successes of each deterministic seed stream are included.',
             'Attempts include all original and added failures; no RMSE-based selection.',
             'This is not the original unconditional 100-attempt benchmark.', '',
             'Epsilon labels are nominal SINGLE-ATTEMPT calibrations. Adaptive retries are',
             'not certified at that same privacy budget, and train-derived preprocessing',
             'is not privatized. Epsilon10 uses the parent analytic Gaussian extension.',
             'C=1 does not certify the unspecified theorem constants.', '']
    for identifier, details in prepare.DATASETS.items():
        lines += [f'## {identifier}: {details[0]}', '',
                  '| p | OLS | eps1 conditional RMSE | eps1 attempts | eps10 conditional RMSE | eps10 attempts |',
                  '| ---: | ---: | ---: | ---: | ---: | ---: |']
        for count in range(1, 7):
            selected = {row['epsilon']: row for row in rows if row['dataset']==identifier and row['p']==count}
            first, second = selected[1], selected[10]
            lines.append(f"| {count} | {first['ols_rmse']:.6f} | {first['mean_rmse']:.6f} +/- {first['sample_sd']:.6f} | {first['attempts']} | {second['mean_rmse']:.6f} +/- {second['sample_sd']:.6f} | {second['attempts']} |")
        lines.append('')
    lines += ['Every cell has 100 successes; failures = attempts - 100.',
              'No estimator, split, gamma, preprocessing or manuscript was changed.', '',
              'See [summary.csv](summary.csv), [audit.json](audit.json), [DESIGN.md](DESIGN.md),',
              'and the unchanged [original results](../RESULTS.md).', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    protocol, _ = continuation.registered()
    with (continuation.ROOT/'run.lock').open('a') as lock:
        continuation.fcntl.flock(lock, continuation.fcntl.LOCK_EX | continuation.fcntl.LOCK_NB)
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            rows = list(pool.map(verify_cell, continuation.cells()))
        continuation.registered()
        result = dict(status='passed', protocol_digest=prepare.digest(protocol),
                      successes=sum(row['successes'] for row in rows),
                      attempts=sum(row['attempts'] for row in rows),
                      failures=sum(row['failures'] for row in rows), cells=rows)
        stream = io.StringIO()
        excluded = {'failure_stages', 'chunk_hashes', 'accepted_attempt_indices'}
        fields = [name for name in rows[0] if name not in excluded]
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows({name: row[name] for name in fields} for row in rows)
        outputs = {'summary.csv': stream.getvalue(), 'RESULTS.md': render(rows),
                   'audit.json': json.dumps(result, sort_keys=True, indent=2)+'\n'}
        for name, content in outputs.items():
            path = continuation.ROOT/name
            if args.check:
                if path.read_text() != content:
                    raise ValueError('Export drift: '+name)
            else:
                temporary = path.with_suffix(path.suffix+'.tmp')
                temporary.write_text(content)
                temporary.replace(path)
        print({name: result[name] for name in ('status', 'successes', 'attempts', 'failures')}, flush=True)


if __name__ == '__main__':
    main()