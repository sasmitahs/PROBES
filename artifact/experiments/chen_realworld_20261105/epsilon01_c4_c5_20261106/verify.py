"""Replay every epsilon 0.1 attempt and export complete-cell comparisons."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import io
import json
import multiprocessing
from statistics import mean, stdev

import numpy as np

import run


def verify_cell(cell):
    registration = run.registered()
    path = run.DATA/'cells'/f'{run.name(cell)}.json'
    saved = run.read_record(path, cell, run.prepare.digest(registration))
    features, target, names = run.prepare.inputs(cell[0])
    design, response, test, truth, info = run.prepare.prepared(features, target, names, cell[1])
    config = run.configuration(cell)
    failures = Counter()
    for repeat, stored in enumerate(saved['outcomes']):
        outcome = run.engine.fit(design, response, run.parent_run.seed(cell[0], cell[1], repeat), config)
        if outcome['status'] == 'success':
            prediction = info['y_min'] + info['y_scale']*(test @ np.asarray(outcome['coefficients']))
            metric = float(np.sqrt(np.mean((prediction-truth)**2)))
            reconstructed = dict(status='success', rmse=metric,
                                 coefficients=outcome['coefficients'],
                                 prediction_sha256=hashlib.sha256(prediction.tobytes()).hexdigest())
        else:
            failures[outcome['failure_stage']] += 1
            reconstructed = dict(status='failure', stage=outcome['failure_stage'],
                                 min_eigenvalue=min(outcome['steps'][-1]['eigenvalues'])
                                 if outcome['failure_stage'].startswith('spectral_') else None)
        if reconstructed != stored:
            raise ValueError(f'Attempt mismatch {run.name(cell)} #{repeat}')
    values = [row['rmse'] for row in saved['outcomes'] if row['status'] == 'success']
    result = dict(dataset=cell[0], p=cell[1], epsilon=run.EPSILON, constant=cell[2],
                  successes=len(values), failures=run.REPEATS-len(values),
                  mean_rmse=mean(values) if len(values) == run.REPEATS else None,
                  sample_sd=stdev(values) if len(values) == run.REPEATS else None,
                  failure_stages=dict(sorted(failures.items())), raw_sha256=run.prepare.sha(path))
    print(f'Verified {run.name(cell)}: {len(values)}/100', flush=True)
    return result


def choose(rows):
    eligible = [row for row in rows if row['successes'] == run.REPEATS]
    return min(eligible, key=lambda row: (row['mean_rmse'], row['constant'])) if eligible else None


def csv_content(rows, fields):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows({field: row[field] for field in fields} for row in rows)
    return stream.getvalue()


def render(rows, winners):
    lines = ['# Chen Real-World epsilon=0.1, C=4 and C=5', '',
             'Each cell uses exactly 100 matched fixed-seed attempts. A C is eligible',
             'only when all 100 fits succeed; among eligible Cs, lowest mean original-unit',
             'test RMSE wins (tie: smaller C). N/A means neither C achieved 100/100.',
             'No partial-success RMSE is used for selection.', '',
             '**Limitations:** C is selected on test RMSE, so the winner is exploratory',
             'and optimistically biased. Train-derived preprocessing is not end-to-end private.',
             'These two Cs do not certify the paper\'s unspecified sufficient constant.', '']
    for dataset, details in run.prepare.DATASETS.items():
        lines += [f'## {dataset}: {details[0]}', '',
                  '| p | C=4 success | C=4 RMSE +/- SD | C=5 success | C=5 RMSE +/- SD | selected C |',
                  '| ---: | ---: | ---: | ---: | ---: | ---: |']
        for count in range(1, 7):
            pair = [row for row in rows if (row['dataset'], row['p']) == (dataset, count)]
            def label(row):
                return (f"{row['mean_rmse']:.6f} +/- {row['sample_sd']:.6f}"
                        if row['mean_rmse'] is not None else 'N/A')
            winner = winners[(dataset, count)]
            lines.append(f"| {count} | {pair[0]['successes']}/100 | {label(pair[0])} | "
                         f"{pair[1]['successes']}/100 | {label(pair[1])} | "
                         f"{winner['constant'] if winner else 'N/A'} |")
        lines.append('')
    lines += ['[cells.csv](cells.csv) includes failure counts; [winners.csv](winners.csv)',
              'contains eligible selections. Original epsilon=1/10 outputs are unchanged.', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    registration = run.registered()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        rows = list(pool.map(verify_cell, run.cells()))
    run.registered()
    winners = {(dataset, count): choose([row for row in rows if
               (row['dataset'], row['p']) == (dataset, count)])
               for dataset in run.prepare.DATASETS for count in range(1, 7)}
    choices = [dict(dataset=dataset, p=count, epsilon=run.EPSILON,
                    constant=choice['constant'] if choice else None,
                    mean_rmse=choice['mean_rmse'] if choice else None,
                    sample_sd=choice['sample_sd'] if choice else None,
                    eligible_constants=sum(row['successes'] == run.REPEATS for row in rows
                                           if (row['dataset'], row['p']) == (dataset, count)))
               for (dataset, count), choice in winners.items()]
    audit = dict(status='passed', protocol_digest=run.prepare.digest(registration),
                 attempts=len(rows)*run.REPEATS,
                 failures=sum(row['failures'] for row in rows),
                 eligible_cells=sum(row['successes'] == run.REPEATS for row in rows),
                 winners=sum(row['constant'] is not None for row in choices), cells=rows)
    outputs = {'cells.csv': csv_content(rows, ['dataset','p','epsilon','constant','successes',
                                              'failures','mean_rmse','sample_sd']),
               'winners.csv': csv_content(choices, ['dataset','p','epsilon','constant',
                                                   'mean_rmse','sample_sd','eligible_constants']),
               'RESULTS.md': render(rows, winners),
               'audit.json': json.dumps(audit, sort_keys=True, indent=2)+'\n'}
    for filename, content in outputs.items():
        path = run.HERE/filename
        if args.check:
            if path.read_text() != content:
                raise ValueError('Export drift: '+filename)
        else:
            path.write_text(content)
    print({key: audit[key] for key in ('status','attempts','failures','eligible_cells','winners')}, flush=True)


if __name__ == '__main__':
    main()