"""Reproduce each fixed-seed attempt and summarize only complete C cells."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import io
import json
import multiprocessing
from pathlib import Path

import numpy as np

import sweep


def verify_cell(cell):
    frozen = sweep.original.registered()
    registration = sweep.registered()
    path = sweep.DATA/'cells'/f'{sweep.name(cell)}.json'
    saved = sweep.load_saved(path, cell, sweep.prepare.digest(registration))
    if saved['source'] != ('verified_original_attempts' if cell[3] == 1 else 'new_100_attempts'):
        raise ValueError('Wrong attempt provenance')
    features, target, names = sweep.prepare.inputs(cell[0])
    design, response, test, truth, info = sweep.prepare.prepared(features, target, names, cell[1])
    config = sweep.configuration(cell, frozen)
    failures = Counter()
    for repeat, stored in enumerate(saved['outcomes']):
        seed = sweep.original.seed(cell[0], cell[1], repeat)
        outcome = sweep.engine.fit(design, response, seed, config)
        if outcome['status'] == 'success':
            prediction = info['y_min']+info['y_scale']*(test @ np.asarray(outcome['coefficients']))
            rmse = float(np.sqrt(np.mean((prediction-truth)**2)))
            predicted_hash = hashlib.sha256(prediction.tobytes()).hexdigest()
        else:
            rmse, predicted_hash = None, None
            failures[outcome['failure_stage']] += 1
        reconstructed = sweep.compact(outcome, rmse, predicted_hash)
        if reconstructed != stored:
            raise ValueError(f'Attempt mismatch {sweep.name(cell)} #{repeat}')
    result = sweep.summarize(cell, saved['outcomes'])
    result['failure_stages'] = dict(sorted(failures.items()))
    result['raw_sha256'] = sweep.prepare.sha(path)
    print(f'Verified {sweep.name(cell)}: {result["successes"]}/100', flush=True)
    return result


def render(rows, choices):
    lines = ['# Chen Real-World C Sweep: 100 Attempts per Cell', '',
             'C grid: 1,2,4,8,16,32,64,128,256. C=1 reuses the audited original attempts.',
             'A C is eligible only with 100/100 successful fits. Among eligible Cs, the',
             'lowest mean original-unit test RMSE wins; ties choose smaller C.',
             'N/A means no C in this grid achieved 100/100; no partial-success mean is used.', '',
             '**Warning:** Winners selected on TEST RMSE are exploratory and optimistically',
             'biased, not an unbiased held-out comparison. The nominal epsilons describe',
             'single attempts; preprocessing is not end-to-end private. Epsilon10 is an',
             'analytic Gaussian extension outside the paper\'s stated alpha<=1 regime.',
             'Neither C nor a finite grid certifies the paper\'s unspecified constants.', '']
    for dataset, details in sweep.prepare.DATASETS.items():
        lines += [f'## {dataset}: {details[0]}', '',
                  '| p | eps1 C | eps1 test RMSE +/- SD | eps10 C | eps10 test RMSE +/- SD |',
                  '| ---: | ---: | ---: | ---: | ---: |']
        for count in range(1, 7):
            first = choices[(dataset, count, 1)]
            second = choices[(dataset, count, 10)]
            def label(row):
                return (str(row['constant']), f"{row['mean_rmse']:.6f} +/- {row['sample_sd']:.6f}") if row else ('N/A','N/A')
            c1, m1 = label(first)
            c10, m10 = label(second)
            lines.append(f'| {count} | {c1} | {m1} | {c10} | {m10} |')
        lines.append('')
    lines += ['Full 648-cell success/failure counts and all eligible means are in',
              '[cells.csv](cells.csv); [winners.csv](winners.csv) records the selected C.',
              'No prior raw data or manuscript was modified.', '']
    return '\n'.join(lines)


def csv_content(rows, fields):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows({field: row[field] for field in fields} for row in rows)
    return stream.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    frozen = sweep.registered()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        rows = list(pool.map(verify_cell, sweep.cells()))
    sweep.registered()
    choices = {(dataset, count, epsilon): sweep.select([row for row in rows if
               (row['dataset'], row['p'], row['epsilon']) == (dataset, count, epsilon)])
               for dataset in sweep.prepare.DATASETS for count in range(1, 7) for epsilon in (1, 10)}
    winners = [dict(dataset=dataset, p=count, epsilon=epsilon,
                    constant=choice['constant'] if choice else None,
                    mean_rmse=choice['mean_rmse'] if choice else None,
                    sample_sd=choice['sample_sd'] if choice else None,
                    eligible_constants=sum(row['successes'] == 100 for row in rows if
                        (row['dataset'], row['p'], row['epsilon']) == (dataset,count,epsilon)))
               for (dataset,count,epsilon),choice in choices.items()]
    cell_fields = ['dataset','p','epsilon','constant','successes','failures','mean_rmse','sample_sd']
    winner_fields = ['dataset','p','epsilon','constant','mean_rmse','sample_sd','eligible_constants']
    audit = dict(status='passed', protocol_digest=sweep.prepare.digest(frozen),
                 attempts=len(rows)*sweep.REPEATS, successes=sum(row['successes'] for row in rows),
                 failures=sum(row['failures'] for row in rows),
                 eligible_cells=sum(row['successes']==100 for row in rows),
                 winners=sum(row['constant'] is not None for row in winners),
                 cells=rows)
    output = {'cells.csv':csv_content(rows,cell_fields),
              'winners.csv':csv_content(winners,winner_fields),
              'RESULTS.md':render(rows,choices),
              'audit.json':json.dumps(audit,sort_keys=True,indent=2)+'\n'}
    for filename,content in output.items():
        path=sweep.HERE/filename
        if args.check:
            if path.read_text()!=content:
                raise ValueError('Export drift: '+filename)
        else:
            path.write_text(content)
    print({name:audit[name] for name in ('status','attempts','failures','eligible_cells','winners')},flush=True)


if __name__ == '__main__':
    main()