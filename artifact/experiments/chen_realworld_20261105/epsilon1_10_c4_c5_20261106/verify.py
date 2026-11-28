"""Replay C=5 attempts and independently validate the reused C=4 cells."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import importlib.util
import io
import json
import multiprocessing
from statistics import mean, stdev

import numpy as np

import run

spec = importlib.util.spec_from_file_location('chen_prior_c_sweep', run.PRIOR/'sweep.py')
prior_sweep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior_sweep)


def verify_cell(cell):
    registration = run.registered()
    path = run.DATA/'cells'/f'{run.name(cell)}.json'
    saved = run.load_saved(path, cell, run.prepare.digest(registration))
    features, target, names = run.prepare.inputs(cell[0])
    design, response, test, truth, info = run.prepare.prepared(features, target, names, cell[1])
    config = run.configuration(cell, run.parent_run.registered())
    failures = Counter()
    for repeat, stored in enumerate(saved['outcomes']):
        outcome = run.engine.fit(design, response, run.parent_run.seed(cell[0], cell[1], repeat), config)
        if outcome['status'] == 'success':
            prediction = info['y_min'] + info['y_scale']*(test @ np.asarray(outcome['coefficients']))
            reconstructed = dict(status='success',
                                 rmse=float(np.sqrt(np.mean((prediction-truth)**2))),
                                 coefficients=outcome['coefficients'],
                                 prediction_sha256=hashlib.sha256(prediction.tobytes()).hexdigest())
        else:
            failures[outcome['failure_stage']] += 1
            reconstructed = dict(status='failure', stage=outcome['failure_stage'],
                                 min_eigenvalue=min(outcome['steps'][-1]['eigenvalues'])
                                 if outcome['failure_stage'].startswith('spectral_') else None)
        if stored != reconstructed:
            raise ValueError(f'C=5 attempt mismatch {run.name(cell)} #{repeat}')
    values = [outcome['rmse'] for outcome in saved['outcomes'] if outcome['status'] == 'success']
    result = dict(dataset=cell[0], p=cell[1], epsilon=cell[2], constant=5,
                  successes=len(values), failures=run.REPEATS-len(values),
                  mean_rmse=mean(values) if len(values) == run.REPEATS else None,
                  sample_sd=stdev(values) if len(values) == run.REPEATS else None,
                  failure_stages=dict(sorted(failures.items())), raw_sha256=run.prepare.sha(path))
    print(f'Verified {run.name(cell)}: {len(values)}/100', flush=True)
    return result


def prior_c4(registration):
    prior = json.loads((run.PRIOR/'protocol.json').read_text())
    if run.prepare.sha(run.PRIOR/'protocol.json') != registration['prior_protocol_sha256']:
        raise ValueError('Prior sweep protocol changed')
    if prior['parent_protocol'] != run.prepare.digest(run.parent_run.registered()):
        raise ValueError('Prior sweep parent drift')
    if any(run.prepare.sha(path) != expected for path, expected in prior['sources'].items()):
        raise ValueError('Prior sweep source drift')
    audit_path = run.PRIOR/'audit.json'
    if run.prepare.sha(audit_path) != registration['prior_audit_sha256']:
        raise ValueError('Prior sweep audit changed')
    audit = json.loads(audit_path.read_text())
    if audit['status'] != 'passed' or audit['attempts'] != 64800:
        raise ValueError('Prior audit incomplete')
    indexed = {(row['dataset'], row['p'], row['epsilon'], row['constant']): row
               for row in audit['cells']}
    if len(indexed) != 648:
        raise ValueError('Prior audit missing cells')
    rows = []
    for dataset, count, epsilon, unused_constant in run.cells():
        cell = (dataset, count, epsilon, 4)
        path = prior_sweep.DATA/'cells'/f'{prior_sweep.name(cell)}.json'
        saved = prior_sweep.load_saved(path, cell, run.prepare.digest(prior))
        audited = indexed[cell]
        if (audited['raw_sha256'] != run.prepare.sha(path)
                or saved['source'] != 'new_100_attempts'):
            raise ValueError(f'Prior C=4 witness drift: {cell}')
        summary = prior_sweep.summarize(cell, saved['outcomes'])
        if any(summary[key] != audited[key] for key in ('successes', 'failures', 'mean_rmse', 'sample_sd')):
            raise ValueError(f'Prior C=4 summary drift: {cell}')
        rows.append(dict(summary, source='prior_replayed_and_hashed', raw_sha256=audited['raw_sha256']))
    return rows


def choose(pair):
    eligible = [row for row in pair if row['successes'] == run.REPEATS]
    return min(eligible, key=lambda row: (row['mean_rmse'], row['constant'])) if eligible else None


def csv_content(rows, fields):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows({field: row[field] for field in fields} for row in rows)
    return stream.getvalue()


def render(rows, winners):
    lines = ['# Chen Real-World epsilon=1 and 10: C=4 versus C=5', '',
             'C=4 uses the 100-attempt cells from the earlier independently replayed C sweep;',
             'their raw hashes and summary statistics were checked against its frozen audit.',
             'C=5 uses 100 new matched-seed attempts per cell, independently replayed here.',
             'A C is eligible only with 100/100 successes. The lower mean original-unit',
             'test RMSE wins; ties choose C=4. Ineligible RMSE is N/A.', '',
             '**Limitations:** C is selected on test RMSE (exploratory/optimistically',
             'biased). Train-derived preprocessing is not end-to-end private. Epsilon=10',
             'extends beyond the paper\'s stated alpha<=1 regime. Neither C certifies',
             'the unspecified sufficient constant in the paper.', '']
    indexed = {(row['dataset'], row['p'], row['epsilon'], row['constant']): row for row in rows}
    for dataset, details in run.prepare.DATASETS.items():
        lines += [f'## {dataset}: {details[0]}', '',
                  '| p | eps1 C4 success | eps1 C4 RMSE +/- SD | eps1 C5 success | eps1 C5 RMSE +/- SD | eps1 winner | eps10 C4 success | eps10 C4 RMSE +/- SD | eps10 C5 success | eps10 C5 RMSE +/- SD | eps10 winner |',
                  '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
        for count in range(1, 7):
            values = [str(count)]
            for epsilon in (1, 10):
                for constant in (4, 5):
                    row = indexed[(dataset, count, epsilon, constant)]
                    label = (f"{row['mean_rmse']:.6f} +/- {row['sample_sd']:.6f}"
                             if row['mean_rmse'] is not None else 'N/A')
                    values += [f"{row['successes']}/100", label]
                winner = winners[(dataset, count, epsilon)]
                values.append(str(winner['constant']) if winner else 'N/A')
            lines.append('| '+' | '.join(values)+' |')
        lines.append('')
    lines += ['[cells.csv](cells.csv) includes both Cs and all failure counts;',
              '[winners.csv](winners.csv) records eligible selections. The original C sweep',
              'and epsilon=0.1 results remain unchanged.', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    registration = run.registered()
    prior_rows = prior_c4(registration)
    with ProcessPoolExecutor(max_workers=args.workers,
                             mp_context=multiprocessing.get_context('spawn')) as pool:
        new_rows = list(pool.map(verify_cell, run.cells()))
    run.registered()
    rows = sorted(prior_rows + [dict(row, source='new_replayed') for row in new_rows],
                  key=lambda row: (row['dataset'], row['p'], row['epsilon'], row['constant']))
    winners = {(dataset, count, epsilon): choose([row for row in rows if
               (row['dataset'], row['p'], row['epsilon']) == (dataset, count, epsilon)])
               for dataset in run.prepare.DATASETS for count in range(1, 7) for epsilon in (1, 10)}
    choices = [dict(dataset=dataset, p=count, epsilon=epsilon,
                    constant=choice['constant'] if choice else None,
                    mean_rmse=choice['mean_rmse'] if choice else None,
                    sample_sd=choice['sample_sd'] if choice else None,
                    eligible_constants=sum(row['successes'] == run.REPEATS for row in rows
                                           if (row['dataset'], row['p'], row['epsilon']) == (dataset, count, epsilon)))
               for (dataset, count, epsilon), choice in winners.items()]
    audit = dict(status='passed', protocol_digest=run.prepare.digest(registration),
                 new_attempts=len(new_rows)*run.REPEATS,
                 new_failures=sum(row['failures'] for row in new_rows),
                 prior_c4_cells=len(prior_rows),
                 eligible_cells=sum(row['successes'] == run.REPEATS for row in rows),
                 winners=sum(row['constant'] is not None for row in choices), cells=rows)
    outputs = {'cells.csv': csv_content(rows, ['dataset','p','epsilon','constant','successes',
                                              'failures','mean_rmse','sample_sd','source']),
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
    print({key: audit[key] for key in ('status','new_attempts','new_failures',
                                      'prior_c4_cells','eligible_cells','winners')}, flush=True)


if __name__ == '__main__':
    main()