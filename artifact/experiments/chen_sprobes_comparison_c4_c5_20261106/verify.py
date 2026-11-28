"""Independent Chen reconstruction and source-labeled comparison exports."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import io
import json
import math
import multiprocessing
from pathlib import Path
from statistics import mean, stdev
import time

import numpy as np

import run

PARENT_VERIFY = run.data.load_module('chen_sprobes_independent_parent_verifier',
                                     run.data.PARENT / 'verify.py')
PRIOR_SYNTHETIC = run.data.BASELINE / 'extension/consolidated_report_20261103/summary.csv'
PRIOR_CORRELATED = run.data.EXTERNAL / 'results/correlated_synthetic_paper_format.csv'
PRIOR_ARCHIVED_D6 = run.data.EXTERNAL / 'results/probes_realworld_large_datasets.csv'
METHODS = ('PROBES', 'Ada-PROBES', 'S-PROBES', 'Naive splitting', 'AdaSSP', 'DiffPrivLib', 'BinAgg')
ALIASES = {'PROBES-plain': 'PROBES', 'Naive-equal-budget': 'Naive splitting',
           'AdaSSP-supplied': 'AdaSSP', 'DiffPrivLib-modified-supplied': 'DiffPrivLib',
           'BinAgg-supplied': 'BinAgg'}


def verify_outcome(prepared_data, config, noise_seed, saved):
    outcome = run.ENGINE.fit(prepared_data[0], prepared_data[1], noise_seed, config)
    if outcome['status'] != saved['status']:
        raise ValueError('Regenerated success/failure changed')
    coefficients = PARENT_VERIFY.replay(prepared_data[0], prepared_data[1], config, noise_seed, outcome)
    if coefficients is None:
        if saved['stage'] != outcome['failure_stage'] or 'rmse' in saved:
            raise ValueError('Saved failure was dropped, mislabeled, or given a metric')
        if saved['min_eigenvalue'] is not None:
            PARENT_VERIFY.close(saved['min_eigenvalue'], min(outcome['steps'][-1]['eigenvalues']))
        return saved
    PARENT_VERIFY.close(saved['coefficients'], coefficients)
    unused_design, unused_response, test, truth, info = prepared_data
    prediction = info['y_min'] + info['y_scale'] * (test @ np.asarray(saved['coefficients']))
    if hashlib.sha256(prediction.tobytes()).hexdigest() != saved['prediction_sha256']:
        raise ValueError('Saved prediction hash is not reproducible')
    rmse = float(np.sqrt(np.mean((prediction - truth) ** 2)))
    if rmse != saved['rmse']:
        raise ValueError('Saved test RMSE is not exactly reproducible')
    independent = info['y_min'] + info['y_scale'] * (test @ coefficients)
    PARENT_VERIFY.close(rmse, np.sqrt(np.mean((independent - truth) ** 2)))
    return saved


def summary(case, outcomes, ols_values):
    values = [outcome['rmse'] for outcome in outcomes if outcome['status'] == 'success']
    complete = len(values) == run.REPEATS
    stages = [outcome['stage'] for outcome in outcomes if outcome['status'] == 'failure']
    config = run.configuration(case)
    return dict(benchmark=case[0], p=case[1], epsilon=case[2], constant=case[3],
                successes=len(values), failures=len(stages), attempts=len(outcomes),
                mean_rmse=mean(values) if complete else None,
                sample_sd_rmse=stdev(values) if complete else None,
                mean_mse=math.fsum(value ** 2 for value in values) / len(values) if complete else None,
                rmse_from_mean_mse=math.sqrt(math.fsum(value ** 2 for value in values) / len(values)) if complete else None,
                ols_rmse_from_mean_mse=math.sqrt(math.fsum(value ** 2 for value in ols_values) / len(ols_values)),
                n_train=config['samples'], n_test=(2000 * case[1] if case[0] in ('iid', 'correlated') else
                                                  25000 if case[0] == 'd6_archived' else 116203),
                gamma=config['gamma'], sigma=config['sigma'], beta=config['beta'],
                analytic_extension=config['analytic_extension'],
                reused=case[:3] == ('d6_archived', 6, 10),
                failure_stages={stage: stages.count(stage) for stage in sorted(set(stages))})


def verify_cell(cell):
    frozen = json.loads((run.ROOT / 'protocol.json').read_text())
    protocol_hash = run.data.prepare.digest(frozen)
    directory = run.STORAGE / 'raw' / run.name(cell)
    if {path.name for path in directory.glob('*.json')} != {f'{repeat:03d}.json' for repeat in range(run.REPEATS)}:
        raise ValueError(f'Incomplete repeat set: {run.name(cell)}')
    outcomes = {constant: [] for constant in run.CONSTANTS}
    ols_values, hashes = [], {}
    for repeat in range(run.REPEATS):
        path = directory / f'{repeat:03d}.json'
        record = run.read_record(path, cell, repeat, protocol_hash)
        prepared_data, data_hash, ols = run.inputs(cell, repeat)
        if (record['data_sha256'] != data_hash or record['info'] != prepared_data[-1]
                or record['ols_rmse'] != ols):
            raise ValueError('Input or OLS fingerprint changed')
        ols_values.append(ols)
        for constant in run.CONSTANTS:
            case = (*cell, constant)
            config = frozen['settings'][run.case_name(case)]
            if run.ENGINE.gaussian_delta(config['epsilon'], config['sigma']) > config['beta'] / 2 * (1 + 1e-8):
                raise ValueError('Gaussian calibration failed')
            saved = record['outcomes'][str(constant)]
            expected_source = ('reused audited archived-D6 cell' if cell == ('d6_archived', 6, 10)
                               else 'new Chen fit')
            if record['sources'][str(constant)] != expected_source:
                raise ValueError('Fit/reuse source label changed')
            if cell == ('d6_archived', 6, 10) and saved != run.prior_outcomes(constant)[repeat]:
                raise ValueError('Reused result is not unchanged')
            outcomes[constant].append(verify_outcome(prepared_data, config, record['seed'], saved))
        hashes[str(path.relative_to(run.STORAGE))] = run.data.prepare.sha(path)
    return [summary((*cell, constant), outcomes[constant], ols_values)
            for constant in run.CONSTANTS], hashes


def prior_baselines():
    references = {}
    with PRIOR_SYNTHETIC.open(newline='') as stream:
        for row in csv.DictReader(stream):
            count, epsilon = int(row['dimension']), float(row['epsilon'])
            if count not in run.DIMENSIONS:
                continue
            benchmark = 'iid' if row['dataset'] == 'synthetic' else 'd6_full'
            method = ALIASES.get(row['method'], row['method'])
            value = float(row['mean_mse_x1000']) / 1000 if row['status'] == 'COMPLETE' else None
            references[benchmark, count, epsilon, method] = math.sqrt(value) if value is not None else None
    with PRIOR_CORRELATED.open(newline='') as stream:
        for row in csv.DictReader(stream):
            count, epsilon = int(row['p']), float(row['epsilon'])
            if count in run.DIMENSIONS and epsilon in (1, 10):
                value = math.sqrt(float(row['mse_mean'])) if int(row['n_iters']) == 100 else None
                references['correlated', count, epsilon, row['method']] = value
    with PRIOR_ARCHIVED_D6.open(newline='') as stream:
        for row in csv.DictReader(stream):
            count, epsilon = int(row['p']), float(row['epsilon'])
            if (row['dataset'] == 'Covertype' and row['protocol'] == 'unit_cube'
                    and count in run.DIMENSIONS and epsilon == 10
                    and int(row['n_train']) == 100000 and int(row['n_test']) == 25000):
                value = math.sqrt(float(row['mse_mean'])) if int(row['n_valid']) == 100 else None
                references['d6_archived', count, epsilon, row['method']] = value
    return [dict(benchmark=key[0], p=key[1], epsilon=key[2], method=key[3], rmse=value)
            for key, value in sorted(references.items())]


def comparison_rows(rows, references):
    baseline = {(row['benchmark'], row['p'], row['epsilon'], row['method']): row['rmse']
                for row in references}
    results = []
    for cell in run.cells():
        selected = {row['constant']: row for row in rows
                    if (row['benchmark'], row['p'], row['epsilon']) == cell}
        ols = selected[4]['ols_rmse_from_mean_mse']
        reference_ols = baseline.get((*cell, 'OLS'))
        if reference_ols is not None:
            np.testing.assert_allclose(ols, reference_ols, rtol=1e-9, atol=1e-10)
        result = dict(benchmark=cell[0], p=cell[1], epsilon=cell[2],
                      n_train=selected[4]['n_train'], n_test=selected[4]['n_test'], OLS=ols)
        result.update({method: baseline.get((*cell, method)) for method in METHODS})
        for constant in run.CONSTANTS:
            result[f'Chen-C{constant}'] = selected[constant]['rmse_from_mean_mse']
            result[f'Chen-C{constant}-successes'] = selected[constant]['successes']
        results.append(result)
    return results


def render(rows, comparisons):
    lines = ['# Chen C4/C5 on the S-PROBES Comparison Grid', '',
             'p=6,8,12,15,20,24; exactly 100 fixed attempts per C and setting.',
             'Comparison entries are RMSE = sqrt(mean test MSE), lower is better.',
             'This is not the mean of per-fit RMSE. That mean and its sample SD are in summary.csv.',
             'No headline metric is given unless all 100 Chen attempts succeed.',
             'There are 8,200 new production fits and 200 unchanged reused archived-D6 p6/epsilon10 fits.', '',
             'C multiplies the appendix-inspired gamma rule; it is not Algorithm 4 versus Algorithm 5.',
             'Both C settings execute Chen Algorithms 4 and 5 together. No theorem constant is certified.',
             'Epsilon10 uses an analytic Gaussian extension outside the stated alpha<=1 theorem regime.',
             'Privacy is conditional on fixed preprocessing, not end-to-end privacy of feature selection',
             'or empirical normalization. Approximate replace-one and pure add-remove baselines do not',
             'have identical privacy guarantees. No PSD repair, reseeding, retry, or test-based C selection.', '',
             'Earlier baselines are imported from saved CSVs, not refit. The correlated and archived-D6',
             'CSV values can differ from manuscript transcriptions; these exports use data-matched CSVs.',
             'DiffPrivLib denotes the supplied/modified implementation, not a new stock-library run.',
             'NA means absent/not run in the saved baseline. Naive splitting exists only for IID.', '']
    titles = dict(correlated='Correlated synthetic: total n=10000p, fixed dataset per p, split seed 42+p',
                  iid='IID synthetic: total n=10000p, per-repeat paired data and sequential 80/20 split',
                  d6_archived='D6 archived-size: 100000 training / 25000 test, fixed seed-42 split',
                  d6_full='D6 full: 464809 training / 116203 test, fixed seed-42 split')
    for benchmark, epsilons in run.EPSILONS.items():
        for epsilon in epsilons:
            lines += [f'## {titles[benchmark]}; epsilon={epsilon:g}', '',
                      '| p | OLS | PROBES | Ada-PROBES | S-PROBES | Naive splitting | AdaSSP | DiffPrivLib | BinAgg | Chen C4 | Chen C5 |',
                      '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
            for row in comparisons:
                if row['benchmark'] != benchmark or row['epsilon'] != epsilon:
                    continue
                def number(value):
                    return 'NA' if value is None else f'{value:.6f}'
                fields = [str(row['p']), number(row['OLS'])] + [number(row[method]) for method in METHODS]
                for constant in run.CONSTANTS:
                    value = row[f'Chen-C{constant}']
                    fields.append(number(value) if value is not None else
                                  f"N/A ({row[f'Chen-C{constant}-successes']}/100)")
                lines.append('| ' + ' | '.join(fields) + ' |')
            lines.append('')
    lines += ['## Completion and Sources', '',
              f"Successful independently replayed Chen fits: {sum(row['successes'] for row in rows)}.",
              f"Reproduced Chen failures: {sum(row['failures'] for row in rows)}.",
              'Scientific failures are completed outcomes, not omitted or unfinished attempts.', '',
              f'IID/full-D6 baseline CSV: {PRIOR_SYNTHETIC}',
              f'Correlated baseline CSV: {PRIOR_CORRELATED}',
              f'Archived-size D6 baseline CSV: {PRIOR_ARCHIVED_D6}', '',
              'See [summary.csv](summary.csv), [comparisons.csv](comparisons.csv),',
              '[audit.json](audit.json), [protocol.json](protocol.json), and [DESIGN.md](DESIGN.md).', '']
    return '\n'.join(lines)


def csv_text(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=sorted(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def publish(result, check=False):
    rows = result['cells']
    comparisons = comparison_rows(rows, result['baselines'])
    exported_rows = [{key: value for key, value in row.items() if key != 'failure_stages'} for row in rows]
    outputs = {'summary.csv': csv_text(exported_rows), 'comparisons.csv': csv_text(comparisons),
               'RESULTS.md': render(rows, comparisons),
               'audit.json': json.dumps(result, sort_keys=True, indent=2) + '\n'}
    for filename, content in outputs.items():
        path = run.ROOT / filename
        if check:
            if path.read_text() != content:
                raise ValueError(f'Export drift: {filename}')
        else:
            path.write_text(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    frozen = run.registered()
    if args.check:
        result = json.loads((run.ROOT / 'audit.json').read_text())
        if result['status'] != 'passed' or result['protocol_digest'] != run.data.prepare.digest(frozen):
            raise ValueError('Audit does not match current frozen protocol')
        for source, expected in result['verification_sources'].items():
            if run.data.prepare.sha(Path(source)) != expected:
                raise ValueError('Independent verification source changed')
        for relative, expected in result['raw_hashes'].items():
            if run.data.prepare.sha(run.STORAGE / relative) != expected:
                raise ValueError('Audited raw record changed')
        if result['baselines'] != prior_baselines():
            raise ValueError('Baseline table changed')
        publish(result, check=True)
        print(f"Checked all {len(result['cells'])} cells and byte-exact exports", flush=True)
        return
    started = time.monotonic()
    with (run.STORAGE / 'run.lock').open('a') as lock:
        run.fcntl.flock(lock, run.fcntl.LOCK_EX | run.fcntl.LOCK_NB)
        with ProcessPoolExecutor(max_workers=args.workers,
                                 mp_context=multiprocessing.get_context('spawn')) as pool:
            results = list(pool.map(verify_cell, run.cells()))
        run.registered()
        rows, hashes = [], {}
        for cell_rows, cell_hashes in results:
            rows.extend(cell_rows)
            hashes.update(cell_hashes)
        result = dict(status='passed', protocol_digest=run.data.prepare.digest(frozen),
                      cells=rows, raw_hashes=hashes, baselines=prior_baselines(),
                      successful_replays=sum(row['successes'] for row in rows),
                      reproduced_failures=sum(row['failures'] for row in rows),
                      verification_sources={str(path): run.data.prepare.sha(path) for path in
                                            (Path(__file__), run.ROOT / 'test_verify.py',
                                             run.data.PARENT / 'verify.py')})
        publish(result)
    print(f"Audit passed: {result['successful_replays']} successes, {result['reproduced_failures']} failures; "
          f'{time.monotonic() - started:.1f}s', flush=True)


if __name__ == '__main__':
    main()