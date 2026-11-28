"""Independently check the iid summary and saved test predictions."""

import csv
import math
import statistics

import numpy as np

import data
import run


def main():
    frozen = run.checked_protocol()
    summary_path = run.ROOT / 'output/summary.csv'
    with summary_path.open(newline='') as stream:
        summary = list(csv.DictReader(stream))
    expected = len(run.DIMENSIONS) * len(run.MULTIPLIERS) * len(run.METHODS)
    if len(summary) != expected:
        raise ValueError(f'Expected {expected} method rows, found {len(summary)}')
    index = {(int(row['p']), int(row['multiplier']), row['method']): row for row in summary}
    if len(index) != expected:
        raise ValueError('Duplicate method row')
    replayed = 0
    for multiplier in run.MULTIPLIERS:
        for dimension in run.DIMENSIONS:
            records = [run.checked_record(run.record_path(dimension, multiplier, repeat),
                                          dimension, multiplier, repeat, frozen)
                       for repeat in range(run.REPEATS)]
            for repeat in (0, run.REPEATS - 1):
                design, target, test, truth, seed = data.prepared(dimension, multiplier, repeat)
                if records[repeat]['data_seed'] != seed:
                    raise ValueError('Dataset seed mismatch')
                for method, result in records[repeat]['outcomes'].items():
                    if result['status'] != 'success':
                        continue
                    coefficients = np.asarray(result['coefficients'])
                    mse = float(np.mean((truth - test @ coefficients) ** 2))
                    if not math.isclose(mse, result['mse'], rel_tol=1e-11, abs_tol=1e-14):
                        raise ValueError(f'Test prediction mismatch: {dimension} {multiplier} {method}')
                    replayed += 1
            for method in run.METHODS:
                outcomes = [record['outcomes'][method] for record in records]
                successes = [outcome['mse'] for outcome in outcomes if outcome['status'] == 'success']
                failures = sum(outcome['status'] == 'failure' for outcome in outcomes)
                row = index[dimension, multiplier, method]
                if int(row['successes']) != len(successes) or int(row['failures']) != failures:
                    raise ValueError(f'Status count mismatch: {row}')
                if len(successes) == run.REPEATS:
                    if (not math.isclose(float(row['mean_mse']), statistics.fmean(successes), rel_tol=1e-12)
                            or not math.isclose(float(row['sample_sd']), statistics.stdev(successes), rel_tol=1e-12)):
                        raise ValueError(f'Summary mismatch: {row}')
                elif row['mean_mse'] or row['sample_sd']:
                    raise ValueError(f'Partial-fit mean displayed: {row}')
    print(f'Verified {expected} method summaries and {replayed} direct predictions')


if __name__ == '__main__':
    main()