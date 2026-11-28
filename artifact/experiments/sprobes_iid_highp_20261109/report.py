"""Audit the full iid grid and render a manuscript-ready PNG."""

import csv
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import run

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'output'


def collect():
    frozen = run.checked_protocol()
    rows = []
    for multiplier in run.MULTIPLIERS:
        for dimension in run.DIMENSIONS:
            samples = {method: [] for method in run.METHODS}
            failures = {method: 0 for method in run.METHODS}
            for repeat in range(run.REPEATS):
                path = run.record_path(dimension, multiplier, repeat)
                if not path.exists():
                    raise ValueError(f'Missing repeat: {path}')
                record = run.checked_record(path, dimension, multiplier, repeat, frozen)
                if (record['data_seed'] != run.data._cell_seed(42, dimension, multiplier, repeat)
                        or record['n_train'] != dimension * multiplier * 4 // 5
                        or record['n_test'] != dimension * multiplier // 5):
                    raise ValueError(f'Incorrect data seed/split: {path}')
                for method, result in record['outcomes'].items():
                    if result['status'] == 'success':
                        if not 0 <= result['mse'] < float('inf') or len(result['coefficients']) != dimension + 1:
                            raise ValueError(f'Invalid result: {path} {method}')
                        samples[method].append(result['mse'])
                    elif result['status'] == 'failure':
                        failures[method] += 1
                    elif result['status'] != 'unavailable' or method != 'Ada-P' or dimension <= 12:
                        raise ValueError(f'Invalid missing outcome: {path} {method}')
            for method in run.METHODS:
                count = len(samples[method])
                if count + failures[method] != (0 if method == 'Ada-P' and dimension > 12 else run.REPEATS):
                    raise ValueError(f'Incomplete statuses: {dimension} {multiplier} {method}')
                rows.append(dict(p=dimension, multiplier=multiplier, method=method,
                                 successes=count, failures=failures[method],
                                 mean_mse=statistics.mean(samples[method]) if count == run.REPEATS else '',
                                 sample_sd=statistics.stdev(samples[method]) if count == run.REPEATS else ''))
    return rows


def format_mse(value):
    scaled = value * 1000
    return f'{scaled:.3f}' if scaled < 1000 else f'{scaled:.3g}'


def render(rows):
    lookup = {(row['p'], row['multiplier'], row['method']): row for row in rows}
    figure, axes = plt.subplots(3, 1, figsize=(15.4, 6.7), dpi=220)
    figure.patch.set_facecolor('#ffffff')
    headings = ('p', 'OLS', 'Ada-P', 'S-P', 'DPrivLib', 'BinAgg', 'AdaSSP',
                'Chen', 'Naive-L', 'Naive-G')
    for axis, multiplier in zip(axes, run.MULTIPLIERS):
        axis.set_axis_off()
        axis.set_title(f'n = {multiplier:,}p', fontsize=13, loc='left', pad=9,
                       fontweight='bold', color='#203639')
        data = []
        for dimension in run.DIMENSIONS:
            cells = [str(dimension)]
            for method in run.METHODS:
                value = lookup[dimension, multiplier, method]['mean_mse']
                cells.append(format_mse(value) if value != '' else '--')
            data.append(cells)
        table = axis.table(cellText=data, colLabels=headings, cellLoc='right',
                           colLoc='right', loc='center', bbox=[0, 0, 1, .84],
                           colWidths=[.055, .095, .09, .09, .12, .095, .095, .09, .105, .105])
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        for (row_index, column), cell in table.get_celld().items():
            cell.set_linewidth(.35)
            cell.set_edgecolor('#c5d0cf')
            cell.set_facecolor('#dce9e6' if row_index == 0 else
                               '#f4f7f6' if row_index % 2 == 0 else 'white')
            if row_index == 0 or column == 0:
                cell.get_text().set_fontweight('bold')
    figure.text(.025, .02, 'Mean test MSE x 1,000; epsilon = 1; 100 iid datasets per cell. '
                '--: unavailable or fewer than 100 successful fits. '
                'Gaussian, Chen, AdaSSP and BinAgg use approximate DP.', fontsize=9,
                color='#34494c')
    figure.subplots_adjust(left=.025, right=.985, top=.97, bottom=.08, hspace=.32)
    figure.savefig(OUTPUT / 'iid_highp.png', dpi=220, facecolor='white')
    plt.close(figure)


def main():
    rows = collect()
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    render(rows)
    (OUTPUT / 'audit.json').write_text(json.dumps(dict(status='passed', cells=18,
                          repeats=1800, method_rows=len(rows), protocol=run.checked_protocol()), indent=2) + '\n')
    print('Audited 1800 repeats, 162 method cells; image rendered', flush=True)


if __name__ == '__main__':
    main()