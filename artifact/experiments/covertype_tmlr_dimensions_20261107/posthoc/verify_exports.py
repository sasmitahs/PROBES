"""Read-only export audit independent of the experiment's summary functions."""

import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    hasher = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def check_row(row, records):
    assert len(records) == 100
    assert [record['repeat'] for record in records] == list(range(100))
    expected_cell = [int(row['p']), int(row['epsilon']), row['method']]
    assert all(record['cell'] == expected_cell and record['origin'] == row['origin'] for record in records)
    successful = [record['outcome']['rmse'] for record in records if record['outcome']['status'] == 'success']
    assert all(record['outcome']['status'] in ('success', 'failure') for record in records)
    for record in records:
        if record['outcome']['status'] == 'failure':
            assert 'rmse' not in record['outcome'] and record['outcome']['stage']
    assert int(row['attempts']) == 100
    assert int(row['successes']) == len(successful)
    assert int(row['failures']) == 100 - len(successful)
    assert (int(row['n_train']), int(row['n_test'])) == (100000, 25000)
    expected = dict(mean_rmse=statistics.mean(successful) if successful else None,
                    mean_mse=math.fsum(value * value for value in successful)/len(successful) if successful else None,
                    root_mean_mse=math.sqrt(math.fsum(value * value for value in successful)/len(successful)) if successful else None,
                    sample_sd_rmse=statistics.stdev(successful) if len(successful) > 1 else None)
    for field, value in expected.items():
        assert row[field] == '' if value is None else float(row[field]) == value
    assert all(float(row['ols_rmse']) == record['preprocessing']['ols_rmse'] for record in records)
    return expected


def main():
    protocol = json.loads((ROOT / 'protocol.json').read_text())
    completion = json.loads((ROOT / 'COMPLETION.json').read_text())
    assert completion['status'] == 'completed_and_independently_verified'
    for filename, expected in completion['hashes'].items():
        assert sha(ROOT / filename) == expected
    for filename, expected in protocol['sources'].items():
        assert sha(Path(filename)) == expected
    audit = json.loads((ROOT / 'audit.json').read_text())
    with (ROOT / 'cells.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    expected_cells = {(count, epsilon, method) for count in (8, 15, 20)
                      for epsilon in (1, 10) for method in ('Chen-C4', 'S-PROBES')}
    assert len(rows) == 12
    assert {(int(row['p']), int(row['epsilon']), row['method']) for row in rows} == expected_cells
    witnessed = set()
    for row in rows:
        directory = Path(protocol['storage']) / f"p{row['p']}-e{row['epsilon']}-{row['method']}"
        paths = sorted(directory.glob('*.json'))
        assert len(paths) == 100
        records = []
        for path in paths:
            assert sha(path) == audit['raw_hashes'][str(path)]
            records.append(json.loads(path.read_text()))
            witnessed.add(str(path))
        check_row(row, records)
    assert witnessed == set(audit['raw_hashes'])
    text = (ROOT / 'RESULTS.md').read_text()
    table_rows = [line for line in text.splitlines() if line.startswith('| ') and line[2:3].isdigit()]
    assert len(table_rows) == 6
    for count in (8, 15, 20):
        for epsilon in (1, 10):
            selected = {row['method']: row for row in rows if int(row['p']) == count and int(row['epsilon']) == epsilon}
            chen, sprobes = selected['Chen-C4'], selected['S-PROBES']
            number = lambda value: 'null' if value == '' else f'{float(value):.9f}'
            expected = f"| {count} | {epsilon} | {number(chen['ols_rmse'])} | {number(chen['root_mean_mse'])} | {chen['successes']}/100 | {number(sprobes['root_mean_mse'])} | {sprobes['successes']}/100 |"
            assert expected in table_rows
    assert sum(int(row['attempts']) for row in rows if row['origin'] == 'new') == 900
    assert sum(int(row['attempts']) for row in rows if row['origin'] == 'imported') == 300
    result = dict(status='passed', outcome_records=1200, csv_cells=12, markdown_rows=6,
                  scientific_hashes=len(protocol['sources']), completion_sha256=sha(ROOT / 'COMPLETION.json'),
                  verifier_sha256=sha(Path(__file__)), raw_hashes_checked=1200)
    path = Path(__file__).with_name('verification.json')
    with path.open('x') as stream:
        json.dump(result, stream, sort_keys=True, indent=2)
        stream.write('\n')
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()