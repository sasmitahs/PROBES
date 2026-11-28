"""Independent block recovery, SciPy solves, Chen replay, and checked exports."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import io
import json
import math
import multiprocessing
from statistics import mean, stdev

import numpy as np
from scipy import linalg

import study


def block_recovery(model, noise):
    dimension = model.p + 1
    gram = np.zeros((dimension, dimension))
    cross = np.zeros(dimension)
    occurrences = Counter(coordinate for block in model.steiner_blocks for coordinate in block)
    offset = 0
    for block in model.steiner_blocks:
        for cell_index in range(2 ** len(block)):
            value = noise[offset + cell_index]
            active = [coordinate for position, coordinate in enumerate(block)
                      if cell_index & (1 << (len(block) - position - 1))]
            for coordinate in active:
                if coordinate == model.p:
                    cross[0] += value / occurrences[coordinate]
                else:
                    gram[0, coordinate + 1] += value / occurrences[coordinate]
                    gram[coordinate + 1, 0] += value / occurrences[coordinate]
            for first_index, first in enumerate(active):
                for second in active[first_index + 1:]:
                    lower, upper = sorted((first, second))
                    if upper == model.p:
                        cross[lower + 1] += value
                    else:
                        gram[lower + 1, upper + 1] += value
                        gram[upper + 1, lower + 1] += value
        offset += 2 ** len(block)
    for block in model.diag_blocks:
        for cell_index in range(2 ** len(block)):
            value = noise[offset + cell_index]
            gram[0, 0] += value / len(model.diag_blocks)
            for position, coordinate in enumerate(block):
                if cell_index & (1 << (len(block) - position - 1)):
                    gram[coordinate + 1, coordinate + 1] += value
        offset += 2 ** len(block)
    assert offset == len(noise)
    return gram, cross


def direct_moments(arrays):
    features, response = arrays[0][:, 1:], arrays[1]
    dimension = features.shape[1] + 1
    gram = np.empty((dimension, dimension))
    cross = np.empty(dimension)
    for row in range(dimension):
        left = np.ones(len(response)) if row == 0 else features[:, row - 1]
        cross[row] = np.dot(left, response)
        for column in range(row, dimension):
            right = np.ones(len(response)) if column == 0 else features[:, column - 1]
            gram[row, column] = gram[column, row] = np.dot(left, right)
    return gram, cross


def prediction_check(outcome, coefficients, arrays):
    if coefficients is None:
        assert outcome['status'] == 'failure' and 'rmse' not in outcome
        return 0., 0.
    assert outcome['status'] == 'success'
    saved = np.asarray(outcome['coefficients'])
    np.testing.assert_allclose(saved, coefficients, rtol=2e-8, atol=2e-9)
    prediction = arrays[-1]['y_min'] + arrays[-1]['y_scale'] * (arrays[2] @ saved)
    assert hashlib.sha256(prediction.tobytes()).hexdigest() == outcome['prediction_sha256']
    rmse = float(np.sqrt(np.mean((prediction - arrays[3]) ** 2)))
    assert rmse == outcome['rmse']
    independent = arrays[-1]['y_min'] + arrays[-1]['y_scale'] * np.einsum('ij,j->i', arrays[2], coefficients)
    np.testing.assert_allclose(prediction, independent, rtol=2e-8, atol=2e-5)
    independent_rmse = math.sqrt(math.fsum(float(error) ** 2 for error in independent - arrays[3]) / len(independent))
    np.testing.assert_allclose(rmse, independent_rmse, rtol=2e-8, atol=2e-7)
    return float(np.max(np.abs(saved-coefficients))), float(np.max(np.abs(prediction-independent)))


def sprobes_replay(cell, repeat, arrays, record, moments=None):
    model = study.models()[cell[0]]
    noise = np.random.RandomState(study.seed(cell, repeat)).laplace(0., model.M / cell[1], model.N)
    np.testing.assert_array_equal(record['noise'], noise)
    noise_gram, noise_cross = block_recovery(model, noise)
    gram, cross = direct_moments(arrays) if moments is None else moments
    gram, cross = gram + noise_gram, cross + noise_cross
    np.testing.assert_allclose(record['gram'], gram, rtol=2e-11, atol=2e-7)
    np.testing.assert_allclose(record['cross'], cross, rtol=2e-11, atol=2e-7)
    ridge = math.sqrt(2 ** max(map(len, model.diag_blocks))) * model.M / cell[1]
    shift = ridge - min(0., float(linalg.eigvalsh(gram)[0]))
    try:
        coefficients = linalg.solve(gram + shift * np.eye(model.p + 1), cross, assume_a='sym')
    except linalg.LinAlgError:
        coefficients = None
    return prediction_check(record['outcome'], coefficients, arrays)


def check_import_population(prior, arrays):
    info = arrays[-1]
    expected_info = {key: info[key] for key in ('y_min', 'y_scale', 'n_train', 'n_test', 'selected_indices', 'selected_names')}
    assert prior['info'] == expected_info
    hasher = hashlib.sha256()
    for array in arrays[:4]:
        hasher.update(str((array.shape, array.dtype.str)).encode())
        hasher.update(np.ascontiguousarray(array).tobytes())
    hasher.update(json.dumps(expected_info, sort_keys=True).encode())
    assert hasher.hexdigest() == prior['data_sha256'], 'Imported population mismatch'
    np.testing.assert_allclose(prior['ols_rmse'], info['ols_rmse'], rtol=1e-12, atol=1e-9)


def summarize(cell, outcomes, ols):
    values = [outcome['rmse'] for outcome in outcomes if outcome['status'] == 'success']
    failed = Counter(outcome['stage'] for outcome in outcomes if outcome['status'] == 'failure')
    assert len(values) + sum(failed.values()) == len(outcomes) == study.ATTEMPTS
    return dict(p=cell[0], epsilon=cell[1], method=cell[2], n_train=100000, n_test=25000,
                attempts=len(outcomes), successes=len(values), failures=sum(failed.values()),
                origin='imported' if cell[2] == 'Chen-C4' and cell[1] == 10 else 'new',
                ols_rmse=ols, mean_rmse=mean(values) if values else None,
                mean_mse=math.fsum(value ** 2 for value in values)/len(values) if values else None,
                root_mean_mse=math.sqrt(math.fsum(value ** 2 for value in values)/len(values)) if values else None,
                sample_sd_rmse=stdev(values) if len(values) > 1 else None,
                failure_stages=dict(failed))


def verify_cell(cell):
    protocol = json.loads((study.ROOT / 'protocol.json').read_text())
    arrays = study.prepared(cell[0])
    directory = study.STORAGE / study.name(cell)
    assert {path.name for path in directory.glob('*.json')} == {f'{repeat:03d}.json' for repeat in range(100)}
    data_hash = study.fingerprint(arrays)
    moments = direct_moments(arrays) if cell[2] == 'S-PROBES' else None
    hashes, outcomes, errors = {}, [], []
    for repeat in range(100):
        path = directory / f'{repeat:03d}.json'
        record = study.read_record(path, cell, repeat, protocol)
        assert record['data_sha256'] == data_hash and record['preprocessing'] == arrays[-1]
        if cell[2] == 'Chen-C4':
            full = study.engine.fit(*arrays[:2], study.seed(cell, repeat), study.configuration(cell))
            assert study.compact(full, arrays) == record['outcome']
            if cell[1] == 10:
                assert record['origin'] == 'imported'
                prior = study.imported(cell[0], repeat)
                check_import_population(prior, arrays)
                assert prior['outcomes']['4'] == record['outcome']
                assert record['source'] == str(study.archive_path(cell[0], repeat))
                config = dict(study.configuration(cell), constant=4)
                assert config == json.loads((study.COMPARISON / 'protocol.json').read_text())['settings'][f'd6_archived-p{cell[0]}-e10-c4']
            else:
                assert record['origin'] == 'new' and full == record['witness']
            coefficients = study.chen_verify.replay(*arrays[:2], study.configuration(cell), study.seed(cell, repeat), full)
            errors.append(prediction_check(record['outcome'], coefficients, arrays))
        else:
            assert record['origin'] == 'new'
            errors.append(sprobes_replay(cell, repeat, arrays, record, moments))
        outcomes.append(record['outcome'])
        hashes[str(path)] = study.prepare.sha(path)
    row = summarize(cell, outcomes, arrays[-1]['ols_rmse'])
    print(f"Audited {study.name(cell)}: {row['successes']}/100", flush=True)
    return row, hashes, dict(max_coefficient_error=max(error[0] for error in errors),
                             max_prediction_error=max(error[1] for error in errors))


def export(results, protocol, check=False):
    rows = [result[0] for result in results]
    audit = dict(status='passed', protocol_digest=study.prepare.digest(protocol),
                 new_fits=sum(row['attempts'] for row in rows if row['origin'] == 'new'),
                 imported_fits=sum(row['attempts'] for row in rows if row['origin'] == 'imported'),
                 attempts=sum(row['attempts'] for row in rows), successes=sum(row['successes'] for row in rows),
                 failures=sum(row['failures'] for row in rows),
                 raw_hashes={key: value for result in results for key, value in result[1].items()},
                 errors={study.name(cell): result[2] for cell, result in zip(study.CELLS, results)}, cells=rows)
    stream = io.StringIO()
    fields = [key for key in rows[0] if key != 'failure_stages']
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows({key: row[key] for key in fields} for row in rows)
    lines = ['# Compact Covertype TMLR Dimension Expansion', '',
             'COMPLETED: 12 method-cells, 900 new fits and 300 unchanged imported Chen C4 fits.',
             '100000 training / 25000 test rows from the existing 125000-row, 53-predictor snapshot.',
             'Each cell has exactly 100 fixed attempts, no replacement or retries. All failed draws are retained.',
             'Aggregates condition on successful attempts; zero successes gives null. Headline is sqrt(mean MSE),',
             'not mean RMSE. Both are exported in cells.csv, in original elevation units.', '',
             '| p | Epsilon | OLS | Chen C4 | Successes | S-PROBES | Successes |',
             '| ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for count in study.COUNTS:
        for epsilon in (1, 10):
            selected = {row['method']: row for row in rows if row['p'] == count and row['epsilon'] == epsilon}
            chen, sprobes = selected['Chen-C4'], selected['S-PROBES']
            fmt = lambda value: 'null' if value is None else f'{value:.9f}'
            lines.append(f"| {count} | {epsilon} | {fmt(chen['ols_rmse'])} | {fmt(chen['root_mean_mse'])} | {chen['successes']}/100 | {fmt(sprobes['root_mean_mse'])} | {sprobes['successes']}/100 |")
    lines += ['', '## Scope and Interpretation', '',
              'TMLR dimensions are 1,2,3,4,5,6,8,12,15,20,24. Only previously missing p=8,15,20 rows are added here.',
              'Existing p=1..6,12,24 rows and historical S-P3 values are not rewritten or re-estimated.',
              'Supplied S-PROBES is undefined at p=1..5: retain dashes, with no padding or invented models.',
              'Other methods in these new rows are unavailable: retain dashes; no baseline or naive trials ran.',
              'S-PROBES uses the supplied stabilized ridge model and exact supplied larger-block designs.',
              'The extension seed convention uses the compact total 125000, not its old full-D6 total 581012.',
              'Earlier full-D6 S-PROBES witnesses are incompatible and were not imported.',
              'Chen C4 means gamma multiplied by four, with Algorithms 4 and 5 executed sequentially.',
              'C4 was inherited from exploratory work; unknown theorem constants are not certified.',
              'Chen approximate replace-one and S-PROBES pure add/remove guarantees are not identical.',
              'Train-derived feature selection and normalization are not end-to-end privately accounted.',
              'Epsilon10 Chen uses the existing analytic Gaussian extension beyond the stated alpha<=1 regime.',
              'Seeded witnesses are research artifacts, not private releases. No superiority or significance claim.', '',
              '## Verification', '',
              'Unit tests and full compute_cells real-data first-draw preflight precede source/data/design freeze.',
              'All 600 Chen outcomes were regenerated and independently replayed with the parent SciPy verifier.',
              'All 600 S-PROBES Laplace draws were regenerated, recovered without supplied recovery matrices,',
              'and solved with SciPy; all saved coefficient predictions and metrics were checked.',
              'All 300 imported Chen records match original checksum, protocol, data fingerprint, seed, C4 and metric.',
              'Scientific hashes exclude manuscript/PDF/ledger metadata; those are recorded separately and never edited.',
              'Raw witnesses are solely in /scratch/shsivaba/covertype_tmlr_dimensions_20261107; retention is not a permanent backup.',
              'See [cells.csv](cells.csv), [audit.json](audit.json), [protocol.json](protocol.json),',
              '[preflight.json](preflight.json), [DESIGN.md](DESIGN.md), and [execution/runtime.json](execution/runtime.json).', '']
    contents = {'cells.csv': stream.getvalue(), 'RESULTS.md': '\n'.join(lines),
                'audit.json': json.dumps(audit, indent=2, sort_keys=True, allow_nan=False) + '\n'}
    for filename, content in contents.items():
        path = study.ROOT / filename
        if check:
            assert path.read_text() == content, f'Export drift: {filename}'
        else:
            with path.open('x') as output:
                output.write(content)
    print(f"PASS: {audit['attempts']} outcomes; {audit['successes']} success; {audit['failures']} failure", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    protocol = study.registered()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        results = list(pool.map(verify_cell, study.CELLS))
    study.registered()
    export(results, protocol, args.check)


if __name__ == '__main__':
    main()