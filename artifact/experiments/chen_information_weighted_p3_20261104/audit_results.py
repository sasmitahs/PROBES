"""Independent matrix-formula replay and all-repeat reporting."""

import argparse
import csv
import io
import json
import math
from statistics import mean, stdev

import numpy as np
from scipy.linalg import sqrtm

import run_benchmark as benchmark


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-11)


def square_root(matrix):
    result = sqrtm(matrix)
    if np.iscomplexobj(result) or not np.isfinite(result).all():
        raise ValueError('Non-positive matrix in independent replay')
    if np.linalg.eigvalsh(matrix).min() <= 0:
        raise ValueError('Non-positive matrix in independent replay')
    return result


def replay(design, target, seed, settings, composed, row=None):
    dimension = settings['dimension']
    total = settings['samples']
    half = total // 2
    batch = half // settings['epochs']
    regularization = 1 / math.sqrt(total)
    sigma = 4 * math.sqrt(math.log(2.5 / settings['beta'])) / settings['alpha']
    logarithm = math.log(settings['epochs'] / settings['confidence_delta'])
    gamma = (settings['gamma_constant'] * settings['bound'] * settings['epochs']
             * (sigma * math.sqrt(dimension + logarithm) + logarithm)
             / (total * regularization))
    close(gamma, settings['gamma'])
    generator = np.random.default_rng(seed)
    weight = np.eye(dimension)
    spectral_sd = sigma * settings['bound'] / (gamma * batch)
    if row is not None:
        close(row['witness']['spectral_sd'], spectral_sd)
        assert len(row['witness']['steps']) == settings['epochs']
    for epoch in range(settings['epochs']):
        selected = design[epoch * batch:(epoch + 1) * batch]
        denominator = 1 + gamma * np.sqrt(np.einsum('ij,ij->i', selected @ weight, selected @ weight))
        weighted_gram = np.einsum('ni,nj,n->ij', selected, selected, 1 / denominator) / batch
        root = square_root(weight)
        moment = root @ weighted_gram @ root
        noise = np.zeros((dimension, dimension))
        for first in range(dimension):
            for second in range(first, dimension):
                noise[first, second] = noise[second, first] = generator.normal(0, spectral_sd)
        update = root @ (moment + noise) @ root + regularization * weight
        inverse_root = np.linalg.inv(square_root(update))
        transformed = inverse_root @ weight
        next_weight = square_root(transformed.T @ transformed)
        if row is not None:
            witness = row['witness']['steps'][epoch]
            assert witness['epoch'] == epoch
            np.testing.assert_array_equal(witness['noise'], noise)
            for field, expected in (('weight_before', weight), ('moment', moment),
                                    ('update', update), ('weight_after', next_weight)):
                close(witness[field], expected)
        weight = next_weight
    selected = design[half:]
    denominator = 1 + gamma * np.linalg.norm(selected @ weight, axis=1)
    vector = weight @ (selected.T @ (target[half:] / denominator)) / half
    matrix = weight @ (selected.T @ (selected / denominator[:, None])) / half
    factor = 2 if composed else 1
    vector_sd = factor * sigma / (gamma * half)
    matrix_sd = vector_sd * settings['bound']
    vector_noise = generator.normal(0, vector_sd, dimension)
    matrix_noise = generator.normal(0, matrix_sd, (dimension, dimension))
    coefficients = np.linalg.solve(matrix + matrix_noise + regularization * np.eye(dimension), vector + vector_noise)
    if row is not None:
        for field, expected in (('weight', weight), ('vector', vector), ('matrix', matrix),
                                ('vector_noise', vector_noise), ('matrix_noise', matrix_noise),
                                ('vector_sd', vector_sd), ('matrix_sd', matrix_sd)):
            close(row['witness'][field], expected)
        close(row['coefficients'], coefficients)
    return coefficients


def summarize(method, rows, origin):
    if len(rows) != 100:
        raise ValueError('Incomplete method coverage')
    successes = [row['mse'] for row in rows if row['status'] == 'success']
    if not all(math.isfinite(value) and value >= 0 for value in successes):
        raise ValueError('Invalid MSE')
    complete = len(successes) == 100
    return {'method': method, 'origin': origin, 'successes': len(successes),
            'failures': 100-len(successes),
            'mean_mse_x1000': 1000*mean(successes) if complete else None,
            'sample_sd_x1000': 1000*stdev(successes) if complete else None}


def audit():
    protocol = json.loads((benchmark.ROOT / 'protocol.json').read_text())
    assert protocol == benchmark.manifest(), 'Frozen scientific inputs changed'
    grouped = {method: [] for method in ('OLS',) + benchmark.METHODS}
    raw_hashes = {}
    replayed = 0
    failures = 0
    for repeat in range(100):
        path = benchmark.ROOT / 'raw' / f'repeat-{repeat:03d}.json'
        record = json.loads(path.read_text())
        checksum = record.pop('record_sha256')
        assert checksum == benchmark.digest(record)
        assert record['repeat'] == repeat and record['protocol_sha256'] == benchmark.digest(protocol)
        expected_seed = (42 + 3*1000003 + 10000*10007 + repeat*97) % (2**32-1)
        assert record['data_seed'] == expected_seed
        assert record['noise_seed'] == benchmark.noise_seed(expected_seed)
        train, target, test, truth = benchmark.data(repeat)
        assert record['data_sha256'] == [benchmark.array_hash(values) for values in (train,target,test,truth)]
        assert [row['method'] for row in record['rows']] == list(grouped)
        for row in record['rows']:
            if row['method'] == 'OLS':
                coefficients = np.linalg.solve(train.T @ train, train.T @ target)
                close(coefficients, row['coefficients'])
            elif row['status'] == 'success':
                coefficients = replay(train, target, record['noise_seed'], protocol['settings'],
                                      row['method'] == benchmark.METHODS[0], row)
                exact_prediction = test @ np.array(row['coefficients'])
                assert benchmark.array_hash(exact_prediction) == row['prediction_sha256']
                replayed += 1
            elif row['status'] == 'failure' and row['mse'] is None and row.get('error'):
                try:
                    replay(train, target, record['noise_seed'], protocol['settings'],
                           row['method'] == benchmark.METHODS[0])
                except (ValueError, np.linalg.LinAlgError, FloatingPointError):
                    failures += 1
                else:
                    raise ValueError('Recorded failure not independently reproduced')
                grouped[row['method']].append(row)
                continue
            else:
                raise ValueError('Invalid outcome')
            close(row['mse'], float(np.mean((test @ coefficients - truth)**2)))
            grouped[row['method']].append(row)
        raw_hashes[path.name] = benchmark.sha(path)
    summary = [summarize(method, rows, 'new') for method, rows in grouped.items()]
    for method in ('Ada-PROBES', 'AdaSSP', 'DiffPrivLib', 'BinAgg'):
        rows = [dict(status='success', mse=float(row['mse'])) for row in benchmark.archive_rows()
                if row['method'] == method]
        summary.append(summarize(method, rows, 'archived Table5 replication'))
    return {'status': 'passed', 'protocol_sha256': benchmark.sha(benchmark.ROOT / 'protocol.json'),
            'raw_sha256': raw_hashes, 'new_successes_replayed': replayed,
            'failures_reproduced': failures, 'ols_checks': 100,
            'summary': summary}


def render(result):
    text = ['# Chen Information-Weighted Regression: p=3', '',
            'n_total=30,000; train=24,000; test=6,000; 100 paired data repeats.',
            'Test MSE multiplied by 1,000, mean +/- sample SD; lower is better.', '',
            '| Method | Successful repeats | Mean +/- sample SD | Origin |',
            '| --- | ---: | ---: | --- |']
    for row in result['summary']:
        value = (f"{row['mean_mse_x1000']:.6f} +/- {row['sample_sd_x1000']:.6f}"
                 if row['successes'] == 100 else 'N/A (failures retained)')
        text.append(f"| {row['method']} | {row['successes']}/100 | {value} | {row['origin']} |")
    text += ['', '## Interpretation Limits', '',
             '- Chen-composed-eps1 uses conservative (1, 1/24000^2)-DP replace-one accounting with alpha/2 in each final channel.',
             '- Chen-literal-alpha1 uses the printed alpha=1 channels; direct sequential composition gives only (2, 1/24000^2)-DP, not a pure epsilon=1 comparator.',
             '- This is a fixed C=1 implementation of Algorithms 4--5, not author code, a published-table replication, or a certified instantiation of the unspecified sufficiently large theorem constant.',
             '- Gamma and lambda were fixed before results. These outcomes do not establish the method\'s best tuned performance.',
             '- Baselines use the archived original Table 5 replication and are not newly rerun. DiffPrivLib is the supplied modified wrapper. S-PROBES was not run at p=3.',
             '- Same data, metric and nominal epsilon do not imply matching pure/approximate privacy or adjacency. No equal-privacy dominance is claimed.',
             '- All raw repeats and numerical witnesses are research artifacts, not jointly private releases. Existing manuscript and benchmark artifacts were not edited.', '',
             'Settings and equations: [DESIGN.md](DESIGN.md). Fixed parameters and source hashes: [protocol.json](protocol.json).',
             'Independent all-repeat replay: [audit.json](audit.json). Machine-readable means: [summary.csv](summary.csv).', '']
    return '\n'.join(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    result = audit()
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(result['summary'][0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(result['summary'])
    outputs = {'audit.json': json.dumps(result, indent=2, sort_keys=True) + '\n',
               'summary.csv': stream.getvalue(), 'RESULTS.md': render(result)}
    for name, content in outputs.items():
        path = benchmark.ROOT / name
        if args.check:
            assert path.read_text() == content, f'Export changed: {name}'
        else:
            path.write_text(content)
    print(json.dumps({key: value for key, value in result.items() if key != 'raw_sha256'}, indent=2))


if __name__ == '__main__':
    main()