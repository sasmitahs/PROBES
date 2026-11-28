"""Matched Covertype and correlated S-PROBES table experiments."""

import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve as independent_solve
from scipy.stats import norm

from mechanism import calibration, solve, unpack

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent / 'chen_sprobes_comparison_c4_c5_20261106'
sys.path.insert(0, str(PARENT))
import data

SPEC = importlib.util.spec_from_file_location('joint_table_realworld', data.EXTERNAL / 'probes_realworld_eval.py')
REALWORLD = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = REALWORLD
SPEC.loader.exec_module(REALWORLD)
MODELS = REALWORLD.build_sprobes_models()
REPEATS = 100
DIMENSIONS = dict(d6_archived=(1, 2, 3, 4, 5, 6, 8, 12, 15, 20, 24),
                  correlated=(4, 5, 6, 8, 12, 15, 20, 24))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def sha(path):
    return data.prepare.sha(path)


def write_json(path, value):
    data.prepare.atomic_json(path, value)


def sources():
    paths = [ROOT / name for name in ('mechanism.py', 'test_mechanism.py', 'run.py')]
    paths += [PARENT / 'data.py', data.PARENT / 'prepare.py',
              data.PARENT / 'data/D6.npz', data.PARENT / 'data/D6.json',
              data.EXTERNAL / 'probes_realworld_eval.py',
              data.EXTERNAL / 'probes_correlated_synthetic_eval.py',
              data.EXTERNAL / 'sprobes_large_p.py',
              data.EXTERNAL / 'sprobes_benchmark_p6_p8_p12.py',
              data.prepare.SUPPLIED / 'utils/normalization.py',
              data.prepare.SUPPLIED / 'utils/synthetic.py']
    return {str(path): sha(path) for path in paths}


def seed(benchmark, dimension, method, repeat):
    text = f'sprobes-joint-20261108|{benchmark}|{dimension}|{method}|{repeat}'
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], 'big')


def prepared(benchmark, dimension):
    values = data.prepared(benchmark, dimension)
    design, response, test, truth, info = values
    if not (np.isfinite(design).all() and np.isfinite(response).all()
            and design.min() >= -1e-12 and design.max() <= 1 + 1e-12
            and response.min() >= -1e-12 and response.max() <= 1 + 1e-12):
        raise ValueError('Training data violates bounded query assumptions')
    fingerprint = hashlib.sha256()
    for array in values[:4]:
        fingerprint.update(str((array.shape, array.dtype.str)).encode())
        fingerprint.update(np.ascontiguousarray(array).tobytes())
    fingerprint.update(json.dumps(info, sort_keys=True).encode())
    return values, fingerprint.hexdigest()


def stats(values):
    design, response, test, truth, info = values
    normalized_truth = (truth - info['y_min']) / info['y_scale']
    return dict(gram=design.T @ design, cross=design.T @ response,
                test_gram=test.T @ test, test_cross=test.T @ normalized_truth,
                target_square=float(normalized_truth @ normalized_truth))


def release_noise(benchmark, dimension, epsilon, method, repeat, settings):
    rng = np.random.default_rng(seed(benchmark, dimension, method, repeat))
    if method == 'sprobes':
        model = MODELS[dimension]
        noise = rng.laplace(0., model.M / epsilon, model.N)
        gram = (model.T_A_flat @ noise).reshape(dimension + 1, dimension + 1)
        cross = model.T_b @ noise
        return gram, cross, float(model.rho_ridge(epsilon))
    if method == 'laplace':
        noise = rng.laplace(0., settings['laplace_scale'], settings['count'])
        ridge = np.sqrt(2.) * settings['laplace_scale']
    else:
        noise = rng.normal(0., settings['gaussian_sd'], settings['count'])
        ridge = settings['gaussian_sd']
    gram, cross = unpack(noise, dimension)
    return gram, cross, float(ridge)


def score(coefficients, moments, values):
    info = values[-1]
    mse = (coefficients @ moments['test_gram'] @ coefficients
           - 2 * coefficients @ moments['test_cross'] + moments['target_square']) / info['n_test']
    if not np.isfinite(coefficients).all() or not np.isfinite(mse) or mse < 0:
        raise ValueError('Invalid fit or metric; no failure dropping')
    return float(info['y_scale'] * np.sqrt(mse))


def methods(dimension):
    return ('laplace', 'gaussian', 'sprobes') if dimension in MODELS else ('laplace', 'gaussian')


def cell_path(benchmark, dimension, epsilon):
    return ROOT / 'output' / f'{benchmark}-p{dimension}-e{epsilon}.json'


def run():
    output = ROOT / 'output'
    if output.exists():
        raise FileExistsError('Refusing to overwrite an experiment')
    frozen = dict(sources=sources(), repeats=REPEATS, dimensions=DIMENSIONS,
                  epsilons=[1, 10], delta='1/n_total^2',
                  adjacency='add/remove; conditional on fixed public unit-cube bounds and preprocessing',
                  query='ONE upper-triangular Gram plus cross vector, intercept and noisy count included',
                  gaussian='analytic Gaussian mechanism; L2 sensitivity sqrt(K); independent isotropic coordinates',
                  laplace='equal scalar epsilon/K, equivalently one vector Laplace with L1 sensitivity K',
                  solver='noise-SD spectral ridge; S-PROBES uses unchanged source rho_ridge',
                  seed='SHA256 per benchmark/dimension/method/repeat; reused across epsilon',
                  preprocessing='unchanged table loaders; train-only data-dependent bounds and correlation selection NOT DP accounted',
                  manuscript_initial_sha256=sha(ROOT.parent / 'probes_popets_revision_20261102/manuscript/main.tex'))
    output.mkdir()
    write_json(output / 'protocol.json', frozen)
    for benchmark, dimensions in DIMENSIONS.items():
        for dimension in dimensions:
            values, fingerprint = prepared(benchmark, dimension)
            moments = stats(values)
            info = values[-1]
            ols_coefficients = np.linalg.lstsq(moments['gram'], moments['cross'], rcond=None)[0]
            ols = score(ols_coefficients, moments, values)
            for epsilon in (1, 10):
                settings = calibration(dimension, info['n_train'] + info['n_test'], epsilon)
                records = []
                for method in methods(dimension):
                    for repeat in range(REPEATS):
                        noise_gram, noise_cross, ridge = release_noise(benchmark, dimension, epsilon, method, repeat, settings)
                        coefficients = solve(moments['gram'] + noise_gram, moments['cross'] + noise_cross, ridge)
                        records.append(dict(method=method, repeat=repeat,
                                            seed=seed(benchmark, dimension, method, repeat),
                                            coefficients=coefficients.tolist(), ridge=ridge,
                                            rmse=score(coefficients, moments, values)))
                record = dict(benchmark=benchmark, dimension=dimension, epsilon=epsilon,
                              data_sha256=fingerprint, info=info, calibration=settings,
                              ols_rmse=ols, records=records, protocol=digest(frozen))
                record['checksum'] = digest(record)
                write_json(cell_path(benchmark, dimension, epsilon), record)
            print(f'{benchmark} p={dimension}: both epsilons, all repeats saved', flush=True)
    if sources() != frozen['sources']:
        raise ValueError('Input source drift')


def verify():
    output = ROOT / 'output'
    frozen = json.loads((output / 'protocol.json').read_text())
    if sources() != frozen['sources']:
        raise ValueError('Frozen source drift')
    rows = []
    checked = 0
    identity_checks = 0
    for benchmark, dimensions in DIMENSIONS.items():
        for dimension in dimensions:
            values, fingerprint = prepared(benchmark, dimension)
            design, response, test, truth, info = values
            gram, cross = design.T @ design, design.T @ response
            ols_beta = np.linalg.lstsq(design, response, rcond=None)[0]
            direct_ols = float(np.sqrt(np.mean((info['y_min'] + info['y_scale'] * (test @ ols_beta) - truth) ** 2)))
            if dimension in MODELS:
                model = MODELS[dimension]
                subset = min(37, len(response))
                cell_gram, cell_cross = model.gram_from_cells(model.compute_cells(design[:subset, 1:], response[:subset]))
                np.testing.assert_allclose(cell_gram, design[:subset].T @ design[:subset], rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(cell_cross, design[:subset].T @ response[:subset], rtol=1e-12, atol=1e-12)
                identity_checks += 1
            for epsilon in (1, 10):
                saved = json.loads(cell_path(benchmark, dimension, epsilon).read_text())
                checksum = saved.pop('checksum')
                if checksum != digest(saved) or saved['protocol'] != digest(frozen) or saved['data_sha256'] != fingerprint:
                    raise ValueError('Cell checksum/protocol/data mismatch')
                if (saved['benchmark'], saved['dimension'], saved['epsilon']) != (benchmark, dimension, epsilon) or saved['info'] != info:
                    raise ValueError('Cell identity mismatch')
                settings = calibration(dimension, len(response) + len(truth), epsilon)
                if saved['calibration'] != settings:
                    raise ValueError('Calibration drift')
                ratio = np.sqrt(settings['count']) / settings['gaussian_sd']
                independent_delta = norm.cdf(ratio / 2 - epsilon / ratio) - np.exp(epsilon) * norm.cdf(-ratio / 2 - epsilon / ratio)
                np.testing.assert_allclose(independent_delta, settings['delta'], rtol=1e-8, atol=0.)
                np.testing.assert_allclose(saved['ols_rmse'], direct_ols, rtol=1e-8, atol=1e-8)
                if len(saved['records']) != REPEATS * len(methods(dimension)):
                    raise ValueError('Missing outcomes')
                for method in methods(dimension):
                    records = [record for record in saved['records'] if record['method'] == method]
                    if [record['repeat'] for record in records] != list(range(REPEATS)):
                        raise ValueError('Duplicate or missing repeats')
                    coefficients = np.asarray([record['coefficients'] for record in records])
                    for record in records:
                        repeat = record['repeat']
                        if record['seed'] != seed(benchmark, dimension, method, repeat):
                            raise ValueError('Seed mismatch')
                        noise_gram, noise_cross, ridge = release_noise(benchmark, dimension, epsilon, method, repeat, settings)
                        noisy_gram = gram + noise_gram
                        shift = ridge + max(0., -float(np.linalg.eigvalsh(noisy_gram)[0]))
                        replay = independent_solve(noisy_gram + shift * np.eye(dimension + 1), cross + noise_cross, assume_a='sym')
                        np.testing.assert_allclose(record['coefficients'], replay, rtol=1e-7, atol=1e-8)
                        np.testing.assert_allclose(record['ridge'], ridge, rtol=0., atol=0.)
                        checked += 1
                    predictions = info['y_min'] + info['y_scale'] * (test @ coefficients.T)
                    rmses = np.sqrt(np.mean((predictions - truth[:, None]) ** 2, axis=0))
                    np.testing.assert_allclose([record['rmse'] for record in records], rmses, rtol=1e-8, atol=1e-8)
                    rows.append(dict(benchmark=benchmark, p=dimension, epsilon=epsilon,
                                     n_train=info['n_train'], n_test=info['n_test'], K=settings['count'],
                                     delta=settings['delta'], method=method, repeats=REPEATS,
                                     ols_rmse=direct_ols, mean_rmse=float(np.mean(rmses)),
                                     sd_rmse=float(np.std(rmses, ddof=1)),
                                     laplace_variance=2 * settings['laplace_scale'] ** 2,
                                     gaussian_variance=settings['gaussian_sd'] ** 2,
                                     classical_gaussian_variance=settings['classical_variance']))
            print(f'verified {benchmark} p={dimension}', flush=True)
    if sources() != frozen['sources']:
        raise ValueError('Post-replay input drift')
    with (output / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = ['# Joint Gaussian SS vs S-PROBES and naive Laplace', '',
              f'{checked} newly fitted and replay-verified outcomes; 100 fixed noise repeats per arm/setting.',
              'Same datasets, preprocessing, held-out tests, and noise-SD spectral ridge convention.',
              'Each dataset is fixed across repeats; repeats measure DP-noise variation, not fresh-dataset variation.',
              'Gaussian: one joint vector release, analytic calibration, delta=1/n_total^2.',
              'Laplace and S-PROBES: pure epsilon-DP conditional on fixed preprocessing.',
              'The Gaussian privacy guarantee is approximate, not the same pure-DP requirement.', '',
              'These are NEW matched runs, not replacements for historical manuscript values.',
              'The existing manuscript and previous experiments were not edited.', '']
    lookup = {(row['benchmark'], row['p'], row['epsilon'], row['method']): row for row in rows}
    for benchmark, title in (('d6_archived', 'Table 1: Covertype (100000 train / 25000 test)'),
                             ('correlated', 'Table 2: Correlated synthetic (total n=10000p; 80/20 split)')):
        report += [f'## {title}', '',
                   '| p | OLS | Laplace eps=1 | S-PROBES eps=1 | Joint Gaussian eps=1 | Laplace eps=10 | S-PROBES eps=10 | Joint Gaussian eps=10 |',
                   '|---:|---:|---:|---:|---:|---:|---:|---:|']
        for dimension in DIMENSIONS[benchmark]:
            first = lookup[benchmark, dimension, 1, 'laplace']
            entries = [str(dimension), f"{first['ols_rmse']:.5f}"]
            for epsilon in (1, 10):
                for method in ('laplace', 'sprobes', 'gaussian'):
                    row = lookup.get((benchmark, dimension, epsilon, method))
                    entries.append(f"{row['mean_rmse']:.5f}" if row else 'NA')
            report.append('| ' + ' | '.join(entries) + ' |')
        report.append('')
    report += ['## Calibration and interpretation', '',
               'K=(p+1)(p+4)/2 includes the unique upper-triangular Gram and cross vector.',
               'Add/remove sensitivity is K in L1 and sqrt(K) in L2 for public unit-bounded rows.',
               'Naive Laplace per-coordinate sum variance: 2K^2/epsilon^2.',
               'Gaussian per-coordinate sum variance: sigma^2 from the analytic Gaussian privacy equation.',
               'At epsilon=1, the looser classical sufficient bound is 2K ln(1.25/delta).',
               'The classical epsilon<=1 formula is NOT applied at epsilon=10.',
               'Variances are unnormalized SS sums, not prediction variance or total vector variance.',
               'For means divide by the squared public reference sample size; that is not a private-count ratio guarantee.',
               'Both SS coordinates and S-PROBES cells are released together, not separately reported output events.',
               'Train-only min/max bounds and Covertype feature selection are data-dependent and NOT DP accounted.',
               'Therefore these are conditional mechanism comparisons, not end-to-end private pipelines.',
               'Noise seeds/coefficients and raw data fingerprints are research artifacts, not a DP release.',
               'NA: no source S-PROBES design for p<6. No dummy features or invented designs.', '',
               '[All means, SDs, sample counts and variances](output/summary.csv).',
               '[Frozen settings and source hashes](output/protocol.json).', '']
    (ROOT / 'REPORT.md').write_text('\n'.join(report))
    write_json(output / 'verification.json', dict(status='passed', fitted_outcomes=checked,
               summary_rows=len(rows), datasets=19, cells=38, repeats=REPEATS,
               source_cell_identity_checks=identity_checks,
               independent='SciPy symmetric solve, direct original-unit test predictions, independent Gaussian CDF equation',
               summary_sha256=sha(output / 'summary.csv'), report_sha256=sha(ROOT / 'REPORT.md'),
               manuscript_initial_sha256=frozen['manuscript_initial_sha256'],
               manuscript_final_sha256=sha(ROOT.parent / 'probes_popets_revision_20261102/manuscript/main.tex')))
    print('\n'.join(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'verify'))
    args = parser.parse_args()
    run() if args.action == 'run' else verify()