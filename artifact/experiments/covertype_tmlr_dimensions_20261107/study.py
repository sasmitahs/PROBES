"""Fixed compact-population Covertype expansion; no manuscript writes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

import numpy as np
import scipy

from sprobes_adapter import build_sprobes_models, recovered, validate_design

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent / 'chen_realworld_20261105'
COMPARISON = ROOT.parent / 'chen_sprobes_comparison_c4_c5_20261106'
BASELINE = ROOT.parent / 'probes_baseline_replication_20261103'
STORAGE = Path('/scratch/shsivaba/covertype_tmlr_dimensions_20261107')
ARCHIVE = Path('/scratch/shsivaba/chen_sprobes_comparison_c4_c5_20261106/raw')
sys.path.insert(0, str(PARENT))
import prepare
import engine
import verify as chen_verify
sys.path.insert(0, str(BASELINE / 'extension'))
import mechanisms
from experiments.synthetic_common import _cell_seed

COUNTS = (8, 15, 20)
CELLS = [(count, epsilon, method) for count in COUNTS for epsilon in (1, 10)
         for method in ('Chen-C4', 'S-PROBES')]
ATTEMPTS = 100


def load(name, path):
    specification = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def name(cell):
    return f'p{cell[0]}-e{cell[1]}-{cell[2]}'


def seed(cell, repeat):
    count, unused_epsilon, method = cell
    if method == 'Chen-C4':
        return int.from_bytes(hashlib.sha256(f'chen-real-v1|D6|{count}|{repeat}|42'.encode()).digest()[:8], 'big')
    base = _cell_seed(42, count, 125000 // count, repeat)
    return int.from_bytes(hashlib.sha256(f'{base}:S-PROBES'.encode()).digest()[:4], 'little')


def configuration(cell):
    result = engine.configuration(100000, cell[0], cell[1], 'appendix_c1')
    result['gamma'] *= 4
    return result


@lru_cache(maxsize=1)
def prepared(count):
    arrays = prepare.inputs('D6')
    assert arrays[0].shape == (125000, 53)
    result = prepare.prepared(*arrays, count)
    assert result[0].shape == (100000, count + 1)
    assert result[2].shape == (25000, count + 1)
    return result


def fingerprint(arrays):
    hasher = hashlib.sha256()
    for array in arrays[:4]:
        hasher.update(str((array.shape, array.dtype.str)).encode())
        hasher.update(np.ascontiguousarray(array).tobytes())
    return hasher.hexdigest()


@lru_cache(maxsize=1)
def models():
    return build_sprobes_models()


def archive_path(count, repeat):
    return ARCHIVE / f'd6_archived-p{count}-e10' / f'{repeat:03d}.json'


def imported(count, repeat):
    record = json.loads(archive_path(count, repeat).read_text())
    checksum = record.pop('checksum')
    assert checksum == prepare.digest(record)
    assert record['cell'] == ['d6_archived', count, 10]
    assert record['repeat'] == repeat and record['seed'] == seed((count, 10, 'Chen-C4'), repeat)
    assert record['protocol'] == prepare.digest(json.loads((COMPARISON / 'protocol.json').read_text()))
    return record


def compact(full, arrays):
    if full['status'] != 'success':
        return dict(status='failure', stage=full['failure_stage'],
                    min_eigenvalue=min(full['steps'][-1]['eigenvalues'])
                    if full['failure_stage'].startswith('spectral_') else None)
    return measured(np.asarray(full['coefficients']), arrays)


def measured(coefficients, arrays):
    if coefficients is None:
        return dict(status='failure', stage='ridge_solve')
    prediction = arrays[-1]['y_min'] + arrays[-1]['y_scale'] * (arrays[2] @ coefficients)
    rmse = float(np.sqrt(np.mean((prediction - arrays[3]) ** 2)))
    if not np.isfinite(coefficients).all() or not np.isfinite(rmse):
        return dict(status='failure', stage='nonfinite')
    return dict(status='success', coefficients=coefficients.tolist(), rmse=rmse,
                prediction_sha256=hashlib.sha256(prediction.tobytes()).hexdigest())


def manifest():
    prior = json.loads((PARENT / 'protocol.json').read_text())
    for filename in ('engine.py', 'prepare.py'):
        assert prepare.sha(PARENT / filename) == prior['sources'][str(PARENT / filename)]
    receipt = json.loads((PARENT / 'data/D6.json').read_text())
    assert prepare.sha(PARENT / 'data/D6.npz') == receipt['snapshot_sha256']
    previous = json.loads((COMPARISON / 'protocol.json').read_text())
    audit = json.loads((COMPARISON / 'audit.json').read_text())
    assert audit['status'] == 'passed'
    paths = list(ROOT.glob('*.py')) + [ROOT / 'DESIGN.md', ROOT / 'run.sbatch', ROOT / 'pipeline.sh']
    paths += [PARENT / item for item in ('engine.py', 'prepare.py', 'verify.py', 'run.py', 'protocol.json', 'data/D6.npz', 'data/D6.json')]
    paths += [engine.PARENT / 'algorithm.py', prepare.SUPPLIED / 'utils/normalization.py',
              prepare.SUPPLIED / 'experiments/synthetic_common.py',
              prepare.SUPPLIED / 'probes/sprobes.py', prepare.SUPPLIED / 'probes/steiner_designs.py',
              BASELINE / 'extension/mechanisms.py', BASELINE / 'extension/run_extension.py',
              COMPARISON / 'protocol.json', COMPARISON / 'audit.json', COMPARISON / 'data.py',
              COMPARISON / 'run.py', BASELINE / 'extension/production_d6/protocol.json']
    for path in (PARENT / 'engine.py', PARENT / 'prepare.py', PARENT / 'data/D6.npz'):
        assert prepare.sha(path) == previous['sources'][str(path)]
    paths += [archive_path(count, repeat) for count in COUNTS for repeat in range(ATTEMPTS)]
    for path in paths[-300:]:
        relative = str(path.relative_to(ARCHIVE.parent))
        assert prepare.sha(path) == audit['raw_hashes'][relative]
    return dict(schema=1, cells=CELLS, attempts=ATTEMPTS, new_fits=900, imported_fits=300,
                population=[100000, 25000], predictors=53,
                settings={name(cell): configuration(cell) for cell in CELLS if cell[2] == 'Chen-C4'},
                seeds=dict(chen='sha256(chen-real-v1|D6|p|repeat|42)[:8] big',
                           sprobes='_cell_seed(42,p,125000//p,repeat), SHA256(base:S-PROBES)[:4] little; RandomState'),
                failures='100 fixed attempts; success-only aggregates; zero success is null; no replacement',
                metric='root_mean_mse headline; mean_rmse separately; raw elevation units',
                designs={str(count): validate_design(models()[count]) for count in COUNTS},
                sources={str(path): prepare.sha(path) for path in sorted(set(paths))},
                runtime=dict(python=sys.version, executable=sys.executable,
                             numpy=np.__version__, scipy=scipy.__version__), storage=str(STORAGE))


def registered(create=False):
    current = json.loads(json.dumps(manifest()))
    path = ROOT / 'protocol.json'
    if path.exists():
        assert json.loads(path.read_text()) == current, 'Scientific protocol drift'
    elif create:
        preflight = json.loads((ROOT / 'preflight.json').read_text())
        assert preflight['status'] == 'passed' and preflight['manifest_digest'] == prepare.digest(current)
        with path.open('x') as stream:
            json.dump(current, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write('\n')
    else:
        raise ValueError('Register before production')
    return current


def preflight():
    import audit_study
    extension = load('tmlr_extension_reference', BASELINE / 'extension/run_extension.py')
    checks = []
    for count, expected in ((6, 187.495615877), (12, 171.574997806), (24, 141.179722628)):
        np.testing.assert_allclose(prepared(count)[-1]['ols_rmse'], expected, rtol=0, atol=1e-8)
    for count in COUNTS:
        arrays = prepared(count)
        model = models()[count]
        exact = mechanisms.exact_moments(arrays[0][:, 1:], arrays[1])
        phi = model.compute_cells(arrays[0][:, 1:], arrays[1])
        full_exact = model.gram_from_cells(phi)
        for actual, expected in zip(exact, full_exact):
            np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=2e-7)
        for epsilon in (1, 10):
            cell = (count, epsilon, 'S-PROBES')
            noise_seed = seed(cell, 0)
            noise, gram, cross, coefficients = recovered(model, arrays[0], arrays[1], epsilon, noise_seed, exact)
            full_gram, full_cross = model.gram_from_cells(model.noisy_cells(phi, epsilon, np.random.RandomState(noise_seed)))
            full_coefficients = model.ridge_solve(full_gram, full_cross, epsilon)
            np.testing.assert_allclose(coefficients, full_coefficients, rtol=2e-9, atol=2e-9)
            extension_coefficients = extension.fit('S-PROBES', arrays[0][:, 1:], arrays[1], epsilon, noise_seed, exact)
            np.testing.assert_allclose(coefficients, extension_coefficients, rtol=2e-10, atol=2e-10)
            np.testing.assert_allclose(arrays[2] @ coefficients, arrays[2] @ full_coefficients, rtol=2e-9, atol=2e-9)
            audit_study.sprobes_replay(cell, 0, arrays, dict(noise=noise.tolist(), gram=gram.tolist(), cross=cross.tolist(), outcome=measured(coefficients, arrays)))
            checks.append(dict(p=count, epsilon=epsilon, full_cell_max_coefficient_error=float(np.max(np.abs(coefficients-full_coefficients)))))
            chen_cell = (count, epsilon, 'Chen-C4')
            full = engine.fit(*arrays[:2], seed(chen_cell, 0), configuration(chen_cell))
            chen_verify.replay(*arrays[:2], configuration(chen_cell), seed(chen_cell, 0), full)
            if epsilon == 10:
                assert compact(full, arrays) == imported(count, 0)['outcomes']['4']
        print(f'Preflight p={count} passed', flush=True)
    prepare.atomic_json(ROOT / 'preflight.json', dict(status='passed', checks=checks,
                        ols_anchors=3, chen_replays=6, manifest_digest=prepare.digest(manifest())))


def read_record(path, cell, repeat, protocol):
    record = json.loads(path.read_text())
    checksum = record.pop('checksum')
    assert checksum == prepare.digest(record), 'Raw checksum mismatch'
    assert record['cell'] == list(cell) and record['repeat'] == repeat
    assert record['seed'] == seed(cell, repeat) and record['protocol'] == prepare.digest(protocol)
    return record


def execute(cell):
    protocol = json.loads((ROOT / 'protocol.json').read_text())
    arrays = prepared(cell[0])
    directory = STORAGE / name(cell)
    directory.mkdir(parents=True, exist_ok=True)
    exact = mechanisms.exact_moments(arrays[0][:, 1:], arrays[1])
    data_hash = fingerprint(arrays)
    for repeat in range(ATTEMPTS):
        path = directory / f'{repeat:03d}.json'
        if path.exists():
            read_record(path, cell, repeat, protocol)
            continue
        record = dict(cell=list(cell), repeat=repeat, seed=seed(cell, repeat),
                      protocol=prepare.digest(protocol), data_sha256=data_hash,
                      preprocessing=arrays[-1], origin='new')
        if cell[2] == 'Chen-C4' and cell[1] == 10:
            prior = imported(cell[0], repeat)
            record.update(outcome=prior['outcomes']['4'], origin='imported',
                          source=str(archive_path(cell[0], repeat)))
        elif cell[2] == 'Chen-C4':
            full = engine.fit(*arrays[:2], seed(cell, repeat), configuration(cell))
            record.update(witness=full, outcome=compact(full, arrays))
        else:
            noise, gram, cross, coefficients = recovered(models()[cell[0]], *arrays[:2], cell[1], seed(cell, repeat), exact)
            record.update(noise=noise.tolist(), gram=gram.tolist(), cross=cross.tolist(), outcome=measured(coefficients, arrays))
        record['checksum'] = prepare.digest(record)
        prepare.atomic_json(path, record)
    print(f'Completed {name(cell)}: 100 fixed outcomes', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('preflight', 'register', 'run', 'check'))
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    assert all(os.environ.get(variable) == '1' for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'))
    if args.action == 'preflight':
        preflight()
        return
    protocol = registered(args.action == 'register')
    if args.action != 'run':
        print(f'Protocol checked: {prepare.digest(protocol)}', flush=True)
        return
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        list(pool.map(execute, CELLS))
    registered()
    prepare.atomic_json(ROOT / 'execution/runtime.json', dict(production_seconds=time.monotonic()-started,
                        new_fits=900, imported_fits=300, slurm_job=os.environ.get('SLURM_JOB_ID')))


if __name__ == '__main__':
    main()