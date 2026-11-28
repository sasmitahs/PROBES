"""Recreate the requested benchmark data without changing earlier studies."""

from functools import lru_cache
import importlib.util
from pathlib import Path
import sys

import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent / 'chen_realworld_20261105'
BASELINE = ROOT.parent / 'probes_baseline_replication_20261103'
EXTERNAL = Path('/home/shsivaba/projects_dpmacadam/2026-07-27_probes')
STORAGE = Path('/scratch/shsivaba/chen_sprobes_comparison_c4_c5_20261106')
FULL_SOURCE = BASELINE / 'extension/data/covtype.data.gz'
sys.path.append(str(PARENT))
import prepare

from experiments.synthetic_common import _cell_seed
from utils.synthetic import generate_iid_linear, split_train_test


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def correlated_module():
    return load_module('chen_comparison_correlated_source',
                       EXTERNAL / 'probes_correlated_synthetic_eval.py')


@lru_cache(maxsize=1)
def extension_module():
    sys.path.insert(0, str(BASELINE / 'extension'))
    return load_module('chen_comparison_baseline_extension',
                       BASELINE / 'extension/run_extension.py')


def ensure_full_snapshot():
    import json
    import os

    directory = STORAGE / 'inputs'
    path = directory / 'd6_full.npz'
    receipt = directory / 'd6_full.json'
    if receipt.exists():
        record = json.loads(receipt.read_text())
        if (prepare.sha(path) != record['snapshot_sha256']
                or prepare.sha(FULL_SOURCE) != record['source_sha256']):
            raise ValueError('Full D6 snapshot drift')
        return record
    if path.exists():
        raise ValueError('Unregistered full D6 snapshot')
    features, target = extension_module().load_d6(FULL_SOURCE)
    if features.shape != (581012, 53) or target.shape != (581012,):
        raise ValueError('Unexpected full D6 data shape')
    directory.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    with temporary.open('xb') as stream:
        np.savez(stream, features=features, target=target)
    os.replace(temporary, path)
    record = dict(source=str(FULL_SOURCE), source_sha256=prepare.sha(FULL_SOURCE),
                  snapshot_sha256=prepare.sha(path), rows=len(target), predictors=53)
    prepare.atomic_json(receipt, record)
    return record


@lru_cache(maxsize=1)
def full_d6():
    with np.load(STORAGE / 'inputs/d6_full.npz', allow_pickle=False) as archive:
        return archive['features'], archive['target']


def prepared_full_d6(features, target, count):
    normalized, response, test, truth, unused_inverse, metadata = (
        extension_module().prepare_d6(features, target, count))
    test_normalized = (test - np.asarray(metadata['x_min'])) / np.asarray(metadata['x_span'])
    info = dict(y_min=metadata['y_min'], y_scale=metadata['y_span'],
                n_train=len(response), n_test=len(truth),
                selected_indices=metadata['selected_predictor_indices'],
                x_min=metadata['x_min'], x_span=metadata['x_span'])
    return (np.column_stack((np.ones(len(response)), normalized)), response,
            np.column_stack((np.ones(len(truth)), test_normalized)), truth, info)


def normalized_split(features, target, names, count, split_seed, select):
    train, test, response, truth = train_test_split(
        features, target, test_size=.2, random_state=split_seed)
    indices = (prepare.select_top_p_by_correlation(train, response, count)
               if select else np.arange(count))
    affine = prepare.build_affine_norm(train, response, indices, names)
    normalized, normalized_response = affine.transform(train[:, indices], response)
    design = np.column_stack((np.ones(len(train)), normalized))
    test_design = np.column_stack((np.ones(len(test)),
                                  (test[:, indices] - affine.x_min) / affine.x_delta))
    info = dict(y_min=affine.y_min, y_scale=affine.y_delta,
                n_train=len(train), n_test=len(test),
                selected_indices=indices.tolist(),
                selected_names=affine.feature_names)
    return design, normalized_response, test_design, truth, info


@lru_cache(maxsize=1)
def archived_d6():
    return prepare.inputs('D6')


def prepared(benchmark, count, repeat=0, total_override=None):
    total = 10000 * count if total_override is None else total_override
    if benchmark == 'iid':
        seed = _cell_seed(42, count, 10000, repeat)
        features, target, unused_truth = generate_iid_linear(total, count, seed=seed)
        train, response, test, truth = split_train_test(features, target)
        return (np.column_stack((np.ones(len(train)), train)), response,
                np.column_stack((np.ones(len(test)), test)), truth,
                dict(y_min=0., y_scale=1., n_train=len(train), n_test=len(test),
                     data_seed=seed, selected_indices=list(range(count))))
    if benchmark == 'correlated':
        generator = correlated_module()
        data_seed = generator.data_seed_for_p(42, count)
        features, target, unused_truth = generator.generate_correlated_data(
            total, count, seed=data_seed)
        result = normalized_split(features, target,
                                  [f'x{index + 1}' for index in range(count)],
                                  count, 42 + count, False)
        result[-1]['data_seed'] = data_seed
        return result
    if benchmark == 'd6_archived':
        features, target, names = archived_d6()
        return normalized_split(features, target, names, count, 42, True)
    if benchmark == 'd6_full':
        return prepared_full_d6(*full_d6(), count)
    raise ValueError(f'Unknown benchmark: {benchmark}')


def ols_rmse(prepared_data):
    design, response, test, truth, info = prepared_data
    coefficients = np.linalg.lstsq(design, response, rcond=None)[0]
    prediction = info['y_min'] + info['y_scale'] * (test @ coefficients)
    return float(np.sqrt(np.mean((prediction - truth) ** 2)))