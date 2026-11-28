"""Pin Table 3 sample sizes and the supplied real-data preprocessing."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
SUPPLIED = ROOT.parent / 'probes_baseline_replication_20261103/supplied/PROBES'
ARTIFACT = ROOT.parents[1]
DATA = ARTIFACT / 'datasets'
EXTERNAL = ARTIFACT / 'legacy/probes_realworld_eval.py'
os.environ['PROBES_REALWORLD_EVAL'] = str(EXTERNAL)
sys.path.insert(0, str(SUPPLIED))
from utils.datasets import load_dataset
from utils.normalization import build_affine_norm, select_top_p_by_correlation

DATASETS = {
    'D1': ('California', 20640, 8, {}),
    'D2': ('NYC-Taxi', 1250, 8, {'n_train': 1000, 'random_state': 42}),
    'D3': ('Appliances', 19735, 25, {}),
    'D4': ('Superconductivity', 21263, 81, {}),
    'D5': ('YearMSD', 62500, 90, {'n_train': 50000, 'random_state': 42}),
    'D6': ('Covertype', 125000, 53, {'n_train': 100000, 'random_state': 42}),
}
PUBLISHED_OLS = {
    'D1': [.842, .838, .833, .806, .799, .746],
    'D2': [3.193, 2.914, 2.402, .824, .806, .805],
    'D3': [97.553, 95.995, 95.941, 95.936, 95.663, 95.637],
    'D4': [23.338, 23.311, 22.505, 21.890, 21.746, 21.688],
    'D5': [10.507, 10.426, 10.230, 10.231, 10.210, 10.206],
}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n')
    os.replace(temporary, path)


def download(name, url):
    directory = DATA / 'sources'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    if not path.exists():
        temporary = path.with_suffix(path.suffix+'.part')
        subprocess.run(['curl', '-L', '--fail', '--retry', '2', '--max-time', '600',
                        url, '-o', str(temporary)], check=True)
        os.replace(temporary, path)
    return path


def zipped_csv(name, url, member):
    archive = download(name+'.zip', url)
    path = archive.parent / member
    if not path.exists():
        with zipfile.ZipFile(archive) as source:
            with source.open(member) as stream, path.open('xb') as output:
                import shutil
                shutil.copyfileobj(stream, output)
    return path


def source_file(identifier):
    if identifier == 'D1':
        return None
    if identifier == 'D2':
        return download('yellow_tripdata_2022-01.parquet',
                        'https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2022-01.parquet')
    if identifier == 'D3':
        local = DATA / 'sources/energydata_complete.csv'
        if local.is_file():
            return local
        return zipped_csv('appliances', 'https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip',
                          'energydata_complete.csv')
    if identifier == 'D4':
        return zipped_csv('superconductivity', 'https://archive.ics.uci.edu/static/public/464/superconductivty+data.zip',
                          'train.csv')
    if identifier == 'D5':
        return download('yearpredictionmsd.zip', 'https://archive.ics.uci.edu/static/public/203/yearpredictionmsd.zip')
    return DATA / 'sources/covtype.data.gz'


def inputs(identifier):
    with np.load(DATA / f'{identifier}.npz', allow_pickle=False) as archive:
        return archive['features'], archive['target'], archive['names'].tolist()


def prepared(features, target, names, count):
    train, test, response, truth = train_test_split(features, target, test_size=.2, random_state=42)
    indices = select_top_p_by_correlation(train, response, count)
    affine = build_affine_norm(train, response, indices, names)
    normalized, target_normalized = affine.transform(train[:, indices], response)
    design = np.column_stack((np.ones(len(train)), normalized))
    test_design = np.column_stack((np.ones(len(test)), (test[:, indices]-affine.x_min)/affine.x_delta))
    coefficients = np.linalg.lstsq(design, target_normalized, rcond=None)[0]
    prediction = affine.predict_orig(test, coefficients)
    rmse = float(np.sqrt(np.mean((prediction-truth)**2)))
    info = dict(selected_indices=indices.tolist(), selected_names=affine.feature_names,
                x_min=affine.x_min.tolist(), x_max=affine.x_max.tolist(),
                y_min=affine.y_min, y_scale=affine.y_delta,
                n_train=len(train), n_test=len(test), ols_rmse=rmse)
    return design, target_normalized, test_design, truth, info


def prepare(identifier):
    path = DATA / f'{identifier}.npz'
    receipt = path.with_suffix('.json')
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        if sha(path) != saved['snapshot_sha256']:
            raise ValueError('Data snapshot changed')
        for key, value in DATASETS[identifier][3].items():
            if saved['loader_kwargs'].get(key) != value:
                raise ValueError('Snapshot loader settings changed')
        return saved
    if path.exists():
        raise ValueError('Unregistered existing snapshot')
    name, rows, columns, options = DATASETS[identifier]
    source = source_file(identifier)
    options = dict(options)
    if source is not None:
        options['csv_path'] = str(source)
    if identifier == 'D1':
        from sklearn.datasets import fetch_california_housing
        from sklearn.datasets._california_housing import ARCHIVE
        from sklearn.datasets._base import _pkl_filepath
        import joblib
        import tarfile
        cache = DATA / 'sources/sklearn'
        cache.mkdir(parents=True, exist_ok=True)
        cached = Path(_pkl_filepath(str(cache), 'cal_housing.pkz'))
        if not cached.exists():
            archive = download('cal_housing.tgz', ARCHIVE.url)
            if sha(archive) != ARCHIVE.checksum:
                raise ValueError('California source differs from the pinned sklearn archive')
            with tarfile.open(archive, mode='r:gz') as stream:
                raw = np.loadtxt(stream.extractfile('CaliforniaHousing/cal_housing.data'), delimiter=',')
            joblib.dump(raw[:, [8, 7, 2, 3, 4, 5, 6, 1, 0]], cached, compress=6)
        fetched = fetch_california_housing(data_home=str(cache), download_if_missing=False)
        features, target, names = fetched.data, fetched.target, list(fetched.feature_names)
    else:
        features, target, names = load_dataset(name, **options)
    if features.shape != (rows, columns) or target.shape != (rows,):
        raise ValueError(f'{identifier}: unexpected shape {features.shape}, {target.shape}')
    if not np.isfinite(features).all() or not np.isfinite(target).all():
        raise ValueError('Nonfinite input data')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix('.tmp').open('wb') as stream:
        np.savez(stream, features=features, target=target, names=np.array(names))
    os.replace(path.with_suffix('.tmp'), path)
    checks = []
    for count in range(1, 7):
        *_, info = prepared(features, target, names, count)
        info['p'] = count
        reference = PUBLISHED_OLS.get(identifier, [None]*6)[count-1]
        info['published_ols'] = reference
        info['matches_published_rounding'] = None if reference is None else abs(info['ols_rmse']-reference) <= .0005
        checks.append(info)
    saved = dict(id=identifier, name=name, rows=rows, features=columns, loader_kwargs=options,
                 snapshot_sha256=sha(path), source_sha256=None if source is None else sha(source),
                 external_loader_sha256=sha(EXTERNAL), preprocessing=checks)
    atomic_json(receipt, saved)
    print(identifier, [(item['p'], item['ols_rmse'], item['matches_published_rounding']) for item in checks], flush=True)
    return saved


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=list(DATASETS))
    args = parser.parse_args()
    for identifier in ([args.dataset] if args.dataset else DATASETS):
        prepare(identifier)