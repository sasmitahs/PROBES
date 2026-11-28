"""Check source-matched OLS and failure/aggregation semantics."""

import csv
import json
from pathlib import Path
from statistics import mean
import unittest

import numpy as np

import experiment


class CorrelatedTests(unittest.TestCase):
    def test_source_ols_and_shapes(self):
        source = experiment.DATA.EXTERNAL / 'results/correlated_synthetic_paper_format.csv'
        with source.open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        for count in (4, 5):
            dataset = experiment.prepared(count)
            ols = experiment.DATA.ols_rmse(dataset)
            expected = float(next(row['ols_rmse'] for row in rows if int(row['p']) == count))
            self.assertAlmostEqual(ols, expected, places=12)
            self.assertEqual(dataset[0].shape, (8000 * count, count + 1))
            self.assertEqual(dataset[2].shape, (2000 * count, count + 1))
            self.assertEqual(dataset[-1]['data_seed'], 42 + 10000 * count)

    def test_unchanged_prior_p6_config_seed_and_data(self):
        prior = json.loads((experiment.PRIOR / 'protocol.json').read_text())
        self.assertEqual(experiment.configuration((6, 1)), prior['settings']['correlated-p6-e1-c4'])
        path = Path('/scratch/shsivaba/chen_sprobes_comparison_c4_c5_20261106/raw/correlated-p6-e1/000.json')
        saved = json.loads(path.read_text())
        self.assertEqual(experiment.noise_seed((6, 1), 0), saved['seed'])
        self.assertEqual(experiment.fingerprint(experiment.prepared(6)), saved['data_sha256'])

    def test_failure_not_dropped(self):
        records = [{'outcome': dict(status='success', rmse=.03, mse=.0009)} for repeat in range(99)]
        records.append({'outcome': dict(status='failure', rmse=None, mse=None)})
        row = experiment.summary((4, 1), records)
        self.assertEqual(row['successes'], 99)
        self.assertIsNone(row['mean_rmse'])
        self.assertIsNone(row['root_mean_mse'])

    def test_mean_rmse_not_root_mean_mse(self):
        records = [{'outcome': dict(status='success', rmse=value, mse=value ** 2)} for value in [1., 3.] * 50]
        row = experiment.summary((4, 1), records)
        self.assertEqual(row['mean_rmse'], 2.)
        self.assertEqual(row['root_mean_mse'], np.sqrt(5))


if __name__ == '__main__':
    unittest.main()