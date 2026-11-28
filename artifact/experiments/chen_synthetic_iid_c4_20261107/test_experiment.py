"""Focused protocol, aggregation and prior-reuse checks."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import experiment


class ReuseTests(unittest.TestCase):
    def test_largest_p6_anchor(self):
        unused_path, prior = experiment.prior_record(0)
        dataset = experiment.prepared((6, 10000), 0)
        self.assertEqual(experiment.fingerprint(dataset), prior['data_sha256'])
        self.assertEqual(dataset[-1], prior['info'])
        self.assertEqual(experiment.metrics(prior['outcomes']['4'], dataset)['rmse'],
                         prior['outcomes']['4']['rmse'])

    def test_multiplier_changes_data_seed(self):
        smaller = experiment.prepared((3, 2000), 0)
        larger = experiment.prepared((3, 10000), 0)
        self.assertNotEqual(smaller[-1]['data_seed'], larger[-1]['data_seed'])
        self.assertEqual(smaller[0].shape, (4800, 4))
        self.assertEqual(smaller[2].shape, (1200, 4))

    def test_all_eighteen_shapes(self):
        self.assertEqual(len(experiment.cells()), 18)
        for cell in experiment.cells():
            dataset = experiment.prepared(cell, 0)
            config = experiment.configuration(cell)
            self.assertEqual(dataset[0].shape, (config['samples'], cell[0] + 1))
            self.assertEqual(len(dataset[3]), cell[0] * cell[1] // 5)
            self.assertEqual(config['constant'], 4)
            self.assertEqual(config['epsilon'], 1)
            self.assertTrue(np.all(dataset[0] >= 0))
            self.assertTrue(np.all(dataset[0] <= 1))


class MetricTests(unittest.TestCase):
    def test_mse_not_mean_rmse(self):
        records = [{'outcome': dict(status='success', mse=value, rmse=np.sqrt(value))}
                   for value in [1., 9.] * 50]
        row = experiment.summarize((1, 2000), records)
        self.assertEqual(row['mean_test_mse'], 5.)
        self.assertEqual(row['mse_times_1000'], 5000.)
        self.assertEqual(row['mean_rmse'], 2.)
        self.assertNotEqual(row['mean_rmse'] ** 2, row['mean_test_mse'])

    def test_failure_not_dropped(self):
        records = [{'outcome': dict(status='success', mse=.001, rmse=np.sqrt(.001))}
                   for unused_repeat in range(99)]
        records.append({'outcome': dict(status='failure', mse=None, rmse=None)})
        row = experiment.summarize((1, 2000), records)
        self.assertEqual(row['successes'], 99)
        self.assertEqual(row['failures'], 1)
        self.assertIsNone(row['mean_test_mse'])
        self.assertIsNone(row['mse_times_1000'])
        self.assertIsNone(row['mean_rmse'])

    def test_prediction_metric_exact(self):
        dataset = (None, None, np.array([[1., 0.], [1., 1.]]), np.array([0., 0.]), {})
        measured = experiment.metrics(dict(status='success', coefficients=[1., 2.]), dataset)
        self.assertEqual(measured['mse'], 5.)
        self.assertEqual(len(measured['prediction_sha256']), 64)

    def test_record_corruption_rejected(self):
        cell = (1, 2000)
        record = dict(cell=list(cell), repeat=0, protocol='fixed',
                      noise_seed=experiment.noise_seed(cell, 0))
        record['checksum'] = experiment.prepare.digest(record)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'record.json'
            path.write_text(json.dumps(record))
            experiment.read_record(path, cell, 0, 'fixed')
            record['repeat'] = 1
            path.write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                experiment.read_record(path, cell, 0, 'fixed')


if __name__ == '__main__':
    unittest.main()