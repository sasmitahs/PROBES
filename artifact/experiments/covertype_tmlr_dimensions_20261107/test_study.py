import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import audit_study
import study


class StudyTests(unittest.TestCase):
    def test_grid_and_seeds(self):
        self.assertEqual(len(set(study.CELLS)), 12)
        extension = study.load('test_extension_seed', study.BASELINE / 'extension/run_extension.py')
        for count in study.COUNTS:
            for repeat in (0, 1, 99):
                expected = extension.method_seed(extension._cell_seed(42, count, 125000 // count, repeat), 'S-PROBES')
                self.assertEqual(study.seed((count, 1, 'S-PROBES'), repeat), expected)
                self.assertEqual(study.seed((count, 10, 'S-PROBES'), repeat), expected)

    def test_c4(self):
        for cell in study.CELLS:
            base = study.engine.configuration(100000, cell[0], cell[1], 'appendix_c1')
            expected = dict(base, gamma=4 * base['gamma'])
            self.assertEqual(study.configuration(cell), expected)

    def test_independent_recovery(self):
        for model in study.models().values():
            noise = np.random.RandomState(17).normal(size=model.N)
            expected = model.gram_from_cells(noise)
            for actual, reference in zip(audit_study.block_recovery(model, noise), expected):
                np.testing.assert_allclose(actual, reference, rtol=1e-12, atol=1e-12)

    def test_conditional_and_zero_aggregates(self):
        failure = dict(status='failure', stage='spectral_0')
        outcomes = [dict(status='success', rmse=3.), dict(status='success', rmse=4.)] + [failure] * 98
        result = audit_study.summarize((8, 1, 'Chen-C4'), outcomes, 2.)
        self.assertEqual((result['successes'], result['failures']), (2, 98))
        self.assertEqual(result['mean_rmse'], 3.5)
        self.assertEqual(result['root_mean_mse'], np.sqrt(12.5))
        result = audit_study.summarize((8, 1, 'Chen-C4'), [failure] * 100, 2.)
        self.assertIsNone(result['mean_rmse'])
        self.assertIsNone(result['root_mean_mse'])
        with self.assertRaises(AssertionError):
            audit_study.summarize((8, 1, 'Chen-C4'), outcomes[:-1], 2.)

    def test_raw_identity_and_checksum(self):
        cell = (8, 1, 'Chen-C4')
        protocol = {'test': True}
        record = dict(cell=list(cell), repeat=0, seed=study.seed(cell, 0), protocol=study.prepare.digest(protocol))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'record.json'
            for field in ('cell', 'repeat', 'seed', 'protocol'):
                corrupt = copy.deepcopy(record)
                corrupt[field] = 'corrupt'
                corrupt['checksum'] = study.prepare.digest(corrupt)
                path.write_text(json.dumps(corrupt))
                with self.assertRaises(AssertionError):
                    study.read_record(path, cell, 0, protocol)
            record['checksum'] = 'bad'
            path.write_text(json.dumps(record))
            with self.assertRaises(AssertionError):
                study.read_record(path, cell, 0, protocol)


if __name__ == '__main__':
    unittest.main()