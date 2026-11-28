"""Narrow checks of the fixed grid, C scaling, records, and reusable inputs."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import data
import run


class ComparisonRunnerTests(unittest.TestCase):
    def test_exact_requested_grid(self):
        self.assertEqual(len(run.cells()), 42)
        self.assertEqual(len(run.cases()), 84)
        self.assertEqual(set(case[1] for case in run.cases()), {6, 8, 12, 15, 20, 24})
        self.assertEqual(set(case[3] for case in run.cases()), {4, 5})
        self.assertEqual({case[2] for case in run.cases() if case[0] == 'd6_full'}, {.5, 1, 10})

    def test_only_gamma_is_scaled_by_constant(self):
        for cell in run.cells():
            fourth = run.configuration((*cell, 4))
            fifth = run.configuration((*cell, 5))
            self.assertAlmostEqual(fifth.pop('gamma') / fourth.pop('gamma'), 1.25)
            self.assertEqual(fourth.pop('constant'), 4)
            self.assertEqual(fifth.pop('constant'), 5)
            self.assertEqual(fourth, fifth)

    def test_reused_noise_seed_matches_original_real_study(self):
        expected = int.from_bytes(run.hashlib.sha256(b'chen-real-v1|D6|6|3|42').digest()[:8], 'big')
        self.assertEqual(run.seed(('d6_archived', 6, 10), 3), expected)
        self.assertEqual(run.seed(('iid', 6, 1), 3), run.seed(('iid', 6, 10), 3))

    def test_success_prediction_metric_and_failure_are_distinct(self):
        prepared = data.prepared('iid', 6, total_override=200)
        success = run.compact(dict(status='success', coefficients=[.2] + [.1] * 6), prepared)
        self.assertTrue(np.isfinite(success['rmse']))
        self.assertEqual(len(success['prediction_sha256']), 64)
        failure = run.compact(dict(status='failure', failure_stage='spectral_0',
                                   steps=[dict(eigenvalues=[-.5, 1])]), prepared)
        self.assertEqual(failure, dict(status='failure', stage='spectral_0', min_eigenvalue=-.5))
        self.assertNotIn('rmse', failure)

    def test_record_corruption_and_identity_are_rejected(self):
        cell = ('iid', 6, 1)
        saved = dict(cell=list(cell), repeat=3, seed=run.seed(cell, 3), protocol='test',
                     outcomes={'4': {'status': 'failure'}, '5': {'status': 'failure'}})
        saved['checksum'] = data.prepare.digest(saved)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / '003.json'
            path.write_text(json.dumps(saved))
            run.read_record(path, cell, 3, 'test')
            with self.assertRaises(ValueError):
                run.read_record(path, cell, 4, 'test')
            saved['repeat'] = 4
            path.write_text(json.dumps(saved))
            with self.assertRaises(ValueError):
                run.read_record(path, cell, 4, 'test')

    def test_existing_c4_and_c5_cells_are_complete_and_checksum_valid(self):
        for constant in run.CONSTANTS:
            rows = run.prior_outcomes(constant)
            self.assertEqual(len(rows), 100)
            self.assertTrue(all(row['status'] in ('success', 'failure') for row in rows))


if __name__ == '__main__':
    unittest.main()