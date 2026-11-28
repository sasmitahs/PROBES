import hashlib
import math
import unittest

import run_missing


class MissingCellTests(unittest.TestCase):
    def test_only_twelve_missing_cells(self):
        expected = [(count, 0.5) for count in range(1, 7)] + [
            (count, epsilon) for count in (12, 24) for epsilon in (0.1, 0.5, 1.0)]
        self.assertEqual(run_missing.CELLS, expected)
        self.assertEqual(len(set(expected)), 12)

    def test_same_c4_and_seed_rule(self):
        for cell in run_missing.CELLS:
            config = run_missing.configuration(cell)
            base = run_missing.engine.configuration(100000, cell[0], cell[1], 'appendix_c1')
            self.assertEqual(config['gamma'], 4 * base['gamma'])
            text = f'chen-real-v1|D6|{cell[0]}|0|42'
            seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], 'big')
            self.assertEqual(run_missing.parent_run.seed('D6', cell[0], 0), seed)
            self.assertEqual(config['samples'], 100000)

    def test_aggregation_is_not_interchangeable(self):
        records = [dict(outcome=dict(status='success', rmse=1 if index < 50 else 3))
                   for index in range(100)]
        row = run_missing.summary((12, 0.5), records)
        self.assertEqual(row['mean_rmse'], 2)
        self.assertEqual(row['root_mean_mse'], math.sqrt(5))

    def test_failure_has_no_headline_mean(self):
        records = [dict(outcome=dict(status='success', rmse=1)) for _ in range(99)]
        records.append(dict(outcome=dict(status='failure', failure_stage='spectral_1')))
        row = run_missing.summary((24, 0.1), records)
        self.assertEqual(row['successes'], 99)
        self.assertEqual(row['failure_stages'], {'spectral_1': 1})
        self.assertIsNone(row['mean_rmse'])
        self.assertIsNone(row['root_mean_mse'])


if __name__ == '__main__':
    unittest.main()