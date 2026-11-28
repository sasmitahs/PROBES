import unittest

import sweep


class SweepTests(unittest.TestCase):
    def test_fixed_grid_and_100_attempts(self):
        self.assertEqual(len(sweep.cells()), 648)
        self.assertEqual(len(set(sweep.cells())), 648)
        self.assertEqual(sweep.CONSTANTS, (1, 2, 4, 8, 16, 32, 64, 128, 256))

    def test_no_partial_success_average_and_selection(self):
        cell = ('D1', 1, 1, 2)
        failures = [dict(status='failure', stage='spectral_0')]
        wins = [dict(status='success', rmse=2.) for unused in range(100)]
        partial = sweep.summarize(cell, wins[:99]+failures)
        self.assertIsNone(partial['mean_rmse'])
        self.assertIsNone(sweep.select([partial]))
        high = sweep.summarize(('D1', 1, 1, 4), wins)
        low = sweep.summarize(cell, [dict(status='success', rmse=1.) for unused in range(100)])
        self.assertEqual(sweep.select([partial, high, low])['constant'], 2)
        self.assertEqual(sweep.select([high, sweep.summarize(cell, wins)])['constant'], 2)

    def test_corrupt_and_incomplete_attempts_rejected(self):
        with self.assertRaises(ValueError):
            sweep.record(('D1', 1, 1, 2), [dict(status='success')], 'protocol', 'new')
        with self.assertRaises(ValueError):
            sweep.compact(dict(status='success'), None, None)


if __name__ == '__main__':
    unittest.main()