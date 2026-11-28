import unittest

import numpy as np

from algorithm import Settings, fit
import audit_results


class AuditTests(unittest.TestCase):
    def test_independent_scipy_replay_and_corruption(self):
        settings = Settings(samples=400, dimension=2)
        generator = np.random.default_rng(42)
        design = np.column_stack((np.ones(400), generator.uniform(size=400)))
        target = .2 + .3*design[:, 1]
        coefficients, witness = fit(design, target, np.random.default_rng(123), settings)
        row = dict(coefficients=coefficients.tolist(), witness=witness)
        replayed = audit_results.replay(design, target, 123, settings.record(), True, row)
        np.testing.assert_allclose(coefficients, replayed, rtol=1e-10)
        row['coefficients'][0] += .001
        with self.assertRaises(AssertionError):
            audit_results.replay(design, target, 123, settings.record(), True, row)

    def test_no_success_only_mean(self):
        rows = [dict(status='success', mse=.001)]*99 + [dict(status='failure', mse=None)]
        summary = audit_results.summarize('test', rows, 'fixture')
        self.assertIsNone(summary['mean_mse_x1000'])
        self.assertEqual(summary['failures'], 1)
        self.assertIn('N/A', audit_results.render({'summary': [summary]}))

    def test_missing_repeat_rejected(self):
        with self.assertRaises(ValueError):
            audit_results.summarize('test', [dict(status='success', mse=.001)]*99, 'fixture')


if __name__ == '__main__':
    unittest.main()