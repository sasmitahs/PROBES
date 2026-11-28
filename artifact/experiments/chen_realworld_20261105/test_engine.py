import unittest
from unittest.mock import patch

import numpy as np

import engine


class EngineTests(unittest.TestCase):
    def test_exact_parent_null(self):
        generator = np.random.default_rng(42)
        design = np.column_stack((np.ones(400), generator.uniform(size=400)))
        target = .2+.3*design[:, 1]
        config = engine.configuration(400, 1, 1, 'appendix_c1')
        old = engine.original.Settings(samples=400, dimension=2, bound=np.sqrt(2), beta=config['beta'])
        expected, witness = engine.original.fit(design, target, np.random.default_rng(123), old, composed=False)
        actual = engine.fit(design, target, 123, config)
        np.testing.assert_array_equal(actual['coefficients'], expected)
        for key in ('weight', 'vector', 'matrix', 'vector_noise', 'matrix_noise'):
            np.testing.assert_array_equal(actual[key], witness[key])

    def test_actual_size_grid_gaussian_guarantee(self):
        for samples in (1000, 15788, 16512, 17010, 50000, 100000):
            for epsilon in (1, 10):
                for features in range(1, 7):
                    for rule in engine.RULES:
                        config = engine.configuration(samples, features, epsilon, rule)
                        self.assertLessEqual(engine.gaussian_delta(epsilon, config['sigma']), config['beta']/2)
                        if epsilon == 1:
                            self.assertFalse(config['analytic_extension'])

    def test_unequal_partition_preserves_all_regression_rows(self):
        config = engine.configuration(402, 1, 1, 'appendix_c1')
        self.assertEqual(config['first_half'], 201)
        self.assertEqual(config['spectral_batch'], 50)
        self.assertEqual(config['unused_first_half'], 1)
        self.assertEqual(config['regression_samples'], 201)
        design = np.column_stack((np.ones(402), np.linspace(.1, .9, 402)))
        with patch.object(engine.original, 'symmetric_noise', return_value=np.zeros((2, 2))):
            actual = engine.fit(design, .2+.3*design[:, 1], 123, config)
        self.assertEqual(actual['status'], 'success')
        self.assertAlmostEqual(actual['vector_sd'], config['sigma']/(config['gamma']*201))


if __name__ == '__main__':
    unittest.main()