import math
import unittest

import numpy as np
from scipy.stats import norm

from mechanism import calibration, gaussian_delta, ss_count, unpack


class MechanismTests(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(ss_count(24), 350)
        for dimension in (1, 6, 8, 12, 15, 20, 24):
            noise = np.arange(ss_count(dimension), dtype=float)
            gram, cross = unpack(noise, dimension)
            np.testing.assert_array_equal(gram, gram.T)
            self.assertEqual(gram.size, (dimension + 1) ** 2)
            self.assertEqual(len(cross), dimension + 1)
            recovered = np.r_[gram[np.triu_indices(dimension + 1)], cross]
            np.testing.assert_array_equal(noise, recovered)

    def test_analytic_privacy(self):
        for total in (125000, 240000):
            for epsilon in (1., 10.):
                settings = calibration(24, total, epsilon)
                ratio = settings['gaussian_ratio']
                independent = (norm.cdf(ratio / 2 - epsilon / ratio)
                               - np.exp(epsilon) * norm.cdf(-ratio / 2 - epsilon / ratio))
                self.assertAlmostEqual(independent / settings['delta'], 1., places=8)
                self.assertAlmostEqual(gaussian_delta(epsilon, ratio) / settings['delta'], 1., places=8)
                self.assertLess(settings['gaussian_sd'] ** 2,
                                2 * settings['laplace_scale'] ** 2)

    def test_classical_p24(self):
        settings = calibration(24, 240000, 1.)
        self.assertAlmostEqual(settings['classical_variance'], 700 * math.log(1.25 * 240000 ** 2), places=8)
        self.assertLess(settings['gaussian_sd'] ** 2, settings['classical_variance'])


if __name__ == '__main__':
    unittest.main()