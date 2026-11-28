import unittest

import numpy as np

from diagnose import matrix_diagnosis


class DiagnosisTests(unittest.TestCase):
    def test_noise_indefiniteness_and_clean_counterfactual(self):
        weight = np.diag([4., 9.])
        root = np.diag([2., 3.])
        moment = np.diag([0., .2])
        noise = np.diag([-.2, 0.])
        ridge = .1
        update = root @ (moment+noise) @ root+ridge*weight
        result = matrix_diagnosis(dict(weight_before=weight, moment=moment, noise=noise, update=update), ridge)
        self.assertAlmostEqual(result['minimum_eigenvalue'], -.4)
        self.assertGreater(result['clean_minimum_eigenvalue'], 0)
        self.assertAlmostEqual(result['signal_rayleigh']+result['noise_rayleigh']+ridge,
                               result['middle_minimum_eigenvalue'])

    def test_reconstruction_corruption_rejected(self):
        with self.assertRaises(AssertionError):
            matrix_diagnosis(dict(weight_before=np.eye(2), moment=np.eye(2),
                                  noise=np.zeros((2,2)), update=np.eye(2)), .1)


if __name__ == '__main__':
    unittest.main()