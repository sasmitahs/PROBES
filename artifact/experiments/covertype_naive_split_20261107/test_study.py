import unittest
from unittest.mock import patch

import numpy as np

import run_study as study


class StudyTests(unittest.TestCase):
    def test_independent_reconstruction_all_shapes(self):
        generator = np.random.default_rng(92)
        for count in study.DIMENSIONS:
            design = np.column_stack((np.ones(70), generator.uniform(size=(70, count))))
            response = generator.uniform(size=70)
            for epsilon in study.EPSILONS:
                gram, cross = design.T @ design, design.T @ response
                result, noise, prediction = study.fit(gram, cross, design, response,
                                                     {'y_min': 0., 'y_scale': 1.}, epsilon,
                                                     study.seed_for(count, epsilon, 0))
                expected, shift = study.independent(gram, cross, noise, epsilon)
                self.assertEqual(result['status'], 'success')
                self.assertEqual(len(noise), (count + 1) * (count + 4) // 2)
                self.assertGreater(shift, 0)
                np.testing.assert_allclose(result['coefficients'], expected, atol=1e-12)
                np.testing.assert_allclose(prediction, design @ expected, atol=1e-12)

    def test_seed_uniqueness(self):
        seeds = [study.seed_for(count, epsilon, repeat) for count in study.DIMENSIONS
                 for epsilon in study.EPSILONS for repeat in range(100)]
        self.assertEqual(len(set(seeds)), 1600)

    def test_conditional_metrics_and_zero_success(self):
        records = [dict(status='success', mse=1., rmse=1.),
                   dict(status='success', mse=9., rmse=3.),
                   dict(status='failure', failure_stage='solve')]
        summary = study.summarize(records, 6, 1)
        self.assertEqual((summary['successes'], summary['attempts']), (2, 3))
        self.assertEqual(summary['table_value'], 2.)
        self.assertAlmostEqual(study.summarize(records, 12, 1)['table_value'], np.sqrt(5))
        self.assertIsNone(study.summarize(records[-1:], 24, 1)['mean_rmse'])

    def test_nonfinite_is_failure(self):
        with patch.object(study.evaluate, 'split_laplace', return_value=np.array([np.nan, 0.])):
            result, noise, prediction = study.fit(np.eye(2), np.ones(2), np.ones((3, 2)),
                                                 np.ones(3), {'y_min': 0., 'y_scale': 1.}, 1, 92)
        self.assertEqual(result['status'], 'failure')
        self.assertEqual(result['failure_stage'], 'coefficients_nonfinite')
        self.assertIsNone(result['rmse'])

    def test_solve_failure_is_not_replaced(self):
        with patch.object(study.evaluate, 'split_laplace', side_effect=np.linalg.LinAlgError('fixture')):
            result, noise, prediction = study.fit(np.eye(2), np.ones(2), np.ones((3, 2)),
                                                 np.ones(3), {'y_min': 0., 'y_scale': 1.}, 1, 92)
        self.assertEqual(result['status'], 'failure')
        self.assertEqual(result['failure_stage'], 'solve')
        self.assertIsNone(result['mse'])


if __name__ == '__main__':
    unittest.main()