import copy
import unittest

import numpy as np

import engine
import run
import verify


class RunTests(unittest.TestCase):
    def test_exact_grid_and_shared_seeds(self):
        self.assertEqual(len(run.cells()), 144)
        self.assertEqual(len({run.key(cell) for cell in run.cells()}), 144)
        self.assertNotEqual(run.seed('D1', 1, 0), run.seed('D1', 1, 1))

    def test_independent_success_failure_and_corruption(self):
        generator = np.random.default_rng(42)
        design = np.column_stack((np.ones(402), generator.uniform(size=402)))
        target = .2+.3*design[:, 1]
        statuses = []
        for rule in engine.RULES:
            for epsilon in (1, 10):
                config = engine.configuration(402, 1, epsilon, rule)
                result = engine.fit(design, target, 123, config)
                coefficients = verify.replay(design, target, config, 123, result)
                statuses.append(result['status'])
                if coefficients is not None:
                    np.testing.assert_allclose(coefficients, result['coefficients'], rtol=1e-9)
                corrupt = copy.deepcopy(result)
                corrupt['steps'][0]['moment'][0][0] += .01
                with self.assertRaises(AssertionError):
                    verify.replay(design, target, config, 123, corrupt)
        self.assertIn('success', statuses)
        self.assertIn('failure', statuses)


if __name__ == '__main__':
    unittest.main()