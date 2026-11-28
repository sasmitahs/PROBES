import unittest

import numpy as np

from sprobes_adapter import build_sprobes_models, recovered, validate_design


class AdapterTests(unittest.TestCase):
    def test_all_supplied_designs_and_full_pipeline(self):
        for count, model in build_sprobes_models().items():
            validate_design(model)
            generator = np.random.default_rng(72 + count)
            features = generator.uniform(size=(71, count))
            response = generator.uniform(size=71)
            design = np.column_stack((np.ones(71), features))
            for epsilon in (1, 10):
                noise, gram, cross, coefficients = recovered(model, design, response, epsilon, 142)
                cells = model.compute_cells(features, response)
                released = model.noisy_cells(cells, epsilon, np.random.RandomState(142))
                np.testing.assert_array_equal(released, cells + noise)
                full_gram, full_cross = model.gram_from_cells(released)
                np.testing.assert_allclose(gram, full_gram, rtol=2e-12, atol=2e-10)
                np.testing.assert_allclose(cross, full_cross, rtol=2e-12, atol=2e-10)
                full = model.ridge_solve(full_gram, full_cross, epsilon)
                np.testing.assert_allclose(coefficients, full, rtol=2e-10, atol=2e-10)


if __name__ == '__main__':
    unittest.main()