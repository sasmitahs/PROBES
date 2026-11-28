import unittest

import numpy as np

import algorithm


class AlgorithmTests(unittest.TestCase):
    def test_channel_scale_and_composition(self):
        scale = algorithm.channel_sigma(1.0, 1e-8)
        self.assertAlmostEqual(scale, 4 * np.sqrt(np.log(2.5e8)))
        self.assertEqual(algorithm.channel_sigma(.5, 1e-8), 2 * scale)

    def test_spectral_step_matches_matrix_definition(self):
        design = np.array([[1., .2], [1., .8], [1., .4]])
        weight = np.array([[2., .3], [.3, 1.]])
        noise = np.array([[.001, -.002], [-.002, .003]])
        updated, moment, matrix = algorithm.spectral_step(design, weight, .7, .2, noise)
        root = algorithm.positive_sqrt(weight)
        expected = sum(np.outer(root @ row, root @ row) / (1 + .7 * np.linalg.norm(weight @ row))
                       for row in design) / len(design)
        np.testing.assert_allclose(moment, expected, rtol=1e-13, atol=1e-14)
        inverse_root = np.linalg.inv(algorithm.positive_sqrt(matrix))
        product = inverse_root @ weight
        np.testing.assert_allclose(updated @ updated, product.T @ product, rtol=1e-12, atol=1e-13)

    def test_noncommuting_regression_orientation(self):
        design = np.array([[1., .2], [1., .8], [1., .4]])
        response = np.array([.2, .4, .6])
        weight = np.array([[2., .3], [.3, 1.]])
        vector, matrix = algorithm.regression_moments(design, response, weight, .7)
        expected_matrix = sum(np.outer(weight @ row, row) / (1 + .7 * np.linalg.norm(weight @ row))
                              for row in design) / len(design)
        expected_vector = sum((weight @ row) * target / (1 + .7 * np.linalg.norm(weight @ row))
                              for row, target in zip(design, response)) / len(design)
        np.testing.assert_allclose(matrix, expected_matrix)
        np.testing.assert_allclose(vector, expected_vector)
        self.assertFalse(np.allclose(matrix, matrix.T))

    def test_invalid_spectrum_is_not_projected(self):
        with self.assertRaises(ValueError):
            algorithm.positive_sqrt(np.diag([1., -.01]))

    def test_final_release_composition_only_changes_final_noise(self):
        settings = algorithm.Settings(samples=400, dimension=2, bound=2.)
        generator = np.random.default_rng(42)
        design = np.column_stack((np.ones(400), generator.uniform(size=400)))
        response = .2 + .3 * design[:, 1]
        _, literal = algorithm.fit(design, response, np.random.default_rng(123), settings, composed=False)
        _, composed = algorithm.fit(design, response, np.random.default_rng(123), settings, composed=True)
        self.assertEqual(literal['steps'], composed['steps'])
        np.testing.assert_array_equal(np.array(composed['vector_noise']), 2*np.array(literal['vector_noise']))
        np.testing.assert_array_equal(np.array(composed['matrix_noise']), 2*np.array(literal['matrix_noise']))
        self.assertFalse(np.allclose(composed['matrix_noise'], np.array(composed['matrix_noise']).T))


if __name__ == '__main__':
    unittest.main()