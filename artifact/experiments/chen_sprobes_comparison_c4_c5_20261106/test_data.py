"""Focused checks for pairing the Chen inputs with the requested baselines."""

import unittest

import numpy as np

import data


class BenchmarkDataTests(unittest.TestCase):
    def test_iid_exact_supplied_generator_and_split(self):
        count, repeat = 6, 3
        prepared = data.prepared('iid', count, repeat, total_override=200)
        seed = data._cell_seed(42, count, 10000, repeat)
        features, target, unused_truth = data.generate_iid_linear(200, count, seed=seed)
        train, response, test, truth = data.split_train_test(features, target)
        np.testing.assert_array_equal(prepared[0][:, 1:], train)
        np.testing.assert_array_equal(prepared[1], response)
        np.testing.assert_array_equal(prepared[2][:, 1:], test)
        np.testing.assert_array_equal(prepared[3], truth)
        self.assertEqual(prepared[4]['data_seed'], seed)

    def test_correlated_p6_archived_ols(self):
        prepared = data.prepared('correlated', 6)
        self.assertEqual(prepared[4]['n_train'], 48000)
        self.assertEqual(prepared[4]['n_test'], 12000)
        self.assertAlmostEqual(data.ols_rmse(prepared), 0.029976625155092314, places=12)

    def test_archived_d6_matches_parent_preprocessing(self):
        features, target, names = data.archived_d6()
        expected = data.prepare.prepared(features, target, names, 6)
        actual = data.prepared('d6_archived', 6)
        for actual_array, expected_array in zip(actual[:4], expected[:4]):
            np.testing.assert_array_equal(actual_array, expected_array)
        self.assertEqual(actual[4]['n_train'], 100000)
        self.assertEqual(actual[4]['n_test'], 25000)
        self.assertAlmostEqual(data.ols_rmse(actual), expected[-1]['ols_rmse'], places=10)

    def test_full_d6_uses_frozen_baseline_selection(self):
        generator = np.random.default_rng(901)
        features = generator.uniform(0, 10, (200, 12))
        target = 200 + features @ np.arange(1, 13) + generator.normal(size=200)
        expected = data.extension_module().prepare_d6(features, target, 6)
        actual = data.prepared_full_d6(features, target, 6)
        np.testing.assert_array_equal(actual[0][:, 1:], expected[0])
        np.testing.assert_array_equal(actual[1], expected[1])
        self.assertEqual(actual[-1]['selected_indices'], expected[-1]['selected_predictor_indices'])
        coefficients = np.linalg.lstsq(actual[0], actual[1], rcond=None)[0]
        original_coefficients = expected[4](coefficients)
        original_prediction = original_coefficients[0] + expected[2] @ original_coefficients[1:]
        prediction = actual[-1]['y_min'] + actual[-1]['y_scale'] * (actual[2] @ coefficients)
        np.testing.assert_allclose(prediction, original_prediction, rtol=1e-13, atol=1e-10)


if __name__ == '__main__':
    unittest.main()