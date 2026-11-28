import unittest

import numpy as np
from sklearn.model_selection import train_test_split

import prepare


class PrepareTests(unittest.TestCase):
    def test_inverse_prediction_and_split_match_supplied(self):
        generator = np.random.default_rng(42)
        features = generator.normal(size=(101, 8))
        target = 20 + features[:, 2]*3 + generator.normal(size=101)
        design, response, test, truth, info = prepare.prepared(features, target, list('abcdefgh'), 3)
        train_raw, test_raw, target_raw, truth_raw = train_test_split(features, target, test_size=.2, random_state=42)
        indices = prepare.select_top_p_by_correlation(train_raw, target_raw, 3)
        affine = prepare.build_affine_norm(train_raw, target_raw, indices, list('abcdefgh'))
        coefficients = np.linalg.lstsq(design, response, rcond=None)[0]
        np.testing.assert_array_equal(truth, truth_raw)
        np.testing.assert_allclose(info['y_min'] + info['y_scale']*(test @ coefficients),
                                   affine.predict_orig(test_raw, coefficients), atol=1e-12)
        self.assertEqual(info['n_train'], 80)
        self.assertEqual(info['n_test'], 21)
        self.assertTrue(np.all((design[:, 1:] >= 0) & (design[:, 1:] <= 1)))
        self.assertEqual(info['selected_indices'], indices.tolist())


if __name__ == '__main__':
    unittest.main()