"""Focused checks for the isolated D6 p40 follow-up."""

import unittest
from unittest.mock import patch

import numpy as np

import audit_d6_p40
import d6_p40_baselines


class D6P40Tests(unittest.TestCase):
    def setUp(self):
        self.train = np.array([[0.], [1.]])
        self.target = np.array([0., 1.])
        self.test = np.array([[2.], [3.]])
        self.truth = np.array([5., 7.])

    def test_inverse_before_unclipped_original_unit_mse(self):
        with patch.object(d6_p40_baselines, "fit", return_value=np.array([0., 1.])):
            row = d6_p40_baselines.evaluate_unbounded(
                "AdaSSP-supplied", self.train, self.target, self.test,
                self.truth, lambda beta: beta * 2, 1., 123,
                (np.zeros((2, 2)), np.zeros(2)))
        self.assertEqual(row["status"], "success")
        self.assertEqual(row["mse"], 1.)
        self.assertEqual(row["coefficients"], [0., 2.])

    def test_failure_retained_without_substitute(self):
        with patch.object(d6_p40_baselines, "fit", side_effect=ValueError("singular")):
            row = d6_p40_baselines.evaluate_unbounded(
                "Naive-equal-budget", self.train, self.target, self.test,
                self.truth, lambda beta: beta, 1., 123, None)
        self.assertEqual(row["status"], "failure")
        self.assertIsNone(row["mse"])
        self.assertEqual(row["error"], "ValueError: singular")

    def test_independent_audit_rejects_bad_success_and_failure(self):
        seed = 42
        method = "OLS"
        base = {"method": method, "seed": audit_d6_p40.method_seed(seed, method),
                "n_train": 2, "n_test": 2, "seconds": 0.1}
        good = dict(base, status="success", mse=1., coefficients=[0.] * 41)
        audit_d6_p40.checked_row(good, method, seed, 2, 2)
        with self.assertRaises(ValueError):
            audit_d6_p40.checked_row(dict(good, coefficients=[float("nan")] * 41), method, seed, 2, 2)
        with self.assertRaises(ValueError):
            audit_d6_p40.checked_row(dict(base, status="failure", mse=1., error="failed"), method, seed, 2, 2)

    def test_incomplete_results_never_get_a_mean_in_report(self):
        summary = [{"epsilon": 1., "method": "AdaSSP-supplied", "repeats": 100,
                    "successes": 99, "failures": 1, "mean_mse": None, "sample_sd_mse": None}]
        text = audit_d6_p40.report({"summary": summary})
        self.assertIn("99 / 100 | 1 | N/A (incomplete or failed repeats)", text)


if __name__ == "__main__":
    unittest.main()