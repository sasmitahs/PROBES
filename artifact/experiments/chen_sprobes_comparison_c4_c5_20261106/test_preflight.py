"""Distinguish fixed-data OLS checks from per-repeat IID evaluation."""

import unittest

import data
import run

preflight = data.load_module('chen_sprobes_test_preflight', run.ROOT / 'preflight.py')


class PreflightReferenceTests(unittest.TestCase):
    def test_iid_single_repeat_not_compared_to_aggregate(self):
        preflight.check_ols_reference('iid', .03, .031)

    def test_fixed_data_mismatch_is_rejected(self):
        with self.assertRaises(AssertionError):
            preflight.check_ols_reference('correlated', .03, .031)

    def test_missing_reference_not_invented(self):
        preflight.check_ols_reference('d6_full', 140., None)


if __name__ == '__main__':
    unittest.main()