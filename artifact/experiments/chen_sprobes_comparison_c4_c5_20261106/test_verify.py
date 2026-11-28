"""Focused independent-replay, failed-cell, and metric-convention checks."""

import json
import unittest

import numpy as np

import data
import run

verify = data.load_module('chen_sprobes_test_posthoc', run.ROOT / 'verify.py')


class ComparisonAuditTests(unittest.TestCase):
    def test_independent_small_success_replay(self):
        prepared = data.prepared('iid', 6, total_override=400)
        config = run.ENGINE.configuration(320, 6, 10, 'appendix_c1')
        config['gamma'] *= 5
        outcome = run.ENGINE.fit(prepared[0], prepared[1], 7101, config)
        self.assertEqual(outcome['status'], 'success')
        saved = run.compact(outcome, prepared)
        verify.verify_outcome(prepared, config, 7101, saved)
        corrupted = dict(saved, prediction_sha256='0' * 64)
        with self.assertRaises(ValueError):
            verify.verify_outcome(prepared, config, 7101, corrupted)

    def test_genuine_spectral_failure_is_replayed(self):
        prepared = data.prepared('iid', 6, total_override=80)
        config = run.ENGINE.configuration(64, 6, 1, 'appendix_c1')
        config['gamma'] *= .01
        outcome = run.ENGINE.fit(prepared[0], prepared[1], 7102, config)
        self.assertEqual(outcome['status'], 'failure')
        saved = run.compact(outcome, prepared)
        verify.verify_outcome(prepared, config, 7102, saved)

    def test_partial_success_has_no_headline_mean(self):
        outcomes = [dict(status='success', rmse=.03)] * 99
        outcomes += [dict(status='failure', stage='spectral_0')]
        summary = verify.summary(('iid', 6, 1, 4), outcomes, [.03] * 100)
        self.assertEqual((summary['successes'], summary['failures']), (99, 1))
        for field in ('mean_rmse', 'sample_sd_rmse', 'mean_mse', 'rmse_from_mean_mse'):
            self.assertIsNone(summary[field])

    def test_root_mean_mse_is_not_mean_rmse(self):
        outcomes = [dict(status='success', rmse=1.)] * 50 + [dict(status='success', rmse=3.)] * 50
        summary = verify.summary(('iid', 6, 1, 4), outcomes, [2.] * 100)
        self.assertEqual(summary['mean_rmse'], 2.)
        self.assertAlmostEqual(summary['rmse_from_mean_mse'], np.sqrt(5))

    def test_naive_baseline_not_invented_for_correlated_or_d6(self):
        rows = verify.prior_baselines()
        self.assertEqual(sum(row['method'] == 'Naive splitting' for row in rows), 6)
        self.assertTrue(all(row['benchmark'] == 'iid' for row in rows if row['method'] == 'Naive splitting'))

    def test_csv_stable_after_sorted_audit_json_roundtrip(self):
        rows = [dict(benchmark='iid', p=6, successes=100, mean_rmse=.03)]
        restored = json.loads(json.dumps(rows, sort_keys=True))
        self.assertEqual(verify.csv_text(rows), verify.csv_text(restored))


if __name__ == '__main__':
    unittest.main()