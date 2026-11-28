import math
import unittest

import study


class StudyTests(unittest.TestCase):
    def test_only_missing_eligible_settings(self):
        self.assertEqual(len(study.configurations()), 26)
        self.assertEqual(sum(method == "Ada-PROBES" for _, _, method in study.configurations()), 2)
        self.assertNotIn("S-PROBES", {method for _, _, method in study.configurations()})
        self.assertNotIn("Chen", {method for _, _, method in study.configurations()})
        for count in (15, 20):
            self.assertNotIn("Ada-PROBES", study.methods(count))

    def test_naive_parent_seed_unchanged(self):
        for count in study.DIMENSIONS:
            for epsilon in study.EPSILONS:
                for repeat in (0, 43, 99):
                    self.assertEqual(study.seed_for(count, epsilon, repeat, "Naive-split-regularized"),
                                     study.naive.seed_for(count, epsilon, repeat))

    def test_fixed_attempt_partition(self):
        partition = [repeat for worker in range(study.WORKERS) for repeat in range(worker, 100, study.WORKERS)]
        self.assertEqual(sorted(partition), list(range(100)))
        self.assertEqual(len(set(partition)), 100)

    def test_aggregate_keeps_failures(self):
        records = [dict(repeat=repeat, status="success", mse=1., rmse=1.) for repeat in range(100)]
        records[0].update(status="failure", mse=None, rmse=None, error="test failure")
        result = study.summarize(records)
        self.assertEqual((result["attempts"], result["successes"], result["failures"]), (100, 99, 1))
        self.assertEqual(result["root_mean_mse"], 1.)
        self.assertEqual(result["failure_errors"], ["test failure"])

    def test_aggregate_metric_not_interchanged(self):
        records = [dict(repeat=repeat, status="success", mse=1. if repeat < 50 else 9.,
                        rmse=1. if repeat < 50 else 3.) for repeat in range(100)]
        result = study.summarize(records)
        self.assertEqual(result["mean_rmse"], 2.)
        self.assertEqual(result["root_mean_mse"], math.sqrt(5.))

    def test_missing_and_duplicate_attempts_rejected(self):
        records = [dict(repeat=repeat, status="success", mse=1., rmse=1.) for repeat in range(100)]
        with self.assertRaises(ValueError):
            study.summarize(records[:-1])
        records[-1]["repeat"] = 0
        with self.assertRaises(ValueError):
            study.summarize(records)


if __name__ == "__main__":
    unittest.main()