import unittest

import verify


class ReportTests(unittest.TestCase):
    def test_summary_is_not_success_only(self):
        good = [dict(status='success', rmse=1.) for unused in range(100)]
        bad = good[:99]+[dict(status='failure', stage='spectral_0')]
        cell = ('D1',1,1,16)
        self.assertEqual(verify.sweep.summarize(cell,good)['mean_rmse'],1.)
        self.assertIsNone(verify.sweep.summarize(cell,bad)['mean_rmse'])

    def test_winner_ties_resolve_to_smaller_c(self):
        good = [dict(status='success',rmse=1.) for unused in range(100)]
        rows = [verify.sweep.summarize(('D1',1,1,constant), good) for constant in (32,4,8)]
        self.assertEqual(verify.sweep.select(rows)['constant'],4)


if __name__ == '__main__':
    unittest.main()