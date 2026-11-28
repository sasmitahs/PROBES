import copy
import unittest

from verify_exports import check_row


class ExportTests(unittest.TestCase):
    def fixture(self):
        row = dict(p='8', epsilon='1', method='S-PROBES', origin='new', attempts='100',
                   successes='100', failures='0', n_train='100000', n_test='25000',
                   mean_rmse='3.0', mean_mse='9.0', root_mean_mse='3.0', sample_sd_rmse='0.0', ols_rmse='2.0')
        records = [dict(repeat=repeat, cell=[8, 1, 'S-PROBES'], origin='new',
                        outcome=dict(status='success', rmse=3.), preprocessing=dict(ols_rmse=2.)) for repeat in range(100)]
        return row, records

    def test_correct(self):
        check_row(*self.fixture())

    def test_every_numeric_export_rejected_when_changed(self):
        row, records = self.fixture()
        for field in ('attempts', 'successes', 'failures', 'n_train', 'n_test', 'mean_rmse',
                      'mean_mse', 'root_mean_mse', 'sample_sd_rmse', 'ols_rmse'):
            corrupted = dict(row, **{field: '7'})
            with self.assertRaises(AssertionError):
                check_row(corrupted, records)

    def test_missing_duplicate_and_failure_metric(self):
        row, records = self.fixture()
        for corrupted in (records[:-1], records[:-1] + [records[0]]):
            with self.assertRaises(AssertionError):
                check_row(row, corrupted)
        corrupted = copy.deepcopy(records)
        corrupted[0]['outcome'].update(status='failure', stage='bad')
        with self.assertRaises(AssertionError):
            check_row(row, corrupted)


if __name__ == '__main__':
    unittest.main()