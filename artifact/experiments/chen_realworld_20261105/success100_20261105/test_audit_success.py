from collections import Counter
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import audit_success
import continue_c1 as continuation


class AuditTests(unittest.TestCase):
    def test_summary_exact_success_target(self):
        cell = ('D1', 1, 1, 'appendix_c1')
        result = audit_success.summarize(cell, [2.0]*100, 150, Counter(spectral_0=50), 1.)
        self.assertEqual(result['mean_rmse'], 2.)
        self.assertEqual(result['sample_sd'], 0.)
        self.assertEqual(result['success_rate'], 100/150)
        with self.assertRaises(ValueError):
            audit_success.summarize(cell, [2.0]*99, 149, Counter(spectral_0=50), 1.)
        with self.assertRaises(ValueError):
            audit_success.summarize(cell, [2.0]*100, 151, Counter(spectral_0=50), 1.)

    def test_compressed_journal_and_corruption(self):
        cell = ('D1', 1, 1, 'appendix_c1')
        with tempfile.TemporaryDirectory() as temporary, patch.object(continuation, 'ROOT', Path(temporary)):
            directory = Path(temporary)/'raw'/continuation.parent.key(cell)
            directory.mkdir(parents=True)
            record = dict(cell=list(cell), repeat=100, seed=continuation.parent.seed('D1', 1, 100),
                          protocol='fixture', outcome=dict(status='failure', rmse=None))
            record['checksum'] = continuation.prepare.digest(record)
            path = directory/'000000000100.json.gz'
            continuation.write_chunk(path, [record])
            loaded = list(continuation.extra_records(cell, 'fixture'))
            self.assertEqual(loaded[0]['repeat'], 100)
            with self.assertRaises(ValueError):
                continuation.write_chunk(path, [record])
            record['repeat'] = 101
            with gzip.open(path, 'wt') as stream:
                json.dump([record], stream)
            with self.assertRaises(ValueError):
                list(continuation.extra_records(cell, 'fixture'))


if __name__ == '__main__':
    unittest.main()