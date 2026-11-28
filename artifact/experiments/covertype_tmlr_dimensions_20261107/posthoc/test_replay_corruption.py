import copy
import json
import os
from pathlib import Path
import sys
import unittest

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import audit_study
import study


class ReplayCorruptionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cell = (20, 1, 'S-PROBES')
        cls.arrays = study.prepared(20)
        cls.record = json.loads((study.STORAGE / study.name(cls.cell) / '000.json').read_text())
        cls.moments = audit_study.direct_moments(cls.arrays)

    def test_original_passes(self):
        audit_study.sprobes_replay(self.cell, 0, self.arrays, self.record, self.moments)

    def test_noise_and_recovery_corruptions(self):
        for field in ('noise', 'cross', 'gram'):
            record = copy.deepcopy(self.record)
            if field == 'gram':
                record[field][0][0] += 1.
            else:
                record[field][0] += 1.
            with self.assertRaises(AssertionError):
                audit_study.sprobes_replay(self.cell, 0, self.arrays, record, self.moments)

    def test_output_corruptions(self):
        for field in ('coefficients', 'rmse', 'prediction_sha256', 'status'):
            record = copy.deepcopy(self.record)
            if field == 'coefficients':
                record['outcome'][field][0] += 1.
            elif field == 'rmse':
                record['outcome'][field] += 1.
            else:
                record['outcome'][field] = 'corrupt'
            with self.assertRaises(AssertionError):
                audit_study.sprobes_replay(self.cell, 0, self.arrays, record, self.moments)

    def test_source_scope(self):
        protocol = study.registered()
        sources = list(protocol['sources'])
        self.assertFalse(any(path.endswith('covtype.data.gz') or path.endswith('d6_full.npz') for path in sources))
        self.assertFalse(any(path.endswith(('main.tex', 'main.pdf', 'REVISION_CHANGE_LEDGER.md')) for path in sources))
        self.assertEqual(protocol['population'], [100000, 25000])
        self.assertEqual(protocol['predictors'], 53)


if __name__ == '__main__':
    unittest.main()