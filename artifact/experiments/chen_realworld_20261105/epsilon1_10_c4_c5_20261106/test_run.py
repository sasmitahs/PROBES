import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import run
import verify


class ExtensionTests(unittest.TestCase):
    def test_cells_and_matching_parent_configuration(self):
        self.assertEqual(len(run.cells()), 72)
        frozen = run.parent_run.registered()
        for cell in run.cells():
            config = run.configuration(cell, frozen)
            base = frozen['settings'][run.parent_run.key((cell[0], cell[1], cell[2], 'appendix_c1'))]
            self.assertEqual(config['gamma'], 5*base['gamma'])
            self.assertEqual({key: value for key, value in config.items() if key != 'gamma'},
                             {key: value for key, value in base.items() if key != 'gamma'})

    def test_selection_rejects_partial_and_ties_smaller(self):
        partial = dict(constant=4, successes=99, mean_rmse=None)
        complete = dict(constant=5, successes=100, mean_rmse=3.0)
        self.assertEqual(verify.choose([partial, complete]), complete)
        self.assertIsNone(verify.choose([partial]))
        self.assertEqual(verify.choose([dict(complete, constant=4), complete])['constant'], 4)

    def test_incomplete_resume_rejected(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)/'incomplete.json'
            record = dict(cell=['D1', 1, 1, 5], protocol='test', outcomes=[])
            record['checksum'] = run.prepare.digest(record)
            path.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                run.load_saved(path, ('D1', 1, 1, 5), 'test')

    def test_prior_c4_hashes_and_eligibility(self):
        rows = verify.prior_c4(run.manifest())
        self.assertEqual(len(rows), 72)
        self.assertTrue(all(row['successes'] == 100 for row in rows))


if __name__ == '__main__':
    unittest.main()