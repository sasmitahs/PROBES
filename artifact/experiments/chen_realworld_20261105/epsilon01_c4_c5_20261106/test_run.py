import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import run
import verify


class Epsilon01Tests(unittest.TestCase):
    def test_cells(self):
        self.assertEqual(len(run.cells()), 72)
        self.assertEqual(len(set(run.cells())), 72)
        self.assertEqual({cell[2] for cell in run.cells()}, {4, 5})

    def test_configuration_changes_only_gamma(self):
        for constant in run.CONSTANTS:
            cell = ('D1', 1, constant)
            config = run.configuration(cell)
            base = run.engine.configuration(config['samples'], 1, 0.1, 'appendix_c1')
            self.assertEqual(config['epsilon'], 0.1)
            self.assertEqual(config['gamma'], constant*base['gamma'])
            self.assertEqual({key: value for key, value in config.items() if key != 'gamma'},
                             {key: value for key, value in base.items() if key != 'gamma'})

    def test_selection_rejects_partial_success(self):
        first = dict(constant=4, successes=99, mean_rmse=None)
        second = dict(constant=5, successes=100, mean_rmse=10.)
        self.assertEqual(verify.choose([first, second]), second)
        self.assertIsNone(verify.choose([first]))
        self.assertEqual(verify.choose([dict(second, constant=4), second])['constant'], 4)

    def test_rejects_incomplete_cell(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)/'incomplete.json'
            saved = dict(cell=['D1', 1, 4], protocol='test', outcomes=[])
            saved['checksum'] = run.prepare.digest(saved)
            path.write_text(json.dumps(saved))
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                run.read_record(path, ('D1', 1, 4), 'test')


if __name__ == '__main__':
    unittest.main()