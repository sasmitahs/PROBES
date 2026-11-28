import copy
import json
from pathlib import Path
import tempfile
import unittest

from validate import STUDY, comparison_reader, encoded, normalize_protected


def leaves(value, prefix=()):
    if isinstance(value, dict) and value:
        for key, child in value.items():
            yield from leaves(child, prefix + (key,))
    elif isinstance(value, list) and value:
        for index, child in enumerate(value):
            yield from leaves(child, prefix + (index,))
    else:
        yield prefix


class ProtectedComparisonTests(unittest.TestCase):
    def setUp(self):
        self.text = (STUDY / 'audit.json').read_text()
        self.saved = json.loads(self.text)
        self.current = {path: not value for path, value in self.saved['protected_unchanged'].items()}
        self.expected = copy.deepcopy(self.saved)
        self.expected['protected_unchanged'] = self.current

    def test_only_protected_metadata_can_change(self):
        self.assertEqual(normalize_protected(self.text, self.current), encoded(self.expected))
        self.assertEqual((STUDY / 'audit.json').read_text(), self.text)

    def test_every_other_leaf_corruption_is_rejected(self):
        checked = 0
        for location in leaves(self.saved):
            if location[0] == 'protected_unchanged':
                continue
            with self.subTest(location=location):
                corrupted = copy.deepcopy(self.saved)
                parent = corrupted
                for key in location[:-1]:
                    parent = parent[key]
                parent[location[-1]] = 'CORRUPTED'
                with self.assertRaises(AssertionError):
                    assert normalize_protected(encoded(corrupted), self.current) == encoded(self.expected)
                checked += 1
        self.assertGreater(checked, 250)

    def test_added_or_removed_scientific_field_is_rejected(self):
        for field in self.saved:
            if field == 'protected_unchanged':
                continue
            with self.subTest(field=field):
                corrupted = copy.deepcopy(self.saved)
                del corrupted[field]
                with self.assertRaises(AssertionError):
                    assert normalize_protected(encoded(corrupted), self.current) == encoded(self.expected)
        corrupted = dict(self.saved, unexpected='CORRUPTED')
        with self.assertRaises(AssertionError):
            assert normalize_protected(encoded(corrupted), self.current) == encoded(self.expected)

    def test_protected_schema_and_noncanonical_text_are_rejected(self):
        with self.assertRaises(AssertionError):
            normalize_protected(self.text + '\n', self.current)
        with self.assertRaises(AssertionError):
            normalize_protected(self.text, dict(self.current, unexpected=True))
        corrupted = copy.deepcopy(self.saved)
        corrupted['protected_unchanged'][next(iter(self.current))] = 'false'
        with self.assertRaises(AssertionError):
            normalize_protected(encoded(corrupted), self.current)

    def test_only_exact_path_intercepted_and_other_exports_remain_exact(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / 'audit.json'
            target.write_text(self.text)
            neighbor = root / 'other'
            neighbor.mkdir()
            other = neighbor / 'audit.json'
            other.write_text('CORRUPTED')
            observations = dict(audit_reads=0)
            reader = comparison_reader(Path.read_text, target,
                                       lambda: ({}, self.current), observations)
            self.assertEqual(reader(target), encoded(self.expected))
            self.assertEqual(reader(other), 'CORRUPTED')
            for name in ('cells.csv', 'RESULTS.md'):
                path = root / name
                path.write_text('CORRUPTED')
                with self.assertRaises(AssertionError):
                    assert reader(path) == (STUDY / name).read_text()
            self.assertEqual(observations['audit_reads'], 1)
            self.assertEqual(target.read_text(), self.text)


if __name__ == '__main__':
    unittest.main()