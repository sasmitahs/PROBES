import json
from pathlib import Path
import tempfile
import unittest

from audit import compare, digest, expected_cells, read_record


class AuditTests(unittest.TestCase):
    def test_nonprivate_columns_are_not_counted_per_privacy_budget(self):
        cells = expected_cells()
        keys = [tuple(cell[key] for key in ("table", "dataset", "p", "epsilon", "multiplier", "method"))
                for cell in cells]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertTrue(all(cell["epsilon"] is None for cell in cells if cell["method"] == "OLS"))

    def test_tampered_record_rejected(self):
        value = {"repeat": 0, "outcome": {"mse": 1.0}}
        value["checksum"] = digest(value)
        value["outcome"]["mse"] = 2.0
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "record.json"
            path.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, "Record checksum mismatch"):
                read_record(path)

    def test_threshold_and_missing_evidence_are_distinct(self):
        base = dict(table="iid_low", dataset="iid", p=1, epsilon=1.,
                    multiplier=2000, method="Chen", printed="100.000", decimal_places=3)
        key = ("iid_low", "iid", 1, 1., 2000, "Chen")
        self.assertEqual(compare([base], {})[0]["status"], "missing_independent_evidence")
        for measured, expected in ((100.0004, "matches_rounding"),
                                   (105., "within_5_percent"),
                                   (105.0001, "disagrees_over_5_percent")):
            self.assertEqual(compare([base], {key: {"measured": measured}})[0]["status"], expected)


if __name__ == "__main__":
    unittest.main()
