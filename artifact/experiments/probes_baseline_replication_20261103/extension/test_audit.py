"""Fabricated posthoc records only: no fitting or production execution."""

import copy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import tempfile
import unittest

import audit_extension as audit


def checksum(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sources = {"sha256": {path: audit.file_hash(path) for path in audit.required_sources()},
                       "python": "fixture", "executable": "fixture",
                       "versions": {name: importlib.metadata.version(name) for name in
                                    ("numpy", "scipy", "scikit-learn", "pandas", "diffprivlib", "binagg")}}

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.input = self.root / "input"
        self.input.mkdir()
        self.config = {"dataset": "synthetic", "dimension": 2, "epsilon": 1., "n_total": 10}
        self.protocol = {"schema": 1, "mode": "smoke", "configs": [self.config], "repeats": 3,
                         "sources": copy.deepcopy(self.sources)}
        self.save_protocol()
        self.paths = []
        for repeat, mse in enumerate((1., 2., 3.)):
            seed = (42 + 2 * 1000003 + 5 * 10007 + repeat * 97) % (2**32 - 1)
            names = ["OLS", "PROBES-plain", "Ada-PROBES", "Naive-equal-budget",
                     "AdaSSP-supplied", "DiffPrivLib-modified-supplied", "BinAgg-supplied"]
            rows = [{"method": method, "status": "success", "mse": mse,
                     "seed": int.from_bytes(hashlib.sha256(f"{seed}:{method}".encode()).digest()[:4], "little"),
                     "n_train": 8, "n_test": 2} for method in names]
            record = {"fingerprint": checksum(self.protocol), "config": self.config,
                      "repeat": repeat, "seed": seed, "rows": rows}
            path = self.input / f"repeat-{checksum(self.config)[:16]}-{repeat:04d}.json"
            self.save_record(path, record)
            self.paths.append(path)

    def save_protocol(self):
        (self.input / "protocol.json").write_text(json.dumps(self.protocol))

    def save_record(self, path, record):
        record.pop("record_sha256", None)
        record["record_sha256"] = checksum(record)
        path.write_text(json.dumps(record))

    def test_mean_sd_and_export(self):
        before = {path.name: path.read_bytes() for path in self.input.iterdir()}
        rows = audit.export_report([self.input], self.root / "report")
        self.assertEqual(rows[0]["OLS_mean_mse"], 2.)
        self.assertEqual(rows[0]["OLS_sample_sd_mse"], 1.)
        self.assertEqual(rows[0]["OLS_mean_mse_x1000"], 2000.)
        self.assertEqual(rows[0]["SPROBES_status"], "NA")
        text = (self.root / "report" / "RESULTS.md").read_text()
        self.assertIn("Raw test MSE", text)
        self.assertIn("Table test MSE * 1000", text)
        self.assertEqual(before, {path.name: path.read_bytes() for path in self.input.iterdir()})

    def test_missing_repeat(self):
        self.paths[0].unlink()
        with self.assertRaisesRegex(ValueError, "Missing repeats"):
            audit.audit_directories([self.input])
        rows, _, _ = audit.audit_directories([self.input], allow_missing=True)
        self.assertEqual(rows[0]["OLS_missing_count"], 1)
        self.assertEqual(rows[0]["OLS_status"], "INCOMPLETE")
        self.assertIsNone(rows[0]["OLS_mean_mse"])

    def test_checksum_corruption(self):
        record = json.loads(self.paths[0].read_text())
        record["rows"][0]["mse"] = 999.
        self.paths[0].write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "Checksum"):
            audit.audit_directories([self.input])

    def test_failure_aggregation(self):
        record = json.loads(self.paths[0].read_text())
        record["rows"][0].update(status="failure", mse=None, error="LinAlgError: fixture")
        self.save_record(self.paths[0], record)
        rows = audit.export_report([self.input], self.root / "report")
        self.assertEqual(rows[0]["OLS_failure_count"], 1)
        self.assertEqual(rows[0]["OLS_success_count"], 2)
        self.assertIsNone(rows[0]["OLS_mean_mse"])
        self.assertIsNone(rows[0]["OLS_sample_sd_mse"])
        self.assertEqual(rows[0]["OLS_success_only_mean_mse"], 2.5)
        self.assertEqual(rows[0]["Naive_status"], "COMPLETE")
        self.assertIn("LinAlgError: fixture", (self.root / "report" / "RESULTS.md").read_text())

    def test_semantic_corruption_with_valid_checksum(self):
        original = json.loads(self.paths[0].read_text())
        for mutation in (lambda record: record.update(fingerprint="bad"),
                         lambda record: record.update(seed=0),
                         lambda record: record.update(repeat=9),
                         lambda record: record["config"].update(epsilon=2.),
                         lambda record: record["rows"].pop(),
                         lambda record: record["rows"][0].update(seed=0),
                         lambda record: record["rows"][0].update(n_train=7),
                         lambda record: record["rows"][0].update(n_test=1),
                         lambda record: record["rows"][0].update(status="unknown"),
                         lambda record: record["rows"][0].update(mse=-1)):
            with self.subTest(mutation=mutation):
                record = copy.deepcopy(original)
                mutation(record)
                self.save_record(self.paths[0], record)
                with self.assertRaises(ValueError):
                    audit.audit_directories([self.input])

    def test_source_corruption(self):
        self.protocol["sources"]["sha256"][str(audit.HERE / "mechanisms.py")] = "0" * 64
        self.save_protocol()
        with self.assertRaisesRegex(ValueError, "Source hash mismatch"):
            audit.audit_directories([self.input])

    def test_unexpected_and_duplicate_coverage(self):
        with self.assertRaisesRegex(ValueError, "Duplicate config"):
            audit.audit_directories([self.input, self.input])
        (self.input / "repeat-extra.json").write_bytes(self.paths[0].read_bytes())
        with self.assertRaisesRegex(ValueError, "Unexpected repeat"):
            audit.audit_directories([self.input])

    def test_single_success_sd_undefined(self):
        self.protocol["repeats"] = 1
        self.save_protocol()
        record = json.loads(self.paths[0].read_text())
        record["fingerprint"] = checksum(self.protocol)
        self.save_record(self.paths[0], record)
        for path in self.paths[1:]:
            path.unlink()
        rows, _, _ = audit.audit_directories([self.input])
        self.assertEqual(rows[0]["OLS_status"], "COMPLETE")
        self.assertIsNone(rows[0]["OLS_sample_sd_mse"])

    def test_designs_and_pair_corruption(self):
        from mechanisms import cyclic_five_design

        for points, pair_count in ((41, 820), (61, 1830)):
            blocks, _ = cyclic_five_design(points)
            self.assertIn(f"{pair_count} pairs", audit.check_blocks(blocks, points))
            corrupt = list(blocks)
            corrupt[0] = corrupt[1]
            with self.assertRaisesRegex(ValueError, "pair coverage"):
                audit.check_blocks(corrupt, points)

    def test_method_applicability(self):
        for dimension in (40, 60):
            names = audit.expected_methods({"dataset": "synthetic", "dimension": dimension})
            self.assertNotIn("PROBES-plain", names)
            self.assertNotIn("Ada-PROBES", names)
            self.assertIn("S-PROBES", names)
        self.assertEqual(audit.expected_methods({"dataset": "d6", "dimension": 40}), ["S-PROBES"])

    def test_combined_d6_export(self):
        directory = self.root / "d6"
        directory.mkdir()
        config = {"dataset": "d6", "dimension": 8, "epsilon": .5, "n_total": 11}
        protocol = copy.deepcopy(self.protocol)
        protocol.update(configs=[config], repeats=1)
        for name in ("probes_realworld_eval.py", "covtype.data.gz"):
            path = self.root / name
            path.write_text("fixture source, not a production dataset")
            protocol["sources"]["sha256"][str(path)] = audit.file_hash(path)
        (directory / "protocol.json").write_text(json.dumps(protocol))
        seed = (42 + 8 * 1000003 + 10007) % (2**32 - 1)
        method_seed = int.from_bytes(hashlib.sha256(f"{seed}:S-PROBES".encode()).digest()[:4], "little")
        record = {"fingerprint": checksum(protocol), "config": config, "repeat": 0, "seed": seed,
                  "rows": [{"method": "S-PROBES", "status": "success", "mse": 7.,
                            "seed": method_seed, "n_train": 8, "n_test": 3}]}
        self.save_record(directory / f"repeat-{checksum(config)[:16]}-0000.json", record)
        output = self.root / "combined"
        rows = audit.export_report([self.input, directory], output)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1]["SPROBES_mean_mse"], 7.)
        self.assertEqual(rows[1]["OLS_status"], "NA")
        text = (output / "RESULTS.md").read_text()
        self.assertIn("## SYNTHETIC", text)
        self.assertIn("## D6", text)
        self.assertIn("7000 +/- NA", text)

    def test_all_failed(self):
        for path in self.paths:
            record = json.loads(path.read_text())
            record["rows"][0].update(status="failure", mse=None, error="fixture failure")
            self.save_record(path, record)
        rows, failures, _ = audit.audit_directories([self.input])
        self.assertEqual(rows[0]["OLS_status"], "INCOMPLETE")
        self.assertEqual(rows[0]["OLS_failure_count"], 3)
        self.assertEqual(rows[0]["OLS_success_count"], 0)
        self.assertIsNone(rows[0]["OLS_success_only_mean_mse"])
        self.assertEqual(len(failures), 3)

    def test_json_duplicate_keys(self):
        self.paths[0].write_text('{"repeat": 0, "repeat": 1}')
        with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
            audit.audit_directories([self.input])

    def test_report_write_guards(self):
        with self.assertRaisesRegex(ValueError, "separate"):
            audit.export_report([self.input], self.input)
        output = self.root / "report"
        audit.export_report([self.input], output)
        with self.assertRaisesRegex(ValueError, "overwrite"):
            audit.export_report([self.input], output)


if __name__ == "__main__":
    unittest.main()