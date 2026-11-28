"""Fabricated, preaudited rows only; never run production mechanisms."""

import copy
import csv
import importlib.metadata
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import audit_extension as audit
import export_consolidated as exporter
from export_consolidated import (D6_DIMENSIONS, D6_EPSILONS, SYNTHETIC_DIMENSIONS,
                                 consolidate, summarize_recovered)
from run_extension import method_seed


class RecoveredSummariesTests(unittest.TestCase):
    def setUp(self):
        self.configs = {dimension: {"dataset": "synthetic", "dimension": dimension,
                                    "epsilon": 1., "n_total": 10000 * dimension}
                        for dimension in (40, 60)}
        self.records = [
            (config, repeat,
             [{"method": method, "status": "success", "mse": float(repeat + 1),
               "coefficients": [1.]}
              for method in audit.expected_methods(config)])
            for config in self.configs.values() for repeat in range(3)
        ]

    def test_complete_recovery_method_aggregation(self):
        summaries = summarize_recovered(self.records, self.configs, repeats=3)
        self.assertEqual(summaries[40]["Binagg_mean_mse"], 2.)
        self.assertEqual(summaries[60]["Binagg_sample_sd_mse"], 1.)
        self.assertEqual(summaries[40]["Binagg_success_count"], 3)
        self.assertEqual(summaries[40]["PROBESplain_status"], "NA")

    def test_failed_recovery_is_not_averaged(self):
        records = copy.deepcopy(self.records)
        rows = records[0][2]
        rows[-1] = {"method": "BinAgg-supplied", "status": "failure", "mse": None,
                    "error": "RuntimeError: fixture recovery failed"}
        summary = summarize_recovered(records, self.configs, repeats=3)[40]
        self.assertEqual(summary["Binagg_failure_count"], 1)
        self.assertEqual(summary["Binagg_status"], "INCOMPLETE")
        self.assertIsNone(summary["Binagg_mean_mse"])

    def test_missing_or_duplicate_recovery_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Missing recovery repeats"):
            summarize_recovered(self.records[:-1], self.configs, repeats=3)
        with self.assertRaisesRegex(ValueError, "Duplicate recovery repeat"):
            summarize_recovered(self.records + [self.records[-1]], self.configs, repeats=3)


class ConsolidationTests(unittest.TestCase):
    def setUp(self):
        configs = ([{"dataset": "synthetic", "dimension": dimension, "epsilon": 1,
                    "n_total": 10000 * dimension} for dimension in SYNTHETIC_DIMENSIONS] +
                   [{"dataset": "d6", "dimension": dimension, "epsilon": epsilon,
                     "n_total": 581012} for dimension in D6_DIMENSIONS for epsilon in D6_EPSILONS])
        self.original = []
        for config in configs:
            summary = {**config, "mode": "production", "expected_repeats": 100,
                       "present_repeats": 100, "missing_repeats": 0,
                       "protocol_sha256": "s" * 64 if config["dataset"] == "synthetic" else "d" * 64}
            for label, method in audit.METHODS.items():
                applicable = method in audit.expected_methods(config)
                for field, value in (("status", "COMPLETE" if applicable else "NA"),
                                     ("success_count", 100 if applicable else 0),
                                     ("failure_count", 0), ("missing_count", 0),
                                     ("mean_mse", 99. if applicable else None),
                                     ("sample_sd_mse", 1. if applicable else None)):
                    summary[f"{label}_{field}"] = value
            self.original.append(summary)
        self.recovered = [(config, repeat,
                           [{"method": method, "status": "success", "mse": float(repeat + 1),
                             "coefficients": [1.]}
                            for method in audit.expected_methods(config)])
                          for config in configs if config["dataset"] == "synthetic" and
                          config["dimension"] in (40, 60) for repeat in range(100)]
        self.manifest = {"parent_sha256": "s" * 64, "method": "BinAgg-supplied",
                         "dimensions": [40, 60], "repeats": 100, "method_timeout": None}

    def test_timeout_rows_are_replaced_without_double_counting(self):
        for summary in self.original:
            if summary["dataset"] == "synthetic" and summary["dimension"] in (40, 60):
                summary.update(present_repeats=40, missing_repeats=60,
                               Binagg_status="INCOMPLETE", Binagg_success_count=0,
                               Binagg_failure_count=40, Binagg_missing_count=60,
                               Binagg_mean_mse=None, Binagg_sample_sd_mse=None)
        rows = consolidate(self.original, self.recovered, self.manifest)
        p40 = [row for row in rows if row["dataset"] == "synthetic" and row["dimension"] == 40]
        self.assertEqual(len(p40), len(audit.METHODS))
        for method in ("OLS", "S-PROBES", "BinAgg-supplied"):
            row = next(row for row in p40 if row["method"] == method)
            self.assertEqual((row["success_count"], row["failure_count"], row["missing_count"]),
                             (100, 0, 0))
            self.assertEqual(row["mean_mse_x1000"], 50500.)
            self.assertEqual(row["original_present_repeats"], 40)
            self.assertEqual(row["recovery_manifest_sha256"], audit.digest(self.manifest))
        p12 = [row for row in rows if row["dataset"] == "synthetic" and row["dimension"] == 12]
        self.assertEqual({row["method"] for row in p12}, set(audit.METHODS.values()))
        self.assertEqual(next(row for row in p12 if row["method"] == "PROBES-plain")["status"],
                         "COMPLETE")
        self.assertEqual(next(row for row in p12 if row["method"] == "Naive-equal-budget")["source"],
                         "original production auditor")
        self.assertTrue(all(not row["recovery_manifest_sha256"] for row in p12))
        d6 = [row for row in rows if row["dataset"] == "d6"]
        self.assertEqual(len(d6), 12)
        self.assertEqual({row["method"] for row in d6}, {"S-PROBES"})
        self.assertEqual({row["epsilon"] for row in d6}, {.5, 1, 10})

    def test_recovery_failure_and_original_failure_hide_headline(self):
        self.recovered[0][2][-1] = {"method": "BinAgg-supplied", "status": "failure", "mse": None,
                                   "error": "RuntimeError: uncapped recovery failed"}
        original_p12 = next(row for row in self.original if row["dataset"] == "synthetic" and
                            row["dimension"] == 12)
        original_p12.update(Naive_status="INCOMPLETE", Naive_success_count=99,
                            Naive_failure_count=1, Naive_mean_mse=None, Naive_sample_sd_mse=None)
        rows = consolidate(self.original, self.recovered, self.manifest)
        for dimension, method in ((40, "BinAgg-supplied"), (12, "Naive-equal-budget")):
            row = next(row for row in rows if row["dataset"] == "synthetic" and
                       row["dimension"] == dimension and row["method"] == method)
            self.assertEqual(row["status"], "INCOMPLETE")
            self.assertEqual(row["failure_count"], 1)
            self.assertIsNone(row["mean_mse_x1000"])

    def test_missing_original_or_recovered_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Missing production configs"):
            consolidate(self.original[:-1], self.recovered, self.manifest)
        self.original[0]["present_repeats"] = 99
        with self.assertRaisesRegex(ValueError, "Missing original repeats"):
            consolidate(self.original, self.recovered, self.manifest)
        self.original[0]["present_repeats"] = 100
        with self.assertRaisesRegex(ValueError, "Missing recovery repeats"):
            consolidate(self.original, self.recovered[:-1], self.manifest)

    def test_recovery_protocol_fingerprint_must_match(self):
        self.manifest["parent_sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "Recovery protocol"):
            consolidate(self.original, self.recovered, self.manifest)

    def test_export_tables_and_current_failures_without_production_audit(self):
        with tempfile.TemporaryDirectory() as temporary:
            report = Path(temporary) / "fresh-report"
            config = self.recovered[0][0]
            timeout = {"file": str(exporter.SYNTHETIC /
                                    f"repeat-{audit.digest(config)[:16]}-0000.json"),
                       "method": "BinAgg-supplied", "error": "TimeoutError: old fixture"}
            self.recovered[0][2][-1] = {"method": "BinAgg-supplied", "status": "failure",
                                       "mse": None, "error": "RuntimeError: recovery fixture"}
            with mock.patch.object(exporter.audit, "audit_directories",
                                   return_value=(self.original, [timeout], ["S41 fixture", "S61 fixture"])) as original_audit, \
                 mock.patch.object(exporter.recovery_audit, "audit_recovery",
                                   return_value=self.recovered) as recovered_audit, \
                 mock.patch.object(exporter.recovery_audit, "manifest", return_value=self.manifest):
                rows = exporter.export_report(report)
                original_audit.assert_called_once_with([exporter.SYNTHETIC, exporter.D6],
                                                       allow_missing=True)
                recovered_audit.assert_called_once_with(exporter.OUTPUT, require_complete=True)
            self.assertEqual(len(rows), len(SYNTHETIC_DIMENSIONS) * len(audit.METHODS) + 12)
            with (report / "summary.csv").open(newline="") as stream:
                saved = list(csv.DictReader(stream))
            self.assertEqual(len(saved), len(rows))
            self.assertEqual(next(row for row in saved if row["dimension"] == "40" and
                                  row["dataset"] == "synthetic" and
                                  row["method"] == "BinAgg-supplied")["mean_mse_x1000"], "")
            text = (report / "RESULTS.md").read_text()
            self.assertEqual(text.count("| 40 | 400000 |"), 1)
            self.assertEqual(text.count("| 12 | 120000 |"), 1)
            self.assertEqual(text.count("| 40 | 10 | 581012 |"), 1)
            self.assertIn("RuntimeError: recovery fixture", text)
            self.assertNotIn("TimeoutError: old fixture", text)
            self.assertIn("INCOMPLETE (success=99, failed=1, missing=0)", text)
            self.assertIn("S41 fixture; S61 fixture", text)

    def test_no_overwrite_and_no_export_with_missing_repeats(self):
        with tempfile.TemporaryDirectory() as temporary:
            report = Path(temporary) / "report"
            report.mkdir()
            (report / "RESULTS.md").write_text("leave this unchanged")
            with mock.patch.object(exporter.audit, "audit_directories") as original_audit:
                with self.assertRaisesRegex(ValueError, "already exists"):
                    exporter.export_report(report)
                original_audit.assert_not_called()
            self.assertEqual((report / "RESULTS.md").read_text(), "leave this unchanged")
            missing_report = Path(temporary) / "missing-report"
            with mock.patch.object(exporter.audit, "audit_directories",
                                   return_value=(self.original, [], [])), \
                 mock.patch.object(exporter.recovery_audit, "audit_recovery",
                                   return_value=self.recovered[:-1]), \
                 mock.patch.object(exporter.recovery_audit, "manifest", return_value=self.manifest):
                with self.assertRaisesRegex(ValueError, "Missing recovery repeats"):
                    exporter.export_report(missing_report)
            self.assertFalse(missing_report.exists())
            with self.assertRaisesRegex(ValueError, "separate from input"):
                exporter.export_report(exporter.SYNTHETIC / "fresh-report")


class IndependentlyAuditedFixtureTests(unittest.TestCase):
    def test_original_timeout_is_linked_and_replaced_by_verified_recovery(self):
        with tempfile.TemporaryDirectory() as temporary:
            synthetic = Path(temporary) / "synthetic"
            recovery = Path(temporary) / "recovery"
            synthetic.mkdir()
            recovery.mkdir()
            configs = [{"dataset": "synthetic", "dimension": dimension, "epsilon": 1.,
                        "n_total": 10000 * dimension} for dimension in (40, 60)]
            sources = {"sha256": {str(path): audit.file_hash(path)
                                  for path in audit.required_sources()},
                       "python": "fixture", "executable": "fixture",
                       "versions": {name: importlib.metadata.version(name) for name in
                                    ("numpy", "scipy", "scikit-learn", "pandas", "diffprivlib", "binagg")}}
            protocol = {"schema": 1, "mode": "production", "configs": configs,
                        "repeats": 100, "sources": sources}
            manifest = {"schema": 1, "parent_sha256": audit.digest(protocol),
                        "worker_sha256": "fixture", "method": "BinAgg-supplied",
                        "dimensions": [40, 60], "repeats": 100, "method_timeout": None}
            (synthetic / "protocol.json").write_text(json.dumps(protocol))
            (recovery / "protocol.json").write_text(json.dumps(manifest))

            def save(path, record):
                record["record_sha256"] = audit.digest(record)
                path.write_text(json.dumps(record))

            for config in configs:
                dimension = config["dimension"]
                for repeat in range(100):
                    seed = (42 + dimension * 1000003 + 10000 * 10007 + repeat * 97) % (2**32 - 1)
                    rows = [{"method": method, "seed": method_seed(seed, method),
                             "n_train": config["n_total"] * 4 // 5,
                             "n_test": config["n_total"] // 5, "status": "success",
                             "mse": float(repeat + 1), "coefficients": [1.]}
                            for method in audit.expected_methods(config)]
                    old_path = synthetic / f"repeat-{audit.digest(config)[:16]}-{repeat:04d}.json"
                    if repeat == 0:
                        rows[-1] = {"method": "BinAgg-supplied",
                                    "seed": method_seed(seed, "BinAgg-supplied"),
                                    "n_train": config["n_total"] * 4 // 5,
                                    "n_test": config["n_total"] // 5,
                                    "status": "failure", "mse": None,
                                    "error": "TimeoutError: original fixture"}
                        save(old_path, {"fingerprint": audit.digest(protocol), "config": config,
                                        "repeat": repeat, "seed": seed, "rows": rows})
                    outcome = ({"status": "failure", "mse": None,
                                "error": "RuntimeError: uncapped fixture"}
                               if dimension == 40 and repeat == 0 else
                               {"status": "success", "mse": float(repeat + 1),
                                "coefficients": [1.]})
                    record = {"manifest_sha256": audit.digest(manifest), "config": config,
                              "repeat": repeat, "cell_seed": seed,
                              "seed": method_seed(seed, "BinAgg-supplied"),
                              "n_train": config["n_total"] * 4 // 5,
                              "n_test": config["n_total"] // 5,
                              "original_path": str(old_path) if repeat == 0 else None,
                              "original_sha256": audit.file_hash(old_path) if repeat == 0 else None,
                              "other_rows": None if repeat == 0 else rows[:-1],
                              "seconds": .01, **outcome}
                    save(recovery / f"binagg-p{dimension}-{repeat:04d}.json", record)

            with mock.patch.object(exporter.recovery_audit, "manifest", return_value=manifest), \
                 mock.patch.object(exporter.recovery_audit, "shard_config",
                                   side_effect=lambda index: (synthetic, protocol, configs[index - 11])):
                original, failures, designs = audit.audit_directories([synthetic], allow_missing=True)
                self.assertEqual(len(failures), 2)
                self.assertEqual(len(designs), 2)
                verified = exporter.recovery_audit.audit_recovery(recovery)
                result = summarize_recovered(verified, {item["dimension"]: item for item in configs})
                self.assertEqual(result[40]["Binagg_failure_count"], 1)
                self.assertIsNone(result[40]["Binagg_mean_mse"])
                self.assertEqual(result[60]["Binagg_failure_count"], 0)
                self.assertEqual(result[60]["Binagg_mean_mse"], 50.5)
                self.assertEqual(original[0]["Binagg_failure_count"], 1)

                damaged_path = recovery / "binagg-p40-0000.json"
                damaged = json.loads(damaged_path.read_text())
                damaged.pop("record_sha256")
                damaged["original_sha256"] = "0" * 64
                save(damaged_path, damaged)
                with self.assertRaisesRegex(ValueError, "Original timeout provenance mismatch"):
                    exporter.recovery_audit.audit_recovery(recovery)


if __name__ == "__main__":
    unittest.main()