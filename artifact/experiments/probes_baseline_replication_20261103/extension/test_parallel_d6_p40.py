"""Scheduling adapter checks; no changes to scientific evaluation."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import parallel_d6_p40 as adapter


class ParallelTests(unittest.TestCase):
    def invoke(self, repeat, worker):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "protocol.json").write_text(json.dumps({"fixed": True}))
            with patch.object(adapter.frozen, "OUTPUT", output), patch.object(
                    adapter.frozen, "manifest", return_value={"fixed": True}), patch.object(
                    adapter.frozen, "run_worker", side_effect=worker):
                return adapter.run_repeat(repeat)

    def test_exactly_one_repeat_preserves_worker_validation_range(self):
        def worker(worker_id):
            self.assertEqual(worker_id, 2)
            self.assertEqual(list(adapter.frozen.range(5)), list(range(5)))
            self.assertEqual(list(adapter.frozen.range(worker_id, 100, 5)), [97])
        self.assertEqual(self.invoke(97, worker), "finished")
        self.assertNotIn("range", adapter.frozen.__dict__)

    def test_busy_repeat_is_not_recomputed(self):
        def worker(worker_id):
            raise RuntimeError("Another runner holds this output lock")
        self.assertEqual(self.invoke(12, worker), "owned")
        self.assertNotIn("range", adapter.frozen.__dict__)

    def test_unrelated_errors_propagate(self):
        def worker(worker_id):
            raise RuntimeError("bad source")
        with self.assertRaisesRegex(RuntimeError, "bad source"):
            self.invoke(12, worker)
        self.assertNotIn("range", adapter.frozen.__dict__)

    def test_invalid_repeat_rejected(self):
        for repeat in (-1, 100):
            with self.assertRaises(ValueError):
                adapter.run_repeat(repeat)


if __name__ == "__main__":
    unittest.main()