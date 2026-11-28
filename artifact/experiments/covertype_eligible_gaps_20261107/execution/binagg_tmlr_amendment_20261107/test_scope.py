import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import scope


class SelectedScopeTests(unittest.TestCase):
    def test_exact_non_binagg_configuration_set(self):
        self.assertEqual(len(scope.configurations()), 20)
        self.assertEqual(len(scope.selected_paths()), 2000)
        self.assertTrue(all(method != scope.EXCLUDED for _, _, method in scope.configurations()))
        self.assertEqual(sum(method == "Ada-PROBES" for _, _, method in scope.configurations()), 2)

    def test_binagg_is_rejected_before_fit(self):
        with patch.object(scope, "ORIGINAL_FIT") as implementation:
            with self.assertRaisesRegex(ValueError, "execution and replay are prohibited"):
                scope.guarded_fit(8, 10, 0, scope.EXCLUDED, None, None)
            implementation.assert_not_called()

    def test_scope_restores_original_functions(self):
        before = scope.study.methods, scope.study.fit
        with scope.selected_scope():
            self.assertNotIn(scope.EXCLUDED, scope.study.methods(8))
            self.assertIs(scope.study.fit, scope.guarded_fit)
        self.assertEqual((scope.study.methods, scope.study.fit), before)

    def test_worker_keeps_saved_attempt_and_never_calls_binagg(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "raw").mkdir()
            (root / "protocol.json").write_text("{}\n")
            protocol_digest = hashlib.sha256((root / "protocol.json").read_bytes()).hexdigest()
            existing = root / "raw/p8-e1-Ada-PROBES-r000.json"
            existing.write_text(json.dumps(dict(protocol_sha256=protocol_digest,
                                record={"seed": scope.study.seed_for(8, 1, 0, "Ada-PROBES")})))
            old_bytes = existing.read_bytes()
            data = np.ones((2, 9)), np.ones(2), np.ones((2, 9)), np.ones(2), {}
            def result(count, epsilon, repeat, method, data, moments):
                return {"seed": scope.study.seed_for(count, epsilon, repeat, method),
                        "status": "success", "seconds": 0.}, np.array([]), np.ones(2)
            with patch.object(scope.study, "HERE", root), patch.object(scope.study, "frozen"), \
                 patch.object(scope.study, "prepared", return_value=data), \
                 patch.object(scope, "ORIGINAL_FIT", side_effect=result) as implementation, \
                 patch("builtins.print"), scope.selected_scope():
                scope.study.execute(0)
            self.assertEqual(existing.read_bytes(), old_bytes)
            self.assertEqual(implementation.call_count, 179)
            self.assertEqual(len(list((root / "raw").glob("*.json"))), 180)
            self.assertTrue(all(call.args[3] != scope.EXCLUDED for call in implementation.call_args_list))


if __name__ == "__main__":
    unittest.main()