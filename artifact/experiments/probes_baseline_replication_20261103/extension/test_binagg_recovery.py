"""Lightweight provenance and aggregation checks; never invoke BinAgg itself."""

import copy
import json

import pytest

import audit_binagg_recovery as auditor
import recover_binagg as recovery
from run_extension import digest


def test_recovery_rejects_outside_scope():
    for index, repeat in ((10, 0), (11, 100), (12, -1)):
        with pytest.raises(ValueError, match="restricted"):
            recovery.run(index, repeat)


def test_recovery_manifest_matches_registration():
    assert json.loads((recovery.OUTPUT / "protocol.json").read_text()) == recovery.manifest()


def test_failure_never_has_a_headline_mean():
    success = {"status": "success", "mse": 1., "coefficients": [1., 0.]}
    failure = {"status": "failure", "mse": None, "error": "ValueError: fixture"}
    auditor.check_outcome(success, "fixture")
    auditor.check_outcome(failure, "fixture")
    with pytest.raises(ValueError):
        auditor.check_outcome({"status": "success", "mse": float("nan"), "coefficients": [1.]}, "fixture")
    with pytest.raises(ValueError):
        auditor.check_outcome({"status": "failure", "mse": 1., "error": "fixture"}, "fixture")


def test_incomplete_recovery_cannot_export(tmp_path):
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(recovery.manifest()))
    with pytest.raises(ValueError, match="Incomplete recovery"):
        auditor.audit_recovery(tmp_path)
    assert auditor.audit_recovery(tmp_path, require_complete=False) == []