"""Resume and verify only non-BinAgg attempts under the latest user scope."""

import argparse
from contextlib import contextmanager
import csv
import io
import json
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
STUDY_ROOT = HERE.parents[1]
sys.path.insert(0, str(STUDY_ROOT))
sys.path.insert(0, str(STUDY_ROOT / "posthoc"))
import study
import algebra_audit
import validate_records

EXCLUDED = "BinAgg-supplied"
ORIGINAL_METHODS = study.methods
ORIGINAL_FIT = study.fit


def methods(count):
    return tuple(method for method in ORIGINAL_METHODS(count) if method != EXCLUDED)


def configurations():
    return [(count, epsilon, method) for count in study.DIMENSIONS
            for epsilon in study.EPSILONS for method in methods(count)]


def guarded_fit(count, epsilon, repeat, method, data, moments):
    if method not in methods(count):
        raise ValueError("BinAgg is source-import-only; execution and replay are prohibited")
    return ORIGINAL_FIT(count, epsilon, repeat, method, data, moments)


@contextmanager
def selected_scope():
    with patch.object(study, "methods", methods), patch.object(study, "fit", guarded_fit):
        yield


def selected_paths():
    return [study.record_path(count, epsilon, repeat, method)
            for count, epsilon, method in configurations() for repeat in range(study.REPEATS)]


def write_once(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert path.read_bytes() == content, f"Artifact drift: {path}"
    else:
        with path.open("xb") as stream:
            stream.write(content)


def write_json(path, value):
    write_once(path, (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())


def register():
    study.frozen()
    raw = {str(path.relative_to(STUDY_ROOT)): study.sha(path)
           for path in sorted((STUDY_ROOT / "raw").glob("*.json"))}
    missing = [str(path.relative_to(STUDY_ROOT)) for path in selected_paths() if not path.exists()]
    inputs = [HERE / name for name in ("scope.py", "test_scope.py", "pipeline.sh", "run.sbatch", "README.md")]
    inputs.extend((Path(validate_records.__file__), Path(algebra_audit.__file__)))
    assert len(configurations()) == 20 and len(selected_paths()) == 2000
    assert len(raw) == 2453 and len(missing) == 118, "Unexpected cancellation snapshot"
    value = dict(status="registered", original_protocol_sha256=study.sha(STUDY_ROOT / "protocol.json"),
                 instruction="Use TMLR BinAgg results; no further BinAgg execution or replay",
                 cancelled_jobs={"678157": "CANCELLED at 2026-11-07T10:18:26",
                                 "679115": "CANCELLED before start at 2026-11-07T10:18:01"},
                 selected_configurations=[dict(p=count, epsilon=epsilon, method=method)
                                          for count, epsilon, method in configurations()],
                 selected_fixed_attempts=2000, existing_selected_attempts=1882,
                 planned_new_attempts=118, excluded_existing_binagg_attempts=571,
                 all_existing_raw_hashes=raw, missing_selected_paths=missing,
                 source_hashes={str(path): study.sha(path) for path in inputs},
                 binagg_import="TMLR tab:covertype_ntrain, 100k, epsilon10, p8/15/20; epsilon1 absent")
    write_json(HERE / "amendment.json", value)
    print("REGISTERED: 20 non-BinAgg settings; 1882 preserved attempts and 118 missing attempts")


def frozen():
    study.frozen()
    value = json.loads((HERE / "amendment.json").read_text())
    assert value["original_protocol_sha256"] == study.sha(STUDY_ROOT / "protocol.json")
    for name, digest in value["source_hashes"].items():
        assert study.sha(Path(name)) == digest, f"Amendment input changed: {name}"
    for name, digest in value["all_existing_raw_hashes"].items():
        assert study.sha(STUDY_ROOT / name) == digest, f"Existing outcome changed: {name}"
    allowed = set(value["all_existing_raw_hashes"]) | set(value["missing_selected_paths"])
    assert {str(path.relative_to(STUDY_ROOT)) for path in (STUDY_ROOT / "raw").glob("*.json")} <= allowed
    assert len(configurations()) == 20 and len(selected_paths()) == 2000
    return value


def run(worker):
    frozen()
    with selected_scope():
        study.execute(worker)
    frozen()


def collect():
    frozen()
    rows = []
    hashes = {}
    protocol_digest = study.sha(STUDY_ROOT / "protocol.json")
    for count, epsilon, method in configurations():
        records = []
        for repeat in range(study.REPEATS):
            path = study.record_path(count, epsilon, repeat, method)
            saved = json.loads(path.read_text())
            record = saved["record"]
            assert saved["protocol_sha256"] == protocol_digest
            assert (record["p"], record["epsilon"], record["method"], record["repeat"]) == (count, epsilon, method, repeat)
            assert record["seed"] == study.seed_for(count, epsilon, repeat, method)
            records.append(record)
            hashes[str(path.relative_to(STUDY_ROOT))] = study.sha(path)
        rows.append(dict(p=count, epsilon=epsilon, method=method, **study.summarize(records)))
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=("p", "epsilon", "method", "attempts", "successes", "failures",
                                               "mean_rmse", "root_mean_mse", "failure_errors"), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write_once(HERE / "cells.csv", output.getvalue().encode())
    value = dict(status="passed", selected_fixed_attempts=2000, cells=rows,
                 successes=sum(row["successes"] for row in rows), failures=sum(row["failures"] for row in rows),
                 original_protocol_sha256=protocol_digest, amendment_sha256=study.sha(HERE / "amendment.json"),
                 raw_hashes=hashes)
    write_json(HERE / "collection.json", value)
    print(f"PASS: 2000 selected attempts; {value['successes']} successes, {value['failures']} failures")


def audit(worker):
    frozen()
    directory = HERE / "audits"
    directory.mkdir(exist_ok=True)
    with selected_scope(), patch.object(validate_records, "HERE", directory):
        validate_records.audit(worker)
    frozen()


def algebra():
    frozen()
    with selected_scope(), patch.object(algebra_audit, "HERE", HERE):
        algebra_audit.audit()
    frozen()


def finalize():
    amendment = frozen()
    collect()
    audits = [json.loads((HERE / f"audits/records-worker-{worker}.json").read_text())
              for worker in range(study.WORKERS)]
    assert all(item["status"] == "passed" for item in audits)
    assert sum(item["checked"] for item in audits) == 2000
    assert all(item["protocol_sha256"] == amendment["original_protocol_sha256"] for item in audits)
    assert all(item["audit_source_sha256"] == study.sha(Path(validate_records.__file__)) for item in audits)
    algebra_receipt = json.loads((HERE / "algebra_verification.json").read_text())
    assert algebra_receipt["status"] == "passed" and algebra_receipt["independent_algebra_checks"] == 800
    assert algebra_receipt["protocol_sha256"] == amendment["original_protocol_sha256"]
    assert algebra_receipt["source_sha256"] == study.sha(Path(algebra_audit.__file__))
    collection = json.loads((HERE / "collection.json").read_text())
    names = ["cells.csv", "collection.json", "algebra_verification.json"]
    names.extend(f"audits/records-worker-{worker}.json" for worker in range(study.WORKERS))
    value = dict(status="completed", selected_fixed_attempts=2000, new_fixed_fits=118,
                 reused_fixed_fits=1882, excluded_existing_binagg_attempts=571, new_binagg_fits=0,
                 successes=collection["successes"], failures=collection["failures"],
                 exact_numerical_replays=sum(item["exact_numerical_replays"] for item in audits),
                 independent_metric_checks=sum(item["independent_metric_checks"] for item in audits),
                 timeout_record_checks=sum(item["timeout_record_checks"] for item in audits),
                 independent_naive_solves=sum(item["independent_naive_solves"] for item in audits),
                 independent_algebra_checks=800, original_protocol_sha256=amendment["original_protocol_sha256"],
                 amendment_sha256=study.sha(HERE / "amendment.json"),
                 artifact_hashes={name: study.sha(HERE / name) for name in names})
    assert value["exact_numerical_replays"] + value["timeout_record_checks"] == 2000
    assert value["independent_metric_checks"] == value["successes"]
    write_json(HERE / "COMPLETION.json", value)
    print("COMPLETED: selected non-BinAgg records, numerical replay, independent algebra and exports")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "run", "collect", "audit", "algebra", "finalize", "check"))
    parser.add_argument("--worker", type=int)
    arguments = parser.parse_args()
    if arguments.action in ("run", "audit"):
        assert arguments.worker in range(study.WORKERS)
        globals()[arguments.action](arguments.worker)
    elif arguments.action == "check":
        frozen()
        print("PASS: original scientific inputs, amendment and preserved outcomes")
    else:
        globals()[arguments.action]()


if __name__ == "__main__":
    main()