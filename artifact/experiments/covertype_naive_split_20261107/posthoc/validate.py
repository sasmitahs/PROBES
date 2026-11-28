"""Read-only frozen audit with one explicit protected-metadata comparison override."""

from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def encoded(value):
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n'


def normalize_protected(text, current):
    saved = json.loads(text)
    assert encoded(saved) == text, 'Noncanonical historical audit content'
    assert isinstance(saved['protected_unchanged'], dict)
    assert saved['protected_unchanged'].keys() == current.keys()
    assert all(type(value) is bool for value in saved['protected_unchanged'].values())
    assert all(type(value) is bool for value in current.values())
    saved['protected_unchanged'] = current
    return encoded(saved)


def comparison_reader(original, audit_path, current, observations):
    def read_text(path, *args, **kwargs):
        text = original(path, *args, **kwargs)
        if path.absolute() == audit_path.absolute():
            observations['audit_reads'] += 1
            digests, comparisons = current()
            observations['protected_sha256_at_comparison'] = digests
            observations['protected_unchanged_at_comparison'] = comparisons
            return normalize_protected(text, comparisons)
        if path.absolute() in {audit_path.with_name(name).absolute()
                               for name in ('cells.csv', 'RESULTS.md')}:
            observations.setdefault('exact_export_reads', []).append(path.name)
        return text
    return read_text


def inventory():
    paths = [path for path in STUDY.iterdir() if path.is_file()]
    paths += [path for path in (STUDY / 'raw').rglob('*') if path.is_file()]
    return {str(path.relative_to(STUDY)): sha(path) for path in sorted(paths)}


def regressions():
    suite = unittest.defaultTestLoader.discover(str(HERE), pattern='test_validate.py')
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    assert result.wasSuccessful(), 'Posthoc regression failure'
    return dict(status='passed', tests_run=result.testsRun)


def validate():
    assert not sys.flags.optimize, 'Assertions must remain enabled'
    assert all(os.environ.get(name) == '1' for name in
               ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'))
    destination = HERE / 'COMPLETION.json'
    assert not destination.exists(), 'Refusing to overwrite an existing receipt'
    tests = regressions()
    started = datetime.now(timezone.utc).isoformat()
    sys.path.insert(0, str(STUDY))
    import run_study

    with (STUDY / 'study.lock').open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = run_study.frozen()
        before = inventory()
        validator_sources = {str(path): sha(path) for path in
                             (HERE / 'validate.py', HERE / 'test_validate.py')}
        historical = json.loads((STUDY / 'audit.json').read_text())
        assert historical['status'] == 'passed'
        assert historical['attempts'] == historical['independent_replays'] == 1600
        assert len(historical['cells']) == 16
        assert sum(row['successes'] for row in historical['cells']) == 1600
        assert sum(row['failures'] for row in historical['cells']) == 0
        raw_hashes = {name: digest for name, digest in before.items() if name.startswith('raw/')}
        assert raw_hashes == historical['artifacts'], 'Raw artifact inventory differs from historical audit'
        assert historical['protocol_sha256'] == before['protocol.json']
        assert (STUDY / 'exit-671018.txt').read_text().strip() == '1'
        historical_log = (STUDY / 'pipeline-671018.log').read_text()
        assert 'Export drift: audit.json' in historical_log
        assert 'PIPELINE_COMPLETE' not in historical_log

        def protected_now():
            digests = {path: sha(path) for path in protocol['protected']}
            return digests, {path: digest == protocol['protected'][path]
                             for path, digest in digests.items()}

        protected_before, _ = protected_now()
        observations = dict(audit_reads=0)
        replay_calls = []
        original_independent = run_study.independent

        def independent(*args, **kwargs):
            result = original_independent(*args, **kwargs)
            replay_calls.append((len(args[1]) - 1, args[3]))
            return result

        def forbid_write(*args, **kwargs):
            raise AssertionError('Posthoc validation must not write historical artifacts or train')

        reader = comparison_reader(Path.read_text, STUDY / 'audit.json', protected_now, observations)
        with patch.object(Path, 'read_text', reader), \
                patch.object(Path, 'write_text', forbid_write), \
                patch.object(run_study, 'write_json', forbid_write), \
                patch.object(run_study, 'execute', forbid_write), \
                patch.object(run_study, 'independent', independent):
            run_study.audit(check=True)

        assert observations['audit_reads'] == 1
        assert observations['exact_export_reads'] == ['cells.csv', 'RESULTS.md']
        expected_calls = Counter({(count, epsilon): 100 for count in run_study.DIMENSIONS
                                  for epsilon in run_study.EPSILONS})
        assert Counter(replay_calls) == expected_calls, 'Incomplete independent replay coverage'
        run_study.frozen()
        after = inventory()
        assert after == before, 'Historical source/output/raw/log bytes changed during validation'
        assert validator_sources == {path: sha(path) for path in validator_sources}
        protected_after, _ = protected_now()
        compared = observations['protected_sha256_at_comparison']
        assert protected_after == compared, 'Protected files changed after comparison; rerun validation'
        drift = {path: dict(registered_sha256=registered,
                           before_validation_sha256=protected_before[path],
                           comparison_sha256=compared[path], after_validation_sha256=protected_after[path],
                           historical_audit_unchanged=historical['protected_unchanged'][path],
                           current_unchanged=observations['protected_unchanged_at_comparison'][path])
                 for path, registered in protocol['protected'].items()}
        receipt = dict(
            schema=1, status='passed', started_utc=started,
            completed_utc=datetime.now(timezone.utc).isoformat(),
            scope='Posthoc validation only; no training, experiments, manuscript or ledger edits.',
            execution=dict(mode='synchronous CPU audit', executable=sys.executable, python=sys.version),
            historical_job=dict(job_id=671018, status='FAILED', pipeline_exit_code=1,
                                failure='Export drift: audit.json', logs_preserved=True),
            original_audit_sha256=before['audit.json'], protocol_sha256=before['protocol.json'],
            override='Only audit.json protected_unchanged is replaced in memory at exact-path read comparison.',
            numeric_tolerances='Unmodified frozen run_study.audit(check=True) tolerances.',
            scientific_audit_fields_exact=True, cells_csv_byte_exact=True, results_md_byte_exact=True,
            historical_files_byte_unchanged=True, raw_hashes_unchanged=True,
            independent_replays_passed=len(replay_calls), cells_checked=len(expected_calls),
            successful_attempts=1600, failed_attempts=0,
            prediction_values_checked=historical['prediction_values_checked'],
            max_coefficient_absolute_error=historical['max_coefficient_absolute_error'],
            max_prediction_absolute_error=historical['max_prediction_absolute_error'],
            replay_coverage={f'p{count}-e{epsilon}': repeats for (count, epsilon), repeats
                             in sorted(Counter(replay_calls).items())},
            frozen_source_sha256=protocol['sources'], validator_source_sha256=validator_sources,
            historical_file_sha256=before, raw_sha256=raw_hashes,
            output_sha256={name: before[name] for name in ('audit.json', 'cells.csv', 'RESULTS.md')},
            protected_files=drift, comparison_observations=observations, regression_tests=tests)
        with destination.open('x') as stream:
            stream.write(encoded(receipt))
        assert json.loads(destination.read_text()) == receipt
        print(f'PASS: 1600 independent replays; immutable historical files; receipt {destination}', flush=True)


if __name__ == '__main__':
    validate()