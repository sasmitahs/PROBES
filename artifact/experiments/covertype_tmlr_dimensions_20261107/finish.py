"""Execution provenance and final receipt; metadata drift is not science drift."""

import json
import os
import platform
import sys
from datetime import datetime, timezone

import study


def metadata():
    parent = study.ROOT.parent / 'probes_popets_revision_20261102'
    return {str(path): study.prepare.sha(path) for path in
            (parent / 'manuscript/main.tex', parent / 'manuscript/main.pdf', parent / 'REVISION_CHANGE_LEDGER.md')
            if path.exists()}


def main():
    directory = study.ROOT / 'execution'
    directory.mkdir(exist_ok=True)
    if sys.argv[1] == 'start':
        value = dict(started_utc=datetime.now(timezone.utc).isoformat(),
                     host=platform.node(), slurm_job=os.environ.get('SLURM_JOB_ID'),
                     metadata_only=metadata(), threads={key: os.environ.get(key) for key in
                     ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')})
        path = directory / 'provenance.json'
    else:
        protocol = study.registered()
        audit = json.loads((study.ROOT / 'audit.json').read_text())
        assert audit['status'] == 'passed' and audit['attempts'] == 1200
        assert audit['new_fits'] == 900 and audit['imported_fits'] == 300
        assert audit['protocol_digest'] == study.prepare.digest(protocol)
        assert len(audit['raw_hashes']) == 1200
        for raw, expected in audit['raw_hashes'].items():
            assert study.prepare.sha(raw) == expected
        files = ['protocol.json', 'preflight.json', 'cells.csv', 'audit.json', 'RESULTS.md',
                 'execution/runtime.json', 'execution/provenance.json']
        value = dict(status='completed_and_independently_verified',
                     completed_utc=datetime.now(timezone.utc).isoformat(),
                     slurm_job=os.environ.get('SLURM_JOB_ID'), attempts=1200,
                     new_fits=900, imported_fits=300, successes=audit['successes'], failures=audit['failures'],
                     hashes={filename: study.prepare.sha(study.ROOT / filename) for filename in files},
                     concurrent_metadata_only=metadata(), scientific_hashes_unchanged=True)
        path = study.ROOT / 'COMPLETION.json'
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write('\n')


if __name__ == '__main__':
    main()