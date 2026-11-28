"""Check real p6/p24 data shapes and Chen replay before production."""

import hashlib
import json
from pathlib import Path
import time

import numpy as np

import run

verify = run.data.load_module('chen_sprobes_preflight_verifier', run.ROOT / 'verify.py')


def check_ols_reference(benchmark, ols, reference):
    if reference is not None and benchmark != 'iid':
        np.testing.assert_allclose(ols, reference, rtol=1e-9, atol=1e-10)


def main():
    frozen = run.registered()
    references = {(row['benchmark'], row['p'], row['epsilon'], row['method']): row['rmse']
                  for row in verify.prior_baselines()}
    checked = []
    for benchmark, epsilons in run.EPSILONS.items():
        epsilon = epsilons[0]
        for count in (6, 24):
            cell = (benchmark, count, epsilon)
            prepared_data, data_hash, ols = run.inputs(cell, 0)
            reference = references.get((*cell, 'OLS'))
            check_ols_reference(benchmark, ols, reference)
            for constant in run.CONSTANTS:
                case = (*cell, constant)
                config = frozen['settings'][run.case_name(case)]
                started = time.monotonic()
                outcome = run.ENGINE.fit(prepared_data[0], prepared_data[1], run.seed(cell, 0), config)
                compact = run.compact(outcome, prepared_data)
                verify.verify_outcome(prepared_data, config, run.seed(cell, 0), compact)
                if cell == ('d6_archived', 6, 10):
                    verify.verify_outcome(prepared_data, config, run.seed(cell, 0),
                                          run.prior_outcomes(constant)[0])
                elapsed = time.monotonic() - started
                checked.append(dict(case=list(case), status=compact['status'], seconds=elapsed,
                                    n_train=len(prepared_data[1]), n_test=len(prepared_data[3]),
                                    data_sha256=data_hash, ols_rmse=ols))
                print(f'Preflight {run.case_name(case)}: {compact["status"]}; {elapsed:.3f}s', flush=True)
    run.registered()
    result = dict(status='passed', protocol_digest=run.data.prepare.digest(frozen),
                  checked=checked, production_records_written=False,
                  source_sha256=run.data.prepare.sha(Path(__file__)))
    path = run.ROOT / 'preflight.json'
    if path.exists():
        prior = json.loads(path.read_text())
        if prior['protocol_digest'] != result['protocol_digest']:
            raise ValueError('Existing preflight is for a different protocol')
    run.data.prepare.atomic_json(path, result)
    print(f'Passed {len(checked)} real-shape preflight fits; no production output changed', flush=True)


if __name__ == '__main__':
    main()