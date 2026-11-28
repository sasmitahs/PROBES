"""Read-only all-draw compatibility check with the supplied extension fit."""

import json
import os
from pathlib import Path
import sys

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import study


def main():
    study.registered()
    extension = study.load('all_draw_extension_reference', study.BASELINE / 'extension/run_extension.py')
    checked = 0
    maximum = 0.
    for count in study.COUNTS:
        arrays = study.prepared(count)
        moments = extension.exact_moments(arrays[0][:, 1:], arrays[1])
        for epsilon in (1, 10):
            cell = (count, epsilon, 'S-PROBES')
            directory = study.STORAGE / study.name(cell)
            for repeat in range(100):
                record = json.loads((directory / f'{repeat:03d}.json').read_text())
                noise_seed = extension.method_seed(extension._cell_seed(42, count, 125000 // count, repeat), 'S-PROBES')
                assert noise_seed == record['seed']
                coefficients = extension.fit('S-PROBES', arrays[0][:, 1:], arrays[1], epsilon, noise_seed, moments)
                assert record['outcome']['status'] == 'success'
                np.testing.assert_allclose(coefficients, record['outcome']['coefficients'], rtol=2e-10, atol=2e-10)
                maximum = max(maximum, float(np.max(np.abs(coefficients - record['outcome']['coefficients']))))
                checked += 1
    study.registered()
    result = dict(status='passed', checked=checked, maximum_coefficient_difference=maximum,
                  verifier_sha256=study.prepare.sha(Path(__file__)),
                  extension_sha256=study.prepare.sha(study.BASELINE / 'extension/run_extension.py'))
    with Path(__file__).with_name('extension_verification.json').open('x') as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write('\n')
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()