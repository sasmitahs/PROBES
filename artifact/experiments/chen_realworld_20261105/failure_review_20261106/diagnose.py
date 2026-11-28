"""Read-only numerical diagnosis of the frozen C=1 benchmark, not new fits."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

import mpmath as mp
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import prepare
import run as parent


def matrix_diagnosis(step, regularization):
    weight = np.array(step['weight_before'])
    moment = np.array(step['moment'])
    noise = np.array(step['noise'])
    update = np.array(step['update'])
    update = (update+update.T)/2
    values, vectors = np.linalg.eigh((weight+weight.T)/2)
    if values.min() <= 0:
        raise ValueError('Incoming weight is not positive definite')
    root = (vectors*np.sqrt(values)) @ vectors.T
    clean = root @ moment @ root+regularization*weight
    middle = moment+noise+regularization*np.eye(len(weight))
    np.testing.assert_allclose(update, root @ middle @ root, rtol=2e-8, atol=2e-10)
    minimum = float(np.linalg.eigvalsh(update)[0])
    clean_minimum = float(np.linalg.eigvalsh((clean+clean.T)/2)[0])
    middle_values, middle_vectors = np.linalg.eigh((middle+middle.T)/2)
    direction = middle_vectors[:, 0]
    return dict(minimum_eigenvalue=minimum, clean_minimum_eigenvalue=clean_minimum,
                middle_minimum_eigenvalue=float(middle_values[0]),
                negative_over_eps_d_norm=-minimum/(np.finfo(float).eps*len(weight)*np.linalg.norm(update, 2)),
                signal_rayleigh=float(direction @ moment @ direction),
                noise_rayleigh=float(direction @ noise @ direction), ridge=regularization)


def high_precision_minimum(step):
    data = step['update']
    with mp.workdps(70):
        matrix = mp.matrix([[(mp.mpf(data[row][column])+mp.mpf(data[column][row]))/2
                             for column in range(len(data))] for row in range(len(data))])
        return mp.nstr(mp.eigsy(matrix, eigvals_only=True)[0], 40)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    frozen = parent.registered()
    audit = json.loads((ROOT.parent/'audit.json').read_text())
    stages, by_epsilon = Counter(), Counter()
    minima, margins, clean_minima = [], [], []
    weakest = None
    checked = 0
    for cell in parent.cells():
        if cell[3] != 'appendix_c1':
            continue
        config = frozen['settings'][parent.key(cell)]
        for repeat in range(parent.REPEATS):
            path = ROOT.parent/'raw'/parent.key(cell)/f'{repeat:03d}.json'
            if prepare.sha(path) != audit['raw_hashes'][str(path.relative_to(ROOT.parent))]:
                raise ValueError('Raw record no longer matches original audit')
            record = parent.read_record(path, cell, repeat, prepare.digest(frozen))
            checked += 1
            if record['outcome']['status'] == 'success':
                continue
            outcome = record['outcome']
            result = matrix_diagnosis(outcome['steps'][-1], config['regularization'])
            if (result['minimum_eigenvalue'] >= 0 or result['middle_minimum_eigenvalue'] >= 0
                    or result['clean_minimum_eigenvalue'] <= 0):
                raise ValueError('Noise-induced indefiniteness hypothesis falsified')
            stages[outcome['failure_stage']] += 1
            by_epsilon[str(cell[2])] += 1
            minima.append(result['minimum_eigenvalue'])
            margins.append(result['negative_over_eps_d_norm'])
            clean_minima.append(result['clean_minimum_eigenvalue'])
            if weakest is None or abs(result['minimum_eigenvalue']) < weakest[0]:
                weakest = (abs(result['minimum_eigenvalue']), path, outcome['steps'][-1])
    if weakest is None:
        raise ValueError('No failure witnesses')
    examples = {}
    for count in (3, 5, 6):
        key = f'D2-p{count}-e1-appendix_c1'
        config = frozen['settings'][key]
        record = json.loads((ROOT.parent/'raw'/key/'000.json').read_text())
        step = record['outcome']['steps'][0]
        examples[key] = matrix_diagnosis(step, config['regularization'])
        examples[key]['high_precision_minimum_eigenvalue'] = high_precision_minimum(step)
        examples[key]['spectral_sd'] = record['outcome']['spectral_sd']
        required = config['sigma']*config['bound']*math.sqrt(config['dimension']+math.log(4/.05))/config['spectral_batch']
        examples[key].update(gamma=config['gamma'], batch=config['spectral_batch'],
                             gamma_lambda=config['gamma']*config['regularization'],
                             proposition_5_2_rhs_if_constant_one=required,
                             implicit_proposition_constant=config['gamma']*config['regularization']/required)
    features, target, names = prepare.inputs('D2')
    design, _, _, _, info = prepare.prepared(features, target, names, 6)
    taxi = dict(selected_names=info['selected_names'],
                batch_ranks=[int(np.linalg.matrix_rank(design[start:start+125])) for start in (0,125,250,375)],
                first_batch_tax_equals_intercept=bool(np.array_equal(design[:125, 5], design[:125, 0])),
                fourth_batch_tax_equals_intercept=bool(np.array_equal(design[375:500, 5], design[375:500, 0])))
    progress_paths = sorted((ROOT.parent/'success100_20261105/progress').glob('*.json'))
    progress = [json.loads(path.read_text()) for path in progress_paths]
    incomplete = [record for record in progress if not record['complete']]
    original_full = sum(row['rule']=='appendix_c1' and row['successes']==100 for row in audit['cells'])
    result = dict(status='passed', original_records_hash_checked=checked,
                  original_c1_failures=sum(stages.values()), failures_by_epsilon=dict(by_epsilon),
                  failure_stages=dict(sorted(stages.items())),
                  all_failed_matrices_have_positive_no_noise_counterfactual=True,
                  minimum_eigenvalue_range=[min(minima), max(minima)],
                  negative_over_eps_d_norm_range=[min(margins), max(margins)],
                  smallest_no_noise_minimum=min(clean_minima), examples=examples, taxi_design=taxi,
                  weakest_failure=dict(path=str(weakest[1].relative_to(ROOT.parent)),
                                       high_precision_minimum_eigenvalue=high_precision_minimum(weakest[2])),
                  retry_progress_not_full_replay=dict(complete_cells=original_full+sum(record['complete'] for record in progress),
                                                      incomplete=incomplete,
                                                      source_hashes={path.name: prepare.sha(path) for path in progress_paths}),
                  protocol_digest=prepare.digest(frozen),
                  paper_sha256=prepare.sha(ROOT.parent.parent/'chen_information_weighted_p3_20261104/paper_v2.pdf'))
    content = json.dumps(result, sort_keys=True, indent=2, allow_nan=False)+'\n'
    output = ROOT/'diagnosis.json'
    if args.check:
        if output.read_text() != content:
            raise ValueError('Diagnosis drift')
    else:
        output.write_text(content)
    parent.registered()
    print(json.dumps({name: result[name] for name in ('status','original_records_hash_checked','original_c1_failures','failure_stages')}))


if __name__ == '__main__':
    main()