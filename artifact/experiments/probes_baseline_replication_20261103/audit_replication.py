import csv
import hashlib
import importlib.metadata
import json
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / 'artifacts'
SUPPLEMENT = ROOT.parent / 'probes_popets_revision_20261102/manuscript/10086_PROBES_A_Bernstein_Simpl_Supplementary Material.zip'
DRAFT = Path('/home/shsivaba/TMLR_PROBES/name.tex')
EXPECTED_ZIP_SHA = '98f4e41754fea4f9f71d96da3d7ad9069cc8dd6ff0b635ab8fd6f9c09703b7db'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(repository, *arguments):
    return subprocess.check_output(['git', '-C', str(repository), *arguments], text=True).strip()


def main():
    assert sha(SUPPLEMENT) == EXPECTED_ZIP_SHA
    extracted = {}
    with zipfile.ZipFile(SUPPLEMENT) as archive:
        for name in archive.namelist():
            if not name.startswith('PROBES/') or name.endswith('/') or name.endswith('.DS_Store'):
                continue
            path = ROOT / 'supplied' / name
            assert archive.read(name) == path.read_bytes(), name
            extracted[name] = sha(path)
    repositories = {}
    for name in ('binagg', 'diffprivlib', 'adassp'):
        repository = ROOT / 'upstream' / name
        assert not git(repository, 'diff', '--name-only')
        repositories[name] = {'url': git(repository, 'remote', 'get-url', 'origin'),
                              'commit': git(repository, 'rev-parse', 'HEAD'),
                              'tracked_files_unchanged': True}
    tests = {}
    for name in ('binagg-tests', 'diffprivlib-linear-tests'):
        tree = ET.parse(ARTIFACTS / (name + '.xml'))
        cases = tree.findall('.//testcase')
        failures = sum(case.find('failure') is not None or case.find('error') is not None for case in cases)
        skips = sum(case.find('skipped') is not None for case in cases)
        assert failures == 0 and cases
        tests[name] = {'passed': len(cases) - skips, 'skipped': skips, 'failed': failures}
    reference = DRAFT.read_text().split(r'\label{tab:synthetic_iid_combined}', 1)[1].split(r'\end{table}', 1)[0]
    comparisons = []
    raw_counts = {}
    completed_dimensions = []
    for features in (1, 2, 3, 4, 5, 6, 8, 12, 15, 20, 24):
        raw_path = ARTIFACTS / f'supplied-iid-p{features}-100.csv'
        if not raw_path.exists():
            continue
        raw = pd.read_csv(raw_path)
        assert len(raw) == 1500
        assert not raw.duplicated(['p', 'mult', 'epsilon', 'iter', 'method']).any()
        assert set(raw['iter']) == set(range(100)) and set(raw.mult) == {2000, 5000, 10000}
        assert (raw.p == features).all() and (raw.epsilon == 1).all()
        assert (raw.n == raw.p * raw.mult).all()
        expected_na = ((raw.method == 'S-PROBES') & (features not in (6, 8, 12, 15, 20, 24))) | (
            (raw.method == 'Ada-PROBES') & (2 * 3 ** features > 200000))
        assert raw.loc[expected_na, 'mse'].isna().all()
        assert np.isfinite(raw.loc[~expected_na, 'mse']).all()
        raw_counts[str(features)] = {'rows': len(raw), 'finite': int((~expected_na).sum()),
                                    'method_not_applicable': int(expected_na.sum()), 'unexpected_missing': 0}
        completed_dimensions.append(features)
        reference_row = re.search(r'\n' + str(features) + r'\s*\n(.*?)\\\\', reference, re.S).group(1)
        values = [float(value) * 1e-3 for value in re.findall(r'\d+\.\d+', reference_row)]
        methods = (['Ada-PROBES'] if 2 * 3 ** features <= 200000 else []) + (
            ['S-PROBES'] if features in (6, 8, 12, 15, 20, 24) else []) + ['AdaSSP', 'DiffPrivLib', 'BinAgg']
        assert len(values) == 3 * len(methods)
        for group, multiplier in enumerate((2000, 5000, 10000)):
            for index, method in enumerate(methods):
                series = raw.loc[(raw.mult == multiplier) & (raw.method == method), 'mse']
                assert len(series) == 100
                mean = float(series.mean())
                expected = values[group * len(methods) + index]
                comparisons.append({'p': features, 'n_total': features * multiplier,
                                    'n_train': int(.8 * features * multiplier), 'epsilon': 1.0,
                                    'method_supplied_label': method, 'repeats': 100,
                                    'archived_test_mse': expected, 'reproduced_test_mse': mean,
                                    'repeat_sd': float(series.std(ddof=1)),
                                    'relative_difference_percent': 100 * (mean / expected - 1),
                                    'matches_archived_3_decimal_milliunits': format(mean * 1000, '.3f') == format(expected * 1000, '.3f')})
    with (ARTIFACTS / 'archived-table-comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)
    matlab = pd.read_csv(ARTIFACTS / 'adassp-official-subset.csv')
    assert len(matlab) == 300 and np.isfinite(matlab.coefficient_error_squared).all()
    assert not matlab.duplicated(['method', 'n', 'epsilon', 'fold']).any()
    assert set(matlab.n) == {40, 160, 640, 2560, 10240}
    assert set(matlab.epsilon) == {.01, .1, 1}
    for name in ('supplied-checks', 'official-example-checks'):
        assert json.loads((ARTIFACTS / (name + '.json')).read_text())['status'] == 'passed'
    ci_result = json.loads((ARTIFACTS / 'binagg-paper-ci.json').read_text())
    ci_rows = pd.read_csv(ARTIFACTS / 'binagg-paper-ci.csv')
    assert len(ci_rows) == 10000 and not ci_rows.duplicated(['repeat', 'coordinate']).any()
    assert set(ci_rows['repeat']) == set(range(2000)) and set(ci_rows.coordinate) == set(range(5))
    assert ci_rows.valid.all()
    covered = (ci_rows.ci_lower <= ci_rows.truth) & (ci_rows.truth <= ci_rows.ci_upper)
    assert (covered == ci_rows.covered).all()
    for row in ci_result['summary']:
        group = ci_rows[ci_rows.coordinate == row['coordinate']]
        np.testing.assert_allclose([group.covered.mean(), group.estimate.std(ddof=1), group.estimated_sd.mean()],
                                   [row['coverage_counting_invalid_as_failure'], row['empirical_sd'], row['mean_estimated_sd']],
                                   rtol=1e-12, atol=1e-12)
    ci_coverage = [row['coverage_counting_invalid_as_failure'] for row in ci_result['summary']]
    tutorial = json.loads((ARTIFACTS / 'ibm-tutorial.json').read_text())
    tutorial_rows = pd.read_csv(ARTIFACTS / 'ibm-tutorial-scores.csv')
    assert len(tutorial_rows) == tutorial['scores'] == 100
    assert np.isfinite(tutorial_rows.test_r2).all()
    package_versions = {distribution.metadata['Name']: distribution.version
                        for distribution in importlib.metadata.distributions()}
    result = {'status': 'setup_and_initial_checks_verified', 'full_paper_replication_complete': False,
              'python': sys.executable, 'python_version': sys.version,
              'packages': package_versions, 'repositories': repositories,
              'original_zip_sha256': EXPECTED_ZIP_SHA, 'supplied_files': extracted,
              'archived_table_source': str(DRAFT), 'archived_table_source_sha256': sha(DRAFT),
              'upstream_tests': tests, 'supplied_raw_counts': raw_counts,
              'supplied_iid_completed_dimensions': completed_dimensions,
              'supplied_iid_full_grid_complete': len(completed_dimensions) == 11,
              'table_comparisons': len(comparisons),
              'printed_precision_matches': sum(row['matches_archived_3_decimal_milliunits'] for row in comparisons),
              'max_absolute_relative_difference_percent': max(abs(row['relative_difference_percent']) for row in comparisons),
              'adassp_official_subset_fold_results': len(matlab),
              'binagg_paper_setting_ci_intervals': len(ci_rows),
              'binagg_paper_setting_coverage': ci_coverage,
              'binagg_table1_exact_reproduction_claimed': False,
              'ibm_official_tutorial_scores': len(tutorial_rows),
              'limitations': ['BinAgg repository supplies examples/tests, not a full paper reproduction driver and numeric targets.',
                              'Ten upstream real-data integration tests skip missing CSV fixtures.',
                              'BinAgg Table 1 reconstruction uses explicit fixed truth/data/noise seeds and fresh data per repetition; these choices are not fully specified by the paper. Coverage is near nominal but standard deviations do not match.',
                              'IBM tutorial uses unseeded private noise and initially infers bounds; the full raw epsilon sweep retains extreme negative R2 values hidden by upstream plot limits.',
                              'AdaSSP run is a seeded five-size subset with the official non-private unit-ridge control, not the full paper grid.',
                              'Supplied benchmark scope is i.i.d. synthetic at epsilon=1, three sample sizes, 100 repeats; completed dimensions are explicitly listed.',
                              'Current upstream dependencies are not an original locked 2026-06-28 environment.',
                              'Supplied DiffPrivLib mutates upstream module globals; official validation was run in another process.',
                              'Fixed seeds and saved raw outputs are research artifacts, not jointly private releases.']}
    (ARTIFACTS / 'verification.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    (ARTIFACTS / 'environment.freeze.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))
    lines = ['# Initial Replication Results', '',
             'Setup and initial checks completed. Full paper replication is NOT complete.', '',
             f"- Upstream tests: BinAgg {tests['binagg-tests']}; DiffPrivLib regression {tests['diffprivlib-linear-tests']}.",
             '- Both seeded BinAgg example executions agree exactly. Stock DiffPrivLib was tested without the supplied monkeypatch.',
             '- Official MATLAB AdaSSP subset: 300 fold results; its non-private reference is unit ridge, not plain OLS.',
             f'- BinAgg paper-setting attempt: 2,000 repetitions, 10,000 valid coefficient intervals; coverages {ci_coverage}. Near-nominal coverage, not exact Table 1 agreement; standard deviations differ.',
             '- IBM official tutorial: all 100 epsilon scores executed and saved, including extreme negative R2 values; no exact upstream numerical target is available.',
             f"- Supplied i.i.d. completed dimensions: {completed_dimensions}.",
             f"- Supplied benchmark: {sum(item['rows'] for item in raw_counts.values())} rows, {sum(item['finite'] for item in raw_counts.values())} finite fits, {sum(item['method_not_applicable'] for item in raw_counts.values())} expected not-applicable rows; no unexpected missing values.",
             f"- Archived printed values matched in {result['printed_precision_matches']}/{len(comparisons)} cells; maximum relative discrepancy {result['max_absolute_relative_difference_percent']:.4f}%.",
             '- No new manuscript values were installed and no existing table was edited.', '',
             '| p | total n | supplied method | archived MSE | reproduced MSE | difference (%) |',
             '|---:|---:|---|---:|---:|---:|']
    for row in comparisons:
        lines.append(f"| {row['p']} | {row['n_total']} | {row['method_supplied_label']} | {row['archived_test_mse']:.9g} | {row['reproduced_test_mse']:.9g} | {row['relative_difference_percent']:+.4f} |")
    lines.extend(['', '## Outstanding', ''] + ['- ' + item for item in result['limitations']])
    (ROOT / 'RESULTS.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({key: result[key] for key in ('status', 'full_paper_replication_complete', 'upstream_tests',
                                                   'supplied_raw_counts', 'table_comparisons', 'printed_precision_matches',
                                                   'max_absolute_relative_difference_percent')}, indent=2))


if __name__ == '__main__':
    main()