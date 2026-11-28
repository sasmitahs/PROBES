import json
import zipfile
from fractions import Fraction

import numpy as np
import pytest

import benchmark as bench
import tables
from probes.probes import ProbesCache, ProbesRelease
from probes.moments import tensor_noise_moments


def archive_case(index, number):
    case = next(case for case in tables.table_cases(number) if case["index"] == index)
    with zipfile.ZipFile(bench.ROOT / f"results/table{number}.zip") as archive:
        record = json.loads(archive.read(f"case-{index:03d}/000.json"))
    return case, record


@pytest.mark.parametrize("index,number", [(81, 5), (38, 9), (4, 8)])
def test_refactored_estimators_match_recorded_coefficients(index, number):
    case, record = archive_case(index, number)
    train, response, test, truth, info = bench.data(case)
    moments = bench.exact_moments(train, response)
    for method, outcome in record["outcomes"].items():
        if outcome["status"] != "success":
            continue
        with bench.fit_timeout(300):
            actual = bench.fit(method, train, response, case["epsilon"], outcome["seed"],
                               len(response) + len(truth), moments)
        np.testing.assert_allclose(actual, outcome["coefficients"], rtol=2e-9, atol=1e-9)


def test_record_tampering_is_rejected():
    case, record = archive_case(81, 5)
    record["outcomes"]["OLS"]["mse"] += 1
    with pytest.raises(ValueError, match="Corrupt record"):
        tables.checked_record(record, case, 0, tables.settings()["original_protocol_sha256"])


def test_failed_fit_has_no_success_only_mean():
    case = dict(dataset="D2", p=1, epsilon=1., multiplier=0, methods=["Chen"])
    records = [{"repeat": 0, "outcomes": {"Chen": {"status": "success", "mse": 4., "rmse": 2.}}},
               {"repeat": 1, "outcomes": {"Chen": {"status": "failure", "error": "test"}}}]
    row = tables.aggregate(case, records, 2)[0]
    assert row["value"] is None
    assert row["failures"] == 1
    with pytest.raises(ValueError, match="Missing or duplicated"):
        tables.aggregate(case, records[:1], 2)


def test_tensor_moment_extraction_matches_full_cells():
    generator = np.random.default_rng(42)
    for p in (1, 2, 4, 6):
        features, response = generator.uniform(size=(17, p)), generator.uniform(size=17)
        cache = ProbesCache(features, response)
        noise = generator.laplace(size=cache.N_joint)
        full = cache.assemble_gram(ProbesRelease(cache.A_c + noise[:cache.K],
                                                cache.B_c + noise[cache.K:], p, 2))
        moments = bench.exact_moments(features, response)
        errors = tensor_noise_moments(noise, p)
        for actual, exact, error in zip(full, moments, errors):
            np.testing.assert_allclose(actual, exact + error, rtol=1e-12, atol=1e-10)


def test_analytical_variances_from_recovery_noise():
    for p in (1, 6):
        count = 2 * 3**p
        weights = []
        for index in range(count):
            noise = np.zeros(count)
            noise[index] = 1
            gram, cross = tensor_noise_moments(noise, p)
            weights.append([gram[0, 0], gram[0, 1], gram[1, 1], cross[0], cross[1]])
        observed = 2 * np.sum(np.asarray(weights)**2, axis=0)
        expected = tables.variance(p)
        np.testing.assert_allclose(observed, [float(expected[key]) for key in ("n", "S_x", "S_x2", "S_y", "S_xy")])


def test_all_fourteen_tables_are_generated(tmp_path):
    for number in range(1, 15):
        if number in tables.EMPIRICAL:
            tables.empirical_output(number, list(tables.archived_records(number)), tmp_path, 100)
        else:
            tables.analytical(number, tmp_path)
        assert (tmp_path / f"table{number}.tex").is_file()
    # Recomputed rational coefficient, not the manuscript's approximate 267.
    assert float(Fraction(800, 3)) == pytest.approx(266.6666666667)
