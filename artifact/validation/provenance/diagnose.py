"""Read-only numerical diagnostics; never replace original experiments."""

import csv
import importlib.util
import json
from pathlib import Path
import statistics
from unittest.mock import patch

import run
import numpy as np
from scipy.optimize import minimize

from probes import diffprivlib_lr as dpl
from diffprivlib.mechanisms import Laplace


def records(case):
    result = []
    for repeat in range(100):
        path = run.ROOT / "raw" / f"case-{case:03d}" / f"{repeat:03d}.json"
        value = json.loads(path.read_text())
        checksum = value.pop("checksum")
        if run.digest(value) != checksum:
            raise ValueError(f"Corrupt record: {path}")
        result.append(value)
    return result


def describe(row, outcomes):
    metric = "mse" if row["dataset"] == "iid" else "rmse"
    factor = 1000. if metric == "mse" else 1.
    values = np.asarray([outcome[metric] * factor for outcome in outcomes])
    mean = float(np.mean(values))
    se = float(np.std(values, ddof=1) / np.sqrt(len(values)))
    target = float(row["printed"])
    return dict(table=row["table"], dataset=row["dataset"], p=int(row["p"]),
                epsilon=float(row["epsilon"]), method=row["method"], paper=target,
                mean=mean, median=float(np.median(values)), minimum=float(values.min()),
                maximum=float(values.max()), q95=float(np.quantile(values, .95)),
                top_one_share=float(values.max() / values.sum()),
                top_five_share=float(np.sort(values)[-5:].sum() / values.sum()),
                standard_error=se,
                paper_within_1_96_fresh_SE=abs(target - mean) <= 1.96 * se,
                caveat="Descriptive single-run SE, not proof of equal historical means or adjusted significance.")


def instrument_diffprivlib(case, record):
    train, response, test, truth, info = run.input_data(case, record["repeat"])
    seed = record["outcomes"]["DPrivLib"]["seed"]
    witness = {}
    real_project = dpl._project_psd
    real_construct = dpl._construct_regression_obj_fixed

    def project(matrix, eig_floor=1e-6):
        eigenvalues = np.linalg.eigvalsh((matrix + matrix.T) / 2)
        witness.update(min_eigenvalue_before=float(eigenvalues[0]),
                       max_eigenvalue_before=float(eigenvalues[-1]),
                       floored_eigenvalues=int(np.sum(eigenvalues < eig_floor)))
        return real_project(matrix, eig_floor)

    def construct(*args, **kwargs):
        value = real_construct(*args, **kwargs)
        eigenvalues = np.linalg.eigvalsh(value[1][2])
        alpha = kwargs["alpha"]
        witness["regularized_condition"] = float((eigenvalues[-1] + alpha) / (eigenvalues[0] + alpha))
        return value

    def optimize(*args, **kwargs):
        result = minimize(*args, **kwargs)
        witness.update(optimizer_success=bool(result.success), optimizer_message=str(result.message),
                       gradient_norm=float(np.linalg.norm(result.jac)), iterations=int(result.nit))
        return result

    with patch.object(dpl, "_project_psd", project), patch.object(dpl, "_construct_regression_obj_fixed", construct), patch.object(dpl, "minimize", optimize):
        coefficients = run.reproduce.baseline.fit("DiffPrivLib-modified-supplied", train, response,
                                                  case["epsilon"], seed)
    expected = np.asarray(record["outcomes"]["DPrivLib"]["coefficients"])
    np.testing.assert_allclose(coefficients, expected, rtol=1e-10, atol=1e-9)
    prediction = info["y_min"] + info["y_scale"] * (coefficients[0] + test @ coefficients[1:])
    witness.update(case=case["index"], dataset=case["dataset"], p=case["p"],
                   epsilon=case["epsilon"], repeat=record["repeat"], seed=seed,
                   rmse=float(np.sqrt(np.mean((prediction - truth) ** 2))),
                   coefficient_norm=float(np.linalg.norm(coefficients)),
                   coefficient_replay="passed")
    return witness


def main():
    plan = run.registered()
    rows = list(csv.DictReader((run.ROOT / "reports/disagreements.csv").open()))
    cache = {}
    descriptions = []
    for row in rows:
        index = int(row["case"])
        if index not in cache:
            cache[index] = records(index)
        descriptions.append(describe(row, [record["outcomes"][row["method"]] for record in cache[index]]))
    witnesses = []
    settings = (("D3", 4, 1.), ("D4", 6, 10.), ("D6", 24, 10.),
                ("correlated", 6, 1.), ("correlated", 12, 10.))
    for dataset, p, epsilon in settings:
        case = next(case for case in plan["cases"] if
                    (case["dataset"], case["p"], case["epsilon"]) == (dataset, p, epsilon))
        saved = cache.setdefault(case["index"], records(case["index"]))
        ranked = sorted(saved, key=lambda value: value["outcomes"]["DPrivLib"]["rmse"])
        for record in (ranked[0], ranked[49], ranked[-1]):
            witnesses.append(instrument_diffprivlib(case, record))

    # Demonstrate the public old wrapper's global-seed limitation directly.
    sample_x = np.random.default_rng(42).uniform(size=(200, 2))
    sample_y = .2 + .3 * sample_x[:, 0]
    unseeded = []
    seeded = []
    for _ in range(2):
        np.random.seed(42)
        unseeded.append(dpl.diffprivlib_linear(sample_x, sample_y, 1.))
        intercept, coefficients = dpl._diffprivlib_fit(
            sample_x, sample_y, 1., (np.zeros(2), np.ones(2)), (0., 1.), random_state=42)
        seeded.append(np.r_[intercept, coefficients])
    np.testing.assert_array_equal(seeded[0], seeded[1])
    rng = dict(global_numpy_state_mechanism_rng=type(Laplace(epsilon=1., sensitivity=1.,
                random_state=np.random.mtrand._rand)._rng).__name__,
               explicit_integer_mechanism_rng=type(Laplace(epsilon=1., sensitivity=1., random_state=42)._rng).__name__,
               old_wrapper_global_seed_exact_replay=bool(np.array_equal(*unseeded)),
               explicit_seed_exact_replay=bool(np.array_equal(*seeded)))

    # Confirm the legacy and packaged fixes produce the same coefficients with explicit RNGs.
    path = run.ARTIFACT / "legacy/sprobes_benchmark_p6_p8_p12.py"
    spec = importlib.util.spec_from_file_location("diagnosis_legacy", path)
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    args = (sample_x, sample_y, 1., (np.zeros(2), np.ones(2)), (0., 1.))
    a = legacy._diffprivlib_fit(*args, random_state=42)
    b = dpl._diffprivlib_fit(*args, random_state=42)
    np.testing.assert_allclose(np.r_[a[0], a[1]], np.r_[b[0], b[1]], rtol=1e-12, atol=1e-12)

    chen = []
    for case_index in (95, 96):
        case = plan["cases"][case_index]
        for record in records(case_index):
            if record["outcomes"]["Chen"]["status"] != "failure":
                continue
            train, response, _, _, _ = run.input_data(case, record["repeat"])
            config = run.reproduce.engine.configuration(len(response), case["p"], case["epsilon"], "appendix_c1")
            config["gamma"] *= 4
            outcome = run.reproduce.engine.fit(np.column_stack((np.ones(len(response)), train)), response,
                                                record["outcomes"]["Chen"]["seed"], config)
            if outcome["status"] != "failure":
                raise ValueError("Previously failed Chen fit did not reproduce")
            chen.append(dict(case=case_index, repeat=record["repeat"], epsilon=case["epsilon"],
                              stage=outcome["failure_stage"],
                              minimum_eigenvalue=min(outcome["steps"][-1]["eigenvalues"])))
    all_rows = list(csv.DictReader((run.ROOT / "reports/every_cell.csv").open()))
    result = dict(descriptions=descriptions, diffprivlib_witnesses=witnesses,
                  random_state_test=rng, same_seed_legacy_packaged_equivalence="passed",
                  reproduced_chen_failures=chen,
                  minimum_successful_repetitions=min(int(row["successes"]) for row in all_rows),
                  all_913_cells_have_at_least_one_success=all(int(row["successes"]) >= 1 for row in all_rows),
                  scope="No historical data, seeds, mechanism or table changed. 15 instrumented DPrivLib replays plus two Chen failure replays.",
                  source_sha256=run.sha(Path(__file__)), protocol_sha256=run.digest(plan))
    run.atomic_json(run.ROOT / "reports/diagnosis.json", result)
    for item in witnesses:
        print(json.dumps(item))
    print("RNG:", json.dumps(rng))
    print("Chen failures:", json.dumps(chen))
    print("Descriptive SE overlaps:", sum(item["paper_within_1_96_fresh_SE"] for item in descriptions), "/", len(descriptions))


if __name__ == "__main__":
    main()
