import numpy as np
import pytest
import json
import signal
import time
from unittest.mock import patch

import run_extension as runner


def test_deterministic_actual_fits():
    features, response, _ = runner.generate_iid_linear(100, 2, seed=17)
    train, target, test, truth = runner.split_train_test(features, response)
    for method in runner.methods(2):
        first = runner.evaluate(method, train, target, test, truth, 1., 123)
        second = runner.evaluate(method, train, target, test, truth, 1., 123)
        assert first["status"] == "success", first
        assert first["mse"] == second["mse"]
        assert first["coefficients"] == second["coefficients"]


def test_failure_retained(monkeypatch):
    def broken(*args, **kwargs):
        raise np.linalg.LinAlgError("singular fixture")
    monkeypatch.setattr(runner, "fit", broken)
    row = runner.evaluate("Naive-equal-budget", np.ones((8, 2)), np.ones(8),
                          np.ones((2, 2)), np.ones(2), 1., 12)
    assert row["status"] == "failure" and row["mse"] is None
    assert "LinAlgError" in row["error"]
    assert row["n_train"] == 8 and row["n_test"] == 2


@pytest.mark.parametrize("method", ["OLS", "Naive-equal-budget"])
def test_method_timeout_and_later_evaluate(method, monkeypatch):
    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.getitimer(signal.ITIMER_REAL)
    assert previous_timer == (0., 0.)
    arguments = (method, np.ones((8, 2)), np.ones(8),
                 np.ones((2, 2)), np.ones(2), 1., 12)

    def slow_fit(*args, **kwargs):
        time.sleep(.2)
        return np.ones(3)

    monkeypatch.setattr(runner, "fit", slow_fit)
    with patch("builtins.print") as progress:
        row = runner.evaluate(*arguments, timeout_seconds=.02)
    assert row["status"] == "failure" and row["mse"] is None
    assert row["error"].startswith("TimeoutError:")
    assert "coefficients" not in row
    assert signal.getsignal(signal.SIGALRM) == previous_handler
    assert signal.getitimer(signal.ITIMER_REAL) == previous_timer
    assert len(progress.call_args_list) == 2
    assert "method start:" in progress.call_args_list[0].args[0]
    assert "method end:" in progress.call_args_list[1].args[0]
    assert all(call.kwargs["flush"] for call in progress.call_args_list)
    monkeypatch.setattr(runner, "fit", lambda *args: np.array([1., 0., 0.]))
    later = runner.evaluate(*arguments)
    assert later["status"] == "success" and later["mse"] == 0.
    assert signal.getsignal(signal.SIGALRM) == previous_handler
    assert signal.getitimer(signal.ITIMER_REAL) == previous_timer


def test_timeout_in_prediction(monkeypatch):
    monkeypatch.setattr(runner, "fit", lambda *args: np.ones(3))

    class SlowFeatures:
        def __matmul__(self, coefficients):
            time.sleep(.2)
            return np.ones(2)

    row = runner.evaluate("OLS", np.ones((8, 2)), np.ones(8),
                          SlowFeatures(), np.ones(2), 1., 12, timeout_seconds=.02)
    assert row["status"] == "failure" and row["error"].startswith("TimeoutError:")
    assert signal.getitimer(signal.ITIMER_REAL) == (0., 0.)


@pytest.mark.parametrize("failure", [ValueError, KeyboardInterrupt])
def test_walllimit_restores_after_exception(failure):
    previous_handler = signal.getsignal(signal.SIGALRM)
    with pytest.raises(failure):
        with runner.method_walllimit(.02):
            raise failure("fixture")
    assert signal.getsignal(signal.SIGALRM) == previous_handler
    assert signal.getitimer(signal.ITIMER_REAL) == (0., 0.)


def test_existing_alarm_rejected_without_replacement(monkeypatch):
    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.getitimer(signal.ITIMER_REAL)
    assert previous_timer == (0., 0.)
    monkeypatch.setattr(runner, "fit", lambda *args: pytest.fail("must not fit"))
    try:
        signal.setitimer(signal.ITIMER_REAL, 60., 10.)
        row = runner.evaluate("OLS", np.ones((8, 2)), np.ones(8),
                              np.ones((2, 2)), np.ones(2), 1., 12, timeout_seconds=.02)
        remaining, interval = signal.getitimer(signal.ITIMER_REAL)
        assert row["status"] == "failure" and "Existing ITIMER_REAL" in row["error"]
        assert 0 < remaining <= 60. and interval == 10.
        assert signal.getsignal(signal.SIGALRM) == previous_handler
    finally:
        signal.setitimer(signal.ITIMER_REAL, *previous_timer)


def test_high_dimension_tensor_guard():
    assert "PROBES-plain" not in runner.methods(40)
    assert "Ada-PROBES" not in runner.methods(60)
    assert "Ada-PROBES" in runner.methods(12)
    with pytest.raises(ValueError, match="restricted"):
        runner.fit("Ada-PROBES", np.ones((8, 40)), np.ones(8), 1., 42)


def test_d6_fixture_columns_and_inverse(tmp_path):
    generator = np.random.RandomState(3)
    raw = generator.randint(0, 100, (100, 55)).astype(float)
    raw[:, 0] = 2000 + 2 * raw[:, 1]
    raw[:, 54] = -999
    path = tmp_path / "fixture.csv"
    np.savetxt(path, raw, delimiter=",")
    features, response = runner.load_d6(path)
    assert features.shape == (100, 53)
    np.testing.assert_array_equal(features, raw[:, 1:54])
    np.testing.assert_array_equal(response, raw[:, 0])
    train, target, test, truth, inverse, metadata = runner.prepare_d6(features, response, 40)
    assert train.shape == (80, 40) and test.shape == (20, 40)
    assert metadata["selected_raw_columns"][0] == 1
    assert 54 not in metadata["selected_raw_columns"]
    beta = np.r_[.4, np.linspace(-.2, .2, 40)]
    original = inverse(beta)
    normalized_test = (test - metadata["x_min"]) / metadata["x_span"]
    expected = metadata["y_min"] + metadata["y_span"] * (beta[0] + normalized_test @ beta[1:])
    np.testing.assert_allclose(original[0] + test @ original[1:], expected)
    assert runner.methods(40, "d6") == ["S-PROBES"]


def test_protocol_resume_and_lock(tmp_path):
    plan = {"config": 1, "source": "abc"}
    with runner.output_lock(tmp_path):
        with pytest.raises(RuntimeError, match="lock"):
            with runner.output_lock(tmp_path):
                pass
        fingerprint = runner.ensure_protocol(tmp_path, plan, register=True)
        assert runner.ensure_protocol(tmp_path, plan) == fingerprint
        with pytest.raises(ValueError, match="mismatch"):
            runner.ensure_protocol(tmp_path, {**plan, "source": "changed"}, register=True)
    with pytest.raises(ValueError, match="Missing protocol"):
        runner.ensure_protocol(tmp_path / "missing", plan)


def test_repeat_resume_and_failure_integrity(tmp_path, monkeypatch):
    config = {"dimension": 2, "dataset": "synthetic", "epsilon": 1., "n_total": 60}
    original = runner.fit
    def broken_naive(method, *args, **kwargs):
        if method == "Naive-equal-budget":
            raise np.linalg.LinAlgError("fixture")
        return original(method, *args, **kwargs)
    monkeypatch.setattr(runner, "fit", broken_naive)
    record = runner.run_repeat(config, 0, "fingerprint")
    record["record_sha256"] = runner.digest(record)
    path = tmp_path / "repeat.json"
    runner.atomic_json(path, record)
    saved = runner.read_repeat(path, "fingerprint", config, 0)
    assert len(saved["rows"]) == len(runner.methods(2))
    assert next(row for row in saved["rows"] if row["method"] == "Naive-equal-budget")["status"] == "failure"
    with pytest.raises(ValueError, match="Incompatible"):
        runner.read_repeat(path, "changed-source", config, 0)
    record["repeat"] = 1
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="checksum"):
        runner.read_repeat(path, "fingerprint", config, 0)


def test_cli_smoke_resume_and_default_dry(tmp_path, monkeypatch, capsys):
    output = tmp_path / "smoke"
    monkeypatch.setattr(runner, "source_manifest", lambda *args: {"fixture": "pinned"})
    runner.main(["--output", str(output)])
    assert not output.exists()
    assert '"mode": "dry-run"' in capsys.readouterr().out
    arguments = ["--mode", "smoke", "--dimensions", "2", "--output", str(output)]
    runner.main(arguments)
    path = next(output.glob("repeat-*.json"))
    before = path.read_bytes()
    monkeypatch.setattr(runner, "run_repeat", lambda *args: pytest.fail("must resume without fitting"))
    runner.main(arguments)
    assert path.read_bytes() == before
    with pytest.raises(ValueError, match="mismatch"):
        runner.main(arguments + ["--repeats", "2"])


def test_naive_exact_unregularized_formula():
    features, response, _ = runner.generate_iid_linear(80, 3, seed=6)
    gram, cross = runner.exact_moments(features, response)
    queries = (3 + 1) * (3 + 4) // 2
    noise = np.random.RandomState(81).laplace(0., queries / .5, queries)
    noise_gram, noise_cross = runner.split_noise_moments(noise, 3)
    expected = np.linalg.solve(gram + noise_gram, cross + noise_cross)
    np.testing.assert_array_equal(runner.fit("Naive-equal-budget", features, response, .5, 81), expected)


@pytest.mark.parametrize("dimension", [12, 40, 60])
def test_requested_dimensions_actual_small_fit(dimension, monkeypatch):
    features, response, _ = runner.generate_iid_linear(100, dimension, seed=15)
    train, target, test, truth = runner.split_train_test(features, response)
    if dimension > 12:
        monkeypatch.setattr(runner, "tensor_noise_moments", lambda *args: pytest.fail("high-p tensor allocation"))
    names = ["S-PROBES"] if dimension > 12 else ["PROBES-plain", "Ada-PROBES", "S-PROBES"]
    for method in names:
        first = runner.evaluate(method, train, target, test, truth, 1., 15)
        second = runner.evaluate(method, train, target, test, truth, 1., 15)
        assert first["status"] == "success", first
        assert first["mse"] == second["mse"]
    if dimension > 12:
        blocks, diagonal = runner.design(dimension)
        assert max(map(len, diagonal)) == 4
        assert len(blocks) == dimension * (dimension + 1) // 20


def test_d6_train_only_and_unclipped_test():
    generator = np.random.RandomState(21)
    features = generator.normal(size=(100, 53))
    response = generator.normal(size=100)
    _, held_out = runner.train_test_split(np.arange(100), test_size=.2, random_state=42)
    initial = runner.prepare_d6(features, response, 40)
    features[held_out] = 1e6
    response[held_out] = 1e9
    changed = runner.prepare_d6(features, response, 40)
    np.testing.assert_array_equal(initial[0], changed[0])
    np.testing.assert_array_equal(initial[1], changed[1])
    assert initial[-1] == changed[-1]
    assert np.all(changed[2] == 1e6) and np.all(changed[3] == 1e9)


def test_production_registration_is_not_execution(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "source_manifest", lambda *args: {"fixture": "pinned"})
    monkeypatch.setattr(runner, "run_repeat", lambda *args: pytest.fail("registration cannot fit"))
    arguments = ["--mode", "production", "--output", str(tmp_path)]
    with pytest.raises(ValueError, match="Missing protocol"):
        runner.main(arguments)
    runner.main(arguments + ["--register"])
    plan = json.loads((tmp_path / "protocol.json").read_text())
    assert [config["n_total"] for config in plan["configs"]] == [120000, 400000, 600000]
    assert plan["repeats"] == 100
    assert plan["method_timeout_seconds"] == 300
    assert "any failed repeat" in plan["failure_policy"]
    assert "prevents an all-repeat headline" in plan["failure_policy"]
    assert "unregularized" in plan["naive_estimator"]
    assert not list(tmp_path.glob("repeat-*.json"))


def test_real_manifest_and_smoke_cli(tmp_path):
    runner.main(["--mode", "smoke", "--dimensions", "2", "--smoke-n-total", "60",
                 "--output", str(tmp_path)])
    protocol = json.loads((tmp_path / "protocol.json").read_text())
    assert protocol["mode"] == "smoke"
    assert any(path.endswith("synthetic_common.py") for path in protocol["sources"]["sha256"])
    assert any("site-packages/binagg/" in path for path in protocol["sources"]["sha256"])
    assert len(list(tmp_path.glob("repeat-*.json"))) == 1


def test_fresh_dataset_author_seed_mapping(monkeypatch):
    observed = []
    generate = runner.generate_iid_linear
    def capture(*args, **kwargs):
        observed.append(kwargs["seed"])
        return generate(*args, **kwargs)
    monkeypatch.setattr(runner, "generate_iid_linear", capture)
    config = {"dataset": "synthetic", "dimension": 2, "epsilon": 1., "n_total": 60}
    for repeat in range(2):
        runner.run_repeat(config, repeat, "fixture")
    assert observed == [runner._cell_seed(42, 2, 30, repeat) for repeat in range(2)]
    assert observed[0] != observed[1]
    assert len({runner.method_seed(observed[0], method) for method in runner.methods(2)}) == len(runner.methods(2))


def test_d6_cli_fixture_original_unit_mse(tmp_path):
    raw = np.random.RandomState(9).randint(0, 100, (100, 55)).astype(float)
    raw[:, 0] = 2000 + raw[:, 1]
    fixture = tmp_path / "covtype.csv"
    np.savetxt(fixture, raw, delimiter=",")
    output = tmp_path / "outputs"
    runner.main(["--mode", "smoke", "--dataset", "d6", "--dimensions", "40",
                 "--epsilon", "1", "--smoke-n-total", "100", "--d6-file", str(fixture),
                 "--output", str(output)])
    saved = json.loads(next(output.glob("repeat-*.json")).read_text())
    assert len(saved["rows"]) == 1
    row = saved["rows"][0]
    assert row["method"] == "S-PROBES" and row["status"] == "success"
    assert row["n_train"] == 80 and row["n_test"] == 20
    _, held_out = runner.train_test_split(np.arange(100), test_size=.2, random_state=42)
    test = raw[held_out][:, saved["metadata"]["selected_raw_columns"]]
    beta = np.array(row["coefficients"])
    expected = float(np.mean((raw[held_out, 0] - (beta[0] + test @ beta[1:])) ** 2))
    assert row["mse"] == expected
    protocol = json.loads((output / "protocol.json").read_text())
    assert protocol["sources"]["sha256"][str(fixture)] == runner.file_hash(fixture)