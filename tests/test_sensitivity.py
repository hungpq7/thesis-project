import json

import duckdb
import pandas as pd
import pytest

from buyrank import ExperimentConfig
from buyrank.data.storage import load_model_inputs
from buyrank.model import Experiment, PurchaseRanker, experiment as experiment_module
from buyrank.model.params import save_params
from buyrank.sensitivity import SensitivityExperiment


def test_sensitivity_grid_keeps_other_settings_fixed(tmp_path):
    config = ExperimentConfig(product=258, random_state=17, affinity_lookback_days=21,
                              n_trials_linear=2, training_lookback_days=28, n_feature_categories=100)
    sensitivity = SensitivityExperiment(259, tmp_path, [50, 100, 50], [14, 28], config=config)
    scenarios = [exp for _, _, exp in sensitivity._experiments()]
    assert [(exp.config.n_feature_categories, exp.config.training_lookback_days) for exp in scenarios] == [
        (50, 14), (50, 28), (100, 14), (100, 28)]
    for exp in scenarios:
        assert isinstance(exp, Experiment)
        assert exp.config.product == 259
        assert exp.config.random_state == 17
        assert exp.config.affinity_lookback_days == 21
        assert exp.config.n_trials_linear == 2
        assert exp.raw_dir == tmp_path / "raw_data"
        assert exp.product_dir == tmp_path / "sensitivity" / "259" / (
            f"D{exp.config.n_feature_categories:03d}_L{exp.config.training_lookback_days}")
    assert config.product == 258 and config.n_feature_categories == 100 and config.training_lookback_days == 28
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("D_values,L_values", [([-1], [28]), ([1.5], [28]), ([0], [0]),
                                                ([0], [1.5]), ([], [28]), ([0], [])])
def test_invalid_sensitivity_values(tmp_path, D_values, L_values):
    with pytest.raises(ValueError):
        SensitivityExperiment(258, tmp_path, D_values, L_values)


def test_missing_best_params_reported_without_preparation(tmp_path, capsys):
    sensitivity = SensitivityExperiment(258, tmp_path, [0], [28])
    candidate = dict(algorithm="linear", objective="poisson", label="count")
    assert sensitivity.evaluate([candidate]) is None
    assert "Missing best params" in capsys.readouterr().out
    assert not sensitivity.metrics_path.exists()


def test_poisson_solver_override_only_changes_linear_poisson_in_memory(tmp_path, monkeypatch):
    sensitivity = SensitivityExperiment(258, tmp_path, [0], [28])
    candidates = [dict(algorithm="linear", objective="poisson", label="binary"),
                  dict(algorithm="linear", objective="poisson", label="count"),
                  dict(algorithm="lightgbm", objective="poisson", label="count"),
                  dict(algorithm="linear", objective="mse", label="count")]
    params = {(258, c["label"], c["objective"], c["algorithm"]): {"pos_weight": 3}
              for c in candidates}
    save_params(sensitivity.params_path, params)
    original = sensitivity.params_path.read_bytes()
    calls = []
    monkeypatch.setattr(sensitivity, "_evaluate_phase",
                        lambda exp, D, L, phase, keys, saved: calls.append(saved))
    sensitivity.evaluate(candidates, phase="valid", poisson_solver="newton-cholesky")
    assert len(calls) == 1
    for key, baseline in params.items():
        expected = dict(baseline)
        if key[2:] == ("poisson", "linear"):
            expected["solver"] = "newton-cholesky"
        assert calls[0][key] == expected
    sensitivity.evaluate(candidates, phase="valid")
    assert calls[1] == params
    assert sensitivity.params_path.read_bytes() == original


def test_old_metrics_without_solver_are_preserved(tmp_path):
    sensitivity = SensitivityExperiment(258, tmp_path, [0], [28])
    sensitivity.metrics_path.parent.mkdir()
    sensitivity.metrics_path.write_text(
        "product,D,L,algorithm,label,objective,phase,recall_20\n"
        "258,0,28,linear,count,poisson,test,0.2\n"
        "259,0,28,lightgbm,count,poisson,test,0.3\n")
    row = (258, 0, 28, "linear", "count", "poisson", "newton-cholesky", "test", 0.5)
    sensitivity._save_metrics([row])
    report = pd.read_csv(sensitivity.metrics_path)
    assert dict(zip(report.solver, report.recall_20)) == {
        "unknown": 0.2, "not_applicable": 0.3, "newton-cholesky": 0.5}


def test_sensitivity_pipeline_writes_only_scenario_artifacts(tmp_path, monkeypatch, capsys):
    base = Experiment(258, tmp_path)
    key = (258, "count", "mse", "linear")
    params = {"lambda_l2": 1.0}
    save_params(base.params_path, {key: params}, {key: 3.0})
    original_params = base.params_path.read_bytes()
    base.report_dir.mkdir()
    base.metrics_path.write_text("original metrics")

    class Connection:
        def close(self):
            pass

    def connect(path):
        assert path == base.raw_dir
        return Connection()

    def build_splits(con, config, categories):
        assert len(categories) == config.n_feature_categories
        frame = pd.DataFrame({f"ft_{i}": [0, 1] * 6 for i in range(config.n_feature_categories + 3)})
        frame["lb_binary"] = [0, 1] * 6
        return {phase: frame.assign(lb_count=frame.lb_binary * count)
                for phase, count in (("train", 2), ("valid", 3), ("test", 4))}

    monkeypatch.setattr(experiment_module, "connect", connect)
    monkeypatch.setattr(experiment_module, "select_feature_categories",
                        lambda con, config: list(range(config.n_feature_categories)))
    monkeypatch.setattr(experiment_module, "build_splits", build_splits)
    monkeypatch.setattr(Experiment, "run", lambda *args, **kwargs: pytest.fail("No tuning in sensitivity"))
    monkeypatch.setattr(PurchaseRanker, "save", lambda *args, **kwargs: pytest.fail("No model saving in sensitivity"))

    original_fit = PurchaseRanker.fit_csr
    fitted_counts = []

    def record_fit(self, X, labels, fitted_params, **kwargs):
        assert fitted_params == params
        fitted_counts.append(labels["lb_count"].max())
        return original_fit(self, X, labels, fitted_params, **kwargs)

    monkeypatch.setattr(PurchaseRanker, "fit_csr", record_fit)
    sensitivity = SensitivityExperiment(258, tmp_path, [0, 2], [14])
    assert sensitivity.prepare_data() is None
    candidate = dict(algorithm="linear", objective="mse", label="count")
    missing = dict(algorithm="linear", objective="poisson", label="count")
    assert sensitivity.evaluate([candidate, missing], phase="valid") is None
    assert "poisson" in capsys.readouterr().out
    assert fitted_counts == [2, 2]
    assert set(pd.read_csv(sensitivity.metrics_path).phase) == {"valid"}
    assert sensitivity.evaluate([candidate], phase="test") is None
    assert fitted_counts == [2, 2, 3, 3]
    report = pd.read_csv(sensitivity.metrics_path)
    assert len(report) == 4
    assert set(report.phase) == {"valid", "test"}
    assert set(report.D) == {0, 2}
    assert set(report.recall_20) == {1 / 3}
    assert sensitivity.evaluate([candidate]) is None
    assert fitted_counts == [2, 2, 3, 3, 2, 3, 2, 3]
    pd.testing.assert_frame_equal(pd.read_csv(sensitivity.metrics_path), report)
    assert base.params_path.read_bytes() == original_params
    assert base.metrics_path.read_text() == "original metrics"
    assert not base.processed_dir.exists()
    assert not list(sensitivity.product_dir.rglob("*.joblib"))
    assert not list(sensitivity.product_dir.rglob("best_params.csv"))
    assert sorted(p.name for p in sensitivity.product_dir.iterdir()) == ["D000_L14", "D002_L14"]

    other = SensitivityExperiment(259, tmp_path, [0], [14])
    assert other.metrics_path == sensitivity.metrics_path == tmp_path / "sensitivity" / "metrics.csv"
    save_params(other.params_path, {(259, "count", "mse", "linear"): params})
    other.prepare_data()
    other.evaluate([candidate], phase="test")
    combined = pd.read_csv(other.metrics_path)
    assert len(combined) == 5
    pd.testing.assert_frame_equal(combined.query("product == 258").reset_index(drop=True), report)
    assert combined.query("product == 259").phase.tolist() == ["test"]
    sensitivity.evaluate([candidate], phase="valid")
    pd.testing.assert_frame_equal(pd.read_csv(other.metrics_path), combined)
    assert list((tmp_path / "sensitivity").rglob("metrics.csv")) == [other.metrics_path]


def test_zero_categories_real_preprocessing_and_poisson_pipeline(tmp_path, monkeypatch):
    con = duckdb.connect()
    con.execute("""
        CREATE TABLE product_properties AS
        SELECT * FROM (VALUES (1, 258), (2, 999)) AS t(sku, category)
    """)
    con.execute("""
        CREATE TABLE product_buy AS
        SELECT client_id, TIMESTAMP '2022-10-20' AS timestamp, 2 AS sku
        FROM range(1, 13) AS clients(client_id)
        UNION ALL
        SELECT client_id, timestamp, 1 AS sku
        FROM range(1, 13) AS clients(client_id)
        CROSS JOIN (VALUES (TIMESTAMP '2022-10-21'), (TIMESTAMP '2022-10-24'),
                           (TIMESTAMP '2022-11-07'), (TIMESTAMP '2022-11-21')) AS dates(timestamp)
        WHERE client_id % 2 = 0
        UNION ALL
        SELECT client_id, timestamp, 1 AS sku
        FROM range(1, 13) AS clients(client_id)
        CROSS JOIN (VALUES (TIMESTAMP '2022-10-25'), (TIMESTAMP '2022-11-08'),
                           (TIMESTAMP '2022-11-22')) AS dates(timestamp)
        WHERE client_id % 4 = 0
    """)
    for table in ("add_to_cart", "remove_from_cart"):
        con.execute(f"""
            CREATE TABLE {table} AS
            SELECT client_id, TIMESTAMP '2022-10-22' AS timestamp, sku
            FROM (VALUES (1, 1), (1, 2), (2, 2)) AS events(client_id, sku)
        """)
    monkeypatch.setattr(experiment_module, "connect", lambda _: con)
    sensitivity = SensitivityExperiment(258, tmp_path, [0], [28])
    assert sensitivity.prepare_data() is None
    _, _, exp = next(sensitivity._experiments())

    assert json.loads((exp.processed_dir / "feature_cats.json").read_text()) == []
    inputs, features = load_model_inputs(exp.processed_dir, splits=("train", "valid", "test"))
    assert features == ["ft_cat_258_add_cart_count", "ft_cat_258_remove_cart_count",
                        "ft_cat_258_buy_count"]
    for X, labels in inputs.values():
        assert X.shape == (12, 3)
        assert labels["lb_binary"].sum() == 6
        assert labels["lb_count"].sum() == 9
    train = pd.read_parquet(exp.processed_dir / "df_train.parquet")
    assert train.loc[1, features].tolist() == [1, 1, 0]
    assert train.loc[2, features].tolist() == [0, 0, 1]

    candidates = [dict(algorithm=algorithm, objective="poisson", label=label)
                  for label in ("binary", "count") for algorithm in ("linear", "lightgbm")]
    params = {(258, c["label"], c["objective"], c["algorithm"]):
              ({"lambda_l2": 1.0} if c["algorithm"] == "linear"
               else {"n_estimators": 5, "n_jobs": 2, "min_child_samples": 1})
              for c in candidates}
    save_params(sensitivity.params_path, params)
    assert sensitivity.evaluate(candidates, poisson_solver="newton-cholesky") is None
    report = pd.read_csv(sensitivity.metrics_path)
    assert len(report) == 8
    assert set(report.query("algorithm == 'linear'").solver) == {"newton-cholesky"}
    assert set(report.query("algorithm == 'lightgbm'").solver) == {"not_applicable"}
    assert sensitivity.evaluate(candidates, poisson_solver="lbfgs") is None
    report = pd.read_csv(sensitivity.metrics_path)
    assert len(report) == 12
    assert set(report.query("algorithm == 'linear'").solver) == {"lbfgs", "newton-cholesky"}
    assert sensitivity.evaluate(candidates) is None
    pd.testing.assert_frame_equal(pd.read_csv(sensitivity.metrics_path), report)
    assert not exp.model_dir.exists()
