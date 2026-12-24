import json

import duckdb
import pandas as pd
import pytest

from buyrank import ExperimentConfig
from buyrank.data.storage import load_model_inputs
from buyrank.model import Experiment, experiment as experiment_module
from buyrank.sensitivity import SensitivityExperiment


def test_sensitivity_grid_keeps_other_settings_fixed(tmp_path):
    config = ExperimentConfig(product=258, random_state=17, affinity_lookback_days=21,
                              n_trials_linear=2, lookback_days=28, n_feature_categories=100)
    sensitivity = SensitivityExperiment(259, tmp_path, config=config)
    scenarios = list(sensitivity.experiments(D_values=[50, 100, 50], L_values=[14, 28]))
    assert [(exp.config.n_feature_categories, exp.config.lookback_days) for exp in scenarios] == [
        (50, 14), (50, 28), (100, 14), (100, 28)]
    for exp in scenarios:
        assert isinstance(exp, Experiment)
        assert exp.config.product == 259
        assert exp.config.random_state == 17
        assert exp.config.affinity_lookback_days == 21
        assert exp.config.n_trials_linear == 2
        assert exp.raw_dir == tmp_path / "raw_data"
        assert exp.product_dir == tmp_path / "sensitivity" / "259" / (
            f"D{exp.config.n_feature_categories}_L{exp.config.lookback_days}")
    assert sensitivity.experiment(D=0).config.lookback_days == 28
    assert sensitivity.experiment(L=14).config.n_feature_categories == 100
    assert config.product == 258 and config.n_feature_categories == 100 and config.lookback_days == 28
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("kwargs", [{"D": -1}, {"D": 1.5}, {"L": 0}, {"L": 1.5}])
def test_invalid_sensitivity_values(tmp_path, kwargs):
    sensitivity = SensitivityExperiment(258, tmp_path)
    with pytest.raises(ValueError):
        sensitivity.experiment(**kwargs)


def test_sensitivity_pipeline_writes_only_scenario_artifacts(tmp_path, monkeypatch):
    base = Experiment(258, tmp_path)
    base.model_dir.mkdir(parents=True)
    base.params_path.write_text("original prediction artifacts")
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
        frame = pd.DataFrame({f"ft_{i}": [j % (i + 2) for j in range(12)]
                              for i in range(config.n_feature_categories + 3)})
        frame["lb_binary"] = [0, 1] * 6
        frame["lb_count"] = [0, 2] * 6
        return {phase: frame for phase in ("train", "valid", "test")}

    monkeypatch.setattr(experiment_module, "connect", connect)
    monkeypatch.setattr(experiment_module, "select_feature_categories",
                        lambda con, config: list(range(config.n_feature_categories)))
    monkeypatch.setattr(experiment_module, "build_splits", build_splits)
    sensitivity = SensitivityExperiment(258, tmp_path, config=ExperimentConfig(n_trials_linear=1))
    for exp in sensitivity.experiments(D_values=[0, 2], L_values=[14]):
        assert exp.prepare_data() is None
        exp.run(algorithm="linear", objective="mse", label="count")
        exp.refit(candidate="all")
        assert exp.evaluate() is None
        assert exp.bootstrap_eval(n_resamples=5) is None
        assert exp.params_path.is_file() and exp.metrics_path.is_file()
        assert exp.pairwise_path.is_file()
        assert len(list(exp.model_dir.glob("*.joblib"))) == 2
        assert len(list((exp.report_dir / "replicates").glob("*.csv"))) == 2
    assert base.params_path.read_text() == "original prediction artifacts"
    assert base.metrics_path.read_text() == "original metrics"
    assert not base.processed_dir.exists()
    assert sorted(p.name for p in (tmp_path / "sensitivity" / "258").iterdir()) == ["D0_L14", "D2_L14"]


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
    config = ExperimentConfig(n_trials_linear=1, n_trials_lightgbm=1)
    exp = SensitivityExperiment(258, tmp_path, config=config).experiment(D=0, L=28)
    assert exp.prepare_data() is None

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

    params = exp.run(objective="poisson")
    assert set(params) == {(258, label, "poisson", algorithm)
                           for label in ("binary", "count")
                           for algorithm in ("linear", "lightgbm")}
    exp.refit(candidate="all")
    exp.evaluate()
    exp.bootstrap_eval(n_resamples=5)
    assert len(list(exp.model_dir.glob("*.joblib"))) == 8
    assert len(pd.read_csv(exp.metrics_path)) == 88
