import pandas as pd
import pytest

from buyrank import ExperimentConfig
from buyrank.model import Experiment
from buyrank.model.params import save_params
from buyrank.data.storage import save_dataset
from buyrank.model import experiment as experiment_module


def test_batch_processes_tuned_candidates_and_repairs_incomplete_outputs(tmp_path, monkeypatch):
    exp = Experiment(ExperimentConfig(), tmp_path)
    frame = pd.DataFrame({"ft_1": range(10), "lb_binary": [0, 1] * 5, "lb_count": [0, 2] * 5})
    save_dataset(exp.processed_dir, {split: frame for split in ("train", "valid", "test")}, [])
    for path in (exp.processed_dir).glob("*.parquet"):
        path.unlink()
    calls = []
    original_load = experiment_module.load_model_inputs

    def record_load(directory, splits):
        calls.append(splits)
        return original_load(directory, splits)

    monkeypatch.setattr(experiment_module, "load_model_inputs", record_load)
    key = (258, "count", "mse", "linear")
    binary = (258, "binary", "mse", "linear")
    unrelated = (259, "count", "mse", "linear")
    assert exp.refit(candidate="new") == {}
    save_params(exp.params_path, {candidate: {"lambda_l2": 1} for candidate in (key, binary, unrelated)})

    models = exp.refit(candidate="all")
    assert calls == [("train",), ("valid",)]
    calls.clear()
    assert set(models) == {key, binary}
    assert set(models[key]) == {"valid", "test"}
    assert exp.evaluate() is None
    assert calls == [("valid",), ("test",)]
    assert not exp.dataset
    assert exp.evaluate() is None

    metrics = pd.read_csv(exp.metrics_path)
    assert len(metrics) == 44
    assert not metrics.duplicated(["product", "label", "objective", "algorithm", "phase", "metric"]).any()
    assert set(metrics.phase) == {"valid", "test"}
    # A partially completed group is "new" even though the shared CSV exists.
    incomplete = (metrics.label == "count") & (metrics.phase == "valid") & (metrics.metric == "r2")
    metrics.loc[~incomplete].to_csv(exp.metrics_path, index=False)
    assert exp.refit(candidate="new") == {key: {}}
    assert exp.evaluate(split="valid") is None
    assert len(pd.read_csv(exp.metrics_path)) == 44
    assert exp.evaluate() is None

    models[key]["test"].unlink()
    assert set(exp.refit(candidate="new")[key]) == {"test"}
    remaining = pd.read_csv(exp.metrics_path)
    assert not ((remaining.label == "count") & (remaining.phase == "test")).any()
    assert len(remaining) == 33
    assert exp.evaluate(candidate="new") is None
    assert len(pd.read_csv(exp.metrics_path)) == 44
    assert exp.evaluate(candidate="new") is None


@pytest.mark.parametrize("all_combinations", [False, True])
def test_evaluation_uses_all_saved_candidates(tmp_path, all_combinations):
    exp = Experiment(ExperimentConfig(), tmp_path)
    # Binary-valued counts let every estimator fit all twelve combinations.
    positive_count = 1 if all_combinations else 2
    frame = pd.DataFrame({"ft_a": range(24), "lb_binary": [0, 1] * 12,
                          "lb_count": [0, positive_count] * 12})
    save_dataset(exp.processed_dir, {phase: frame for phase in ("train", "valid", "test")}, [])
    variants = ([(label, objective) for label in ("binary", "count")
                 for objective in ("logistic", "mse", "poisson")] if all_combinations
                else [("binary", "logistic"), ("count", "mse"), ("count", "poisson"), ("binary", "poisson")])
    keys = [(258, label, objective, algorithm)
            for algorithm in ("linear", "lightgbm") for label, objective in variants]
    params = {key: ({"lambda_l2": 1.0} if key[3] == "linear"
                    else {"n_jobs": 2, "n_estimators": 3, "min_child_samples": 1}) for key in keys}
    save_params(exp.params_path, params)
    exp.refit(candidate="all")
    assert len(list(exp.model_dir.glob("*.joblib"))) == len(keys) * 2
    # Omitted label must include both Poisson variants.
    assert exp.evaluate("valid", algorithm="linear") is None
    metrics = pd.read_csv(exp.metrics_path)
    assert len(metrics) == len(variants) * 11
    if all_combinations:
        assert exp.evaluate("test", algorithm="linear", objective="logistic", label="count") is None
        explicit = pd.read_csv(exp.metrics_path).query("phase == 'test' and algorithm == 'linear' and objective == 'logistic' and label == 'count'")
        assert len(explicit) == 11
    assert exp.bootstrap_eval(split="test", objective="poisson", n_resamples=5) is None
    result = {"metrics": pd.read_csv(exp.metrics_path)}
    assert len(result["metrics"].query("phase == 'test' and objective == 'poisson'")) == 44
    exp.evaluate()
    assert exp.bootstrap_eval(n_resamples=5) is None
    result = {"metrics": pd.read_csv(exp.metrics_path)}
    assert len(result["metrics"]) == len(keys) * 2 * 11
    assert len(list((exp.report_dir / "replicates").glob("*.csv"))) == len(keys) * 2
    assert set(result["metrics"][["product", "label", "objective", "algorithm"]]
               .drop_duplicates().itertuples(index=False, name=None)) == set(keys)


def test_batch_evaluation_reports_rankers_missing_from_params(tmp_path):
    exp = Experiment(ExperimentConfig(), tmp_path)
    exp.model_dir.mkdir(parents=True)
    path = exp.model_dir / "linear_binary_poisson_test.joblib"
    path.touch()
    with pytest.raises(ValueError, match=path.name):
        exp.evaluate()
    with pytest.raises(ValueError, match=path.name):
        exp.bootstrap_eval(n_resamples=5)
