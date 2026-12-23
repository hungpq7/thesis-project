import pandas as pd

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
    results = exp.evaluate()
    assert calls == [("valid",), ("test",)]
    assert not exp.dataset
    assert set(results) == {key, binary}
    assert set(results[key]) == {"valid", "test"}
    assert exp.evaluate() == {}

    metrics = pd.read_csv(exp.metrics_path)
    assert len(metrics) == 44
    assert not metrics.duplicated(["product", "label", "objective", "algorithm", "phase", "metric"]).any()
    assert set(metrics.phase) == {"valid", "test"}
    # A partially completed group is "new" even though the shared CSV exists.
    incomplete = (metrics.label == "count") & (metrics.phase == "valid") & (metrics.metric == "r2")
    metrics.loc[~incomplete].to_csv(exp.metrics_path, index=False)
    assert exp.refit(candidate="new") == {key: {}}
    assert set(exp.evaluate(split="valid")[key]) == {"valid"}
    assert exp.evaluate() == {}

    models[key]["test"].unlink()
    assert set(exp.refit(candidate="new")[key]) == {"test"}
    remaining = pd.read_csv(exp.metrics_path)
    assert not ((remaining.label == "count") & (remaining.phase == "test")).any()
    assert len(remaining) == 33
    assert set(exp.evaluate(candidate="new")[key]) == {"valid", "test"}
    assert exp.evaluate(candidate="new") == {}
