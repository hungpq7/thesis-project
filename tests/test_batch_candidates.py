import pandas as pd

from buyrank import ExperimentConfig
from buyrank.model import Experiment
from buyrank.model.params import save_params


def test_batch_processes_tuned_candidates_and_repairs_incomplete_outputs(tmp_path):
    exp = Experiment(ExperimentConfig(), tmp_path)
    frame = pd.DataFrame({"ft_1": range(10), "lb_binary": [0, 1] * 5, "lb_count": [0, 2] * 5})
    exp.dataset = {split: frame for split in ("train", "valid", "test")}
    key = (258, "count", "mse", "linear")
    binary = (258, "binary", "mse", "linear")
    unrelated = (259, "count", "mse", "linear")
    assert exp.refit(candidate="new") == {}
    save_params(exp.params_path, {candidate: {"lambda_l2": 1} for candidate in (key, binary, unrelated)})

    models = exp.refit(candidate="all")
    assert set(models) == {key, binary}
    assert set(models[key]) == {"valid", "test"}
    results = exp.evaluate(candidate="all")
    assert set(results) == {key, binary}
    assert set(results[key]) == {"valid", "test"}
    assert exp.evaluate(candidate="new") == {}

    report_dir = exp.model_dir / "runs" / "linear-mse-count"
    (report_dir / "valid_metrics.csv").rename(report_dir / "valid_recall.csv")
    assert exp.refit(candidate="new") == {key: {}}
    assert set(exp.evaluate(candidate="new")) == {key}

    models[key]["test"].unlink()
    assert set(exp.refit(candidate="new")[key]) == {"test"}
    assert not (report_dir / "test_metrics.csv").exists()
    assert set(exp.evaluate(candidate="new")[key]) == {"valid", "test"}
    assert exp.evaluate(candidate="new") == {}
