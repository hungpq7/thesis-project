import pandas as pd
import pytest

from buyrank import ExperimentConfig
from buyrank.data.storage import load_dataset
from buyrank.model import Experiment
from buyrank.model import experiment as experiment_module
from buyrank.model import tuning as tuning_module
from buyrank.model.ranker import PurchaseRanker


def test_fit_and_evaluation_use_separate_labels(tmp_path, monkeypatch):
    df = pd.DataFrame({"ft_a": [0, 1, 2], "lb_binary": [0, 1, 1], "lb_count": [0, 3, 7]})
    fitted_labels = []
    score_labels = []

    class Estimator:
        def fit(self, x, y, **kwargs):
            fitted_labels.append(y.tolist())

        def predict(self, x):
            return x["ft_a"].to_numpy()

    monkeypatch.setattr(PurchaseRanker, "_build_linear", lambda self, params: Estimator())
    monkeypatch.setattr(PurchaseRanker, "save", lambda self, path: path)
    original_recall = tuning_module.recall_at_k
    original_compare = experiment_module.compare_recall

    def record_validation(labels, *args, **kwargs):
        score_labels.append(labels.tolist())
        return original_recall(labels, *args, **kwargs)

    def record_evaluation(thresholds, scores, *, true_col, pred_cols):
        score_labels.append(scores[true_col].tolist())
        return original_compare(thresholds, scores, true_col=true_col, pred_cols=pred_cols)

    monkeypatch.setattr(tuning_module, "recall_at_k", record_validation)
    monkeypatch.setattr(experiment_module, "compare_recall", record_evaluation)
    exp = Experiment(ExperimentConfig(n_trials_linear=1), tmp_path)

    def load_data():
        exp.datasets = {split: df for split in ("train", "valid", "test")}

    monkeypatch.setattr(exp, "load_data", load_data)
    for label, expected in (("binary", [0, 1, 1]), ("count", [0, 3, 7])):
        fitted_labels.clear()
        score_labels.clear()
        exp.run(algorithm="linear", loss="mse", label=label)
        assert fitted_labels == [expected] * 4
        assert score_labels == [[0, 1, 1]] * 3
        assert (tmp_path / f"model/258/runs/linear-mse-{label}/test_recall.csv").is_file()

    with pytest.raises(ValueError, match="Logistic"):
        exp.run(algorithm="linear", loss="logistic", label="count")


def test_load_legacy_label_columns(tmp_path):
    for split in ("train", "valid", "test"):
        pd.DataFrame({"lb_clf": [0, 1], "lb_reg": [0, 2]}).to_parquet(tmp_path / f"df_{split}.parquet")
    datasets, _ = load_dataset(tmp_path)
    assert datasets["train"].columns.tolist() == ["lb_binary", "lb_count"]


def test_run_reports_missing_parquet(tmp_path):
    exp = Experiment(ExperimentConfig(), tmp_path)
    with pytest.raises(FileNotFoundError) as exc:
        exp.run(algorithm="linear", loss="mse")
    assert "exp.prepare_data()" in str(exc.value)
    for split in ("train", "valid", "test"):
        assert str(exp.processed_dir / f"df_{split}.parquet") in str(exc.value)
