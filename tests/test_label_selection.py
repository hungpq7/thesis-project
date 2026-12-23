import pandas as pd
import pytest
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from buyrank import ExperimentConfig
from buyrank.data.storage import load_dataset, save_dataset
from buyrank.model import Experiment
from buyrank.model import experiment as experiment_module
from buyrank.model import tuning as tuning_module
from buyrank.model.ranker import PurchaseRanker


def test_fit_and_evaluation_use_separate_labels(tmp_path, monkeypatch):
    df = pd.DataFrame({"ft_a": [0, 1, 2], "lb_binary": [0, 1, 1], "lb_count": [0, 3, 7]})
    fitted_labels = []
    score_labels = []

    class Estimator(BaseEstimator):
        def fit(self, x, y, **kwargs):
            fitted_labels.append(y.tolist())
            self.fitted_ = True
            return self

        def predict(self, x):
            return x[:, 0].toarray().ravel()

    monkeypatch.setattr(PurchaseRanker, "_build_linear", lambda self, params: Pipeline([
        ("scaler", StandardScaler(with_mean=False)), ("estimator", Estimator())
    ]))
    saved_models = {}

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        saved_models[path] = self

    monkeypatch.setattr(PurchaseRanker, "save", save)
    monkeypatch.setattr(PurchaseRanker, "load", staticmethod(saved_models.__getitem__))
    original_recall = tuning_module.recall_at_k
    original_evaluate = experiment_module.evaluate_predictions

    def record_validation(labels, *args, **kwargs):
        score_labels.append(labels.tolist())
        return original_recall(labels, *args, **kwargs)

    def record_evaluation(frame, predictions, label, **kwargs):
        score_labels.append(frame["lb_binary"].tolist())
        return original_evaluate(frame, predictions, label, **kwargs)

    monkeypatch.setattr(tuning_module, "recall_at_k", record_validation)
    monkeypatch.setattr(experiment_module, "evaluate_predictions", record_evaluation)
    exp = Experiment(ExperimentConfig(n_trials_linear=1), tmp_path)

    validation = df.assign(lb_count=[0, 9, 11])
    save_dataset(exp.processed_dir, {"train": df, "valid": validation, "test": df}, [])

    def load_data():
        pytest.fail("Model operations must not load Parquet")

    monkeypatch.setattr(exp, "load_data", load_data)
    for label, expected in (("binary", [0, 1, 1]), ("count", [0, 3, 7])):
        fitted_labels.clear()
        score_labels.clear()
        candidate = dict(algorithm="linear", objective="mse", label=label)
        best_params = exp.run(**candidate)
        assert not exp.dataset
        assert list(best_params) == [(258, label, "mse", "linear")]
        assert fitted_labels == [expected]
        assert not list(exp.model_dir.glob(f"linear_{label}_mse_*.joblib"))
        assert score_labels == [[0, 1, 1]]
        evaluator = Experiment(exp.config, tmp_path)
        monkeypatch.setattr(evaluator, "load_data", load_data)
        with pytest.raises(FileNotFoundError, match="refit"):
            evaluator.evaluate("valid", **candidate)
        evaluator.refit("valid", **candidate)
        evaluator.refit("test", **candidate)
        evaluator.evaluate("valid", **candidate)
        evaluator.evaluate("test", **candidate)
        expected_test_fit = [0, 1, 1] if label == "binary" else [0, 9, 11]
        assert fitted_labels == [expected, expected, expected_test_fit]
        assert score_labels == [[0, 1, 1]] * 3
        fresh = Experiment(exp.config, tmp_path)
        load_calls = []

        original_load = experiment_module.load_model_inputs

        def record_load(directory, splits=("train", "valid")):
            load_calls.append(splits)
            return original_load(directory, splits)

        with monkeypatch.context() as patch:
            patch.setattr(experiment_module, "load_model_inputs", record_load)
            patch.setattr(fresh, "load_data", load_data)
            fresh.evaluate("valid", **candidate)
            fresh.evaluate("test", **candidate)
        assert fitted_labels == [expected, expected, expected_test_fit]
        fresh.refit("test", **candidate)
        assert fitted_labels[-2:] == [expected_test_fit] * 2
        assert len(fitted_labels) == 4
        assert load_calls == [("valid",), ("test",)]
        assert fresh.metrics_path.is_file()


def test_load_legacy_label_columns(tmp_path):
    for split in ("train", "valid", "test"):
        pd.DataFrame({"lb_clf": [0, 1], "lb_reg": [0, 2]}).to_parquet(tmp_path / f"df_{split}.parquet")
    dataset, _ = load_dataset(tmp_path)
    assert dataset["train"].columns.tolist() == ["lb_binary", "lb_count"]
    summary = pd.read_csv(tmp_path / "split_summary.csv").set_index("split")
    assert summary.loc["valid"].to_dict() == dict(n_rows=2, n_positive=1, n_selected_05=1, n_selected_10=1, n_selected_20=1)


def test_run_reports_missing_model_inputs(tmp_path):
    exp = Experiment(ExperimentConfig(), tmp_path)
    with pytest.raises(FileNotFoundError) as exc:
        exp.run(algorithm="linear", objective="mse")
    assert "exp.prepare_data()" in str(exc.value)
    assert "feature_names.json" in str(exc.value)
    for split in ("train", "valid"):
        for prefix in ("X", "y"):
            assert str(exp.processed_dir / f"{prefix}_{split}.npz") in str(exc.value)
    assert "X_test.npz" not in str(exc.value)


def test_run_reuses_npz_matrices_across_algorithms_and_trials(tmp_path, monkeypatch):
    from scipy.sparse import isspmatrix_csr
    from buyrank.model import ranker as ranker_module

    df = pd.DataFrame({"ft_b": [0, 1, 2], "ft_a": [1, 0, 2],
                       "lb_binary": [0, 1, 1], "lb_count": [0, 3, 7]})
    exp = Experiment(ExperimentConfig(n_trials_linear=2, n_trials_lightgbm=2), tmp_path)
    save_dataset(exp.processed_dir, {"train": df, "valid": df}, [])
    for path in (exp.processed_dir).glob("*.parquet"):
        path.unlink()

    def no_conversion(*args, **kwargs):
        pytest.fail("NPZ run must not convert a DataFrame")

    monkeypatch.setattr(ranker_module, "_to_csr", no_conversion)
    monkeypatch.setattr(tuning_module, "_to_csr", no_conversion)
    train_matrices, valid_matrices = [], []
    train_values, valid_values = [], []
    calls = []
    original_scale = experiment_module.scale_linear_inputs

    def record_scaling(X_train, X_valid=None, *, copy=True):
        assert copy is False
        result = original_scale(X_train, X_valid, copy=copy)
        assert result[1] is X_train
        assert result[2] is X_valid
        calls.append(result[0])
        return result

    monkeypatch.setattr(experiment_module, "scale_linear_inputs", record_scaling)

    class Estimator(BaseEstimator):
        def fit(self, X, y, **kwargs):
            assert isspmatrix_csr(X)
            train_matrices.append(X)
            train_values.append(X.toarray())
            self.classes_ = np.unique(y)
            self.fitted_ = True
            return self

        def predict(self, X):
            assert isspmatrix_csr(X)
            valid_matrices.append(X)
            valid_values.append(X.toarray())
            return X[:, 0].toarray().ravel()

        def predict_proba(self, X):
            import numpy as np
            p = self.predict(X) / 2
            probs = np.zeros((len(p), len(self.classes_)))
            probs[:, 0], probs[:, -1] = 1 - p, p
            return probs

    monkeypatch.setattr(PurchaseRanker, "_build_linear", lambda self, params: Pipeline([
        ("scaler", StandardScaler(with_mean=False)), ("estimator", Estimator())
    ]))
    monkeypatch.setattr(PurchaseRanker, "_build_lightgbm", lambda self, params: Estimator())
    best_params = exp.run()
    assert set(best_params) == {
        (258, label, objective, algorithm)
        for algorithm in ("linear", "lightgbm")
        for objective in ("logistic", "mse", "poisson")
        for label in ("binary", "count")
    }
    assert len(train_matrices) == len(valid_matrices) == 24
    assert all(X is train_matrices[0] for X in train_matrices)
    assert all(X is valid_matrices[0] for X in valid_matrices)
    assert len(calls) == 1
    raw = df[["ft_b", "ft_a"]].to_numpy()
    scaled = raw / raw.std(axis=0)
    for observed in train_values[:12] + valid_values[:12]:
        np.testing.assert_allclose(observed, raw)
    for observed in train_values[12:] + valid_values[12:]:
        np.testing.assert_allclose(observed, scaled)
    assert not exp.dataset
    monkeypatch.setattr(PurchaseRanker, "save", lambda self, path: path)
    exp.train()
    assert len(exp.models) == 12
    assert len(calls) == 2
    assert not exp.dataset
