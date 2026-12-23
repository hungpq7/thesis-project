import numpy as np
import pandas as pd
import pytest
from scipy.sparse import isspmatrix_csr
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from buyrank.model.ranker import PurchaseRanker, _to_csr, scale_linear_inputs

@pytest.mark.parametrize("algorithm", ["LINEAR", "LIGHTGBM"])
@pytest.mark.parametrize("objective", ["CLASSIFICATION", "REGRESSION", "POISSON"])
def test_ranker_roundtrip(tmp_path, algorithm, objective):
    data = pd.DataFrame({"ft_a": [0, 1, 2, 3, 4, 5] * 8,
                        "lb_binary": [0, 0, 1, 0, 1, 1] * 8,
                        "lb_count": [0, 0, 1, 0, 2, 3] * 8})
    params = {"n_jobs": 2, "n_estimators": 5} if algorithm == "LIGHTGBM" else {"lambda_l2": 1.0}
    label = "binary" if objective == "CLASSIFICATION" else "count"
    ranker = PurchaseRanker(objective, algorithm, ["ft_a"]).fit(data, params, label=label)
    scores = ranker.predict(data)
    X = _to_csr(data, ["ft_a"])
    before = X.copy()
    csr_ranker = PurchaseRanker(objective, algorithm, ["ft_a"]).fit_csr(
        X, {"lb_binary": data["lb_binary"].to_numpy(), "lb_count": data["lb_count"].to_numpy()}, params, label=label
    )
    np.testing.assert_allclose(csr_ranker.predict_csr(X), scores)
    np.testing.assert_array_equal(X.data, before.data)
    assert len(scores) == len(data)
    path = ranker.save(tmp_path / "ranker.joblib")
    np.testing.assert_allclose(scores, PurchaseRanker.load(path).predict(data))


def test_linear_scaler_preserves_input_and_reuses_fit_statistics(tmp_path):
    frame = pd.DataFrame({"ft_a": [0, 2, 4, 6], "lb_binary": [0, 1, 0, 1], "lb_count": [0, 2, 0, 3]})
    original = frame.copy()
    ranker = PurchaseRanker("REGRESSION", "LINEAR", ["ft_a"]).fit(frame, label="count")
    scaler = ranker.model_.named_steps["scaler"]
    assert scaler.copy is True
    assert scaler.with_mean is False
    assert "copy_features" not in ranker.model_.named_steps
    assert "imputer" not in ranker.model_.named_steps
    np.testing.assert_allclose(scaler.mean_, [3])
    np.testing.assert_allclose(scaler.scale_, [np.sqrt(5)])

    prediction_frame = frame.assign(ft_a=[10, 12, 14, 16])
    prediction_before = prediction_frame.copy()
    reloaded = PurchaseRanker.load(ranker.save(tmp_path / "linear.joblib"))
    expected = ranker.model_.named_steps["estimator"].predict(
        prediction_frame[["ft_a"]].to_numpy() / np.sqrt(5)
    )
    np.testing.assert_allclose(reloaded.predict(prediction_frame), expected)
    pd.testing.assert_frame_equal(prediction_frame, prediction_before)
    pd.testing.assert_frame_equal(frame, original)


def test_csr_conversion_preserves_order_and_values():
    frame = pd.DataFrame({"ft_a": [0, 2, 0], "ft_b": [3, 0, 4]})
    matrix = _to_csr(frame, ["ft_b", "ft_a"])
    assert isspmatrix_csr(matrix)
    assert matrix.dtype == np.float64
    assert matrix.nnz == 3
    np.testing.assert_array_equal(matrix.toarray(), frame[["ft_b", "ft_a"]].to_numpy())


def test_legacy_dense_ranker_prediction(tmp_path):
    frame = pd.DataFrame({"ft_a": [0, 2, 4], "lb_count": [0, 1, 2]})
    ranker = PurchaseRanker("REGRESSION", "LINEAR", ["ft_a"])
    ranker.model_ = Pipeline([("scaler", StandardScaler()), ("estimator", Ridge())])
    ranker.model_.fit(frame[["ft_a"]], frame["lb_count"])
    expected = ranker.model_.predict(frame[["ft_a"]])
    reloaded = PurchaseRanker.load(ranker.save(tmp_path / "legacy.joblib"))
    np.testing.assert_allclose(reloaded.predict(frame), expected)


@pytest.mark.parametrize("objective", ["CLASSIFICATION", "REGRESSION", "POISSON"])
def test_prescaled_linear_matches_pipeline_and_saved_predictions(tmp_path, objective):
    data = pd.DataFrame({"ft_a": [0, 1, 2, 3, 4, 5] * 8,
                         "ft_b": [1, 0, 2, 0, 3, 5] * 8,
                         "lb_binary": [0, 0, 1, 0, 1, 1] * 8,
                         "lb_count": [0, 0, 1, 0, 2, 3] * 8})
    features = ["ft_a", "ft_b"]
    validation = data.assign(ft_a=data.ft_a * 3, ft_b=data.ft_b * 2)
    X_train = _to_csr(data, features)
    X_valid = _to_csr(validation, features)
    label = "binary" if objective == "CLASSIFICATION" else "count"
    baseline = PurchaseRanker(objective, "LINEAR", features).fit_csr(
        X_train, data, {"lambda_l2": 0.5, "pos_weight": 3}, label=label
    )
    expected = baseline.predict_csr(X_valid)
    scaler, X_train_scaled, X_valid_scaled = scale_linear_inputs(
        X_train, X_valid, copy=False
    )
    assert X_train_scaled is X_train and X_valid_scaled is X_valid
    np.testing.assert_allclose(scaler.mean_, data[features].mean())
    np.testing.assert_allclose(scaler.scale_, data[features].std(ddof=0))
    before = X_train_scaled.copy()
    ranker = PurchaseRanker(objective, "LINEAR", features).fit_csr(
        X_train_scaled, data, {"lambda_l2": 0.5, "pos_weight": 3}, label=label, fitted_scaler=scaler
    )
    np.testing.assert_allclose(ranker.predict_scaled_csr(X_valid_scaled), expected)
    np.testing.assert_array_equal(X_train_scaled.data, before.data)
    reloaded = PurchaseRanker.load(ranker.save(tmp_path / "prescaled.joblib"))
    raw_valid = _to_csr(validation, features)
    raw_before = raw_valid.copy()
    np.testing.assert_allclose(reloaded.predict_csr(raw_valid), expected)
    np.testing.assert_array_equal(raw_valid.data, raw_before.data)
    np.testing.assert_allclose(reloaded.predict(validation), expected)


def test_logistic_count_uses_estimator_classes_without_label_restriction(tmp_path):
    frame = pd.DataFrame({"ft_a": [0, 1, 2, 3, 4, 5] * 6,
                          "lb_binary": [0, 0, 1, 0, 1, 1] * 6,
                          "lb_count": [0, 0, 1, 0, 2, 3] * 6})
    X = _to_csr(frame, ["ft_a"])
    ranker = PurchaseRanker("CLASSIFICATION", "LINEAR", ["ft_a"]).fit_csr(X, frame, label="count")
    np.testing.assert_array_equal(ranker.model_.classes_, [0, 1, 2, 3])
    expected = ranker.model_.predict_proba(X) @ ranker.model_.classes_
    np.testing.assert_allclose(ranker.predict_csr(X), expected)
    reloaded = PurchaseRanker.load(ranker.save(tmp_path / "logistic_count.joblib"))
    np.testing.assert_allclose(reloaded.predict(frame), expected)


def test_model_decides_if_target_is_supported(monkeypatch):
    frame = pd.DataFrame({"ft_a": [0, 1, 2], "lb_binary": [0, 1, 1], "lb_count": [0, 2, 3]})

    class RejectingEstimator:
        def fit(self, X, y, **kwargs):
            np.testing.assert_array_equal(y, frame.lb_count)
            raise RuntimeError("estimator rejects target")

    monkeypatch.setattr(PurchaseRanker, "_build_lightgbm", lambda self, params: RejectingEstimator())
    ranker = PurchaseRanker("CLASSIFICATION", "LIGHTGBM", ["ft_a"])
    with pytest.raises(RuntimeError, match="estimator rejects target"):
        ranker.fit(frame, label="count")
