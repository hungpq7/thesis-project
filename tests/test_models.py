import numpy as np
import pandas as pd
import pytest
from buyrank.model.ranker import PurchaseRanker

@pytest.mark.parametrize("algorithm", ["LINEAR", "LIGHTGBM"])
@pytest.mark.parametrize("objective", ["CLASSIFICATION", "REGRESSION", "POISSON"])
def test_ranker_roundtrip(tmp_path, algorithm, objective):
    data = pd.DataFrame({"ft_a": [0, 1, 2, 3, 4, 5] * 8,
                        "lb_binary": [0, 0, 1, 0, 1, 1] * 8,
                        "lb_count": [0, 0, 1, 0, 2, 3] * 8})
    params = {"n_jobs": 2, "n_estimators": 5} if algorithm == "LIGHTGBM" else {"lambda_l2": 1.0}
    ranker = PurchaseRanker(objective, algorithm, ["ft_a"]).fit(data, params)
    scores = ranker.predict(data)
    assert len(scores) == len(data)
    path = ranker.save(tmp_path / "ranker.joblib")
    np.testing.assert_allclose(scores, PurchaseRanker.load(path).predict(data))


def test_linear_scaler_preserves_input_and_reuses_fit_statistics(tmp_path):
    frame = pd.DataFrame({"ft_a": [0, 2, 4, 6], "lb_binary": [0, 1, 0, 1], "lb_count": [0, 2, 0, 3]})
    original = frame.copy()
    ranker = PurchaseRanker("REGRESSION", "LINEAR", ["ft_a"]).fit(frame)
    scaler = ranker.model_.named_steps["scaler"]
    assert scaler.copy is True
    assert "copy_features" not in ranker.model_.named_steps
    assert "imputer" not in ranker.model_.named_steps
    np.testing.assert_allclose(scaler.mean_, [3])
    np.testing.assert_allclose(scaler.scale_, [np.sqrt(5)])

    prediction_frame = frame.assign(ft_a=[10, 12, 14, 16])
    prediction_before = prediction_frame.copy()
    reloaded = PurchaseRanker.load(ranker.save(tmp_path / "linear.joblib"))
    expected = ranker.model_.named_steps["estimator"].predict(
        (prediction_frame[["ft_a"]].to_numpy() - 3) / np.sqrt(5)
    )
    np.testing.assert_allclose(reloaded.predict(prediction_frame), expected)
    pd.testing.assert_frame_equal(prediction_frame, prediction_before)
    pd.testing.assert_frame_equal(frame, original)
