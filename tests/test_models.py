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
