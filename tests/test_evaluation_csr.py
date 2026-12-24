import os
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

from buyrank import ExperimentConfig
from buyrank.data.storage import save_dataset, tabular_path
from buyrank.model import Experiment, PurchaseRanker
from buyrank.model.params import save_params
from buyrank.model.metrics import evaluate_predictions


@pytest.mark.parametrize("legacy", ["none", "csr", "dense", "lightgbm"])
def test_evaluate_csr_and_legacy_rankers(tmp_path, monkeypatch, legacy):
    exp = Experiment(ExperimentConfig(), tmp_path)
    algorithm = "lightgbm" if legacy == "lightgbm" else "linear"
    candidate = dict(algorithm=algorithm, objective="mse", label="count")
    key = (258, "count", "mse", algorithm)
    train = pd.DataFrame({"ft_a": [0, 1, 4, 2], "lb_binary": [0, 1, 1, 0], "lb_count": [0, 3, 4, 0]})
    valid = train.assign(ft_a=[0, 4, 1, 2])
    save_dataset(exp.processed_dir, {"train": train, "valid": valid, "test": valid}, [])
    params = ({"n_estimators": 5, "n_jobs": 2, "min_child_samples": 1}
              if legacy == "lightgbm" else {"lambda_l2": 1.0})
    save_params(exp.params_path, {key: params})
    path = exp._evaluation_model_path(key, "valid")

    if legacy in ("none", "lightgbm"):
        exp.refit("valid", **candidate)
        ranker = PurchaseRanker.load(path)
    else:
        ranker = PurchaseRanker("REGRESSION", "LINEAR", ["ft_a"])
        if legacy == "csr":
            ranker.fit(train, params, label="count")
        else:
            ranker.model_ = Pipeline([("scaler", StandardScaler()), ("estimator", Ridge())])
            ranker.model_.fit(train[["ft_a"]], train["lb_count"])
            ranker.params_ = params
        ranker.fit_data_version_ = tabular_path(exp.processed_dir, "train").stat().st_mtime_ns
        ranker.save(path)

    expected = evaluate_predictions(valid, ranker.predict(valid), "count")
    if legacy != "dense":
        def fail(*args, **kwargs):
            pytest.fail("CSR evaluation must not read Parquet")
        monkeypatch.setattr(pd, "read_parquet", fail)
    assert exp.evaluate("valid", **candidate) is None
    result = pd.read_csv(exp.metrics_path)
    actual = result.set_index("metric")["value"].to_dict()
    assert actual.keys() == expected.keys()
    np.testing.assert_allclose([actual[metric] for metric in expected], list(expected.values()))
    assert not exp.dataset

    if legacy in ("none", "lightgbm"):
        fit_file = exp.processed_dir / "y_train.npz"
        old = fit_file.stat().st_mtime_ns
        os.utime(fit_file, ns=(old, old + 1_000_000_000))
        with pytest.raises(ValueError, match="stale"):
            exp.evaluate("valid", **candidate)
