import pandas as pd
import pytest

from buyrank import ExperimentConfig
from buyrank.data.storage import save_dataset, model_input_version
from buyrank.model import Experiment, PurchaseRanker
from buyrank.model.params import save_params, load_params
from buyrank.model.metrics import evaluate_predictions
from buyrank.model.reports import POINT_FIELDS


def test_migrate_legacy_product_artifacts_without_overwrite(tmp_path):
    exp = Experiment(ExperimentConfig(), tmp_path)
    old_splits = tmp_path / "preprocessed" / "258"
    old_models = tmp_path / "model" / "258"
    frame = pd.DataFrame({"ft_a": [0, 1, 2, 3], "lb_binary": [0, 1, 0, 1], "lb_count": [0, 1, 0, 2]})
    save_dataset(old_splits, {split: frame for split in ("train", "valid", "test")}, [])
    (old_splits / "tabular").mkdir()
    (old_splits / "model_input").mkdir()
    for path in old_splits.glob("*.parquet"):
        path.rename(old_splits / "tabular" / path.name)
    for path in old_splits.glob("*.npz"):
        path.rename(old_splits / "model_input" / path.name)
    key = (258, "count", "mse", "linear")
    other = (259, "count", "mse", "linear")
    params = {"lambda_l2": 1.0}
    save_params(tmp_path / "model" / "best_params.csv", {key: params, other: params}, {key: 2.0})
    ranker = PurchaseRanker("REGRESSION", "LINEAR", ["ft_a"]).fit(frame, params, label="count")
    ranker.fit_data_version_ = model_input_version(old_splits, "train")
    old_path = old_models / "LINEAR" / "REGRESSION" / "count" / "valid" / "ranker.joblib"
    ranker.save(old_path)
    metrics = evaluate_predictions(frame, ranker.predict(frame), "count")
    rows = [(*key, "valid", metric, value) for metric, value in metrics.items()]
    report = old_models / "runs" / "linear-mse-count"
    report.mkdir(parents=True)
    pd.DataFrame(rows, columns=POINT_FIELDS).to_csv(report / "valid_metrics.csv", index=False)

    assert exp.migrate_artifacts() == tmp_path / "258"
    assert old_path.is_file() and (old_splits / "model_input" / "X_train.npz").is_file()
    assert exp.processed_dir == tmp_path / "258" / "splits"
    assert (exp.processed_dir / "X_train.npz").is_file()
    assert (exp.processed_dir / "split_summary.csv").is_file()
    assert exp.params_path == tmp_path / "258" / "models" / "best_params.csv"
    assert load_params(exp.params_path) == {key: params}
    assert pd.read_csv(exp.params_path).seconds.iloc[0] == 2.0
    assert (exp.model_dir / "linear_count_mse_valid.joblib").is_file()
    assert exp.metrics_path == tmp_path / "258" / "evaluation" / "metrics.csv"
    assert len(pd.read_csv(exp.metrics_path)) == 11
    exp.evaluate("valid", algorithm="linear", objective="mse", label="count")
    assert len(pd.read_csv(exp.metrics_path)) == 11
    with pytest.raises(FileExistsError):
        exp.migrate_artifacts()
