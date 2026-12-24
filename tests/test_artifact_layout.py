import pytest

from buyrank import ExperimentConfig
from buyrank.model import Experiment


@pytest.mark.parametrize("product", [258, 259])
def test_prediction_artifact_layout(tmp_path, product):
    exp = Experiment(ExperimentConfig(product=product), tmp_path)
    product_dir = tmp_path / "predictions" / str(product)
    assert exp.raw_dir == tmp_path / "raw_data"
    assert exp.product_dir == product_dir
    assert exp.processed_dir == product_dir / "splits"
    assert exp.model_dir == product_dir / "models"
    assert exp.params_path == exp.model_dir / "best_params.csv"
    assert exp.report_dir == product_dir / "evaluation"
    assert exp.metrics_path == exp.report_dir / "metrics.csv"
    assert exp.pairwise_path == exp.report_dir / "pairwise.csv"
