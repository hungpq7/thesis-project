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


def test_custom_output_directory(tmp_path):
    config = ExperimentConfig(product=258, random_state=17)
    exp = Experiment(product=259, root_dir=tmp_path, output_dir="custom", config=config)
    assert exp.config.product == 259 and exp.config.random_state == 17
    assert config.product == 258
    assert exp.raw_dir == tmp_path / "raw_data"
    assert exp.product_dir == tmp_path / "custom" / "259"
    assert exp.params_path == exp.product_dir / "models" / "best_params.csv"
    assert not (tmp_path / "predictions").exists()
