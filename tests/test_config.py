from buyrank import ExperimentConfig


def test_default_config():
    config = ExperimentConfig()
    assert config.product == 258
    assert config.horizon_days == 14
