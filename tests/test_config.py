from buyrank import ExperimentConfig


def test_default_config():
    config = ExperimentConfig()
    assert config.target_cat == 258
    assert config.horizon_days == 14
