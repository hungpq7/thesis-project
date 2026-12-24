from buyrank import ExperimentConfig


def test_default_config():
    config = ExperimentConfig()
    assert config.product == 258
    assert config.training_lookback_days == 28
    assert config.affinity_lookback_days == 28
    assert config.prediction_horizon_days == 14
    assert config.n_trials_linear == 30
    assert config.n_startup_trials_linear == 10
    assert config.n_trials_lightgbm == 30
    assert config.n_startup_trials_lightgbm == 10
