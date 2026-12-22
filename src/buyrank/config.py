"""Configuration for thesis experiments."""

from dataclasses import dataclass

DEFAULT_RANDOM_STATE = 42


@dataclass
class ExperimentConfig:
    """Default temporal windows and tuning settings."""

    product: int = 258
    cutoff_train: str = "2022-10-24"
    cutoff_valid: str = "2022-11-07"
    cutoff_test: str = "2022-11-21"
    lookback_days: int = 28
    horizon_days: int = 14
    affinity_lookback_days: int = 28
    affinity_periods: int = 6
    n_feature_categories: int = 100
    n_trials_linear: int = 30
    n_trials_lightgbm: int = 30
    random_state: int = DEFAULT_RANDOM_STATE
    n_startup_trials_linear: int = 10
    n_startup_trials_lightgbm: int = 10
