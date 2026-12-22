"""Optuna search space and validation recall optimization."""
from time import perf_counter

import optuna
from ..config import DEFAULT_RANDOM_STATE
from ..data.storage import _to_csr
from .ranker import PurchaseRanker, scale_linear_inputs
from .metrics import recall_at_k
def suggest_params(trial, algorithm):
    if algorithm == "LIGHTGBM":
        max_depth = trial.suggest_int("max_depth", 4, 8)
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_depth": max_depth,
            "num_leaves": min(63, 2**max_depth - 1),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
        }
    elif algorithm == "LINEAR":
        params = {"lambda_l2": trial.suggest_float("lambda_l2", 1e-6, 1e4, log=True)}
    else:
        raise ValueError("algorithm must be LIGHTGBM or LINEAR")

    params["pos_weight"] = trial.suggest_categorical("pos_weight", [1, 3, 9, 27, 81])
    return params


def tune_ranker(df_train, df_valid, objective, algorithm, n_trials, random_state=DEFAULT_RANDOM_STATE, *, n_startup_trials=None, label=None):
    """Compatibility wrapper for callers providing DataFrames."""
    features = [col for col in df_train if col.startswith("ft_")]
    binary_col = "lb_binary" if "lb_binary" in df_valid else "lb_clf"
    return tune_ranker_csr(
        _to_csr(df_train, features), df_train,
        _to_csr(df_valid, features), df_valid[binary_col].to_numpy(), features,
        objective, algorithm, n_trials, random_state,
        n_startup_trials=n_startup_trials, label=label,
    )


def tune_ranker_csr(X_train, y_train, X_valid, y_valid_binary, features,
                    objective, algorithm, n_trials, random_state=DEFAULT_RANDOM_STATE, *,
                    n_startup_trials=None, label=None, fitted_scaler=None):
    # Standalone callers can pass raw matrices; preserve their inputs.
    if algorithm == "LINEAR" and fitted_scaler is None:
        fitted_scaler, X_train, X_valid = scale_linear_inputs(X_train, X_valid)
    if n_startup_trials is None:
        n_startup_trials = 10

    def objective_fn(trial):
        params = suggest_params(trial, algorithm)
        ranker = PurchaseRanker(objective=objective, algorithm=algorithm, ft_cols=features, random_state=random_state)
        ranker.fit_csr(X_train, y_train, params, label=label, fitted_scaler=fitted_scaler)
        predictions = (ranker.predict_scaled_csr(X_valid) if fitted_scaler is not None
                       else ranker.predict_csr(X_valid))
        return float(recall_at_k(y_valid_binary, predictions, top_k=0.2, random_state=random_state))
    def log_progress(study, trial):
        number = trial.number + 1
        if number % 5 == 0:
            best = study.best_trial
            print(
                f"Trial {number}/{n_trials} | current={trial.value:.6f} | "
                f"best={best.value:.6f} (trial {best.number + 1})",
                flush=True,
            )

    sampler = optuna.samplers.TPESampler(seed=random_state, n_startup_trials=n_startup_trials)
    verbosity = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(max(verbosity, optuna.logging.WARNING))
    try:
        study = optuna.create_study(direction="maximize", sampler=sampler)
        started = perf_counter()
        study.optimize(objective_fn, n_trials=n_trials, callbacks=[log_progress])
        study.set_user_attr("seconds", perf_counter() - started)
    finally:
        optuna.logging.set_verbosity(verbosity)
    return suggest_params(optuna.trial.FixedTrial(study.best_params), algorithm), study
