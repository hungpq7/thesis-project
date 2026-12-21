"""Run the thesis protocol: tune on train/validation, refit on validation, test."""
from pathlib import Path
import json
import pandas as pd
from ..data.loading import connect
from ..data.storage import save_dataset, load_dataset, load_model_inputs, tabular_path
from ..data.affinity import select_feature_categories
from ..data.features import build_splits
from .ranker import PurchaseRanker, scale_linear_inputs
from .tuning import tune_ranker_csr
from .metrics import evaluate_predictions
from .params import load_params, save_params


OBJECTIVES = {"logistic": "CLASSIFICATION", "mse": "REGRESSION", "poisson": "POISSON"}

class Experiment:
    def __init__(self, config, root_dir):
        self.config = config
        self.root_dir = Path(root_dir)
        self.raw_dir = self.root_dir / "raw_data"
        self.processed_dir = self.root_dir / "preprocessed" / str(config.product)
        self.model_dir = self.root_dir / "model" / str(config.product)
        self.params_path = self.model_dir.parent / "best_params.csv"
        self.report_dir = self.model_dir
        self.candidate = (None, None, None)
        self.dataset = {}
        self._data_versions = {}
        self.best_params = {}
        self.studies = {}
        self.models = {}

    def prepare_data(self):
        """Prepare and save artifacts without returning or caching the dataset."""
        self.dataset = {}
        self._data_versions = {}
        con = connect(self.raw_dir)
        try:
            self.feature_cats = select_feature_categories(con, self.config)
            dataset = build_splits(con, self.config, self.feature_cats)
            save_dataset(self.processed_dir, dataset, self.feature_cats)
        finally:
            con.close()
        self.dataset = {}
        self._data_versions = {}

    def load_data(self):
        """Reload the prepared splits from disk into the dataset cache."""
        self.dataset, self.feature_cats = load_dataset(self.processed_dir)
        self._record_data_versions()
        return self.dataset

    def _record_data_versions(self):
        self._data_versions = {
            split: tabular_path(self.processed_dir, split).stat().st_mtime_ns
            for split in self.dataset
        }

    def _ensure_data_loaded(self):
        if not self.dataset:
            self.load_data()

    def _tuning_candidates(self, algorithm, objective, label):
        budgets = {
            "linear": (self.config.n_trials_linear, self.config.n_startup_trials_linear),
            "lightgbm": (self.config.n_trials_lightgbm, self.config.n_startup_trials_lightgbm),
        }
        algorithm = algorithm.strip().lower() if algorithm is not None else None
        objective = objective.strip().lower() if objective is not None else None
        if algorithm is not None and algorithm not in budgets:
            raise ValueError("algorithm must be 'linear' or 'lightgbm'")
        if objective is not None and objective not in OBJECTIVES:
            raise ValueError("objective must be 'logistic', 'mse', or 'poisson'")

        if label is not None and label not in ("binary", "count"):
            raise ValueError("label must be 'binary' or 'count'")
        if objective == "logistic" and label == "count":
            raise ValueError("Logistic objective requires label='binary'")

        algorithms = [algorithm] if algorithm is not None else budgets
        selected_objectives = [objective] if objective is not None else OBJECTIVES
        configurations = [
            (int(self.config.product), label or ("binary" if selected == "logistic" else "count"), selected, name)
            for name in algorithms
            for selected in selected_objectives
            if label != "count" or selected != "logistic"
        ]
        report_dir = self.model_dir
        if algorithm is not None or objective is not None or label is not None:
            algorithm_name = algorithm.lower() if algorithm is not None else "all"
            run_name = f"{algorithm_name}-{objective or 'all'}"
            if label is not None:
                run_name += f"-{label}"
            report_dir = self.model_dir / "runs" / run_name
        return configurations, report_dir, budgets

    def tune(self, *, algorithm=None, objective=None, label=None):
        """Tune selected configurations, using all options for each omitted filter."""
        configurations, report_dir, budgets = self._tuning_candidates(algorithm, objective, label)
        self.dataset = {}
        self._data_versions = {}
        inputs, features = load_model_inputs(self.processed_dir)
        X_train, y_train = inputs["train"]
        X_valid, y_valid = inputs["valid"]
        best_params = {}
        studies = {}
        scaler = None
        # LightGBM consumes raw CSR before Linear scales the owned matrices in-place.
        for key in sorted(configurations, key=lambda key: key[3] == "linear"):
            _, fit_label, selected, name = key
            if name == "linear" and scaler is None:
                scaler, X_train, X_valid = scale_linear_inputs(X_train, X_valid, copy=False)
            trials, startup_trials = budgets[name]
            best_params[key], studies[key] = tune_ranker_csr(
                X_train, y_train,
                X_valid, y_valid["lb_binary"],
                features,
                OBJECTIVES[selected],
                name.upper(),
                n_trials=trials,
                random_state=self.config.random_state,
                n_startup_trials=startup_trials,
                label=fit_label,
                fitted_scaler=scaler,
            )
        save_params(self.params_path, best_params, {key: study.user_attrs["seconds"] for key, study in studies.items()})
        self.report_dir = report_dir
        self.candidate = (algorithm, objective, label)
        self.best_params = best_params
        self.studies = studies
        self.models = {}
        return self.best_params

    def train(self):
        if not self.best_params:
            return self.models
        self.dataset = {}
        self._data_versions = {}
        inputs, features = load_model_inputs(self.processed_dir, splits=("train",))
        X_train, y_train = inputs["train"]
        scaler = None
        for key in sorted(self.best_params, key=lambda key: key[3] == "linear"):
            params = self.best_params[key]
            _, label, objective, algorithm = key
            if algorithm == "linear" and scaler is None:
                scaler, X_train, _ = scale_linear_inputs(X_train, copy=False)
            ranker = PurchaseRanker(OBJECTIVES[objective], algorithm.upper(), features)
            ranker.fit_csr(X_train, y_train, params, label=label, fitted_scaler=scaler)
            model_dir = self.model_dir / algorithm.upper() / OBJECTIVES[objective] / label
            ranker.save(model_dir / "ranker.joblib")
            self.models[key] = ranker
        return self.models

    def _evaluation_context(self, split, algorithm, objective, label):
        if split not in ("valid", "test"):
            raise ValueError("split must be valid or test")

        if algorithm is None and objective is None and label is None:
            algorithm, objective, label = self.candidate
        configurations, report_dir, _ = self._tuning_candidates(algorithm, objective, label)
        saved_params = load_params(self.params_path)
        missing = [key for key in configurations if key not in saved_params]
        legacy_path = report_dir / "best_params.json"
        if missing and legacy_path.is_file():
            legacy_params = json.loads(legacy_path.read_text())
            for key in missing:
                _, _, selected, name = key
                legacy_key = f"{name.upper()}_{OBJECTIVES[selected]}"
                if legacy_key in legacy_params:
                    saved_params[key] = legacy_params[legacy_key]
            missing = [key for key in missing if key not in saved_params]
        if missing:
            raise FileNotFoundError(
                f"Missing fitted parameters in {self.params_path} for {missing}. Run exp.run() first."
            )
        self._ensure_data_loaded()
        fit_split = "train" if split == "valid" else "valid"
        fit_version = self._data_versions.get(fit_split)
        features = [c for c in self.dataset["train"] if c.startswith("ft_")]
        return configurations, report_dir, saved_params, fit_split, fit_version, features

    def _evaluation_model_path(self, key, split):
        _, label, objective, algorithm = key
        return self.model_dir / algorithm.upper() / OBJECTIVES[objective] / label / split / "ranker.joblib"

    def _run_batch(self, method, candidate, split, algorithm, objective, label):
        if candidate not in ("all", "new"):
            raise ValueError("candidate must be 'all' or 'new'")
        if any(value is not None for value in (split, algorithm, objective, label)):
            raise ValueError("Batch candidate mode runs both splits and takes no individual filters")

        results = {}
        for key in sorted(load_params(self.params_path)):
            if key[0] != int(self.config.product):
                continue
            _, fit_label, fit_objective, fit_algorithm = key
            filters = dict(algorithm=fit_algorithm, objective=fit_objective, label=fit_label)
            _, report_dir, _ = self._tuning_candidates(**filters)
            phases = ("valid", "test")
            missing_models = {phase for phase in phases if not self._evaluation_model_path(key, phase).is_file()}
            report_paths = {phase: report_dir / f"{phase}_metrics.csv" for phase in phases}
            missing_reports = any(not path.is_file() for path in report_paths.values())
            if candidate == "new" and not (missing_models or missing_reports):
                continue

            results[key] = {}
            for phase in phases:
                if method == "refit":
                    if candidate == "new" and phase not in missing_models:
                        continue
                    # A report from a previous ranker must be regenerated.
                    results[key][phase] = self.refit(phase, **filters)[key]
                    report_paths[phase].unlink(missing_ok=True)
                else:
                    results[key][phase] = self.evaluate(phase, **filters)
        return results

    def refit(self, split=None, *, algorithm=None, objective=None, label=None, candidate=None):
        """Fit and save rankers for one split or a batch of tuned candidates."""
        if candidate is not None:
            return self._run_batch("refit", candidate, split, algorithm, objective, label)
        if split is None:
            split = "test"
        configurations, _, saved_params, fit_split, fit_version, features = self._evaluation_context(
            split, algorithm, objective, label
        )
        paths = {}
        for key in configurations:
            _, fit_label, selected, name = key
            ranker = PurchaseRanker(OBJECTIVES[selected], name.upper(), features)
            ranker.fit(self.dataset[fit_split], saved_params[key], label=fit_label)
            ranker.fit_data_version_ = fit_version
            model_path = self._evaluation_model_path(key, split)
            ranker.save(model_path)
            paths[key] = model_path
        return paths

    def evaluate(self, split=None, *, algorithm=None, objective=None, label=None, candidate=None):
        """Score one split or both splits for a batch of tuned candidates."""
        if candidate is not None:
            return self._run_batch("evaluate", candidate, split, algorithm, objective, label)
        if split is None:
            split = "test"
        configurations, report_dir, saved_params, _, fit_version, features = self._evaluation_context(
            split, algorithm, objective, label
        )
        frame = self.dataset[split]
        rows = []
        for key in configurations:
            product, fit_label, selected, name = key
            model_path = self._evaluation_model_path(key, split)
            if not model_path.is_file():
                raise FileNotFoundError(f"Missing ranker at {model_path}. Run exp.refit({split!r}) with the same candidate.")
            ranker = PurchaseRanker.load(model_path)
            if (ranker.params_ != saved_params[key] or ranker.ft_cols != features
                    or getattr(ranker, "fit_data_version_", None) != fit_version):
                raise ValueError(f"Saved ranker is stale at {model_path}. Run exp.refit({split!r}) with the same candidate.")
            metrics = evaluate_predictions(frame, ranker.predict(frame), fit_label)
            rows.extend(
                (product, fit_label, selected, name, split, metric, value)
                for metric, value in metrics.items()
            )
        report_dir.mkdir(parents=True, exist_ok=True)
        results = pd.DataFrame(
            rows, columns=["product", "label", "objective", "algorithm", "phase", "metric", "value"]
        )
        results.to_csv(report_dir / f"{split}_metrics.csv", index=False)
        return results

    def run(self, *, algorithm=None, objective=None, label=None):
        """Tune and save one parameter bundle for the selected configurations.

        Example: run(algorithm="linear", objective="poisson").
        """
        return self.tune(algorithm=algorithm, objective=objective, label=label)
