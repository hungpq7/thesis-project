"""Run the thesis protocol: tune on train/validation, refit on validation, test."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
from ..data.loading import connect
from ..data.storage import save_dataset, load_dataset, load_model_inputs, model_input_version, tabular_path
from ..data.affinity import select_feature_categories
from ..data.features import build_splits
from .ranker import PurchaseRanker, scale_linear_inputs
from .tuning import tune_ranker_csr
from .metrics import evaluate_predictions
from .bootstrap import paired_bootstrap_recall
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
        return configurations, report_dir, saved_params

    def _evaluation_model_path(self, key, split):
        _, label, objective, algorithm = key
        return self.model_dir / algorithm.upper() / OBJECTIVES[objective] / label / split / "ranker.joblib"

    def _run_batch(self, method, candidate, split, algorithm, objective, label):
        if candidate not in ("all", "new"):
            raise ValueError("candidate must be 'all' or 'new'")
        if any(value is not None for value in (split, algorithm, objective, label)):
            raise ValueError("Batch candidate mode runs both splits and takes no individual filters")

        saved_params = load_params(self.params_path)
        results = {}
        selected = {}
        for key in sorted(saved_params):
            if key[0] != int(self.config.product):
                continue
            _, fit_label, fit_objective, fit_algorithm = key
            _, report_dir, _ = self._tuning_candidates(fit_algorithm, fit_objective, fit_label)
            phases = ("valid", "test")
            missing_models = {phase for phase in phases if not self._evaluation_model_path(key, phase).is_file()}
            report_paths = {phase: report_dir / f"{phase}_metrics.csv" for phase in phases}
            missing_reports = any(not path.is_file() for path in report_paths.values())
            if candidate == "new" and not (missing_models or missing_reports):
                continue
            results[key] = {}
            selected[key] = (report_dir, missing_models)

        # Load one split at a time and reuse it across all selected candidates.
        for phase in ("valid", "test"):
            keys = [key for key, (_, missing) in selected.items()
                    if method != "refit" or candidate == "all" or phase in missing]
            if not keys:
                continue
            if method == "refit":
                paths = self._fit_rankers(phase, keys, saved_params)
                for key, path in paths.items():
                    results[key][phase] = path
                    (selected[key][0] / f"{phase}_metrics.csv").unlink(missing_ok=True)
            else:
                reports = self._score_rankers(phase, keys, saved_params)
                for key, rows in reports.items():
                    results[key][phase] = self._write_metrics(rows, selected[key][0], phase)
        return results

    def _fit_rankers(self, split, configurations, saved_params):
        self.dataset = {}
        self._data_versions = {}
        fit_split = "train" if split == "valid" else "valid"
        fit_version = model_input_version(self.processed_dir, fit_split)
        inputs, features = load_model_inputs(self.processed_dir, splits=(fit_split,))
        X, labels = inputs[fit_split]
        paths = {}
        scaler = None
        for key in sorted(configurations, key=lambda key: key[3] == "linear"):
            _, fit_label, selected, name = key
            if name == "linear" and scaler is None:
                scaler, X, _ = scale_linear_inputs(X, copy=False)
            ranker = PurchaseRanker(OBJECTIVES[selected], name.upper(), features)
            ranker.fit_csr(X, labels, saved_params[key], label=fit_label, fitted_scaler=scaler)
            ranker.fit_data_version_ = fit_version
            model_path = self._evaluation_model_path(key, split)
            ranker.save(model_path)
            paths[key] = model_path
        return paths

    def refit(self, split=None, *, algorithm=None, objective=None, label=None, candidate=None):
        """Fit and save rankers for one split or a batch of tuned candidates."""
        if candidate is not None:
            return self._run_batch("refit", candidate, split, algorithm, objective, label)
        if split is None:
            split = "test"
        configurations, _, saved_params = self._evaluation_context(split, algorithm, objective, label)
        return self._fit_rankers(split, configurations, saved_params)

    def _ranker_predictions(self, split, configurations, saved_params):
        self.dataset = {}
        self._data_versions = {}
        fit_split = "train" if split == "valid" else "valid"
        fit_version = model_input_version(self.processed_dir, fit_split)
        inputs, features = load_model_inputs(self.processed_dir, splits=(split,))
        X, labels = inputs[split]
        legacy_frame = None
        for key in configurations:
            model_path = self._evaluation_model_path(key, split)
            if not model_path.is_file():
                raise FileNotFoundError(f"Missing ranker at {model_path}. Run exp.refit({split!r}) with the same candidate.")
            ranker = PurchaseRanker.load(model_path)
            saved_version = getattr(ranker, "fit_data_version_", None)
            current_version = fit_version
            if isinstance(saved_version, int):
                # Previously fitted rankers recorded the Parquet timestamp.
                legacy_path = tabular_path(self.processed_dir, fit_split)
                current_version = legacy_path.stat().st_mtime_ns if legacy_path.is_file() else None
            if (ranker.params_ != saved_params[key] or ranker.ft_cols != features
                    or saved_version is None or saved_version != current_version):
                raise ValueError(f"Saved ranker is stale at {model_path}. Run exp.refit({split!r}) with the same candidate.")
            if getattr(ranker, "feature_format_", None) == "csr":
                predictions = ranker.predict_csr(X)
            else:
                # Dense legacy pipelines may require centering; do not pass CSR to them.
                if legacy_frame is None:
                    path = tabular_path(self.processed_dir, split)
                    if not path.is_file():
                        raise FileNotFoundError(f"Missing legacy Parquet at {path}. Run exp.refit({split!r}) to use CSR.")
                    legacy_frame = pd.read_parquet(path)
                    legacy_frame.rename(columns={old: new for old, new in
                        (("lb_clf", "lb_binary"), ("lb_reg", "lb_count")) if new not in legacy_frame}, inplace=True)
                    if any(not np.array_equal(legacy_frame[col].to_numpy(), values)
                           for col, values in labels.items()):
                        raise ValueError("Legacy Parquet and NPZ labels differ. Run exp.prepare_data() and refit.")
                predictions = ranker.predict(legacy_frame)
            yield key, labels, predictions

    def _score_rankers(self, split, configurations, saved_params):
        reports = {}
        for key, labels, predictions in self._ranker_predictions(split, configurations, saved_params):
            product, fit_label, selected, name = key
            metrics = evaluate_predictions(labels, predictions, fit_label)
            reports[key] = [
                (product, fit_label, selected, name, split, metric, value)
                for metric, value in metrics.items()
            ]
        return reports

    def _write_metrics(self, rows, report_dir, split):
        report_dir.mkdir(parents=True, exist_ok=True)
        results = pd.DataFrame(
            rows, columns=["product", "label", "objective", "algorithm", "phase", "metric", "value"]
        )
        results.to_csv(report_dir / f"{split}_metrics.csv", index=False)
        return results

    def evaluate(self, split=None, *, algorithm=None, objective=None, label=None, candidate=None):
        """Score one split or both splits for a batch of tuned candidates."""
        if candidate is not None:
            return self._run_batch("evaluate", candidate, split, algorithm, objective, label)
        if split is None:
            split = "test"
        configurations, report_dir, saved_params = self._evaluation_context(split, algorithm, objective, label)
        reports = self._score_rankers(split, configurations, saved_params)
        return self._write_metrics([row for rows in reports.values() for row in rows], report_dir, split)

    def _bootstrap_candidate(self, split, candidate):
        if not isinstance(candidate, dict) or set(candidate) != {"algorithm", "objective", "label"}:
            raise ValueError("Specify candidate as dict(algorithm=..., objective=..., label=...)")
        configurations, _, saved_params = self._evaluation_context(split, **candidate)
        if len(configurations) != 1:
            raise ValueError("Bootstrap requires exactly one candidate per side")
        return configurations[0], saved_params

    def _bootstrap_client_index(self, split, labels):
        # Index and binary label only; the feature matrix remains CSR.
        frame = pd.read_parquet(tabular_path(self.processed_dir, split), columns=["lb_binary"])
        ids = frame.index
        if ids.name != "client_id" or not ids.is_unique or ids.hasnans:
            raise ValueError("Paired temporal bootstrap requires unique nonmissing client_id indices")
        if not np.array_equal(frame["lb_binary"].to_numpy(), labels):
            raise ValueError("Parquet and NPZ labels differ. Run exp.prepare_data() and refit.")
        return ids

    def bootstrap_eval(self, candidate_a, candidate_b=None, *, split="test",
                       split_b=None, n_resamples=2000, confidence=0.95, random_state=None):
        """Compare B minus A on a common split, or on customers in both periods."""
        split_b = split if split_b is None else split_b
        if candidate_b is None:
            if split == split_b:
                raise ValueError("Specify candidate_b to compare two models on the same split")
            candidate_b = candidate_a
        key_a, params_a = self._bootstrap_candidate(split, candidate_a)
        key_b, params_b = self._bootstrap_candidate(split_b, candidate_b)
        if random_state is None:
            random_state = self.config.random_state

        if split == split_b:
            keys = list(dict.fromkeys((key_a, key_b)))
            predictions = {key: (labels["lb_binary"], scores) for key, labels, scores in
                           self._ranker_predictions(split, keys, {**params_a, **params_b})}
            labels_a, scores_a = predictions[key_a]
            labels_b, scores_b = predictions[key_b]
        else:
            _, labels, scores_a = next(self._ranker_predictions(split, [key_a], params_a))
            labels_a = labels["lb_binary"]
            _, labels, scores_b = next(self._ranker_predictions(split_b, [key_b], params_b))
            labels_b = labels["lb_binary"]
        n_a, n_b = len(labels_a), len(labels_b)
        if split != split_b:
            ids_a = self._bootstrap_client_index(split, labels_a)
            ids_b = self._bootstrap_client_index(split_b, labels_b)
            common = ids_a.intersection(ids_b, sort=False)
            if not len(common):
                raise ValueError("No common customers between evaluation splits")
            ia, ib = ids_a.get_indexer(common), ids_b.get_indexer(common)
            labels_a, scores_a = labels_a[ia], scores_a[ia]
            labels_b, scores_b = labels_b[ib], scores_b[ib]

        results = paired_bootstrap_recall(
            labels_a, scores_a, labels_b, scores_b, n_resamples=n_resamples,
            confidence=confidence, random_state=random_state,
        )
        metadata = {
            "product": int(self.config.product),
            "phase_a": split, "label_a": key_a[1], "objective_a": key_a[2], "algorithm_a": key_a[3],
            "phase_b": split_b, "label_b": key_b[1], "objective_b": key_b[2], "algorithm_b": key_b[3],
            "n_rows_a": n_a, "n_rows_b": n_b,
        }
        for col, value in reversed(list(metadata.items())):
            results.insert(0, col, value)

        report_dir = self.model_dir / "bootstrap"
        report_dir.mkdir(parents=True, exist_ok=True)
        name_a = "-".join((split, *key_a[1:]))
        name_b = "-".join((split_b, *key_b[1:]))
        results.to_csv(report_dir / f"{name_a}__{name_b}_bootstrap.csv", index=False)
        return results

    def run(self, *, algorithm=None, objective=None, label=None):
        """Tune and save one parameter bundle for the selected configurations.

        Example: run(algorithm="linear", objective="poisson").
        """
        return self.tune(algorithm=algorithm, objective=objective, label=label)
