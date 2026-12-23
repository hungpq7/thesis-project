"""Run the thesis protocol: tune on train/validation, refit on validation, test."""
from pathlib import Path
import pandas as pd
import numpy as np
from ..data.loading import connect
from ..data.storage import save_dataset, load_dataset, load_model_inputs, model_input_version, tabular_path
from ..data.affinity import select_feature_categories
from ..data.features import build_splits
from .ranker import PurchaseRanker, scale_linear_inputs
from .tuning import tune_ranker_csr
from .metrics import evaluate_predictions
from .bootstrap import paired_bootstrap_recall, bootstrap_metric_replicates
from . import bootstrap_reports as bs_reports
from .params import load_params, save_params
from .reports import GROUP_FIELDS, read_metrics, upsert_metrics, complete_report_keys, invalidate_metrics
from .artifacts import migrate_product_artifacts


OBJECTIVES = {"logistic": "CLASSIFICATION", "mse": "REGRESSION", "poisson": "POISSON"}

class Experiment:
    def __init__(self, config, root_dir):
        self.config = config
        self.root_dir = Path(root_dir)
        self.raw_dir = self.root_dir / "raw_data"
        self.product_dir = self.root_dir / str(config.product)
        self.processed_dir = self.product_dir / "splits"
        self.model_dir = self.product_dir / "models"
        self.params_path = self.model_dir / "best_params.csv"
        self.report_dir = self.product_dir / "evaluation"
        self.metrics_path = self.report_dir / "metrics.csv"
        self.pairwise_path = self.report_dir / "pairwise.csv"
        self.candidate = (None, None, None)
        self.dataset = {}
        self._data_versions = {}
        self.best_params = {}
        self.studies = {}
        self.models = {}

    def migrate_artifacts(self):
        """Copy artifacts from the previous layout without modifying the originals."""
        return migrate_product_artifacts(self.root_dir, int(self.config.product))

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
        self._refresh_bootstrap_reports()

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

    @staticmethod
    def _validate_candidate_filters(algorithm, objective, label):
        algorithm = algorithm.strip().lower() if algorithm is not None else None
        objective = objective.strip().lower() if objective is not None else None
        if algorithm is not None and algorithm not in ("linear", "lightgbm"):
            raise ValueError("algorithm must be 'linear' or 'lightgbm'")
        if objective is not None and objective not in OBJECTIVES:
            raise ValueError("objective must be 'logistic', 'mse', or 'poisson'")

        if label is not None and label not in ("binary", "count"):
            raise ValueError("label must be 'binary' or 'count'")
        if objective == "logistic" and label == "count":
            raise ValueError("Logistic objective requires label='binary'")
        return algorithm, objective, label

    def _tuning_candidates(self, algorithm, objective, label):
        algorithm, objective, label = self._validate_candidate_filters(algorithm, objective, label)
        budgets = {
            "linear": (self.config.n_trials_linear, self.config.n_startup_trials_linear),
            "lightgbm": (self.config.n_trials_lightgbm, self.config.n_startup_trials_lightgbm),
        }
        algorithms = [algorithm] if algorithm is not None else budgets
        selected_objectives = [objective] if objective is not None else OBJECTIVES
        configurations = [
            (int(self.config.product), label or ("binary" if selected == "logistic" else "count"), selected, name)
            for name in algorithms
            for selected in selected_objectives
            if label != "count" or selected != "logistic"
        ]
        return configurations, self.report_dir, budgets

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
            ranker = PurchaseRanker(OBJECTIVES[objective], algorithm.upper(), features, random_state=self.config.random_state)
            ranker.fit_csr(X_train, y_train, params, label=label, fitted_scaler=scaler)
            ranker.save(self._evaluation_model_path(key, "train"))
            self.models[key] = ranker
        return self.models

    def _evaluation_context(self, split, algorithm, objective, label):
        if split not in ("valid", "test"):
            raise ValueError("split must be valid or test")

        if algorithm is None and objective is None and label is None:
            algorithm, objective, label = self.candidate
        algorithm, objective, label = self._validate_candidate_filters(algorithm, objective, label)
        saved_params = load_params(self.params_path)
        # Evaluation selects existing candidates, not the default label used
        # when tuning a new configuration. An omitted label is a wildcard.
        configurations = [
            key for key in sorted(saved_params)
            if key[0] == int(self.config.product)
            and (algorithm is None or key[3] == algorithm)
            and (objective is None or key[2] == objective)
            and (label is None or key[1] == label)
        ]
        if not configurations:
            raise FileNotFoundError(
                f"No matching fitted parameters in {self.params_path} for "
                f"algorithm={algorithm}, objective={objective}, label={label}. Run exp.run() first."
            )
        return configurations, self.report_dir, saved_params

    def _check_evaluation_models(self, saved_params, phases):
        """Do not silently omit saved rankers that have no parameter record."""
        missing = []
        for path in sorted(self.model_dir.glob("*.joblib")):
            parts = path.stem.split("_")
            if len(parts) != 4:
                continue
            algorithm, label, objective, phase = parts
            if (phase not in phases or algorithm not in ("linear", "lightgbm")
                    or label not in ("binary", "count") or objective not in OBJECTIVES):
                continue
            key = (int(self.config.product), label, objective, algorithm)
            if key not in saved_params:
                missing.append(path.name)
        if missing:
            raise ValueError(f"Saved rankers missing from {self.params_path}: {', '.join(missing)}. "
                             "Restore the matching parameter records before batch evaluation.")

    def _evaluation_model_path(self, key, split):
        _, label, objective, algorithm = key
        return self.model_dir / f"{algorithm}_{label}_{objective}_{split}.joblib"

    def _run_batch(self, method, candidate, split, algorithm, objective, label):
        if candidate not in ("all", "new"):
            raise ValueError("candidate must be 'all' or 'new'")
        if any(value is not None for value in (algorithm, objective, label)):
            raise ValueError("Batch candidate mode takes no individual filters")
        if split is not None and (method != "evaluate" or split not in ("valid", "test")):
            raise ValueError("Only batch evaluation can select a valid or test split")
        phases = (split,) if split is not None else ("valid", "test")

        saved_params = load_params(self.params_path)
        if method == "evaluate":
            self._check_evaluation_models(saved_params, phases)
        results = {}
        selected = {}
        complete = complete_report_keys(read_metrics(self.metrics_path))
        for key in sorted(saved_params):
            if key[0] != int(self.config.product):
                continue
            missing_models = {phase for phase in phases if not self._evaluation_model_path(key, phase).is_file()}
            missing_reports = any((*key, phase) not in complete for phase in phases)
            if candidate == "new" and not (missing_models or missing_reports):
                continue
            results[key] = {}
            selected[key] = missing_models

        # Load one split at a time and reuse it across all selected candidates.
        for phase in phases:
            keys = [key for key, missing in selected.items()
                    if method != "refit" or candidate == "all" or phase in missing]
            if not keys:
                continue
            if method == "refit":
                paths = self._fit_rankers(phase, keys, saved_params)
                for key, path in paths.items():
                    results[key][phase] = path
            else:
                reports = self._score_rankers(phase, keys, saved_params)
                # Upsert the whole phase once, preserving every other candidate/phase.
                published = self._publish_metrics([row for rows in reports.values() for row in rows])
                for key, group in published.groupby(GROUP_FIELDS, sort=False):
                    results[key[:4]][phase] = group.reset_index(drop=True)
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
            ranker = PurchaseRanker(OBJECTIVES[selected], name.upper(), features, random_state=self.config.random_state)
            ranker.fit_csr(X, labels, saved_params[key], label=fit_label, fitted_scaler=scaler)
            ranker.fit_data_version_ = fit_version
            model_path = self._evaluation_model_path(key, split)
            ranker.save(model_path)
            invalidate_metrics(self.metrics_path, [(*key, split)])
            bs_reports.replicate_path(self, key, split).unlink(missing_ok=True)
            paths[key] = model_path
        self._refresh_bootstrap_reports()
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
            metrics = evaluate_predictions(labels, predictions, fit_label, random_state=self.config.random_state)
            reports[key] = [
                (product, fit_label, selected, name, split, metric, value)
                for metric, value in metrics.items()
            ]
        return reports

    def evaluate(self, split=None, *, algorithm=None, objective=None, label=None, candidate="new"):
        """Score new candidates by default, or explicitly selected configurations."""
        if candidate == "new" and any(value is not None for value in (algorithm, objective, label)):
            candidate = None  # Preserve the explicit single-candidate evaluation path.
        if candidate is not None:
            return self._run_batch("evaluate", candidate, split, algorithm, objective, label)
        if split is None:
            split = "test"
        configurations, report_dir, saved_params = self._evaluation_context(split, algorithm, objective, label)
        reports = self._score_rankers(split, configurations, saved_params)
        return self._publish_metrics([row for rows in reports.values() for row in rows])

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

    def _refresh_bootstrap_reports(self):
        if self.pairwise_path.is_file() or (self.report_dir / "replicates").is_dir():
            return self.aggregate_bootstrap()
        return None

    def _publish_metrics(self, rows):
        incoming = upsert_metrics(self.metrics_path, rows)
        refreshed = self._refresh_bootstrap_reports()
        if refreshed is None:
            return incoming
        keys = set(incoming[GROUP_FIELDS].itertuples(index=False, name=None))
        metrics = refreshed["metrics"]
        return metrics.loc[[key in keys for key in metrics[GROUP_FIELDS].itertuples(index=False, name=None)]].reset_index(drop=True)

    def aggregate_bootstrap(self):
        """Recompute both CSV reports from saved replicates, without prediction."""
        return bs_reports.aggregate(self, load_params(self.params_path))

    def _bootstrap_phase(self, phase, keys, params, n_resamples, only_new):
        if only_new:
            complete = complete_report_keys(read_metrics(self.metrics_path))
            keys = [key for key in keys if (*key, phase) not in complete
                    or bs_reports.read_replicates(self, key, phase, params[key], n_resamples) is None]
        if not keys:
            return
        for key, labels, scores in self._ranker_predictions(phase, keys, params):
            metrics = evaluate_predictions(labels, scores, key[1], random_state=self.config.random_state)
            samples = bootstrap_metric_replicates(
                labels, scores, key[1], n_resamples=n_resamples,
                random_state=self.config.random_state,
            )
            # Persist each candidate before proceeding; interrupted runs can resume.
            upsert_metrics(self.metrics_path, [(*key, phase, metric, value) for metric, value in metrics.items()])
            bs_reports.save_replicates(self, key, phase, params[key], samples, len(scores))

    def bootstrap_eval(self, candidate_a=None, candidate_b=None, *, split=None, split_b=None,
                       algorithm=None, objective=None, label=None, candidate="new",
                       n_resamples=2000, confidence=0.95, random_state=None):
        """Save per-candidate replicates and aggregate 95% percentile CIs.

        candidate="new" (default) or "all" processes tuned candidates in both
        phases (or one named split). A specific candidate uses the evaluate filters.
        """
        if not isinstance(n_resamples, (int, np.integer)) or n_resamples < 1:
            raise ValueError("n_resamples must be a positive integer")
        if confidence != 0.95:
            raise ValueError("The q_025/q_975 report uses fixed 95% intervals")
        if random_state is not None and random_state != self.config.random_state:
            raise ValueError("Set random_state in ExperimentConfig to use a different seed")
        if split is not None and split not in ("valid", "test"):
            raise ValueError("split must be valid or test")

        if candidate_a is not None:
            if candidate not in (None, "new") or any(value is not None for value in (algorithm, objective, label)):
                raise ValueError("Use either candidate dictionaries or evaluation filters")
            split = split or "test"
            split_b = split if split_b is None else split_b
            if split_b != split:
                return self._bootstrap_temporal(candidate_a, candidate_b or candidate_a, split, split_b, n_resamples)
            if candidate_b is None:
                raise ValueError("Specify candidate_b to compare two models on the same split")
            key_a, params = self._bootstrap_candidate(split, candidate_a)
            key_b, _ = self._bootstrap_candidate(split_b, candidate_b)
            self._bootstrap_phase(split, list(dict.fromkeys((key_a, key_b))), params, n_resamples, True)
            pairwise = self.aggregate_bootstrap()["pairwise"]
            # The file keeps one canonical orientation; explicit comparisons return B minus A.
            def select(a, b):
                mask = np.ones(len(pairwise), dtype=bool)
                for col, value in bs_reports.pair_metadata((*a, split), (*b, split)).items():
                    mask &= pairwise[col].eq(value).to_numpy()
                return pairwise.loc[mask].copy()
            selected = select(key_a, key_b)
            if selected.empty and key_a != key_b:
                selected = select(key_b, key_a)
                selected[["value", "q_025", "q_975"]] = -selected[["value", "q_975", "q_025"]].to_numpy()
                selected = selected.rename(columns={f"{field}_{side}": f"{field}_{other}"
                    for field in ("phase", "label", "objective", "algorithm", "source")
                    for side, other in (("a", "b"), ("b", "a"))})
            return selected.reindex(columns=bs_reports.PAIR_FIELDS).reset_index(drop=True)

        if candidate_b is not None or split_b is not None:
            raise ValueError("Specify candidate_a for an explicit pair")
        if candidate == "new" and any(value is not None for value in (algorithm, objective, label)):
            candidate = None  # Preserve explicitly filtered bootstrap calls.
        if candidate is not None:
            if candidate not in ("all", "new"):
                raise ValueError("candidate must be 'all' or 'new'")
            if any(value is not None for value in (algorithm, objective, label)):
                raise ValueError("Batch candidate mode takes no individual filters")
            params = load_params(self.params_path)
            phases = (split,) if split else ("valid", "test")
            self._check_evaluation_models(params, phases)
            keys = [key for key in sorted(params) if key[0] == int(self.config.product)]
            for phase in phases:
                self._bootstrap_phase(phase, keys, params, n_resamples, candidate == "new")
        else:
            split = split or "test"
            keys, _, params = self._evaluation_context(split, algorithm, objective, label)
            self._bootstrap_phase(split, keys, params, n_resamples, False)
        return self.aggregate_bootstrap()

    def _bootstrap_temporal(self, candidate_a, candidate_b, split, split_b, n_resamples):
        """Retain explicit cross-period Recall comparisons on common client IDs."""
        key_a, params_a = self._bootstrap_candidate(split, candidate_a)
        key_b, params_b = self._bootstrap_candidate(split_b, candidate_b)
        _, labels, scores_a = next(self._ranker_predictions(split, [key_a], params_a))
        labels_a = labels["lb_binary"]
        _, labels, scores_b = next(self._ranker_predictions(split_b, [key_b], params_b))
        labels_b = labels["lb_binary"]
        ids_a = self._bootstrap_client_index(split, labels_a)
        ids_b = self._bootstrap_client_index(split_b, labels_b)
        common = ids_a.intersection(ids_b, sort=False)
        if not len(common):
            raise ValueError("No common customers between evaluation splits")
        ia, ib = ids_a.get_indexer(common), ids_b.get_indexer(common)
        results = paired_bootstrap_recall(
            labels_a[ia], scores_a[ia], labels_b[ib], scores_b[ib],
            n_resamples=n_resamples, random_state=self.config.random_state,
        )
        _, source_a = bs_reports.source_ids(self, key_a, split, params_a[key_a])
        _, source_b = bs_reports.source_ids(self, key_b, split_b, params_b[key_b])
        metadata = bs_reports.pair_metadata((*key_a, split), (*key_b, split_b))
        incoming = pd.DataFrame([
            dict(metadata, metric=f"recall_{row.top_k_percent:02d}", value=row.delta,
                 q_025=row.ci_low, q_975=row.ci_high, n_customers=row.n_customers,
                 n_resamples=row.n_resamples, n_effective=row.n_effective,
                 source_a=source_a, source_b=source_b)
            for row in results.itertuples()
        ], columns=bs_reports.PAIR_FIELDS)
        previous = self.aggregate_bootstrap()["pairwise"]
        mask = np.ones(len(previous), dtype=bool)
        for col, value in metadata.items():
            mask &= previous[col].eq(value).to_numpy()
        previous = previous.loc[~mask]
        bs_reports.save_pairwise(self.pairwise_path, incoming if previous.empty else pd.concat([previous, incoming]))
        return incoming

    def run(self, *, algorithm=None, objective=None, label=None):
        """Tune and save one parameter bundle for the selected configurations.

        Example: run(algorithm="linear", objective="poisson").
        """
        return self.tune(algorithm=algorithm, objective=objective, label=label)
