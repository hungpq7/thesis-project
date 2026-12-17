"""Run the thesis protocol: tune on train/validation, refit on validation, test."""
from pathlib import Path
import json
import pandas as pd
from ..data.loading import connect
from ..data.storage import save_dataset, load_dataset
from ..data.affinity import select_feature_categories
from ..data.features import build_splits
from .ranker import PurchaseRanker
from .tuning import tune_ranker
from .metrics import compare_recall

class Experiment:
    def __init__(self, config, root_dir):
        self.config = config
        self.root_dir = Path(root_dir)
        self.raw_dir = self.root_dir / "raw_data"
        self.processed_dir = self.root_dir / "preprocessed" / str(config.target_cat)
        self.model_dir = self.root_dir / "model" / str(config.target_cat)
        self.report_dir = self.model_dir
        self.label = None
        self.datasets = {}
        self.best_params = {}
        self.studies = {}
        self.models = {}

    def prepare_data(self):
        con = connect(self.raw_dir)
        try:
            self.feature_cats = select_feature_categories(con, self.config)
            self.datasets = build_splits(con, self.config, self.feature_cats)
            save_dataset(self.processed_dir, self.datasets, self.feature_cats)
        finally:
            con.close()
        return self.datasets

    def load_data(self):
        self.datasets, self.feature_cats = load_dataset(self.processed_dir)
        return self.datasets

    def _tuning_selection(self, algorithm, loss, label):
        budgets = {
            "LINEAR": (self.config.n_trials_linear, self.config.n_startup_trials_linear),
            "LIGHTGBM": (self.config.n_trials_lightgbm, self.config.n_startup_trials_lightgbm),
        }
        objectives = {"logistic": "CLASSIFICATION", "mse": "REGRESSION", "poisson": "POISSON"}
        algorithm = algorithm.strip().upper() if algorithm is not None else None
        loss = loss.strip().lower() if loss is not None else None
        if algorithm is not None and algorithm not in budgets:
            raise ValueError("algorithm must be 'linear' or 'lightgbm'")
        if loss is not None and loss not in objectives:
            raise ValueError("loss must be 'logistic', 'mse', or 'poisson'")

        if label is not None and label not in ("binary", "count"):
            raise ValueError("label must be 'binary' or 'count'")
        if loss == "logistic" and label == "count":
            raise ValueError("Logistic loss requires label='binary'")

        algorithms = [algorithm] if algorithm is not None else budgets
        selected_objectives = [objectives[loss]] if loss is not None else objectives.values()
        configurations = [
            (name, objective, *budgets[name])
            for name in algorithms
            for objective in selected_objectives
            if label != "count" or objective != "CLASSIFICATION"
        ]
        report_dir = self.model_dir
        if algorithm is not None or loss is not None or label is not None:
            algorithm_name = algorithm.lower() if algorithm is not None else "all"
            run_name = f"{algorithm_name}-{loss or 'all'}"
            if label is not None:
                run_name += f"-{label}"
            report_dir = self.model_dir / "runs" / run_name
        return configurations, report_dir

    def tune(self, *, algorithm=None, loss=None, label=None):
        """Tune selected configurations, using all options for each omitted filter."""
        configurations, report_dir = self._tuning_selection(algorithm, loss, label)
        best_params = {}
        studies = {}
        for name, objective, trials, startup_trials in configurations:
            best_params[name, objective], studies[name, objective] = tune_ranker(
                self.datasets["train"],
                self.datasets["valid"],
                objective,
                name,
                n_trials=trials,
                random_state=self.config.random_state,
                n_startup_trials=startup_trials,
                label=label,
            )
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / "best_params.json").write_text(
            json.dumps({"_".join(key): params for key, params in best_params.items()}, indent=2)
        )
        self.report_dir = report_dir
        self.label = label
        self.best_params = best_params
        self.studies = studies
        self.models = {}
        return self.best_params

    def train(self):
        features = [c for c in self.datasets["train"] if c.startswith("ft_")]
        for (algorithm, objective), params in self.best_params.items():
            ranker = PurchaseRanker(objective, algorithm, features)
            ranker.fit(self.datasets["train"], params, label=self.label)
            model_dir = self.model_dir / algorithm / objective
            if self.label is not None:
                model_dir = model_dir / self.label
            ranker.save(model_dir / "ranker.joblib")
            self.models[(algorithm, objective)] = ranker
        return self.models

    def evaluate(self, split="test", *, algorithm=None, loss=None, label=None):
        """Load saved ranker parameters and refit for one evaluation split."""
        if split not in ("valid", "test"):
            raise ValueError("split must be valid or test")

        if algorithm is None and loss is None and label is None:
            report_dir, label = self.report_dir, self.label
        else:
            _, report_dir = self._tuning_selection(algorithm, loss, label)
        params_path = report_dir / "best_params.json"
        if not params_path.is_file():
            raise FileNotFoundError(f"Missing ranker parameters at {params_path}. Run exp.run() first.")
        saved_params = json.loads(params_path.read_text())
        if not self.datasets:
            self.load_data()
        fit_split = "train" if split == "valid" else "valid"
        frame = self.datasets[split]
        scores = pd.DataFrame({"lb_binary": frame["lb_binary"]}, index=frame.index)
        features = [c for c in self.datasets["train"] if c.startswith("ft_")]
        for key, params in saved_params.items():
            name, objective = key.split("_", 1)
            ranker = PurchaseRanker(objective, name, features)
            ranker.fit(self.datasets[fit_split], params, label=label)
            scores[key] = ranker.predict(frame)
        results = compare_recall([0.05, 0.1, 0.2], scores, true_col="lb_binary", pred_cols=list(scores.columns[1:]))
        results.to_csv(report_dir / f"{split}_recall.csv")
        return results

    def run(self, *, algorithm=None, loss=None, label=None):
        """Tune and save one parameter bundle for the selected configurations.

        Example: run(algorithm="linear", loss="poisson").
        """
        self._tuning_selection(algorithm, loss, label)
        self.load_data()
        return self.tune(algorithm=algorithm, loss=loss, label=label)
