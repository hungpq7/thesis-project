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

    def tune(self):
        budgets = (
            ("LINEAR", self.config.n_trials_linear, self.config.n_startup_trials_linear),
            ("LIGHTGBM", self.config.n_trials_lightgbm, self.config.n_startup_trials_lightgbm),
        )
        for algorithm, trials, startup_trials in budgets:
            for objective in ("CLASSIFICATION", "REGRESSION", "POISSON"):
                key = (algorithm, objective)
                self.best_params[key], self.studies[key] = tune_ranker(
                    self.datasets["train"],
                    self.datasets["valid"],
                    objective,
                    algorithm,
                    n_trials=trials,
                    random_state=self.config.random_state,
                    n_startup_trials=startup_trials,
                )
        self.model_dir.mkdir(parents=True, exist_ok=True)
        (self.model_dir / "best_params.json").write_text(json.dumps({"_".join(k): v for k,v in self.best_params.items()}, indent=2))
        return self.best_params

    def train(self):
        features = [c for c in self.datasets["train"] if c.startswith("ft_")]
        for (algorithm, objective), params in self.best_params.items():
            ranker = PurchaseRanker(objective, algorithm, features)
            ranker.fit(self.datasets["train"], params)
            ranker.save(self.model_dir / algorithm / objective / "ranker.joblib")
            self.models[(algorithm, objective)] = ranker
        return self.models

    def evaluate(self, split="test"):
        if split not in ("valid", "test"):
            raise ValueError("split must be valid or test")
        frame = self.datasets[split]
        scores = pd.DataFrame({"clf_label": frame["lb_clf"]}, index=frame.index)
        features = [c for c in self.datasets["train"] if c.startswith("ft_")]
        for (algorithm, objective), params in self.best_params.items():
            ranker = PurchaseRanker(objective, algorithm, features)
            ranker.fit(self.datasets["valid" if split == "test" else "train"], params)
            scores[f"{algorithm}_{objective}"] = ranker.predict(frame)
        results = compare_recall([0.05, 0.1, 0.2], scores, pred_cols=list(scores.columns[1:]))
        results.to_csv(self.model_dir / f"{split}_recall.csv")
        return results

    def run(self, *, use_processed=False):
        self.load_data() if use_processed else self.prepare_data()
        self.tune()
        self.train()
        return {"valid": self.evaluate("valid"), "test": self.evaluate("test")}
