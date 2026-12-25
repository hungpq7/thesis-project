"""Sensitivity analysis using the main experiment's tuned parameters."""
from dataclasses import replace
from itertools import product as cartesian_product
from numbers import Integral
from pathlib import Path

import pandas as pd

from ..config import ExperimentConfig
from ..data.storage import load_model_inputs
from ..model import Experiment
from ..model.metrics import recall_at_k
from ..model.params import load_params
from ..model.reports import write_csv


FIELDS = ["product", "D", "L", "algorithm", "label", "objective", "solver", "phase", "recall_20"]


def _grid_values(values, name, minimum):
    values = tuple(values)
    if not values or any(not isinstance(v, Integral) or isinstance(v, bool) or v < minimum for v in values):
        raise ValueError(f"{name} must contain integers >= {minimum}")
    return sorted(set(map(int, values)))


class SensitivityExperiment:
    def __init__(self, product, root_dir, D_values, L_values, *, config=None):
        self.config = replace(config or ExperimentConfig(), product=int(product))
        self.root_dir = Path(root_dir)
        self.D_values = _grid_values(D_values, "D", 0)
        self.L_values = _grid_values(L_values, "L", 1)
        self.product_dir = self.root_dir / "sensitivity" / str(self.config.product)
        self.params_path = Experiment(self.config, self.root_dir).params_path
        self.metrics_path = self.product_dir.parent / "metrics.csv"

    def _experiments(self):
        for D, L in cartesian_product(self.D_values, self.L_values):
            config = replace(self.config, n_feature_categories=D, training_lookback_days=L)
            yield D, L, Experiment(config, self.root_dir, output_dir="sensitivity",
                                   scenario=f"D{D:03d}_L{L}")

    def prepare_data(self):
        """Prepare and save all scenario splits."""
        for _, _, exp in self._experiments():
            exp.prepare_data()

    def _candidate_keys(self, candidates, saved_params):
        keys = []
        for candidate in candidates:
            if not isinstance(candidate, dict) or set(candidate) != {"algorithm", "label", "objective"}:
                raise ValueError("Each candidate must specify algorithm, label and objective")
            algorithm, objective, label = Experiment._validate_candidate_filters(**candidate)
            if any(value is None for value in (algorithm, objective, label)):
                raise ValueError("Each candidate must specify algorithm, label and objective")
            key = (self.config.product, label, objective, algorithm)
            if key not in saved_params:
                print(f"Missing best params for product {self.config.product}: {candidate} ({self.params_path})")
            elif key not in keys:
                keys.append(key)
        return keys

    def _save_metrics(self, rows):
        frame = pd.DataFrame(rows, columns=FIELDS)
        if self.metrics_path.is_file():
            previous = pd.read_csv(self.metrics_path, float_precision="round_trip")
            if "solver" not in previous:
                # Old reports did not record which solver was used.
                previous["solver"] = "not_applicable"
                poisson = previous.algorithm.eq("linear") & previous.objective.eq("poisson")
                previous.loc[poisson, "solver"] = "unknown"
            frame = pd.concat([previous, frame], ignore_index=True).drop_duplicates(FIELDS[:-1], keep="last")
        frame = frame.assign(_phase_order=frame.phase.map({"valid": 0, "test": 1})).sort_values(
            ["product", "D", "L", "algorithm", "label", "objective", "solver", "_phase_order"])[FIELDS]
        write_csv(self.metrics_path, frame)

    def _evaluate_phase(self, exp, D, L, phase, keys, saved_params):
        # Keep only this phase's scoring and fitting matrices in memory.
        inputs, _ = load_model_inputs(exp.processed_dir, splits=(phase,))
        X, labels = inputs[phase]
        rows = []
        for key, ranker in exp._iter_fitted_rankers(phase, keys, saved_params):
            product, label, objective, algorithm = key
            solver = (ranker.model_.named_steps["estimator"].solver
                      if key[2:] == ("poisson", "linear") else "not_applicable")
            recall = recall_at_k(labels["lb_binary"], ranker.predict_csr(X),
                                 top_k=0.2, random_state=self.config.random_state)
            rows.append((product, D, L, algorithm, label, objective, solver, phase, recall))
        self._save_metrics(rows)

    def evaluate(self, candidates, phase="both", *, poisson_solver=None):
        """Refit with baseline parameters; optionally override the Linear Poisson solver."""
        if phase not in ("valid", "test", "both"):
            raise ValueError("phase must be 'valid', 'test' or 'both'")
        phases = ("valid", "test") if phase == "both" else (phase,)
        saved_params = load_params(self.params_path)
        keys = self._candidate_keys(candidates, saved_params)
        if not keys:
            return
        if poisson_solver is not None:
            for key in keys:
                if key[2:] == ("poisson", "linear"):
                    saved_params[key] = {**saved_params[key], "solver": poisson_solver}

        for D, L, exp in self._experiments():
            for split in phases:
                self._evaluate_phase(exp, D, L, split, keys, saved_params)
