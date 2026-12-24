"""Create independent prediction experiments for selected D and L settings."""
from dataclasses import replace
from itertools import product as cartesian_product
from numbers import Integral

from ..config import ExperimentConfig
from ..model import Experiment


class SensitivityExperiment:
    def __init__(self, product, root_dir, *, config=None):
        self.config = replace(config or ExperimentConfig(), product=int(product))
        self.root_dir = root_dir

    def experiment(self, *, D=None, L=None):
        """Create one scenario, keeping all other experiment settings fixed."""
        D = self.config.n_feature_categories if D is None else D
        L = self.config.lookback_days if L is None else L
        if not isinstance(D, Integral) or isinstance(D, bool) or D < 0:
            raise ValueError("D must be a nonnegative integer")
        if not isinstance(L, Integral) or isinstance(L, bool) or L <= 0:
            raise ValueError("L must be a positive integer")
        config = replace(self.config, n_feature_categories=int(D), lookback_days=int(L))
        return Experiment(config, self.root_dir, output_dir="sensitivity", scenario=f"D{D}_L{L}")

    def experiments(self, *, D_values=None, L_values=None):
        """Yield independent experiments for the Cartesian product of D and L values."""
        D_values = (self.config.n_feature_categories,) if D_values is None else dict.fromkeys(D_values)
        L_values = (self.config.lookback_days,) if L_values is None else dict.fromkeys(L_values)
        for D, L in cartesian_product(D_values, L_values):
            yield self.experiment(D=D, L=L)
