# @title `PurchaseRanker`
import numpy as np
from scipy.sparse import isspmatrix_csr
from ..config import DEFAULT_RANDOM_STATE
from ..data.storage import _to_csr
import lightgbm as lgb
import joblib
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, Ridge, PoissonRegressor


def _copy_linear_features(features):
    """Support loading rankers saved with the previous copy-features step."""
    return features.to_numpy(dtype=np.float64, copy=True)


def scale_linear_inputs(X_train, X_valid=None, *, copy=True):
    """Fit on train only; copy=False requires caller-owned matrices."""
    scaler = StandardScaler(with_mean=False)
    scaler.fit(X_train)
    X_train = scaler.transform(X_train, copy=copy)
    if X_valid is not None:
        X_valid = scaler.transform(X_valid, copy=copy)
    return scaler, X_train, X_valid


class PurchaseRanker:
    OBJECTIVES = {"CLASSIFICATION", "REGRESSION", "POISSON"}
    ALGORITHMS = {"LIGHTGBM", "LINEAR"}

    def __init__(self, objective, algorithm, ft_cols, lb_count_col='lb_count', lb_binary_col='lb_binary', *, random_state=DEFAULT_RANDOM_STATE):
        if objective not in self.OBJECTIVES:
            raise ValueError(f"objective must be one of {sorted(self.OBJECTIVES)}")
        if algorithm not in self.ALGORITHMS:
            raise ValueError(f"algorithm must be one of {sorted(self.ALGORITHMS)}")
        if not ft_cols or len(set(ft_cols)) != len(ft_cols):
            raise ValueError("ft_cols must contain nonempty, unique feature names")

        self.objective = objective
        self.algorithm = algorithm
        self.ft_cols = list(ft_cols)
        self.lb_count_col = lb_count_col
        self.lb_binary_col = lb_binary_col
        self.random_state = random_state
        self.model_ = None

    def _build_lightgbm(self, params):
        fixed_objective = {
            "CLASSIFICATION": "binary",
            "REGRESSION": "regression",
            "POISSON": "poisson",
        }[self.objective]

        model_params = {"random_state": self.random_state, "n_jobs": -1, "verbose": -1}
        model_params.update(params)
        model_params["objective"] = fixed_objective
        model_params["random_state"] = self.random_state

        if self.objective == "CLASSIFICATION":
            return lgb.LGBMClassifier(**model_params)
        return lgb.LGBMRegressor(**model_params)

    def _build_linear(self, params):
        params = dict(params)
        lambda_l2 = float(params.pop("lambda_l2", 1.0))

        if not np.isfinite(lambda_l2) or lambda_l2 <= 0:
            raise ValueError("lambda_l2 must be finite and greater than 0")
        if "C" in params or "alpha" in params:
            raise ValueError("Use lambda_l2 instead of C or alpha")

        if self.objective == "CLASSIFICATION":
            model_params = {"C": 1.0 / lambda_l2, "solver": "lbfgs", "max_iter": 2000, "tol": 1e-4}
            model_params.update(params)
            model_params['random_state'] = self.random_state
            estimator = LogisticRegression(**model_params)
        elif self.objective == "REGRESSION":
            model_params = {"alpha": lambda_l2}
            model_params.update(params)
            model_params['random_state'] = self.random_state
            estimator = Ridge(**model_params)
        else:
            model_params = {"alpha": lambda_l2, "max_iter": 2000, "tol": 1e-6}
            model_params.update(params)
            estimator = PoissonRegressor(**model_params)

        return Pipeline([
            ("scaler", StandardScaler(with_mean=False)),
            ("estimator", estimator),
        ])

    def fit(self, df_train, params=None, *, label=None):
        return self.fit_csr(_to_csr(df_train, self.ft_cols), df_train, params, label=label)

    def _validate_csr(self, X):
        if not isspmatrix_csr(X) or X.shape[1] != len(self.ft_cols):
            raise ValueError("Expected CSR matrix matching ft_cols")

    def fit_csr(self, X, labels, params=None, *, label=None, fitted_scaler=None):
        """Fit raw CSR, or pre-scaled CSR with its already fitted Linear scaler."""
        self._validate_csr(X)
        if fitted_scaler is not None and self.algorithm != "LINEAR":
            raise ValueError("A fitted scaler is only supported for Linear")
        model_params = dict(params or {})
        pos_weight = float(model_params.pop("pos_weight", 1.0))

        if not np.isfinite(pos_weight) or pos_weight <= 0:
            raise ValueError("pos_weight must be finite and greater than 0")
        if "objective" in model_params:
            raise ValueError("Set objective through PurchaseRanker.__init__")

        if label is None:
            label = "binary" if self.objective == "CLASSIFICATION" else "count"
        if label not in ("binary", "count"):
            raise ValueError("label must be 'binary' or 'count'")
        if self.objective == "CLASSIFICATION" and label == "count":
            raise ValueError("Logistic loss requires label='binary'")
        label_col = self.lb_binary_col if label == "binary" else self.lb_count_col
        if label_col not in labels:
            legacy = {"lb_binary": "lb_clf", "lb_count": "lb_reg"}
            label_col = legacy.get(label_col, label_col)
        y = np.asarray(labels[label_col], dtype=float)
        if y.shape != (X.shape[0],):
            raise ValueError("Feature/label row mismatch")

        if not np.isfinite(y).all():
            raise ValueError(f"{label_col} contains missing or infinite values")
        if self.objective == "CLASSIFICATION":
            if not np.isin(y, [0, 1]).all() or np.unique(y).size != 2:
                raise ValueError("Classification requires both binary classes 0 and 1")
        elif label == "binary" and not np.isin(y, [0, 1]).all():
            raise ValueError("Binary labels must be 0 or 1")
        elif (y < 0).any() or (y != np.floor(y)).any():
            raise ValueError("Count labels must be nonnegative integers")
        elif self.objective == "POISSON" and not (y > 0).any():
            raise ValueError("Poisson requires at least one positive count")

        sample_weight = np.where(y > 0, pos_weight, 1.0)

        if self.algorithm == "LIGHTGBM":
            model = self._build_lightgbm(model_params)
            model.fit(X, y, sample_weight=sample_weight)
        else:
            model = self._build_linear(model_params)
            if fitted_scaler is None:
                model.fit(X, y, estimator__sample_weight=sample_weight)
            else:
                # Keep the scaler in the saved pipeline, but bypass it during fitting.
                model.set_params(scaler=fitted_scaler)
                model.named_steps["estimator"].fit(X, y, sample_weight=sample_weight)

        self.model_ = model
        self.feature_format_ = 'csr'
        self.params_ = dict(params or {})
        self.pos_weight_ = pos_weight
        return self

    def predict(self, df_pred):
        if self.model_ is None:
            raise RuntimeError("Call fit() before predict()")

        if getattr(self, 'feature_format_', None) == 'csr':
            return self.predict_csr(_to_csr(df_pred, self.ft_cols))
        return self._predict(df_pred[self.ft_cols])

    def predict_csr(self, X):
        if self.model_ is None:
            raise RuntimeError("Call fit() before predict()")
        if getattr(self, 'feature_format_', None) != 'csr':
            raise ValueError("This ranker was not fitted with CSR features")
        self._validate_csr(X)
        return self._predict(X)

    def predict_scaled_csr(self, X):
        """Score CSR already transformed by this Linear ranker's scaler."""
        if self.model_ is None or self.algorithm != "LINEAR":
            raise RuntimeError("A fitted Linear ranker is required")
        self._validate_csr(X)
        return self._predict(X, model=self.model_.named_steps["estimator"])

    def _predict(self, X, model=None):
        model = self.model_ if model is None else model
        if self.objective == "CLASSIFICATION":
            return model.predict_proba(X)[:, 1]
        return model.predict(X)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, path):
        return joblib.load(path)
