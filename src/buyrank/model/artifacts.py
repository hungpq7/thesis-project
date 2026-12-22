"""Explicit, non-destructive migration from the previous product layout."""
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

import pandas as pd

from ..data.storage import model_input_path, tabular_path
from .params import _read_params, save_params
from .reports import METRIC_FIELDS, upsert_metrics

OBJECTIVE_NAMES = {"CLASSIFICATION": "logistic", "REGRESSION": "mse", "POISSON": "poisson"}


def migrate_product_artifacts(root, product):
    """Copy old splits, CSV params, refitted models and metrics into a new product folder."""
    root = Path(root)
    target = root / str(product)
    old_splits = root / "preprocessed" / str(product)
    old_models = root / "model" / str(product)
    old_params = root / "model" / "best_params.csv"
    if target.exists():
        raise FileExistsError(f"{target} already exists; migration will not overwrite it.")
    params, durations = _read_params(old_params)
    params = {key: value for key, value in params.items() if key[0] == product}
    if not (old_splits.is_dir() or old_models.is_dir() or params):
        raise FileNotFoundError(f"No legacy artifacts found for product {product}")

    # Build in a temporary sibling; publish only when copying is complete.
    with TemporaryDirectory(dir=root, prefix=f".migrate-{product}-") as temporary:
        staged = Path(temporary) / str(product)
        splits, models, evaluation = (staged / name for name in ("splits", "models", "evaluation"))
        for directory in (splits, models, evaluation):
            directory.mkdir(parents=True)

        for split in ("train", "valid", "test"):
            for source in (tabular_path(old_splits, split),
                           model_input_path(old_splits, "X", split),
                           model_input_path(old_splits, "y", split)):
                if source.is_file():
                    copy2(source, splits / source.name)
        for name in ("feature_cats.json", "feature_names.json", "split_summary.csv"):
            source = old_splits / name
            if source.is_file():
                copy2(source, splits / name)

        if params:
            save_params(models / "best_params.csv", params,
                        {key: durations[key] for key in params if key in durations})
        for source in old_models.glob("*/*/*/**/ranker.joblib"):
            parts = source.relative_to(old_models).parts
            if len(parts) not in (4, 5):
                continue
            algorithm, objective, label = parts[:3]
            phase = parts[3] if len(parts) == 5 else "train"
            if (algorithm not in ("LINEAR", "LIGHTGBM") or objective not in OBJECTIVE_NAMES
                    or label not in ("binary", "count") or phase not in ("train", "valid", "test")):
                continue
            name = f"{algorithm.lower()}_{label}_{OBJECTIVE_NAMES[objective]}_{phase}.joblib"
            copy2(source, models / name)

        # Aggregate old per-phase/per-run reports; newest overlapping group wins.
        reports = [path for pattern in ("valid_metrics.csv", "test_metrics.csv")
                   for path in old_models.rglob(pattern)]
        for source in sorted(reports, key=lambda path: (path.stat().st_mtime_ns, str(path))):
            frame = pd.read_csv(source)
            if not set(METRIC_FIELDS).issubset(frame.columns):
                continue  # Old wide Recall-only files must be recomputed.
            rows = frame.loc[frame["product"] == product, METRIC_FIELDS].drop_duplicates(
                METRIC_FIELDS[:-1], keep="last"
            )
            upsert_metrics(evaluation / "metrics.csv", rows)

        for source in (old_models / "bootstrap").glob("*.csv"):
            destination = evaluation / "bootstrap" / source.name
            destination.parent.mkdir(exist_ok=True)
            copy2(source, destination)
        staged.rename(target)
    return target
