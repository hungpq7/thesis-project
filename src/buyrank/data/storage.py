"""Artifact paths for local or mounted storage."""
from pathlib import Path
import json
import pandas as pd

def save_dataset(directory, datasets, feature_cats):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, df in datasets.items():
        df.to_parquet(directory / f"df_{name}.parquet")
    (directory / "feature_cats.json").write_text(json.dumps([int(c) for c in feature_cats]))

def load_dataset(directory):
    directory = Path(directory)
    datasets = {name: pd.read_parquet(directory / f"df_{name}.parquet") for name in ("train", "valid", "test")}
    for df in datasets.values():
        legacy = {"lb_clf": "lb_binary", "lb_reg": "lb_count"}
        df.rename(columns={old: new for old, new in legacy.items() if new not in df}, inplace=True)
    path = directory / "feature_cats.json"
    if path.exists():
        categories = json.loads(path.read_text())
    else:
        # Recover categories from columns in previously processed datasets.
        categories = [int(c.split("_")[2]) for c in datasets["train"].columns if c.startswith("ft_cat_") and c.endswith("_buy_count")]
    return datasets, categories
