"""Artifact paths for local or mounted storage."""
from pathlib import Path
import json
import pandas as pd

TOP_K_PERCENTAGES = (5, 10, 20)


def top_k_size(n_rows, fraction):
    return min(n_rows, max(1, int(n_rows * fraction)))


def save_split_summary(directory, dataset):
    rows = []
    for split, frame in dataset.items():
        n_rows = len(frame)
        rows.append({
            "split": split,
            "n_rows": n_rows,
            "n_positive": int(frame["lb_binary"].sum()),
            **{f"n_selected_{k:02d}": top_k_size(n_rows, k / 100) for k in TOP_K_PERCENTAGES},
        })
    pd.DataFrame(rows).to_csv(directory / "split_summary.csv", index=False)


def save_dataset(directory, dataset, feature_cats):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, df in dataset.items():
        df.to_parquet(directory / f"df_{name}.parquet")
    (directory / "feature_cats.json").write_text(json.dumps([int(c) for c in feature_cats]))
    save_split_summary(directory, dataset)

def load_dataset(directory):
    directory = Path(directory)
    split_paths = {name: directory / f"df_{name}.parquet" for name in ("train", "valid", "test")}
    missing = [str(path) for path in split_paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing preprocessed Parquet files. Run exp.prepare_data() first.\n"
            + "\n".join(missing)
        )
    dataset = {name: pd.read_parquet(path) for name, path in split_paths.items()}
    for df in dataset.values():
        legacy = {"lb_clf": "lb_binary", "lb_reg": "lb_count"}
        df.rename(columns={old: new for old, new in legacy.items() if new not in df}, inplace=True)
    path = directory / "feature_cats.json"
    if path.exists():
        categories = json.loads(path.read_text())
    else:
        # Recover categories from columns in previously processed dataset.
        categories = [int(c.split("_")[2]) for c in dataset["train"].columns if c.startswith("ft_cat_") and c.endswith("_buy_count")]
    if not (directory / "split_summary.csv").is_file():
        save_split_summary(directory, dataset)
    return dataset, categories
