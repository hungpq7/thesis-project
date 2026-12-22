"""Artifact paths for local or mounted storage."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
from scipy.sparse import csc_matrix, isspmatrix_csr, load_npz, save_npz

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


def _to_csr(frame, columns):
    """Build sparse features column by column without a full dense temporary."""
    n_rows = len(frame)
    counts = [np.count_nonzero(frame[col].to_numpy()) for col in columns]
    nnz = sum(counts)
    index_dtype = np.int32 if max(n_rows, len(columns), nnz) <= np.iinfo(np.int32).max else np.int64
    indptr = np.empty(len(columns) + 1, dtype=index_dtype)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])
    indices = np.empty(nnz, dtype=index_dtype)
    data = np.empty(nnz, dtype=np.float64)
    for j, col in enumerate(columns):
        values = frame[col].to_numpy()
        rows = np.flatnonzero(values)
        start, end = indptr[j:j + 2]
        indices[start:end] = rows
        data[start:end] = values[rows]
    return csc_matrix((data, indices, indptr), shape=(n_rows, len(columns))).tocsr()



def tabular_path(directory, split):
    directory = Path(directory)
    current = directory / f"df_{split}.parquet"
    legacy = directory / "tabular" / f"df_{split}.parquet"
    return current if current.exists() or not legacy.exists() else legacy


def model_input_path(directory, prefix, split):
    directory = Path(directory)
    current = directory / f"{prefix}_{split}.npz"
    legacy = directory / "model_input" / f"{prefix}_{split}.npz"
    return current if current.exists() or not legacy.exists() else legacy


def save_dataset(directory, dataset, feature_cats):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    features = [col for col in dataset["train"] if col.startswith("ft_")]
    for name, df in dataset.items():
        if [col for col in df if col.startswith("ft_")] != features:
            raise ValueError(f"Inconsistent feature columns in {name}")
        df.to_parquet(directory / f"df_{name}.parquet")
        save_npz(directory / f"X_{name}.npz", _to_csr(df, features))
        np.savez_compressed(
            directory / f"y_{name}.npz",
            lb_binary=df["lb_binary"].to_numpy(),
            lb_count=df["lb_count"].to_numpy(),
        )
    (directory / "feature_names.json").write_text(json.dumps(features))
    (directory / "feature_cats.json").write_text(json.dumps([int(c) for c in feature_cats]))
    save_split_summary(directory, dataset)

def model_input_version(directory, split):
    """Track the actual CSR feature and label files used for fitting."""
    paths = [model_input_path(directory, prefix, split)
             for prefix in ("X", "y")]
    if any(not path.is_file() for path in paths):
        raise FileNotFoundError("Missing fitted NPZ inputs. Run exp.prepare_data() first.")
    return ("npz", *(path.stat().st_mtime_ns for path in paths))


def load_model_inputs(directory, splits=("train", "valid")):
    """Load only requested sparse features and fitting/scoring labels."""
    directory = Path(directory)
    features_path = directory / "feature_names.json"
    paths = [features_path] + [
        model_input_path(directory, prefix, split)
        for split in splits for prefix in ("X", "y")
    ]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing preprocessed model inputs. Run exp.prepare_data() first.\n"
            + "\n".join(missing)
        )
    features = json.loads(features_path.read_text())
    if not features or len(set(features)) != len(features):
        raise ValueError("feature_names.json must contain nonempty, unique feature names")
    inputs = {}
    for split in splits:
        X = load_npz(model_input_path(directory, "X", split))
        if not isspmatrix_csr(X) or X.shape[1] != len(features):
            raise ValueError(f"Invalid CSR feature matrix for {split}")
        with np.load(model_input_path(directory, "y", split), allow_pickle=False) as archive:
            labels = {name: archive[name] for name in ("lb_binary", "lb_count")}
        if any(y.shape != (X.shape[0],) for y in labels.values()):
            raise ValueError(f"Feature/label row mismatch for {split}")
        inputs[split] = (X, labels)
    return inputs, features


def load_dataset(directory):
    directory = Path(directory)
    split_paths = {name: tabular_path(directory, name) for name in ("train", "valid", "test")}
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
