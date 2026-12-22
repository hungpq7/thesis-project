"""Persist paired bootstrap samples and aggregate them without model prediction."""
from hashlib import sha256
from itertools import combinations
import json

import numpy as np
import pandas as pd

from ..data.storage import model_input_version, tabular_path
from .reports import GROUP_FIELDS, CI_FIELDS, metric_names, read_metrics, save_metrics, write_csv

PAIR_FIELDS = [
    "product", "phase_a", "label_a", "objective_a", "algorithm_a",
    "phase_b", "label_b", "objective_b", "algorithm_b", "metric", "value",
    *CI_FIELDS, "n_customers", "n_resamples", "n_effective", "source_a", "source_b",
]
PAIR_KEYS = PAIR_FIELDS[:10]
REPLICATE_METADATA = ["replicate", "sample_id", "model_id", "n_customers"]


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _file_version(path):
    if not path.is_file():
        return None
    stat = path.stat()
    return (stat.st_mtime_ns, stat.st_size)


def source_ids(exp, key, phase, params):
    """Identify the sampling stream/cohort and fitted prediction source."""
    key = (int(key[0]), *key[1:])
    fit = "train" if phase == "valid" else "valid"
    sample = _digest([1, key[0], phase, exp.config.random_state, np.__version__,
                      model_input_version(exp.processed_dir, phase)])
    model = exp._evaluation_model_path(key, phase)
    if not model.is_file():
        raise FileNotFoundError(model)
    model_id = _digest([sample, key, params, _file_version(model),
                        model_input_version(exp.processed_dir, fit),
                        _file_version(exp.processed_dir / "feature_names.json"),
                        _file_version(tabular_path(exp.processed_dir, fit)),
                        _file_version(tabular_path(exp.processed_dir, phase))])
    return sample, model_id


def replicate_path(exp, key, phase):
    _, label, objective, algorithm = key
    return exp.report_dir / "replicates" / f"{algorithm}_{label}_{objective}_{phase}.csv"


def read_replicates(exp, key, phase, params, n_resamples=None):
    path = replicate_path(exp, key, phase)
    if not path.is_file():
        return None
    try:
        sample_id, model_id = source_ids(exp, key, phase, params)
        frame = pd.read_csv(path, float_precision="round_trip")
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return None
    if (not len(frame) or set(frame.columns) != set(REPLICATE_METADATA) | metric_names(key[1])
            or (n_resamples is not None and len(frame) != n_resamples)
            or not np.array_equal(frame.replicate.to_numpy(), np.arange(len(frame)))
            or not frame.sample_id.eq(sample_id).all()
            or not frame.model_id.eq(model_id).all()
            or frame.n_customers.nunique() != 1 or frame.n_customers.iloc[0] <= 0):
        return None
    return frame


def save_replicates(exp, key, phase, params, frame, n_customers):
    sample_id, model_id = source_ids(exp, key, phase, params)
    frame = frame.assign(sample_id=sample_id, model_id=model_id, n_customers=n_customers)
    write_csv(replicate_path(exp, key, phase), frame[REPLICATE_METADATA + [col for col in frame if col not in REPLICATE_METADATA]])


def quantiles(values):
    values = np.asarray(values, dtype=float)
    valid = values[np.isfinite(values)]
    if not len(valid):
        return np.nan, np.nan, 0
    low, high = np.quantile(valid, [0.025, 0.975])
    return low, high, len(valid)


def pair_metadata(a, b):
    return {
        "product": a[0], "phase_a": a[4], "label_a": a[1], "objective_a": a[2], "algorithm_a": a[3],
        "phase_b": b[4], "label_b": b[1], "objective_b": b[2], "algorithm_b": b[3],
    }


def read_pairwise(path):
    if not path.is_file():
        return pd.DataFrame(columns=PAIR_FIELDS)
    frame = pd.read_csv(path, float_precision="round_trip")
    if list(frame.columns) != PAIR_FIELDS:
        raise ValueError(f"Invalid pairwise schema: {path}")
    return frame


def save_pairwise(path, frame):
    write_csv(path, frame.reindex(columns=PAIR_FIELDS).sort_values(
        ["product", "phase_a", "phase_b", "algorithm_a", "label_a", "objective_a",
         "algorithm_b", "label_b", "objective_b", "metric"]))


def aggregate(exp, saved_params):
    """Refresh metrics CI and same-phase pairwise CI from compatible replicate files."""
    metrics = read_metrics(exp.metrics_path)
    metrics[CI_FIELDS] = np.nan
    cached = {}
    points = {}
    for group, rows in metrics.groupby(GROUP_FIELDS, sort=False):
        key, phase = group[:4], group[4]
        if key not in saved_params:
            continue
        samples = read_replicates(exp, key, phase, saved_params[key])
        if samples is None:
            continue
        cached[group] = samples
        points[group] = rows.set_index("metric").value
        for row in rows.itertuples():
            if row.metric in samples:
                low, high, _ = quantiles(samples[row.metric])
                metrics.loc[row.Index, CI_FIELDS] = [low, high]

    pairs = []
    ordered = sorted(cached, key=lambda group: (group[0], group[4], group[3], group[1], group[2]))
    for a, b in combinations(ordered, 2):
        if (a[0], a[4]) != (b[0], b[4]):
            continue
        left, right = cached[a], cached[b]
        if (left.sample_id.iloc[0] != right.sample_id.iloc[0]
                or len(left) != len(right) or left.n_customers.iloc[0] != right.n_customers.iloc[0]):
            continue
        shared = metric_names(a[1]) & metric_names(b[1]) & set(points[a].index) & set(points[b].index)
        for metric in sorted(shared):
            low, high, effective = quantiles(right[metric].to_numpy() - left[metric].to_numpy())
            pairs.append(dict(pair_metadata(a, b), metric=metric,
                              value=points[b][metric] - points[a][metric],
                              q_025=low, q_975=high, n_customers=left.n_customers.iloc[0],
                              n_resamples=len(left), n_effective=effective,
                              source_a=left.model_id.iloc[0], source_b=right.model_id.iloc[0]))

    # Preserve explicit temporal comparisons only while both model/data sources
    # are unchanged. Full-split replicates cannot be used for temporal pairing.
    old = read_pairwise(exp.pairwise_path)
    temporal = old[old.phase_a != old.phase_b]
    for row in temporal.to_dict("records"):
        try:
            a = (row["product"], row["label_a"], row["objective_a"], row["algorithm_a"])
            b = (row["product"], row["label_b"], row["objective_b"], row["algorithm_b"])
            _, source_a = source_ids(exp, a, row["phase_a"], saved_params[a])
            _, source_b = source_ids(exp, b, row["phase_b"], saved_params[b])
        except (KeyError, FileNotFoundError):
            continue
        if source_a == row["source_a"] and source_b == row["source_b"]:
            pairs.append(row)

    pairwise = pd.DataFrame(pairs, columns=PAIR_FIELDS)
    if exp.metrics_path.is_file() or not metrics.empty:
        save_metrics(exp.metrics_path, metrics)
    save_pairwise(exp.pairwise_path, pairwise)
    return {"metrics": read_metrics(exp.metrics_path), "pairwise": read_pairwise(exp.pairwise_path)}
