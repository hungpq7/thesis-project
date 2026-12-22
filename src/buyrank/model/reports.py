"""One long-form metrics table per product."""
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from ..data.storage import TOP_K_PERCENTAGES

METRIC_FIELDS = ["product", "label", "objective", "algorithm", "phase", "metric", "value"]
GROUP_FIELDS = METRIC_FIELDS[:5]


def read_metrics(path):
    if not path.is_file():
        return pd.DataFrame(columns=METRIC_FIELDS)
    frame = pd.read_csv(path)
    if list(frame.columns) != METRIC_FIELDS:
        raise ValueError(f"Invalid metrics schema: {path}")
    return frame


def complete_report_keys(frame):
    common = {f"{metric}_{k:02d}" for metric in ("tp", "recall", "precision")
              for k in TOP_K_PERCENTAGES}
    complete = set()
    for key, group in frame.groupby(GROUP_FIELDS, sort=False):
        extra = {"roc_auc", "average_precision"} if key[1] == "binary" else {"r2", "rmse"}
        metrics = set(group.metric)
        if (common | extra) <= metrics and not group.metric.duplicated().any():
            complete.add(key)
    return complete


def _without_groups(frame, keys):
    if frame.empty:
        return frame
    keys = set(keys)
    keep = [key not in keys for key in frame[GROUP_FIELDS].itertuples(index=False, name=None)]
    return frame.loc[keep]


def _save_metrics(path, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = frame.assign(_phase_order=frame.phase.map({"valid": 0, "test": 1})).sort_values(
        ["algorithm", "label", "objective", "product", "_phase_order", "metric"]
    )[METRIC_FIELDS]
    with NamedTemporaryFile(mode="w", newline="", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            ordered.to_csv(stream, index=False)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def upsert_metrics(path, rows):
    """Replace candidate/phase groups, preserving unrelated metrics."""
    incoming = pd.DataFrame(rows, columns=METRIC_FIELDS)
    if incoming.empty:
        return incoming
    if incoming.duplicated(METRIC_FIELDS[:-1]).any():
        raise ValueError("Duplicate candidate/phase/metric in evaluation results")
    existing = _without_groups(read_metrics(path), incoming[GROUP_FIELDS].itertuples(index=False, name=None))
    merged = incoming if existing.empty else pd.concat([existing, incoming], ignore_index=True)
    _save_metrics(path, merged)
    return incoming


def invalidate_metrics(path, keys):
    if path.is_file():
        frame = read_metrics(path)
        remaining = _without_groups(frame, keys)
        if len(remaining) != len(frame):
            _save_metrics(path, remaining)
