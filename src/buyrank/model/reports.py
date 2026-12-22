"""Long-form point estimates and confidence intervals per product."""
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from ..data.storage import TOP_K_PERCENTAGES

POINT_FIELDS = ["product", "label", "objective", "algorithm", "phase", "metric", "value"]
CI_FIELDS = ["q_025", "q_975"]
METRIC_FIELDS = POINT_FIELDS + CI_FIELDS
GROUP_FIELDS = POINT_FIELDS[:5]


def read_metrics(path):
    if not path.is_file():
        return pd.DataFrame(columns=METRIC_FIELDS)
    frame = pd.read_csv(path, float_precision="round_trip")
    if list(frame.columns) not in (POINT_FIELDS, METRIC_FIELDS):
        raise ValueError(f"Invalid metrics schema: {path}")
    # Older long-form reports retain their point estimates and get empty CIs.
    return frame.reindex(columns=METRIC_FIELDS)


def metric_names(label):
    common = {f"{metric}_{k:02d}" for metric in ("tp", "recall", "precision")
              for k in TOP_K_PERCENTAGES}
    return common | ({"roc_auc", "average_precision"} if label == "binary" else {"r2", "rmse"})


def complete_report_keys(frame):
    complete = set()
    for key, group in frame.groupby(GROUP_FIELDS, sort=False):
        if metric_names(key[1]) <= set(group.metric) and not group.metric.duplicated().any():
            complete.add(key)
    return complete


def _without_groups(frame, keys):
    if frame.empty:
        return frame
    keys = set(keys)
    keep = [key not in keys for key in frame[GROUP_FIELDS].itertuples(index=False, name=None)]
    return frame.loc[keep]


def write_csv(path, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", newline="", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            frame.to_csv(stream, index=False)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def save_metrics(path, frame):
    ordered = frame.assign(_phase_order=frame.phase.map({"valid": 0, "test": 1})).sort_values(
        ["algorithm", "label", "objective", "product", "_phase_order", "metric"]
    )[METRIC_FIELDS]
    write_csv(path, ordered)


def upsert_metrics(path, rows):
    """Replace candidate/phase groups, preserving unrelated metrics."""
    incoming = (rows.reindex(columns=METRIC_FIELDS) if isinstance(rows, pd.DataFrame)
                else pd.DataFrame(rows, columns=POINT_FIELDS).reindex(columns=METRIC_FIELDS))
    if incoming.empty:
        return incoming
    if incoming.duplicated(POINT_FIELDS[:-1]).any():
        raise ValueError("Duplicate candidate/phase/metric in evaluation results")
    existing = _without_groups(read_metrics(path), incoming[GROUP_FIELDS].itertuples(index=False, name=None))
    merged = incoming if existing.empty else pd.concat([existing, incoming], ignore_index=True)
    save_metrics(path, merged)
    return incoming


def invalidate_metrics(path, keys):
    if path.is_file():
        frame = read_metrics(path)
        remaining = _without_groups(frame, keys)
        if len(remaining) != len(frame):
            save_metrics(path, remaining)
