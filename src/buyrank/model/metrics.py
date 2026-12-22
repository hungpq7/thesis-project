import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, r2_score, roc_auc_score, root_mean_squared_error

from ..config import DEFAULT_RANDOM_STATE
from ..data.storage import TOP_K_PERCENTAGES, top_k_size

def rank_scores(scores, seed=DEFAULT_RANDOM_STATE):
    """Rank descending, breaking all exact score ties by seeded random priority."""
    scores = np.asarray(scores, dtype=float)
    tie_breaker = np.random.default_rng(seed).permutation(len(scores))
    return np.lexsort((tie_breaker, -scores))


def recall_at_k(y_true, y_pred, top_k=0.2, *, random_state=DEFAULT_RANDOM_STATE):
    y_true = np.asarray(y_true)
    n = top_k_size(len(y_true), top_k)
    top_idx = rank_scores(y_pred, seed=random_state)[:n]
    return y_true[top_idx].sum() / y_true.sum() if y_true.sum() else 0.0

def compare_recall(thresholds, df_pred_result, true_col='clf_label', pred_cols=None, *, random_state=DEFAULT_RANDOM_STATE):
    """
    Computes Recall at given top_k thresholds for each model listed in pred_cols.
    """
    metrics_data = []
    for key in pred_cols:
        row_metrics = {'Candidate': key}
        for k_ratio in thresholds:
            score = recall_at_k(
                y_true=df_pred_result[true_col],
                y_pred=df_pred_result[key],
                top_k=k_ratio, random_state=random_state
            )
            column_name = f"Recall@{int(k_ratio * 100)}%"
            row_metrics[column_name] = score
        metrics_data.append(row_metrics)

    df_metrics_comparison = pd.DataFrame(metrics_data).set_index('Candidate')
    return df_metrics_comparison


def evaluate_predictions(frame, predictions, label, *, random_state=DEFAULT_RANDOM_STATE):
    """Compute metrics from a DataFrame or mapping of label arrays."""
    binary = np.asarray(frame["lb_binary"])
    predictions = np.asarray(predictions)
    ranking = rank_scores(predictions, seed=random_state)
    n_positive = binary.sum()
    metrics = {}
    for k in TOP_K_PERCENTAGES:
        n_selected = top_k_size(len(binary), k / 100)
        tp = int(binary[ranking[:n_selected]].sum())
        metrics[f"tp_{k:02d}"] = tp
        metrics[f"recall_{k:02d}"] = tp / n_positive if n_positive else 0.0
        metrics[f"precision_{k:02d}"] = tp / n_selected if n_selected else 0.0

    if label == "count":
        count = np.asarray(frame["lb_count"])
        metrics["r2"] = r2_score(count, predictions) if len(count) > 1 else np.nan
        metrics["rmse"] = root_mean_squared_error(count, predictions) if len(count) else np.nan
    else:
        metrics["roc_auc"] = roc_auc_score(binary, predictions) if 0 < n_positive < len(binary) else np.nan
        metrics["average_precision"] = average_precision_score(binary, predictions) if len(binary) else np.nan
    return metrics
