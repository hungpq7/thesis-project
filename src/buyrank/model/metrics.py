import numpy as np
import pandas as pd
# @title `compare_recall`

def recall_at_k(y_true, y_pred, top_k=0.2):
    y_true = np.asarray(y_true)
    n = max(1, int(len(y_true) * top_k))
    top_idx = np.argsort(-np.asarray(y_pred))[:n]
    return y_true[top_idx].sum() / y_true.sum() if y_true.sum() else 0.0

def compare_recall(thresholds, df_pred_result, true_col='clf_label', pred_cols=None):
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
                top_k=k_ratio
            )
            column_name = f"Recall@{int(k_ratio * 100)}%"
            row_metrics[column_name] = score
        metrics_data.append(row_metrics)

    df_metrics_comparison = pd.DataFrame(metrics_data).set_index('Candidate')
    return df_metrics_comparison
