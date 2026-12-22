"""Paired customer bootstrap for differences in top-K recall."""
import numpy as np
import pandas as pd

from ..config import DEFAULT_RANDOM_STATE
from ..data.storage import TOP_K_PERCENTAGES, top_k_size
from .metrics import rank_scores


def _ranked_positives(labels, scores, random_state=DEFAULT_RANDOM_STATE):
    # Keep the same ranking/tie order as evaluate_predictions.
    order = rank_scores(scores, seed=random_state)
    positive_ranks = np.flatnonzero(labels[order])
    return order, positive_ranks


def _weighted_recall(weights, ranking, positive_ranks, cutoffs):
    """Recall when each original customer is repeated weights[i] times.

    A repeated customer at the top-K boundary contributes only the number of
    copies still inside the budget. Ties keep the original ranking priority.
    """
    ranked_weights = weights[ranking]
    positive_weights = ranked_weights[positive_ranks]
    n_positive = positive_weights.sum()
    if not n_positive:
        return None
    cumulative = np.cumsum(ranked_weights)
    before = cumulative[positive_ranks] - positive_weights
    return np.array([
        np.minimum(positive_weights, np.maximum(k - before, 0)).sum() / n_positive
        for k in cutoffs
    ])


def paired_bootstrap_recall(labels_a, scores_a, labels_b, scores_b, *,
                            n_resamples=2000, confidence=0.95, random_state=DEFAULT_RANDOM_STATE):
    """Percentile CI for Recall(B)-Recall(A), resampling aligned customers.

    Models and scores are fixed; each replicate draws N customers with
    replacement using the same weights for both sides. Only O(N) RAM is used.
    """
    labels_a, scores_a, labels_b, scores_b = map(
        np.asarray, (labels_a, scores_a, labels_b, scores_b)
    )
    n = len(labels_a)
    if n == 0 or any(a.shape != (n,) for a in (labels_a, scores_a, labels_b, scores_b)):
        raise ValueError("Bootstrap requires nonempty aligned one-dimensional arrays")
    if any(not np.isin(y, [0, 1]).all() or not y.any() for y in (labels_a, labels_b)):
        raise ValueError("Both sets of buyer labels must be binary and contain positives")
    if not np.isfinite(scores_a).all() or not np.isfinite(scores_b).all():
        raise ValueError("Bootstrap scores must be finite")
    if not isinstance(n_resamples, (int, np.integer)) or n_resamples < 1:
        raise ValueError("n_resamples must be a positive integer")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")

    rank_a, pos_a = _ranked_positives(labels_a, scores_a, random_state)
    rank_b, pos_b = _ranked_positives(labels_b, scores_b, random_state)
    cutoffs = np.array([top_k_size(n, k / 100) for k in TOP_K_PERCENTAGES])
    # The point estimate matches ordinary evaluation on this cohort.
    recall_a = np.array([np.count_nonzero(pos_a < k) / len(pos_a) for k in cutoffs])
    recall_b = np.array([np.count_nonzero(pos_b < k) / len(pos_b) for k in cutoffs])

    rng = np.random.default_rng(random_state)
    deltas = np.empty((n_resamples, len(cutoffs)), dtype=float)
    effective = 0
    for _ in range(n_resamples):
        weights = np.bincount(rng.integers(n, size=n), minlength=n)
        a = _weighted_recall(weights, rank_a, pos_a, cutoffs)
        b = _weighted_recall(weights, rank_b, pos_b, cutoffs)
        if a is None or b is None:
            # Recall is undefined on a resample with no positive customers.
            continue
        deltas[effective] = b - a
        effective += 1
    if effective == 0:
        raise ValueError("No valid bootstrap replicates with positives in both samples")

    tail = (1 - confidence) / 2
    low, high = np.quantile(deltas[:effective], [tail, 1 - tail], axis=0)
    return pd.DataFrame({
        "top_k_percent": TOP_K_PERCENTAGES,
        "n_customers": n,
        "n_selected": cutoffs,
        "n_positive_a": len(pos_a),
        "n_positive_b": len(pos_b),
        "recall_a": recall_a,
        "recall_b": recall_b,
        "delta": recall_b - recall_a,
        "ci_low": low,
        "ci_high": high,
        "confidence": confidence,
        "n_resamples": n_resamples,
        "n_effective": effective,
        "random_state": random_state,
    })


def bootstrap_metric_replicates(labels, scores, label, *, n_resamples=2000,
                                random_state=DEFAULT_RANDOM_STATE):
    """All evaluation metrics for fixed-size paired customer resamples.

    Sort once; use multiplicities instead of materializing duplicated rows.
    The RNG is restarted for each candidate on the same split, so replicate i
    always draws the same customers. Undefined values retain their replicate ID.
    """
    binary = np.asarray(labels["lb_binary"])
    scores = np.asarray(scores, dtype=np.float64)
    n = len(binary)
    if not n or binary.shape != (n,) or scores.shape != (n,):
        raise ValueError("Bootstrap requires nonempty aligned one-dimensional arrays")
    if not np.isin(binary, [0, 1]).all() or not np.isfinite(scores).all():
        raise ValueError("Bootstrap requires binary labels and finite scores")
    if not isinstance(n_resamples, (int, np.integer)) or n_resamples < 1:
        raise ValueError("n_resamples must be a positive integer")
    if label not in ("binary", "count"):
        raise ValueError("label must be binary or count")

    ranking, positives = _ranked_positives(binary, scores, random_state)
    cutoffs = np.array([top_k_size(n, k / 100) for k in TOP_K_PERCENTAGES])
    names = [f"{metric}_{k:02d}" for metric in ("tp", "recall", "precision")
             for k in TOP_K_PERCENTAGES]
    if label == "binary":
        names += ["roc_auc", "average_precision"]
        # ROC AUC and AP group exact score ties, unlike the top-K selection.
        # Only groups containing buyers can contribute to either metric.
        sorted_scores = scores[ranking]
        group_start = np.searchsorted(-sorted_scores, -sorted_scores[positives], side="left")
        group_end = np.searchsorted(-sorted_scores, -sorted_scores[positives], side="right") - 1
        group_first = np.r_[0, np.flatnonzero(np.diff(group_start)) + 1] if len(positives) else np.array([], dtype=int)
        starts, ends = group_start[group_first], group_end[group_first]
    else:
        names += ["r2", "rmse"]
        count = np.asarray(labels["lb_count"], dtype=np.float64)
        if count.shape != (n,) or not np.isfinite(count).all():
            raise ValueError("Bootstrap requires aligned finite count labels")
        errors2 = (count - scores) ** 2
        # Count outcomes are sparse. Compute variance from nonzero outcomes.
        nonzero = np.flatnonzero(count)
        nonzero_count = count[nonzero]

    values = np.full((n_resamples, len(names)), np.nan)
    rng = np.random.default_rng(random_state)
    for i in range(n_resamples):
        weights = np.bincount(rng.integers(n, size=n), minlength=n)
        ranked_weights = weights[ranking]
        positive_weights = ranked_weights[positives]
        n_positive = positive_weights.sum()
        cumulative = np.cumsum(ranked_weights)
        before = cumulative[positives] - positive_weights
        tp = np.array([np.minimum(positive_weights, np.maximum(k - before, 0)).sum()
                       for k in cutoffs])
        values[i, :3] = tp
        if n_positive:
            values[i, 3:6] = tp / n_positive
        values[i, 6:9] = tp / cutoffs
        if label == "binary":
            if not n_positive:
                values[i, -1] = 0.0
                continue
            group_positive = np.add.reduceat(positive_weights, group_first)
            cumulative_positive = np.cumsum(group_positive)
            total_through = cumulative[ends]
            total_before = np.where(starts == 0, 0, cumulative[starts - 1])
            precision = np.divide(cumulative_positive, total_through,
                                  out=np.zeros_like(cumulative_positive, dtype=float),
                                  where=total_through != 0)
            values[i, -1] = np.sum(group_positive * precision) / n_positive
            n_negative = n - n_positive
            if n_negative:
                group_negative = total_through - total_before - group_positive
                negatives_below = n_negative - (total_through - cumulative_positive)
                values[i, -2] = np.sum(group_positive * (negatives_below + 0.5 * group_negative)) / (n_positive * n_negative)
        else:
            sse = np.sum(weights * errors2)
            values[i, -1] = np.sqrt(sse / n)
            if n > 1:
                # Centered weighted variance avoids cancellation for constant labels.
                nonzero_weights = weights[nonzero]
                mean = np.sum(nonzero_weights * nonzero_count) / n
                sst = np.sum(nonzero_weights * (nonzero_count - mean) ** 2)
                sst += (n - nonzero_weights.sum()) * mean ** 2
                values[i, -2] = 1 - sse / sst if sst > 0 else float(sse == 0)
    return pd.DataFrame(values, columns=names).rename_axis("replicate").reset_index()
