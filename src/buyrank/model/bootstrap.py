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
