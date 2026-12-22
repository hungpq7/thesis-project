import numpy as np
from buyrank.model.metrics import rank_scores, recall_at_k

def test_recall():
    assert recall_at_k([1, 0, 1, 0], [0.8, 0.1, 0.9, 0.2], .5) == 1
    assert recall_at_k([0, 0], [1, 2], .5) == 0


def test_long_report_metrics_follow_fit_label():
    import pandas as pd
    from buyrank.model.metrics import evaluate_predictions

    frame = pd.DataFrame({"lb_binary": [0] * 18 + [1, 1], "lb_count": [0] * 18 + [2, 3]})
    predictions = frame["lb_count"].to_numpy()
    binary = evaluate_predictions(frame, predictions, "binary")
    assert binary["tp_05"] == 1
    assert binary["tp_20"] == 2
    assert binary["recall_05"] == 0.5
    assert binary["precision_20"] == 0.5
    assert binary["roc_auc"] == binary["average_precision"] == 1
    count = evaluate_predictions(frame, predictions, "count")
    assert count["r2"] == 1 and count["rmse"] == 0
    assert "roc_auc" not in count and "r2" not in binary
    labels = {col: frame[col].to_numpy() for col in frame}
    assert evaluate_predictions(labels, predictions, "binary") == binary
    assert evaluate_predictions(labels, predictions, "count") == count


def test_rank_scores_randomizes_all_ties_reproducibly():
    scores = np.repeat([1., 3., 2.], 20)
    order = rank_scores(scores)
    np.testing.assert_array_equal(order, rank_scores(scores))
    np.testing.assert_array_equal(np.sort(order), np.arange(len(scores)))
    np.testing.assert_array_equal(scores[order], np.repeat([3., 2., 1.], 20))
    for group in (order[:20], order[20:40], order[40:]):
        assert not np.array_equal(group, np.sort(group))
    assert not np.array_equal(order, rank_scores(scores, seed=43))
    labels = np.arange(len(scores)) % 2
    for k in (.05, .1, .2, .5):
        assert recall_at_k(labels, scores, k) == labels[order[:int(len(scores)*k)]].sum() / labels.sum()


def test_custom_seed_shared_by_metrics_and_bootstrap():
    from buyrank.model.metrics import evaluate_predictions
    from buyrank.model.bootstrap import paired_bootstrap_recall
    scores = np.ones(100)
    labels = np.arange(100) % 2
    seed = 17
    order = rank_scores(scores, seed=seed)
    metrics = evaluate_predictions({"lb_binary": labels}, scores, "binary", random_state=seed)
    result = paired_bootstrap_recall(labels, scores, labels, scores, n_resamples=10, random_state=seed)
    for row in result.itertuples():
        k = row.top_k_percent
        expected = labels[order[:k]].sum() / labels.sum()
        assert metrics[f"recall_{k:02d}"] == row.recall_a == expected
        assert recall_at_k(labels, scores, k / 100, random_state=seed) == expected
