import numpy as np
from buyrank.model.metrics import recall_at_k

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
