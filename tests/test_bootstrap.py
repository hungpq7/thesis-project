import numpy as np
import pandas as pd
import pytest

from buyrank import ExperimentConfig
from buyrank.data.storage import save_dataset
from buyrank.model import Experiment, paired_bootstrap_recall
from buyrank.model.bootstrap import _ranked_positives, _weighted_recall
from buyrank.model.metrics import rank_scores, recall_at_k
from buyrank.model.params import save_params


def test_weighted_top_k_matches_explicit_repeated_rows_at_ties():
    labels = np.array([0, 1, 0, 1, 1])
    scores = np.array([2., 2., 1., 0., 0.])
    weights = np.array([3, 2, 0, 1, 3])
    order, positives = _ranked_positives(labels, scores)
    repeated = np.repeat(labels[order], weights[order])
    cutoffs = [1, 4, 8, 9]
    expected = [repeated[:k].sum() / repeated.sum() for k in cutoffs]
    np.testing.assert_allclose(_weighted_recall(weights, order, positives, cutoffs), expected)


def test_paired_bootstrap_reproducible_and_point_estimate():
    y = np.array([0, 1, 0, 0, 1] * 20)
    a = np.arange(len(y), dtype=float)
    b = y.astype(float) + a / 1000
    first = paired_bootstrap_recall(y, a, y, b, n_resamples=100, random_state=7)
    second = paired_bootstrap_recall(y, a, y, b, n_resamples=100, random_state=7)
    pd.testing.assert_frame_equal(first, second)
    for row in first.itertuples():
        k = row.top_k_percent / 100
        assert row.recall_a == recall_at_k(y, a, k, random_state=7)
        assert row.recall_b == recall_at_k(y, b, k, random_state=7)
        assert row.delta == pytest.approx(row.recall_b - row.recall_a)
        assert row.ci_low <= row.ci_high
    identical = paired_bootstrap_recall(y, a, y, a, n_resamples=50)
    assert (identical[["delta", "ci_low", "ci_high"]] == 0).all().all()


def test_bootstrap_omits_undefined_replicates_and_requires_positives():
    y = np.array([1, 0])
    result = paired_bootstrap_recall(y, y, y, y, n_resamples=100, random_state=42)
    assert 0 < result.n_effective.iloc[0] < 100
    with pytest.raises(ValueError, match="positives"):
        paired_bootstrap_recall([0, 0], y, y, y)


def test_bootstrap_eval_uses_saved_models_and_matches_temporal_customers(tmp_path, monkeypatch):
    exp = Experiment(ExperimentConfig(), tmp_path)
    a = dict(algorithm="linear", objective="mse", label="count")
    b = dict(algorithm="linear", objective="mse", label="binary")
    key_a = (258, "count", "mse", "linear")
    key_b = (258, "binary", "mse", "linear")
    train = pd.DataFrame({"ft_a": [0, 1, 2, 3, 4], "lb_binary": [0, 1, 0, 1, 1],
                          "lb_count": [0, 3, 0, 2, 4]}, index=pd.Index([1, 2, 3, 4, 5], name="client_id"))
    valid = train.loc[[5, 1, 3, 2]]
    test = train.loc[[2, 3, 5, 4]].copy()
    test.loc[3, ["lb_binary", "lb_count"]] = [1, 2]
    save_dataset(exp.processed_dir, {"train": train, "valid": valid, "test": test}, [])
    save_params(exp.params_path, {key_a: {"lambda_l2": 1.0}, key_b: {"lambda_l2": 1.0}})
    exp.refit(candidate="all")

    def no_fit(*args, **kwargs):
        pytest.fail("Bootstrap must not refit")
    monkeypatch.setattr(exp, "refit", no_fit)
    original_read = pd.read_parquet
    with monkeypatch.context() as patch:
        patch.setattr(pd, "read_parquet", lambda *args, **kwargs: pytest.fail("CSR same-split bootstrap must not read Parquet"))
        same = exp.bootstrap_eval(a, b, n_resamples=30)
        assert same.n_customers.tolist() == [4] * 3

    read_columns = []
    def read_index(*args, **kwargs):
        read_columns.append(kwargs.get("columns"))
        return original_read(*args, **kwargs)
    monkeypatch.setattr(pd, "read_parquet", read_index)
    temporal = exp.bootstrap_eval(a, split="valid", split_b="test", n_resamples=30)
    assert temporal.n_customers.tolist() == [3] * 3
    assert temporal.n_positive_a.tolist() == [2] * 3
    assert temporal.n_positive_b.tolist() == [3] * 3
    assert read_columns == [["lb_binary"], ["lb_binary"]]
    assert not exp.dataset
    assert len(list((exp.report_dir / "bootstrap").glob("*.csv"))) == 2


def test_paired_interval_matches_explicit_resamples():
    a = np.array([0, 1, 0, 1, 1, 0, 1, 0, 0, 0])
    b = np.array([1, 1, 0, 0, 0, 1, 0, 1, 0, 0])
    sa = np.array([2., 2., 1., 0., 3., 4., 2., 2., 0., 0.])
    sb = np.array([3., 0., 1., 1., 2., 2., 2., 4., 1., 0.])
    order_a, order_b = rank_scores(sa, seed=3), rank_scores(sb, seed=3)
    rng = np.random.default_rng(3)
    deltas = []
    for _ in range(100):
        weights = np.bincount(rng.integers(len(a), size=len(a)), minlength=len(a))
        ya = np.repeat(a[order_a], weights[order_a])
        yb = np.repeat(b[order_b], weights[order_b])
        if ya.sum() and yb.sum():
            deltas.append([yb[:k].sum() / yb.sum() - ya[:k].sum() / ya.sum()
                           for k in (1, 1, 2)])
    result = paired_bootstrap_recall(a, sa, b, sb, n_resamples=100, random_state=3)
    expected = np.quantile(deltas, [.025, .975], axis=0)
    np.testing.assert_allclose(result.ci_low, expected[0])
    np.testing.assert_allclose(result.ci_high, expected[1])
    assert result.n_effective.iloc[0] == len(deltas)
