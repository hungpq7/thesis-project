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
        assert exp.bootstrap_eval(a, b, n_resamples=30) is None
        same = pd.read_csv(exp.pairwise_path)
        assert same.n_customers.tolist() == [4] * 9
        assert set(same.label_a) == {"binary"} and set(same.label_b) == {"count"}

    read_columns = []
    def read_index(*args, **kwargs):
        read_columns.append(kwargs.get("columns"))
        return original_read(*args, **kwargs)
    monkeypatch.setattr(pd, "read_parquet", read_index)
    assert exp.bootstrap_eval(a, split="valid", split_b="test", n_resamples=30) is None
    temporal = pd.read_csv(exp.pairwise_path).query("phase_a != phase_b")
    assert temporal.n_customers.tolist() == [3] * 3
    assert read_columns == [["lb_binary"], ["lb_binary"]]
    assert not exp.dataset
    assert len(list((exp.report_dir / "replicates").glob("*.csv"))) == 2
    pairwise = pd.read_csv(exp.pairwise_path)
    assert len(pairwise) == 12
    assert (pairwise.phase_a != pairwise.phase_b).sum() == 3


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


@pytest.mark.parametrize("label", ["binary", "count"])
def test_metric_replicates_match_explicit_repeated_rows(label):
    from buyrank.model.bootstrap import bootstrap_metric_replicates
    from sklearn.metrics import average_precision_score, roc_auc_score, r2_score, root_mean_squared_error

    binary = np.array([0, 1, 0, 1, 0, 0, 1, 0, 1, 0])
    count = binary * np.arange(1, len(binary) + 1)
    scores = np.array([2., 2., 1., 0., 3., 4., 2., 2., 0., 0.])
    n, seed = len(binary), 7
    order = rank_scores(scores, seed=seed)
    rng = np.random.default_rng(seed)
    result = bootstrap_metric_replicates({"lb_binary": binary, "lb_count": count},
                                         scores, label, n_resamples=100, random_state=seed)
    assert result.replicate.tolist() == list(range(100))
    for row in result.itertuples():
        weights = np.bincount(rng.integers(n, size=n), minlength=n)
        indices = np.repeat(order, weights[order])
        y, p = binary[indices], scores[indices]
        for k, selected in ((5, 1), (10, 1), (20, 2)):
            tp = y[:selected].sum()
            assert getattr(row, f"tp_{k:02d}") == tp
            assert getattr(row, f"precision_{k:02d}") == tp / selected
            np.testing.assert_allclose(getattr(row, f"recall_{k:02d}"), tp / y.sum() if y.sum() else np.nan)
        if label == "binary":
            expected_auc = roc_auc_score(y, p) if 0 < y.sum() < n else np.nan
            expected_ap = average_precision_score(y, p) if y.sum() else 0
            np.testing.assert_allclose(row.roc_auc, expected_auc)
            np.testing.assert_allclose(row.average_precision, expected_ap)
        else:
            np.testing.assert_allclose(row.r2, r2_score(count[indices], p))
            np.testing.assert_allclose(row.rmse, root_mean_squared_error(count[indices], p))


def test_replicate_ids_preserved_when_recall_undefined():
    from buyrank.model.bootstrap import bootstrap_metric_replicates
    samples = bootstrap_metric_replicates({"lb_binary": [1, 0]}, [0, 0],
                                          "binary", n_resamples=100)
    assert samples.replicate.tolist() == list(range(100))
    missing = samples.recall_05.isna()
    assert 0 < missing.sum() < 100
    assert (samples.loc[missing, ["tp_05", "precision_05", "average_precision"]] == 0).all().all()
    assert samples.loc[missing, "roc_auc"].isna().all()


def test_aggregate_bootstrap_reuses_saved_samples_and_invalidates_refitted_models(tmp_path, monkeypatch):
    from buyrank.model.reports import POINT_FIELDS, METRIC_FIELDS

    exp = Experiment(ExperimentConfig(random_state=19), tmp_path)
    frame = pd.DataFrame({"ft_a": range(20), "lb_binary": [0, 1] * 10, "lb_count": [0, 2] * 10})
    save_dataset(exp.processed_dir, {phase: frame for phase in ("train", "valid", "test")}, [])
    a = (258, "binary", "mse", "linear")
    b = (258, "count", "mse", "linear")
    save_params(exp.params_path, {key: {"lambda_l2": 1.0} for key in (a, b)})
    exp.refit(candidate="all")
    exp.evaluate(candidate="all")
    # Old schema still works and can be upgraded by evaluating/bootstrapping.
    metrics = pd.read_csv(exp.metrics_path)
    assert metrics.columns.tolist() == METRIC_FIELDS
    assert metrics[["q_025", "q_975"]].isna().all().all()
    metrics[POINT_FIELDS].to_csv(exp.metrics_path, index=False)

    exp.bootstrap_eval(split="test",
                       algorithm="linear", objective="mse", label="binary", n_resamples=30)
    first_path = exp.report_dir / "replicates" / "linear_binary_mse_test.csv"
    first_version = first_path.stat().st_mtime_ns
    assert pd.read_csv(exp.pairwise_path).empty
    exp.bootstrap_eval(split="test", algorithm="linear", objective="mse", label="count", n_resamples=30)
    assert first_path.stat().st_mtime_ns == first_version
    second_path = exp.report_dir / "replicates" / "linear_count_mse_test.csv"
    first, second = (pd.read_csv(path, float_precision="round_trip") for path in (first_path, second_path))
    assert first.sample_id.equals(second.sample_id)

    def no_predict(*args, **kwargs):
        pytest.fail("Aggregation and candidate=new must reuse matching replicates")
    with monkeypatch.context() as patch:
        patch.setattr(exp, "_ranker_predictions", no_predict)
        result = exp.aggregate_bootstrap()
        exp.bootstrap_eval(split="test", n_resamples=30)
    metrics, pairwise = result["metrics"], result["pairwise"]
    assert len(metrics) == 44
    assert metrics.loc[metrics.phase == "valid", ["q_025", "q_975"]].isna().all().all()
    assert len(pairwise) == 9
    assert set(pairwise.phase_a) == set(pairwise.phase_b) == {"test"}
    for row in pairwise.itertuples():
        expected = np.quantile(second[row.metric] - first[row.metric], [0.025, 0.975])
        np.testing.assert_allclose([row.q_025, row.q_975], expected)
    for row in metrics.query("phase == 'test'").itertuples():
        sample = first if row.label == "binary" else second
        np.testing.assert_allclose([row.q_025, row.q_975],
                                   np.quantile(sample[row.metric].dropna(), [0.025, 0.975]))
    # Re-evaluating unchanged models keeps their CIs.
    exp.evaluate(candidate="all")
    refreshed = pd.read_csv(exp.metrics_path)
    pd.testing.assert_frame_equal(metrics, refreshed, check_exact=False)

    # Incompatible repeat counts are never paired.
    exp.bootstrap_eval(split="test", algorithm="linear", objective="mse", label="count", n_resamples=20)
    assert pd.read_csv(exp.pairwise_path).empty
    exp.bootstrap_eval(candidate="new", split="test", n_resamples=30)
    assert len(pd.read_csv(exp.pairwise_path)) == 9

    exp.refit("test", algorithm="linear", objective="mse", label="binary")
    assert not first_path.exists()
    assert second_path.is_file()
    assert pd.read_csv(exp.pairwise_path).empty
    assert len(pd.read_csv(exp.metrics_path)) == 33


def test_batch_bootstrap_all_pairs_include_label_specific_metrics(tmp_path):
    exp = Experiment(ExperimentConfig(), tmp_path)
    frame = pd.DataFrame({"ft_a": range(12), "lb_binary": [0, 1] * 6, "lb_count": [0, 2] * 6})
    save_dataset(exp.processed_dir, {phase: frame for phase in ("train", "valid", "test")}, [])
    keys = [(258, "binary", "mse", "linear"), (258, "binary", "logistic", "linear"),
            (258, "count", "mse", "linear")]
    save_params(exp.params_path, {key: {"lambda_l2": 1.0} for key in keys})
    exp.refit(candidate="all")
    assert exp.bootstrap_eval(n_resamples=10) is None
    pairs = pd.read_csv(exp.pairwise_path)
    assert len(list((exp.report_dir / "replicates").glob("*.csv"))) == 6
    assert len(pd.read_csv(exp.metrics_path)) == 66
    assert len(pairs) == 2 * (11 + 9 + 9)
    assert set(pairs.phase_a) == {"valid", "test"}
    assert (pairs.phase_a == pairs.phase_b).all()
    assert set(pairs.query("label_a == label_b").metric) >= {"roc_auc", "average_precision"}
    assert not pairs.duplicated(["phase_a", "label_a", "objective_a", "algorithm_a",
                                 "phase_b", "label_b", "objective_b", "algorithm_b", "metric"]).any()
