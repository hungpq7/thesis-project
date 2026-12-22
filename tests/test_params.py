import csv

from buyrank.model.params import load_params, save_params


def test_csv_has_one_parameter_set_per_configuration(tmp_path):
    path = tmp_path / "model" / "best_params.csv"
    binary = (258, "binary", "mse", "linear")
    count = (258, "count", "mse", "linear")
    other_product = (259, "count", "mse", "linear")
    save_params(path, {binary: {"alpha": 1, "unused": 0}, count: {"alpha": 2.5}}, {binary: 1.0, count: 2.5})
    save_params(path, {binary: {"alpha": 3}, other_product: {"alpha": 4}}, {binary: 3.0})

    assert load_params(path) == {
        binary: {"alpha": 3}, count: {"alpha": 2.5}, other_product: {"alpha": 4},
    }
    with path.open() as stream:
        assert next(csv.reader(stream)) == [
            "product", "algorithm", "label", "objective", "param_name", "param_value", "seconds",
        ]
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert [row["seconds"] for row in rows] == ["3.0", "2.5", ""]


def test_csv_order_after_adding_candidates_to_legacy_file(tmp_path):
    path = tmp_path / "best_params.csv"
    path.write_text(
        "product,label,objective,algorithm,param_name,param_value,seconds\n"
        "258,count,poisson,linear,alpha,2.5,3.0\n"
        "258,binary,mse,linear,alpha,1,2.0\n"
    )
    new = {
        (259, "count", "mse", "lightgbm"): {"max_depth": 3},
        (258, "binary", "logistic", "lightgbm"): {"max_depth": 2},
        (258, "binary", "logistic", "linear"): {"lambda_l2": 4},
        (258, "count", "mse", "linear"): {"lambda_l2": 5},
    }
    save_params(path, new)
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert [(r["algorithm"], r["label"], r["objective"]) for r in rows] == [
        ("lightgbm", "binary", "logistic"),
        ("lightgbm", "count", "mse"),
        ("linear", "binary", "logistic"),
        ("linear", "binary", "mse"),
        ("linear", "count", "mse"),
        ("linear", "count", "poisson"),
    ]
    assert load_params(path) == {
        (258, "count", "poisson", "linear"): {"alpha": 2.5},
        (258, "binary", "mse", "linear"): {"alpha": 1},
        **new,
    }
