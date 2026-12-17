import csv

from buyrank.model.params import load_params, save_params


def test_csv_has_one_parameter_set_per_configuration(tmp_path):
    path = tmp_path / "model" / "best_params.csv"
    binary = (258, "binary", "mse", "linear")
    count = (258, "count", "mse", "linear")
    other_product = (259, "count", "mse", "linear")
    save_params(path, {binary: {"alpha": 1, "unused": 0}, count: {"alpha": 2.5}})
    save_params(path, {binary: {"alpha": 3}, other_product: {"alpha": 4}})

    assert load_params(path) == {
        binary: {"alpha": 3}, count: {"alpha": 2.5}, other_product: {"alpha": 4},
    }
    with path.open() as stream:
        assert next(csv.reader(stream)) == [
            "product", "label", "objective", "algorithm", "param_name", "param_value",
        ]
