import json
import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from buyrank.data.storage import save_dataset, load_dataset, load_model_inputs


def test_save_tabular_and_model_input(tmp_path):
    frame = pd.DataFrame(
        {"ft_b": [0, 2], "ft_a": [3, 0], "lb_binary": [0, 1], "lb_count": [0, 4]},
        index=pd.Index([102, 101], name="client_id"),
    )
    dataset = {split: frame for split in ("train", "valid", "test")}
    save_dataset(tmp_path, dataset, [258])
    assert json.loads((tmp_path / "feature_names.json").read_text()) == ["ft_b", "ft_a"]
    loaded, categories = load_dataset(tmp_path)
    assert categories == [258]
    for split in dataset:
        pd.testing.assert_frame_equal(loaded[split], frame)
        X = load_npz(tmp_path / "model_input" / f"X_{split}.npz")
        assert X.format == "csr"
        np.testing.assert_array_equal(X.toarray(), frame[["ft_b", "ft_a"]].to_numpy())
        with np.load(tmp_path / "model_input" / f"y_{split}.npz") as y:
            assert set(y.files) == {"lb_binary", "lb_count"}
            for col in ("lb_binary", "lb_count"):
                np.testing.assert_array_equal(y[col], frame[col])
    assert (tmp_path / "split_summary.csv").is_file()

    # Older NPZ files may still contain client IDs; the model loader ignores them.
    np.savez_compressed(
        tmp_path / "model_input" / "y_train.npz",
        client_id=frame.index.to_numpy(),
        lb_binary=frame["lb_binary"].to_numpy(),
        lb_count=frame["lb_count"].to_numpy(),
    )
    inputs, features = load_model_inputs(tmp_path)
    assert features == ["ft_b", "ft_a"]
    for split, (X, labels) in inputs.items():
        np.testing.assert_array_equal(X.toarray(), frame[features].to_numpy())
        assert set(labels) == {"lb_binary", "lb_count"}
        for col in labels:
            np.testing.assert_array_equal(labels[col], frame[col].to_numpy())
