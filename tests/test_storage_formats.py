import json
import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from buyrank.data.storage import save_dataset, load_dataset


def test_save_tabular_and_model_input(tmp_path):
    frame = pd.DataFrame(
        {"ft_b": [0, 2], "ft_a": [3, 0], "lb_binary": [0, 1], "lb_count": [0, 4]},
        index=pd.Index([101, 102], name="client_id"),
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
            np.testing.assert_array_equal(y["client_id"], frame.index)
            for col in ("lb_binary", "lb_count"):
                np.testing.assert_array_equal(y[col], frame[col])
    assert (tmp_path / "split_summary.csv").is_file()
