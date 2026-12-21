import pandas as pd
from buyrank import ExperimentConfig
from buyrank.model import Experiment
from buyrank.model import experiment as experiment_module


def test_prepare_data_only_saves(tmp_path, monkeypatch):
    exp = Experiment(ExperimentConfig(), tmp_path)
    frame = pd.DataFrame({"ft_a": [0, 1], "lb_binary": [0, 1], "lb_count": [0, 2]})
    dataset = {split: frame for split in ("train", "valid", "test")}
    exp.dataset = dataset
    exp._data_versions = {"train": 1}
    class Connection:
        def close(self):
            pass
    monkeypatch.setattr(experiment_module, "connect", lambda _: Connection())
    monkeypatch.setattr(experiment_module, "select_feature_categories", lambda *args: [258])
    monkeypatch.setattr(experiment_module, "build_splits", lambda *args: dataset)
    assert exp.prepare_data() is None
    assert exp.dataset == {}
    assert exp._data_versions == {}
    assert (exp.processed_dir / "model_input" / "X_train.npz").is_file()
    assert (exp.processed_dir / "tabular" / "df_train.parquet").is_file()
