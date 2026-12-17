# buyrank

Thesis research implementation for ranking customers by target category purchase interest.

## Colab

Open the [experiment notebook](examples/experiment.ipynb) or run the following cells.

### Setup

```python
%pip install "buyrank[viz] @ git+https://github.com/hungpq7/thesis-project.git"
```

```python
from google.colab import drive
from buyrank import ExperimentConfig
from buyrank.model import Experiment

drive.mount("/content/drive")
config = ExperimentConfig(target_cat=258)
exp = Experiment(config, "/content/drive/MyDrive/ThesisProject")
```

### Prepare data once

Place the raw Parquet files in `ThesisProject/raw_data/`. Run this cell on the first use of a category and whenever the raw data, cutoffs, feature or label windows, or affinity settings change.

```python
exp.prepare_data()
```

This writes `df_train.parquet`, `df_valid.parquet`, `df_test.parquet`, and `feature_cats.json` to `ThesisProject/preprocessed/<target_cat>/`. Rebuild files produced under the previous affinity policy.

### Run one configuration

After setup, run this cell in any Colab session with the prepared files on Drive. If a split is missing, `run()` raises `FileNotFoundError` with its path. Run `exp.prepare_data()` to create the splits.

```python
results = exp.run(algorithm="lightgbm", loss="poisson", label="count")
display(results["valid"])
display(results["test"])
```

Set `algorithm` to `linear` or `lightgbm`, and `loss` to `logistic`, `mse`, or `poisson`. Change either selection or the tuning budget and reuse the same Parquet files. Omitting either filter runs all compatible options for that dimension. `label` selects the fit target (`binary` → `lb_binary`, `count` → `lb_count`). Logistic requires `binary`. MSE and Poisson allow either target. Without `label`, Logistic fits binary targets and MSE/Poisson fit count targets. Recall always uses `lb_binary`, including during tuning. Older Parquet files are normalized on load.

Models are saved under `ThesisProject/model/<target_cat>/<ALGORITHM>/<OBJECTIVE>/`. Filtered runs write parameters and Recall reports to `ThesisProject/model/<target_cat>/runs/<algorithm>-<loss>/`. An explicit `label` adds a subdirectory to the model path and a suffix to the report directory, so binary and count runs can coexist. Only reload trusted Joblib artifacts.

Each Linear configuration uses 10 trials, including 5 TPE startup trials. Each LightGBM configuration uses 30 trials, including 10 startup trials. Tuning uses validation Recall@20%. Validation evaluation refits on train, and test evaluation refits on validation. The default six affinity periods use target windows ending before the training cutoff.

## Development
```bash
uv sync --extra viz
uv run pytest
```

## Packages
- `buyrank.data`: Parquet, DuckDB, EDA, affinity and temporal features/labels.
- `buyrank.plots`: optional visualization.
- `buyrank.model`: ranker, optimization, recall and experiments.

Results on the complete original dataset have not yet been independently reproduced.
