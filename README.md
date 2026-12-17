# buyrank

Thesis research implementation for ranking customers by target category purchase interest.

## Colab

Copy the following cells into your Colab notebook.

### Setup

```python
%pip install "buyrank[viz] @ git+https://github.com/hungpq7/thesis-project.git"
```

```python
from pathlib import Path
from google.colab import drive
from buyrank import ExperimentConfig
from buyrank.model import Experiment

drive.mount("/content/drive")
config = ExperimentConfig(product=258)
project_root = Path("/content/drive/MyDrive") / input("Project folder or absolute path: ").strip()
exp = Experiment(config, project_root)
```

### Prepare data once

For this project, enter `ThesisProject` at the prompt. Place the raw Parquet files in `raw_data/` relative to `project_root`. Run this cell on the first use of a category and whenever the raw data, cutoffs, feature or label windows, or affinity settings change.

```python
exp.prepare_data()
```

This writes `df_train.parquet`, `df_valid.parquet`, `df_test.parquet`, and `feature_cats.json` to `preprocessed/<product>/` under `project_root`. Rebuild files produced under the previous affinity policy.

### Tune and save parameters

```python
selection = dict(algorithm="lightgbm", objective="poisson", label="count")
best_params = exp.run(**selection)
```

`run()` loads the prepared splits and tunes the selected configurations. It returns the parameter set and updates one shared `model/best_params.csv` file with the columns `product,label,objective,algorithm,param_name,param_value`. Each tuning run replaces the parameter set for its selected combinations. Other combinations stay in the file. `param_value` uses JSON encoding to preserve its type. This includes tuning fits. Call `evaluate()` separately to run the final refits and score the splits. If prepared data is missing, run `exp.prepare_data()` first.

### Evaluate from saved parameters

```python
display(exp.evaluate("valid", **selection))
display(exp.evaluate("test", **selection))
```

Reuse the same selection after setup in a new session to load the same bundle. On first evaluation, validation fits on train and test fits on validation. Each fitted ranker is saved under `model/<product>/<ALGORITHM>/<OBJECTIVE>/<label>/<split>/ranker.joblib`. Later evaluations load the saved ranker if parameters, feature columns, and the training Parquet modification time match. Use `exp.evaluate("test", **selection, refit=True)` to force a new fit and overwrite that split’s saved ranker. Only load Joblib artifacts you trust. Recall always uses `lb_binary`. An explicit `label` chooses the fitting target. Logistic requires binary labels. MSE and Poisson accept either binary or count labels. If omitted, Logistic uses binary and MSE and Poisson use count.

Filtered runs save Recall reports under `model/<product>/runs/<algorithm>-<objective>[-<label>]/` relative to `project_root`. An unfiltered run uses `model/<product>/`.

Each Linear configuration uses 10 trials, including 5 TPE startup trials. Each LightGBM configuration uses 30 trials, including 10 startup trials. Tuning uses validation Recall@20%. The default six affinity periods use target windows ending before the training cutoff.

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
