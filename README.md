# buyrank

Customer purchase interest ranking for thesis research.

- `main`: stable code.
- `develop`: experiments and new features.

## Colab

### 1. Install

Choose one branch.

**main**

```python
%pip install "buyrank[viz] @ git+https://github.com/hungpq7/thesis-project.git@main"
```

**develop**

```python
%pip install "buyrank[viz] @ git+https://github.com/hungpq7/thesis-project.git@develop"
```

### 2. Update code

**main**

```python
%pip uninstall -y buyrank
%pip install "buyrank[viz] @ git+https://github.com/hungpq7/thesis-project.git@main"
```

**develop**

```python
%pip uninstall -y buyrank
%pip install "buyrank[viz] @ git+https://github.com/hungpq7/thesis-project.git@develop"
```

Only buyrank is reinstalled; missing or incompatible dependencies are resolved. Restart the Colab session after updating.

### 3. Setup

```python
from pathlib import Path
from google.colab import drive
from buyrank import ExperimentConfig
from buyrank.model import Experiment

drive.mount("/content/drive")
config = ExperimentConfig(product=258)
project_root = Path("/content/drive/MyDrive/ThesisProject")
exp = Experiment(config, project_root)
```

### 4. Prepare data

Place raw Parquet files in `raw_data/`. Run once per product or when data/config changes.

```python
exp.prepare_data()
```

On `develop`, this only saves files and returns `None`:

```text
preprocessed/<product>/
  tabular/df_{train,valid,test}.parquet
  model_input/X_{train,valid,test}.npz
  model_input/y_{train,valid,test}.npz
  feature_names.json
  feature_cats.json
  split_summary.csv
```

Features use CSR; labels contain client IDs, `lb_binary` and `lb_count`. Row and feature order match Parquet. Rebuild older Parquet-only data before tuning on `develop`.

### 5. Tune

```python
candidate = dict(algorithm="lightgbm", objective="poisson", label="count")
best_params = exp.run(**candidate)
```

- Algorithms: `linear`, `lightgbm`.
- Objectives: `logistic` (binary), `mse` and `poisson` (binary or count; default count).
- Linear: 15 trials (5 startup); LightGBM: 30 trials (10 startup).
- Optimize validation Recall@20% using `lb_binary`.

On `develop`, tuning loads train/valid NPZ once, never the test split. Linear scales sparse features per trial with `StandardScaler(with_mean=False)`.

Parameters are saved to `model/best_params.csv` with columns `product,label,objective,algorithm,param_name,param_value,seconds`. Each run replaces only selected candidates.

### 6. Refit and evaluate

```python
exp.refit("valid", **candidate)
exp.refit("test", **candidate)
display(exp.evaluate("valid", **candidate))
display(exp.evaluate("test", **candidate))
```

Refit on train for validation, and validation for test. Rankers are saved under `model/<product>/<ALGORITHM>/<OBJECTIVE>/<label>/<split>/ranker.joblib`. Refit if a ranker is missing or stale. Refit/evaluate still load Parquet on `develop`.

Batch mode:

```python
exp.refit(candidate="new")
results = exp.evaluate(candidate="new")
```

`"new"` handles missing rankers or metric reports; `"all"` handles every tuned candidate for the product. Older Recall-only reports are not considered complete.

Metric files (`valid_metrics.csv`, `test_metrics.csv`) use columns `product,label,objective,algorithm,phase,metric,value`.

- All candidates: TP, Recall, Precision at 5%, 10%, 20%.
- Binary: ROC AUC, average precision.
- Count: R², RMSE.

Split denominators are saved in `split_summary.csv` (`n_rows,n_positive,n_selected_05/10/20`). Filtered reports are under `model/<product>/runs/<algorithm>-<objective>[-<label>]/`.

## Development

```bash
uv sync --extra viz
uv run pytest
```

Results on the complete original dataset have not yet been independently reproduced.
