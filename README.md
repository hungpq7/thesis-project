# buyrank

Customer purchase interest ranking for thesis research.

- `main`: stable code.
- `develop`: experiments and new features.

## Colab

### 1. Install or update

Run one cell for the desired branch, whether installing for the first time or updating.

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

If buyrank was already imported, restart the Colab session.

### 2. Setup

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

### 3. Prepare data

Place raw Parquet files in `raw_data/`. Run once per product or when data/config changes.

```python
exp.prepare_data()
```

On `develop`, this only saves files and returns `None`:

```text
<product>/
  splits/
    df_{train,valid,test}.parquet
    X_{train,valid,test}.npz
    y_{train,valid,test}.npz
    feature_names.json
    feature_cats.json
    split_summary.csv
  models/
    best_params.csv
    <algorithm>_<label>_<objective>_<phase>.joblib
  evaluation/
    metrics.csv
    bootstrap/
```

Features use CSR; labels contain only `lb_binary` and `lb_count`. Client IDs remain in Parquet. Row and feature order match Parquet. Existing NPZ files with client IDs still work. Rebuild older Parquet-only data before tuning on `develop`.

### 4. Tune

```python
candidate = dict(algorithm="lightgbm", objective="poisson", label="count")
best_params = exp.run(**candidate)
```

- Algorithms: `linear`, `lightgbm`.
- Objectives: `logistic` (binary), `mse` and `poisson` (binary or count; default count).
- Linear and LightGBM: 30 trials each (10 startup + 20 TPE).
- Optimize validation Recall@20% using `lb_binary`.

On `develop`, tuning loads train/valid NPZ once, never the test split. Linear fits `StandardScaler(with_mean=False)` on train once and transforms train/valid in-place (`copy=False`), reusing them across all Linear studies in a single run. If both algorithms are selected, LightGBM runs first on raw CSR. `train()` also scales once; saved Linear rankers retain the fitted scaler for raw-input prediction. The scaler is not cached across separate runs.

Parameters are saved to `<product>/models/best_params.csv` with columns `product,algorithm,label,objective,param_name,param_value,seconds`. Each run replaces only selected candidates and sorts all rows by algorithm, label, objective (then product and parameter). `seconds` measures the Optuna search, excluding shared scaling.

### 5. Refit and evaluate

```python
exp.refit("valid", **candidate)
exp.refit("test", **candidate)
display(exp.evaluate("valid", **candidate))
display(exp.evaluate("test", **candidate))
```

Refit on train for validation, and validation for test. Rankers are saved as `<product>/models/<algorithm>_<label>_<objective>_<phase>.joblib`. Refit if a ranker is missing or stale. Refit/evaluate load only the required CSR/label NPZ split; batch mode reuses it across candidates. Refit scales once per fitting split for Linear. Old CSR rankers can be evaluated if their recorded Parquet timestamp still matches; old dense rankers use Parquet until refitted. New rankers check NPZ timestamps.

Batch mode:

```python
exp.refit(candidate="new")
results = exp.evaluate(candidate="new")
```

`"new"` handles missing rankers or metric reports; `"all"` handles every tuned candidate for the product. Older Recall-only reports are not considered complete.

One table, `<product>/evaluation/metrics.csv`, stores both phases and uses columns `product,label,objective,algorithm,phase,metric,value`.

- All candidates: TP, Recall, Precision at 5%, 10%, 20%.
- Binary: ROC AUC, average precision.
- Count: R², RMSE.

Split denominators are saved in `<product>/splits/split_summary.csv` (`n_rows,n_positive,n_selected_05/10/20`). Evaluation replaces only the selected candidate/phase groups; refitting invalidates only affected rows.

### 6. Paired bootstrap

Compare two fitted candidates on the same split (B minus A):

```python
a = dict(algorithm="linear", objective="poisson", label="count")
b = dict(algorithm="lightgbm", objective="poisson", label="count")
display(exp.bootstrap_eval(a, b, split="test"))
```

Or compare validation and test for the same candidate:

```python
display(exp.bootstrap_eval(a, split="valid", split_b="test"))
```

Defaults: 2,000 paired resamples of the full common cohort, 95% percentile CI, Recall@5/10/20%, fixed seed from config. Temporal comparisons match `client_id` using only the Parquet index and binary label; same-split comparisons use NPZ alone for CSR rankers. Models are not refitted. Scores are sorted once, with fixed tie order; resamples use multiplicity weights and omit zero-positive replicates. Reports are saved in `<product>/evaluation/bootstrap/` with recalls, B−A, CI bounds, cohort sizes and effective replicate count.

Intervals quantify customer-sampling uncertainty conditional on fitted models and observed periods; they do not establish temporal generalization or diagnose overfitting.

### Migrate existing outputs

Before using the new product folder, run once:

```python
exp.migrate_artifacts()
```

Copies the previous `preprocessed/<product>/` and `model/` CSV/model artifacts into the new layout, retaining originals and durations. Old long-format metric reports are merged; older wide reports must be evaluated again. If NPZ files are missing, prepare again. If copied timestamps differ, refit stale rankers. Migration refuses to overwrite an existing product folder.

## Development

```bash
uv sync --extra viz
uv run pytest
```

Results on the complete original dataset have not yet been independently reproduced.
