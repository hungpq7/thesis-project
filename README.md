# buyrank

Thesis research implementation for ranking customers by target category purchase interest.

## Colab

Copy the following cells into your Colab notebook.

### Install for the first time

Choose the source branch:

```python
# main
%pip install "buyrank[viz] @ git+https://github.com/hungpq7/thesis-project.git@main"

# Or the development branch (run instead of the command above)
# %pip install "buyrank[viz] @ git+https://github.com/hungpq7/thesis-project.git@perf/sparse-csr"
```

### Update to the latest code

Uninstall only buyrank, then install again from the desired branch. This fetches the latest code even when the package version has not changed and also installs missing dependencies.

```python
%pip uninstall -y buyrank

# Latest code on main
%pip install "buyrank[viz] @ git+https://github.com/hungpq7/thesis-project.git@main"

# Or latest code on the development branch (run instead of the install command above)
# %pip install "buyrank[viz] @ git+https://github.com/hungpq7/thesis-project.git@perf/sparse-csr"
```

Restart the Colab session after updating, then run the setup cell below.

### Setup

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

### Prepare data once

Place the raw Parquet files in `raw_data/` relative to `project_root`. Run this cell on the first use of a category and whenever the raw data, cutoffs, feature or label windows, or affinity settings change.

```python
exp.prepare_data()
```

This returns `None` and writes `tabular/df_{train,valid,test}.parquet`, `model_input/X_{train,valid,test}.npz` (CSR), `model_input/y_{train,valid,test}.npz` (client IDs and both labels), and shared `feature_names.json`, `feature_cats.json`, and `split_summary.csv` under `preprocessed/<product>/`. Rows and feature order match across formats. Existing flat Parquet layouts remain readable. Tuning and `train()` load the NPZ model inputs directly; older Parquet-only data must be prepared again before tuning. The default observation window covers the 28 days before each cutoff, including the first day and excluding the cutoff itself. `ft_cat_<product>_buy_count` counts purchases in the target category during this window. Rebuild Parquet from earlier versions and rerun tuning and refit for the updated feature set.

### Tune and save parameters

```python
candidate = dict(algorithm="lightgbm", objective="poisson", label="count")
best_params = exp.run(**candidate)
```

`run()` loads only train and validation CSR matrices and both labels from NPZ, reusing them across all selected configurations and trials. It does not load the test split or Parquet files. It returns the parameter set and updates one shared `model/best_params.csv` file with the columns `product,label,objective,algorithm,param_name,param_value,seconds`. Each tuning run replaces the parameter set for its selected combinations. Other combinations stay in the file. `param_value` uses JSON encoding to preserve its type. `seconds` records the wall-clock duration of the full Optuna search and repeats on each row for the same configuration. Rows from older CSVs can have a blank duration. This includes tuning fits. Call `refit()` to save fitted rankers, then `evaluate()` to score the splits. `run()` and `train()` clear the tabular cache and use local NPZ inputs; `refit()` and `evaluate()` still reuse the Parquet cache (`exp.dataset`) on the same `Experiment` object. `exp.prepare_data()` only writes artifacts and clears the dataset cache; it returns `None`. Call `exp.load_data()` explicitly to refresh it after another session rewrites the Parquet files. If prepared data is missing, run `exp.prepare_data()` first.

### Refit, then evaluate from saved models

```python
exp.refit("valid", **candidate)
exp.refit("test", **candidate)

display(exp.evaluate("valid", **candidate))
display(exp.evaluate("test", **candidate))
```

To process both phases for the current product, use:

```python
exp.refit(candidate="new")
results = exp.evaluate(candidate="new")
```

Batch mode reads candidate keys from `model/best_params.csv`. Use `"all"` to refit or score every tuned candidate. Use `"new"` to select candidates missing any of the two rankers or two Recall reports. In `"new"` mode, refit builds missing rankers and evaluation scores both phases for selected candidates. Batch refit clears the corresponding per-candidate report when it rebuilds a ranker. Batch results are keyed by candidate and phase. Run refit before evaluation when models are missing.

Reuse the same candidate after setup in a new session to load the same bundle. `refit('valid')` fits on train and `refit('test')` fits on validation. Rankers are saved under `model/<product>/<ALGORITHM>/<OBJECTIVE>/<label>/<split>/ranker.joblib`. In later sessions, call `evaluate()` directly with the same candidate. If a ranker is missing or stale, run `refit()` for that split again. Only load Joblib artifacts you trust. Recall always uses `lb_binary`. An explicit `label` chooses the fitting target. Logistic requires binary labels. MSE and Poisson accept either binary or count labels. If omitted, Logistic uses binary and MSE and Poisson use count.

Evaluation writes `valid_metrics.csv` and `test_metrics.csv` in long format: `product,label,objective,algorithm,phase,metric,value`. Every candidate records `tp_05/10/20`, `recall_05/10/20`, and `precision_05/10/20` using buyer labels. Binary-fit candidates also report `roc_auc` and `average_precision`. Count-fit candidates report `r2` and `rmse`. The split summary contains the shared denominators `n_positive` and `n_selected_05/10/20`. Loading existing Parquet creates the summary if it is missing.

Use `exp.evaluate(candidate="new")` to generate metric files from existing compatible rankers. Older Recall-only CSVs do not count as completed metric reports.

Filtered runs save metric reports under `model/<product>/runs/<algorithm>-<objective>[-<label>]/` relative to `project_root`. An unfiltered run uses `model/<product>/`.

Each Linear configuration uses 15 trials: 5 startup trials and 10 TPE trials. Each LightGBM configuration uses 30 trials, including 10 startup trials. Tuning uses validation Recall@20%. The default six affinity periods use target windows ending before the training cutoff.

## Model feature representation

Both LightGBM and Linear use float64 SciPy CSR matrices. `run()` and `train()` load them directly from NPZ; the DataFrame fit and prediction APIs convert features to CSR. Conversion works column by column without materializing a full dense feature matrix. Prepared Parquet files and public DataFrame APIs are unchanged. Linear uses `StandardScaler(with_mean=False)` to preserve sparsity; scaling still runs per trial. Previously saved dense rankers retain their original prediction path. Re-tune and refit to use the new representation. Numerical results can differ due to solver and scaling changes.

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
