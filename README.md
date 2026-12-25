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
project_root = Path("/content/drive/MyDrive/ThesisProject")
exp = Experiment(product=258, root_dir=project_root)
```

Customize settings with `config=ExperimentConfig(...)` and the artifact parent with `output_dir="predictions"` (default). A relative output directory is resolved under `project_root`; raw data always comes from `project_root/raw_data/`. Existing `Experiment(config, project_root)` calls still work.

Temporal settings:

```python
config = ExperimentConfig(
    training_lookback_days=28,   # Feature counts before each cutoff (L)
    affinity_lookback_days=28,   # Related-category selection window
    prediction_horizon_days=14,  # Label window after each cutoff
    affinity_periods=6,          # Historical windows for affinity ranking
)
```

The training lookback applies to train, valid and test features. It is independent of the affinity lookback. The new names replace `lookback_days` and `horizon_days`.

### 3. Prepare data

Place raw Parquet files in `raw_data/`. Run once per product or when data/config changes.

```python
exp.prepare_data()
```

On `develop`, this only saves files and returns `None`:

```text
predictions/<product>/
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
    pairwise.csv
    replicates/
      <algorithm>_<label>_<objective>_<phase>.csv
```

Features use CSR; labels contain only `lb_binary` and `lb_count`. Client IDs remain in Parquet. Row and feature order match Parquet. Existing NPZ files with client IDs still work. Rebuild older Parquet-only data before tuning on `develop`.

### 4. Tune

```python
candidate = dict(algorithm="lightgbm", objective="poisson", label="count")
best_params = exp.run(**candidate)
```

- Algorithms: `linear`, `lightgbm`.
- Labels: `binary`, `count`.
- Objectives: `logistic`, `mse`, `poisson`.
- The three filters are independent. Omitting a filter selects all of its values (12 combinations if none are specified). Unsupported combinations fail at the estimator; specify the candidates you want. Low-level `PurchaseRanker.fit` and `tune_ranker` require an explicit label. Classifier scores are the expected numeric class label (identical to the positive-class probability for 0/1 labels).
- Linear and LightGBM: 30 trials each (10 startup + 20 TPE).
- Optimize validation Recall@20% using `lb_binary`.

On `develop`, tuning loads train/valid NPZ once, never the test split. Linear fits `StandardScaler(with_mean=False)` on train once and transforms train/valid in-place (`copy=False`), reusing them across all Linear studies in a single run. If both algorithms are selected, LightGBM runs first on raw CSR. `train()` also scales once; saved Linear rankers retain the fitted scaler for raw-input prediction. The scaler is not cached across separate runs.

Parameters are saved to `predictions/<product>/models/best_params.csv` with columns `product,algorithm,label,objective,param_name,param_value,seconds`. Each run replaces only selected candidates and sorts all rows by algorithm, label, objective (then product and parameter). `seconds` measures the Optuna search, excluding shared scaling.

### 5. Refit and evaluate

```python
exp.refit("valid", **candidate)
exp.refit("test", **candidate)
exp.evaluate("valid", **candidate)
exp.evaluate("test", **candidate)
```

Refit on train for validation, and validation for test. Rankers are saved as `predictions/<product>/models/<algorithm>_<label>_<objective>_<phase>.joblib`. Refit if a ranker is missing or stale. Refit/evaluate load only the required CSR/label NPZ split; batch mode reuses it across candidates. Refit scales once per fitting split for Linear. Old CSR rankers can be evaluated if their recorded Parquet timestamp still matches; old dense rankers use Parquet until refitted. New rankers check NPZ timestamps.

Batch mode:

```python
exp.refit(candidate="new")
exp.evaluate()  # candidate="new" by default
```

`evaluate()` and `bootstrap_eval()` save results and return `None`. Read the CSV files to inspect results.

`evaluate()` defaults to `"new"`; `"all"` handles every tuned candidate. Add `split="test"` to evaluate one phase. Older Recall-only reports are not considered complete. Evaluation filters match every saved candidate (an omitted label selects both labels if tuned); batch evaluation reports any model files missing from `best_params.csv`.

One table, `predictions/<product>/evaluation/metrics.csv`, stores both phases and uses columns `product,label,objective,algorithm,phase,metric,value,q_025,q_975`. CI bounds are empty until bootstrap is run.

- All candidates: TP, Recall, Precision at 5%, 10%, 20%.
- Binary: ROC AUC, average precision.
- Count: R², RMSE.

Split denominators are saved in `predictions/<product>/splits/split_summary.csv` (`n_rows,n_positive,n_selected_05/10/20`). Evaluation replaces only the selected candidate/phase groups; valid bootstrap intervals are retained. Refitting invalidates the affected metrics, replicates and pairwise results.

### 6. Bootstrap evaluation

```python
exp.bootstrap_eval()  # candidate="new", n_resamples=2000 by default
# Or bootstrap all tuned candidates again:
# exp.bootstrap_eval(candidate="all", n_resamples=2000)
```

Both modes process valid and test by default; add `split="test"` to run one phase. Single candidates use the same algorithm/objective/label filters as `evaluate`. Models are not refitted. `"new"` skips compatible, complete replicate files; changing the seed, fitted model, split inputs or replicate count requires new samples.

- `replicates/<algorithm>_<label>_<objective>_<phase>.csv`: one row per replicate, all evaluation metrics for that label, and sampling/model version IDs.
- `metrics.csv`: point estimates and the 2.5%/97.5% bootstrap quantiles.
- `pairwise.csv`: one row per candidate pair, phase and shared metric. `value` is B−A; `q_025,q_975` are percentiles of the paired replicate differences, not differences of individual CI endpoints. `n_effective` counts valid paired replicates. Pairs are stored once in algorithm/label/objective order.

Resample the full split with replacement using the shared config seed (same draws for each candidate within a phase). Scores are predicted once per candidate and sorted once for resampling; multiplicities preserve fixed randomized tie priorities. ROC AUC/AP keep score ties grouped. Undefined replicate metrics stay empty, with replicate IDs retained. All other metrics use the same definitions as evaluation. Matching sampling IDs, replicate counts and customer counts are required for pairwise CIs; cross-label pairs compare only shared metrics.

To refresh the two CI tables without predicting or resampling:

```python
exp.aggregate_bootstrap()
```

An explicit temporal Recall comparison is still available on common `client_id` values; these rows also go to `pairwise.csv` with different phases and are not derived from full-split replicates:

```python
exp.bootstrap_eval(candidate, split="valid", split_b="test")
```

Intervals quantify customer-sampling uncertainty conditional on fitted models and observed periods, not training or tuning uncertainty. They do not establish temporal generalization, diagnose overfitting, or adjust for multiple comparisons.

## Sensitivity analysis

On `develop`, evaluate different numbers of related categories (D) and feature lookback days (L), keeping the main experiment's best parameters fixed. D=0 skips affinity selection and retains only the three target-category count features.

```python
from buyrank.sensitivity import SensitivityExperiment

sensitivity = SensitivityExperiment(
    product=258, root_dir=project_root,
    D_values=[0, 50, 100], L_values=[14, 28, 56],
)
sensitivity.prepare_data()

candidates = [
    dict(algorithm="lightgbm", objective="poisson", label="count"),
    dict(algorithm="linear", objective="poisson", label="count"),
]
sensitivity.evaluate(candidates)  # phase="both" by default
```

The Cartesian grid stores splits in `sensitivity/<product>/D000_L28/splits/` (D is zero-padded to at least three digits). Both methods save files and return `None`. Evaluation reads `predictions/<product>/models/best_params.csv`, prints and skips missing candidates, refits in memory on train for valid and on valid for test, and scores Recall@20% using binary labels. No tuning or model files are created. Use `phase="valid"` or `phase="test"` for one phase.

Optionally pass `poisson_solver="newton-cholesky"` or `poisson_solver="lbfgs"` to `evaluate()` to override only the Linear Poisson solver in memory. This does not change the main best parameters or artifacts; other candidates keep their original settings. Results with different solvers are stored separately.

One shared `sensitivity/metrics.csv` contains `product,D,L,algorithm,label,objective,solver,phase,recall_20` for all products. The solver column records the configured Linear Poisson solver; other candidates use `not_applicable`. Older Linear Poisson rows without solver metadata are retained as `unknown`. Re-evaluation replaces matching rows including solver while retaining other results. All other configuration parameters are fixed; pass `config=ExperimentConfig(...)` to customize them. The main prediction artifacts are read-only.

## Development

```bash
uv sync --extra viz
uv run pytest
```

Results on the complete original dataset have not yet been independently reproduced.
