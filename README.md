# buyrank

Thesis research implementation for ranking customers by target category purchase interest.

## Colab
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
results = exp.run()
display(results["test"])
```

The Colab example uses `/content/drive/MyDrive/ThesisProject` with raw Parquet files in `raw_data/`, processed files in `preprocessed/<target_cat>/`, and trained models and metrics in `model/<target_cat>/`.

Run with `use_processed=True` to reuse the three processed Parquet files. Original feature columns are recovered if the new feature category JSON is absent.

The six algorithm/objective pairs use the source notebook's search space and validation Recall@20%. Each Linear configuration uses 10 trials, including 5 TPE startup trials. Each LightGBM configuration uses 30 trials, including 10 startup trials. Validation evaluation refits on train; test evaluation refits on validation only, as in the notebook. Affinity uses six periods by default. The latest starts at `cutoff_train - horizon_days`, so its target window ends the day before `cutoff_train`. Rebuild processed Parquet with `exp.prepare_data()` if it was generated with the previous affinity policy. No dataset or models are bundled. Data and outputs reside under the supplied root. Only reload trusted joblib artifacts.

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
