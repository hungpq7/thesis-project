# buyrank

Research-oriented Python library for customer purchase interest prediction and ranking.

Initial scaffold: implementation and validation are pending.

## Installation

```bash
pip install "buyrank[viz] @ git+https://github.com/hungpq7/thesis-project.git"
```

## Layout

- `buyrank.data`: data loading, storage, EDA, affinity, features, labels.
- `buyrank.plots`: visualization.
- `buyrank.model`: ranking models, tuning, metrics, experiments.

Data and trained models are stored separately, e.g. on mounted Google Drive. No dataset is bundled.
