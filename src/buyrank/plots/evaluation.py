"""Model evaluation plots."""
def plot_recall_comparison(metrics):
    import plotly.express as px
    if {"algorithm", "objective", "label", "metric", "value"}.issubset(metrics.columns):
        data = metrics.loc[metrics["metric"].str.startswith("recall_")].copy()
        data["candidate"] = data["algorithm"] + "/" + data["objective"] + "/" + data["label"]
        data = data.rename(columns={"value": "recall"})
    else:
        data = metrics.rename_axis("candidate").reset_index().melt(id_vars="candidate", var_name="metric", value_name="recall")
    return px.bar(data, x="candidate", y="recall", color="metric", barmode="group")

def plot_feature_importance(ranker):
    import pandas as pd
    import plotly.express as px
    import numpy as np
    model = ranker.model_
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    else:
        values = np.abs(np.asarray(model.named_steps["estimator"].coef_).ravel())
    data = pd.DataFrame({"feature": ranker.ft_cols, "importance": values}).sort_values("importance", ascending=False)
    return px.bar(data.head(20), x="importance", y="feature", orientation="h")
