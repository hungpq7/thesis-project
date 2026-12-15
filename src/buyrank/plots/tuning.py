"""Optuna study visualizations."""
def plot_optimization_history(study):
    from optuna.visualization import plot_optimization_history as plot
    return plot(study)
