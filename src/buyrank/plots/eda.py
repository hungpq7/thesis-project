"""Visualizations of precomputed summary statistics."""

def plot_price_distribution(stats):
    import matplotlib.pyplot as plt
    import seaborn as sns
    fig, ax = plt.subplots(figsize=(6, 2))
    sns.boxplot(x=stats["sku_count"], ax=ax)
    ax.set(xlabel="Number of SKUs", title="Distribution of SKU counts per price bucket")
    return fig

def plot_purchase_calendar(stats):
    import pandas as pd
    import plotly.express as px
    data = stats.copy()
    date = pd.to_datetime(data.buy_date)
    data["week"] = date.dt.isocalendar().week.astype(int)
    data["day"] = date.dt.dayofweek
    matrix = data.pivot_table(index="day", columns="week", values="cat_target_buy_count", aggfunc="sum")
    return px.imshow(matrix, aspect="auto", labels={"x": "Week", "y": "Day", "color": "Purchases"})

def plot_weekly_buyers(stats, exclude_weeks=(25,49)):
    import plotly.express as px
    data = stats.loc[~stats.week_of_year.isin(exclude_weeks)].melt(id_vars="week_of_year", value_vars=["unique_buyers", "first_time_buyers"], var_name="buyer_type", value_name="buyers")
    return px.line(data, x="week_of_year", y="buyers", color="buyer_type", markers=True)

def plot_purchase_intervals(stats):
    import plotly.express as px
    return px.bar(stats, x="days_grouped", y="repeat_purchases")

def plot_label_distribution(stats):
    import plotly.express as px
    return px.bar(stats, x="buy_count", y="num_customers")

def plot_category_affinity(stats):
    import plotly.express as px
    return px.bar(stats.assign(category=stats.category.astype(str)), x="category", y="buyer_count")
