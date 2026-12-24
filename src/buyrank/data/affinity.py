# @title `get_category_affinity`
from datetime import timedelta
import pandas as pd

def get_category_affinity(con, target_date_str: str, product: int, affinity_lookback_days=28, prediction_horizon_days=14) -> pd.DataFrame:
    """
    Calculates category affinity based on buyers of product, excluding product itself.

    Input:
      target_date_str: Anchor date in 'YYYY-MM-DD' format.
      affinity_lookback_days: Days before the anchor used to count related-category buyers.
      prediction_horizon_days: Days from the anchor used to identify target buyers.
    Output:
      A pandas DataFrame with columns ['category', 'buyer_count'].
    """
    product = int(product)
    T = pd.to_datetime(target_date_str)
    period_target_start = T
    period_target_end = T + timedelta(days=prediction_horizon_days - 1)

    lookback_start = T - timedelta(days=affinity_lookback_days)
    lookback_end = T - timedelta(days=1)

    # 1. Find the client_ids who bought target category in the prediction horizon starting at T
    cat_target_user_query = f"""
    SELECT DISTINCT pb.client_id
    FROM product_buy pb
    JOIN product_properties pp ON pb.sku = pp.sku
    WHERE pp.category = {product}
      AND CAST(pb.timestamp AS DATE) >= '{period_target_start.strftime('%Y-%m-%d')}'
      AND CAST(pb.timestamp AS DATE) <= '{period_target_end.strftime('%Y-%m-%d')}'
    """
    cat_target_buyers_df = con.execute(cat_target_user_query).df()

    if cat_target_buyers_df.empty:
        return pd.DataFrame(columns=['category', 'buyer_count'])

    # Register the temporary table in DuckDB
    con.register('cat_target_buyers_tmp', cat_target_buyers_df)

    # 2. Query other categories bought by these clients in the configured affinity lookback period (excluding product)
    affinity_query = f"""
    SELECT
        pp.category,
        COUNT(DISTINCT pb.client_id) AS buyer_count
    FROM product_buy pb
    JOIN product_properties pp ON pb.sku = pp.sku
    JOIN cat_target_buyers_tmp ctb ON pb.client_id = ctb.client_id
    WHERE CAST(pb.timestamp AS DATE) >= '{lookback_start.strftime('%Y-%m-%d')}'
      AND CAST(pb.timestamp AS DATE) <= '{lookback_end.strftime('%Y-%m-%d')}'
      AND pp.category != {product}
    GROUP BY pp.category
    ORDER BY buyer_count DESC;
    """

    try:
        return con.execute(affinity_query).df()
    finally:
        con.unregister('cat_target_buyers_tmp')

def select_feature_categories(con, config):
    if config.n_feature_categories == 0:
        return []  # Target-only features do not require category affinity.
    # The latest target window must end before the training cutoff.
    dates = [pd.Timestamp(config.cutoff_train) - timedelta(days=config.prediction_horizon_days * i)
             for i in range(1, config.affinity_periods + 1)]
    frames = []
    for date in dates:
        frame = get_category_affinity(
            con, date.strftime("%Y-%m-%d"), int(config.product),
            affinity_lookback_days=config.affinity_lookback_days,
            prediction_horizon_days=config.prediction_horizon_days,
        )
        if not frame.empty:
            frames.append(frame.assign(cutoff_date=date))
    if not frames:
        raise ValueError("No category affinity observations")
    pivot = pd.concat(frames).pivot(index="category", columns="cutoff_date", values="buyer_count").fillna(0)
    means = pivot.mean(axis=1).sort_values(ascending=False)
    return means.head(config.n_feature_categories).index.astype(int).tolist()
