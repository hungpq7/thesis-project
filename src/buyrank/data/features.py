"""Customer-level features and temporal dataset."""
import pandas as pd
from .labels import build_labels

def build_cohort(con, cutoff):
    return con.execute("SELECT DISTINCT client_id FROM product_buy WHERE CAST(timestamp AS DATE) < ?", [pd.Timestamp(cutoff).date()]).df()

def build_features(con, cutoff, product, feature_cats, training_lookback_days=28):
    cutoff = pd.Timestamp(cutoff).date()
    start = cutoff - pd.Timedelta(days=training_lookback_days)
    product = int(product)
    purchase_categories = list(dict.fromkeys([product, *(int(cat) for cat in feature_cats)]))
    cart = con.execute(f"""
        SELECT client_id,
        COUNT(CASE WHEN action_type = 'add' THEN 1 END) AS ft_cat_{product}_add_cart_count,
        COUNT(CASE WHEN action_type = 'remove' THEN 1 END) AS ft_cat_{product}_remove_cart_count
        FROM (
          SELECT client_id, sku, timestamp, 'add' AS action_type FROM add_to_cart
          UNION ALL
          SELECT client_id, sku, timestamp, 'remove' AS action_type FROM remove_from_cart
        ) c JOIN product_properties pp ON c.sku = pp.sku
        WHERE pp.category = ? AND CAST(c.timestamp AS DATE) >= ? AND CAST(c.timestamp AS DATE) < ?
        GROUP BY client_id
    """, [product, start, cutoff]).df()
    base = build_cohort(con, cutoff).merge(cart, on="client_id", how="left")
    expr = ", ".join(f"COUNT(CASE WHEN pp.category = {cat} THEN 1 END) AS ft_cat_{cat}_buy_count" for cat in purchase_categories)
    buys = con.execute(f"""
        SELECT pb.client_id, {expr}
        FROM product_buy pb JOIN product_properties pp ON pb.sku = pp.sku
        WHERE CAST(pb.timestamp AS DATE) >= ? AND CAST(pb.timestamp AS DATE) < ?
        GROUP BY pb.client_id
    """, [start, cutoff]).df()
    base = base.merge(buys, on="client_id", how="left")
    cols = [c for c in base if c.startswith("ft_")]
    base[cols] = base[cols].fillna(0).astype(int)
    return base

def build_dataset(con, cutoff, product, feature_cats, training_lookback_days=28, prediction_horizon_days=14):
    df = build_features(con, cutoff, product, feature_cats, training_lookback_days)
    df = df.merge(build_labels(con, cutoff, product, prediction_horizon_days), on="client_id", how="left")
    df[["lb_count", "lb_binary"]] = df[["lb_count", "lb_binary"]].fillna(0).astype(int)
    return df.set_index("client_id")

def build_splits(con, config, feature_cats):
    return {name: build_dataset(con, cutoff, config.product, feature_cats, config.training_lookback_days, config.prediction_horizon_days)
            for name, cutoff in (("train", config.cutoff_train), ("valid", config.cutoff_valid), ("test", config.cutoff_test))}
