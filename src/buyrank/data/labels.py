"""Binary and count labels for a prediction window."""
import pandas as pd

def build_labels(con, cutoff, product, prediction_horizon_days=14):
    start = pd.Timestamp(cutoff).date()
    end = start + pd.Timedelta(days=prediction_horizon_days)
    return con.execute("""
        SELECT pb.client_id, COUNT(pb.sku) AS lb_count, 1 AS lb_binary
        FROM product_buy pb JOIN product_properties pp ON pb.sku = pp.sku
        WHERE pp.category = ? AND CAST(pb.timestamp AS DATE) >= ?
          AND CAST(pb.timestamp AS DATE) < ?
        GROUP BY pb.client_id
    """, [int(product), start, end]).df()
