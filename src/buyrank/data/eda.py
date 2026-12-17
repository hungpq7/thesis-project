"""Exploratory statistics separated from rendering."""
import numpy as np
import pandas as pd

def get_popular_categories(con, exclude_cat=None, top_cat=50) -> list:
    """
    Retrieves the top popular categories based on monthly unique buyers.

    Parameters:
      exclude_cat: int, str, or None. Category ID to exclude from the results.
      top_cat: int. Number of top categories to return.

    Returns:
      A list of category IDs ordered from most popular to least popular.
    """
    # Determine the exclusion clause for SQL
    if exclude_cat is not None:
        exclude_clause = f"WHERE pp.category != {int(exclude_cat)}"
    else:
        exclude_clause = ""

    query = f"""
    WITH monthly_stats AS (
        SELECT
            pp.category,
            DATE_TRUNC('month', CAST(pb."timestamp" AS DATE)) AS month_year,
            COUNT(pb.sku) AS monthly_buy_count,
            COUNT(DISTINCT pb.client_id) AS monthly_unique_buyers
        FROM product_buy pb
        JOIN product_properties pp ON pb.sku = pp.sku
        {exclude_clause}
        GROUP BY
            pp.category,
            month_year
    )
    SELECT
        category,
        AVG(monthly_buy_count) AS avg_monthly_buy_count,
        AVG(monthly_unique_buyers) AS avg_monthly_unique_buyers,
        RANK() OVER (ORDER BY AVG(monthly_unique_buyers) DESC) AS rank_of_buyers
    FROM monthly_stats
    GROUP BY
        category
    ORDER BY
        rank_of_buyers ASC;
    """

    df_stats = con.execute(query).df()
    # Keep only 'category' and return as a sorted list up to top_cat
    popular_cats_list = df_stats['category'].head(top_cat).tolist()
    return popular_cats_list

def get_dataset_summary(con):
    return con.execute("SELECT COUNT(DISTINCT sku) AS total_products, COUNT(DISTINCT category) AS total_categories FROM product_properties").df()

def get_price_distribution(con):
    return con.execute("SELECT price, COUNT(sku) AS sku_count FROM product_properties GROUP BY price ORDER BY price").df()

def get_daily_purchase_counts(con, target_cat):
    return con.execute("""
        SELECT CAST(pb.timestamp AS DATE) AS buy_date, COUNT(pb.sku) AS cat_target_buy_count
        FROM product_buy pb JOIN product_properties pp ON pb.sku=pp.sku
        WHERE pp.category=? GROUP BY buy_date ORDER BY buy_date
    """, [int(target_cat)]).df()

def get_weekly_buyers(con, target_cat):
    return con.execute("""
        WITH purchases AS (
            SELECT pb.client_id, CAST(pb.timestamp AS DATE) AS d
            FROM product_buy pb JOIN product_properties pp ON pb.sku=pp.sku WHERE pp.category=?
        ), firsts AS (SELECT client_id, MIN(d) AS d FROM purchases GROUP BY client_id),
        totals AS (SELECT EXTRACT(WEEK FROM d) AS week_of_year, COUNT(DISTINCT client_id) AS unique_buyers FROM purchases GROUP BY 1),
        new AS (SELECT EXTRACT(WEEK FROM d) AS week_of_year, COUNT(*) AS first_time_buyers FROM firsts GROUP BY 1)
        SELECT totals.*, COALESCE(new.first_time_buyers, 0) AS first_time_buyers
        FROM totals LEFT JOIN new USING (week_of_year) ORDER BY week_of_year
    """, [int(target_cat)]).df()

def _purchases(con, target_cat, cutoff):
    return con.execute("""
        SELECT pb.client_id, pb.timestamp FROM product_buy pb JOIN product_properties pp ON pb.sku=pp.sku
        WHERE pp.category=? AND CAST(pb.timestamp AS DATE) < ? ORDER BY pb.client_id, pb.timestamp
    """, [int(target_cat), pd.Timestamp(cutoff).date()]).df()

def get_repeat_purchase_stats(con, target_cat, cutoff):
    df = _purchases(con, target_cat, cutoff)
    counts = df.groupby("client_id").size()
    repeats = counts[counts > 1]
    return {"total_purchases": len(df), "unique_buyers": len(counts), "repeat_buyers": len(repeats),
            "repeat_purchases": int((repeats-1).sum()), "repeat_buyer_ratio": len(repeats)/len(counts) if len(counts) else 0,
            "avg_purchases_per_repeat_buyer": float(repeats.mean()) if len(repeats) else 0}

def get_purchase_interval_distribution(con, target_cat, cutoff, rare_threshold=7):
    df = _purchases(con, target_cat, cutoff)
    days = df.groupby("client_id").timestamp.diff().dt.days.dropna().astype(int)
    counts = days.clip(upper=rare_threshold).value_counts().sort_index()
    return pd.DataFrame({"days_grouped": [str(x) if x < rare_threshold else f"{rare_threshold}+" for x in counts.index],
                         "repeat_purchases": counts.values, "percentage": counts.values / max(len(days), 1) * 100})

def get_label_distribution(df, rare_threshold=5):
    counts = df.loc[df.lb_count > 0, "lb_count"].clip(upper=rare_threshold).value_counts().sort_index()
    return pd.DataFrame({"buy_count": [str(x) if x < rare_threshold else f"{rare_threshold}+" for x in counts.index],
                         "num_customers": counts.values, "percentage": counts.values / max(counts.sum(), 1) * 100})

def get_split_summary(datasets):
    return pd.DataFrame([{"set": name, "total": len(df), "positive": int(df.lb_binary.sum()),
                          "percent": df.lb_binary.mean() if len(df) else 0} for name, df in datasets.items()]).set_index("set")
