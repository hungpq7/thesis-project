import duckdb
from buyrank.data.features import build_dataset

def test_temporal_boundaries():
    con = duckdb.connect()
    con.execute("CREATE TABLE product_properties AS SELECT 1 AS sku, 258 AS category UNION ALL SELECT 2, 999")
    con.execute("CREATE TABLE product_buy AS SELECT 7 AS client_id, TIMESTAMP '2022-10-23' AS timestamp, 2 AS sku UNION ALL SELECT 7, TIMESTAMP '2022-10-24', 1 UNION ALL SELECT 7, TIMESTAMP '2022-11-07', 1")
    for table in ('add_to_cart', 'remove_from_cart'):
        con.execute(f"CREATE TABLE {table} AS SELECT * FROM product_buy WHERE FALSE")
    df = build_dataset(con, "2022-10-24", 258, [999])
    assert df.loc[7, "lb_count"] == 1
    assert df.loc[7, "ft_cat_999_buy_count"] == 1
    assert df.loc[7, "ft_cat_258_add_cart_count"] == 0
    assert df.loc[7, "ft_cat_258_remove_cart_count"] == 0
    assert not df.filter(like="ft_").isna().any().any()
    con.close()


def test_target_purchase_count_uses_28_day_window():
    with duckdb.connect() as con:
        con.execute("CREATE TABLE product_properties AS SELECT 1 AS sku, 258 AS category")
        con.execute("""
            CREATE TABLE product_buy AS
            SELECT 7 AS client_id, 1 AS sku, timestamp
            FROM (VALUES
                (TIMESTAMP '2022-09-25'),
                (TIMESTAMP '2022-09-26'),
                (TIMESTAMP '2022-10-23'),
                (TIMESTAMP '2022-10-24')
            ) AS events(timestamp)
        """)
        for table in ("add_to_cart", "remove_from_cart"):
            con.execute(f"CREATE TABLE {table} AS SELECT * FROM product_buy WHERE FALSE")
        for feature_cats in ([], [258]):
            df = build_dataset(con, "2022-10-24", 258, feature_cats)
            assert df.columns.tolist().count("ft_cat_258_buy_count") == 1
            assert df.loc[7, "ft_cat_258_buy_count"] == 2
            assert df.loc[7, "lb_count"] == 1
