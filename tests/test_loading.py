import duckdb

from buyrank.data.loading import connect


def test_register_tables_parses_product_name(tmp_path):
    with duckdb.connect(":memory:") as con:
        for table in ("product_buy", "add_to_cart", "remove_from_cart"):
            con.execute(
                f"""COPY (SELECT 1 AS client_id, TIMESTAMP '2022-01-01' AS "timestamp", 42 AS sku)
                TO '{tmp_path / (table + ".parquet")}' (FORMAT PARQUET)"""
            )
        con.execute(
            f"""COPY (SELECT 42 AS sku, 258 AS category, 10 AS price, '[1 2 42]' AS name)
            TO '{tmp_path / "product_properties.parquet"}' (FORMAT PARQUET)"""
        )

    with connect(tmp_path) as con:
        assert con.execute("SELECT name FROM product_properties").fetchone() == ([1, 2, 42],)
