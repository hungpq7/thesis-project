"""DuckDB views over raw Parquet files."""
from pathlib import Path
import duckdb

def register_tables(con, raw_data_dir):
    raw_data_dir = Path(raw_data_dir)
    con.execute("SET enable_progress_bar = false")
    
    def parquet_path(name: str) -> str:
        path = raw_data_dir / f"{name}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Missing file: {path}")
        return str(path).replace("'", "''")
    
    # Helper SQL expression:
    # Converts strings like "[1 2 42]" into INTEGER[]
    def vector_expr(col: str) -> str:
        return f"""
            list_transform(
                regexp_split_to_array(
                    trim(regexp_replace(CAST({col} AS VARCHAR), '^\\[|\\]$', '', 'g')),
                    '\\s+'
                ),
                lambda x: CAST(x AS INTEGER)
            )
        """
    
    # WHERE CAST("timestamp" AS DATE) < '2022-12-08'
    
    # Regular event files
    con.execute(f"""
    CREATE OR REPLACE VIEW product_buy AS
    SELECT
        client_id,
        CAST("timestamp" AS TIMESTAMP) AS "timestamp",
        sku
    FROM read_parquet('{parquet_path("product_buy")}')
    """)
    
    con.execute(f"""
    CREATE OR REPLACE VIEW add_to_cart AS
    SELECT
        client_id,
        CAST("timestamp" AS TIMESTAMP) AS "timestamp",
        sku
    FROM read_parquet('{parquet_path("add_to_cart")}')
    """)
    
    con.execute(f"""
    CREATE OR REPLACE VIEW remove_from_cart AS
    SELECT
        client_id,
        CAST("timestamp" AS TIMESTAMP) AS "timestamp",
        sku
    FROM read_parquet('{parquet_path("remove_from_cart")}')
    """)
    
    # con.execute(f"""
    # CREATE OR REPLACE VIEW page_visit AS
    # SELECT
    #     client_id,
    #     CAST("timestamp" AS TIMESTAMP) AS "timestamp",
    #     url
    # FROM read_parquet('{parquet_path("page_visit")}')
    # """)
    
    con.execute(f"""
    CREATE OR REPLACE VIEW product_properties AS
    SELECT
        sku,
        category,
        price,
        {vector_expr("name")} AS name
    FROM read_parquet('{parquet_path("product_properties")}')
    """)
    return con

def connect(raw_data_dir):
    con = duckdb.connect(":memory:")
    try:
        return register_tables(con, raw_data_dir)
    except Exception:
        con.close()
        raise
