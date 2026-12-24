import duckdb

from buyrank import ExperimentConfig
from buyrank.data.affinity import select_feature_categories


def test_zero_categories_skips_affinity_queries():
    assert select_feature_categories(None, ExperimentConfig(n_feature_categories=0)) == []


def test_affinity_uses_six_periods_before_training_cutoff():
    config = ExperimentConfig()
    assert config.affinity_periods == 6

    with duckdb.connect() as con:
        con.execute("""
            CREATE TABLE product_properties AS
            SELECT * FROM (VALUES (1, 258), (2, 900), (3, 901)) AS t(sku, category)
        """)
        con.execute("""
            CREATE TABLE product_buy AS
            SELECT * FROM (VALUES
                (10, TIMESTAMP '2022-10-09', 2),
                (10, TIMESTAMP '2022-10-23', 1),
                (20, TIMESTAMP '2022-10-23', 3),
                (20, TIMESTAMP '2022-10-24', 1)
            ) AS t(client_id, timestamp, sku)
        """)
        assert select_feature_categories(con, config) == [900]
