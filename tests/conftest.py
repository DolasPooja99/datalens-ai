"""
Shared fixtures for all tests.
Creates a temporary DuckDB file with two tables:
  - orders      (numeric + categorical + datetime columns, some nulls, duplicates)
  - tiny        (3 rows — for edge-case tests)
"""

import pytest
import tempfile
import os
import duckdb


@pytest.fixture(scope="session")
def db_path(tmp_path_factory):
    """Session-scoped temp DuckDB with realistic sample data."""
    path = str(tmp_path_factory.mktemp("db") / "test.db")
    conn = duckdb.connect(path)

    conn.execute("""
        CREATE TABLE orders (
            order_id    VARCHAR,
            customer_id VARCHAR,
            order_date  DATE,
            category    VARCHAR,
            status      VARCHAR,
            quantity    INTEGER,
            unit_price  DOUBLE,
            revenue     DOUBLE,
            discount    DOUBLE
        )
    """)

    conn.execute("""
        INSERT INTO orders VALUES
        ('ORD001', 'C01', '2024-01-05', 'Electronics', 'completed',  2, 299.99,  599.98,  0.0),
        ('ORD002', 'C02', '2024-01-10', 'Clothing',    'completed',  1,  49.99,   49.99,  5.0),
        ('ORD003', 'C03', '2024-01-15', 'Electronics', 'cancelled',  3, 199.99,  599.97, 10.0),
        ('ORD004', 'C04', '2024-01-20', 'Food',        'completed',  5,   9.99,   49.95,  0.0),
        ('ORD005', 'C05', '2024-02-01', 'Electronics', 'completed',  1, 999.00,  999.00, 20.0),
        ('ORD006', 'C01', '2024-02-05', 'Clothing',    'pending',    2,  79.99,  159.98,  0.0),
        ('ORD007', 'C02', '2024-02-10', 'Food',        'completed',  4,  12.50,   50.00,  2.5),
        ('ORD008', 'C06', '2024-02-15', 'Electronics', 'completed',  1, 499.00,  499.00,  0.0),
        ('ORD009', 'C07', '2024-03-01', 'Clothing',    'cancelled',  1,  39.99,   39.99,  0.0),
        ('ORD010', 'C08', '2024-03-10', 'Food',        'completed', 10,   5.99,   59.90,  0.0),
        -- duplicate row
        ('ORD010', 'C08', '2024-03-10', 'Food',        'completed', 10,   5.99,   59.90,  0.0),
        -- rows with nulls
        ('ORD011', 'C09', '2024-03-15', NULL,          'completed',  2,   NULL,   30.00,  0.0),
        ('ORD012', 'C10', '2024-03-20', 'Electronics', NULL,         1,  149.99,  NULL,   0.0),
        -- outlier row
        ('ORD013', 'C11', '2024-04-01', 'Electronics', 'completed',  1, 9999.00, 9999.00, 0.0)
    """)

    # Tiny table for edge-case / small-data tests
    conn.execute("""
        CREATE TABLE tiny (
            id    INTEGER,
            value DOUBLE,
            label VARCHAR
        )
    """)
    conn.execute("""
        INSERT INTO tiny VALUES
        (1, 10.0, 'A'),
        (2, 20.0, 'B'),
        (3, 30.0, 'A')
    """)

    conn.close()
    return path
