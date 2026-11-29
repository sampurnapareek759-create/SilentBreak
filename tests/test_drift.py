"""Unit tests for Detection Layer 2 (Statistical Drift Checks)."""

import json
from pathlib import Path
import duckdb
import numpy as np
import pytest

from src.detect.drift import check_drift


def setup_drift_test_db(tmp_path: Path) -> tuple[Path, duckdb.DuckDBPyConnection]:
    """Helper to initialize database and tables for drift tests."""
    db_path = tmp_path / "drift_test.duckdb"
    con = duckdb.connect(str(db_path))

    con.execute(
        """
        CREATE TABLE batch_profile (
            batch_date VARCHAR PRIMARY KEY,
            row_count BIGINT,
            columns JSON,
            dtypes JSON,
            duplicate_row_share DOUBLE,
            profiled_at TIMESTAMP
        );
        CREATE TABLE column_profile (
            batch_date VARCHAR,
            "column" VARCHAR,
            kind VARCHAR,
            null_share DOUBLE,
            mean DOUBLE,
            std DOUBLE,
            min DOUBLE,
            max DOUBLE,
            p05 DOUBLE,
            p25 DOUBLE,
            p50 DOUBLE,
            p75 DOUBLE,
            p95 DOUBLE,
            distinct_count BIGINT,
            top_values JSON
        );
        CREATE TABLE column_sample (
            batch_date VARCHAR,
            "column" VARCHAR,
            value DOUBLE
        );
        """
    )
    return db_path, con


def seed_baseline_drift(
    con: duckdb.DuckDBPyConnection,
    n_days: int = 10,
    row_count: int = 100,
    dup_share: float = 0.01,
    null_share: float = 0.02,
    price_p50: float = 50.0,
    cat_shares: dict[str, float] | None = None,
) -> None:
    """Helper to populate n baseline batches with stable distributions."""
    cols = ["order_id", "price", "payment_type"]
    dtypes = {"order_id": "object", "price": "float64", "payment_type": "object"}
    top_v = cat_shares or {"credit_card": 0.80, "boleto": 0.20}

    for day in range(1, n_days + 1):
        d_str = f"2020-01-{day:02d}"
        con.execute(
            """
            INSERT INTO batch_profile (
                batch_date, row_count, columns, dtypes, duplicate_row_share, profiled_at
            ) VALUES (?, ?, ?, ?, ?, current_timestamp)
            """,
            [d_str, row_count, json.dumps(cols), json.dumps(dtypes), dup_share],
        )

        # price (numeric)
        con.execute(
            """
            INSERT INTO column_profile (
                batch_date, "column", kind, null_share, mean, std, min, max,
                p05, p25, p50, p75, p95, distinct_count, top_values
            ) VALUES (?, 'price', 'numeric', ?, 50.0, 10.0, 10.0, 100.0,
                      20.0, 35.0, ?, 65.0, 80.0, NULL, NULL)
            """,
            [d_str, null_share, price_p50],
        )

        # payment_type (text)
        con.execute(
            """
            INSERT INTO column_profile (
                batch_date, "column", kind, null_share, mean, std, min, max,
                p05, p25, p50, p75, p95, distinct_count, top_values
            ) VALUES (?, 'payment_type', 'text', 0.0, NULL, NULL, NULL, NULL,
                      NULL, NULL, NULL, NULL, NULL, 2, ?)
            """,
            [d_str, json.dumps(top_v)],
        )

        # price samples: standard normal centered at 50
        samples = np.random.default_rng(day).normal(50.0, 10.0, 50).tolist()
        sample_rows = [(d_str, "price", float(v)) for v in samples]
        con.executemany('INSERT INTO column_sample VALUES (?, ?, ?)', sample_rows)


def test_row_count_drop_drift(tmp_path: Path) -> None:
    """Verify check_drift flags a severe row count drop (partial batch)."""
    db_path, con = setup_drift_test_db(tmp_path)
    seed_baseline_drift(con, n_days=10, row_count=100)

    # Day 11 arrives with only 10 rows (10% of baseline median)
    target_date = "2020-01-11"
    con.execute(
        """
        INSERT INTO batch_profile VALUES (?, 10, '["price"]', '{"price":"float64"}', 0.0, current_timestamp)
        """,
        [target_date],
    )
    con.execute(
        """
        INSERT INTO column_profile (batch_date, "column", kind, null_share, p50)
        VALUES (?, 'price', 'numeric', 0.0, 50.0)
        """,
        [target_date],
    )
    con.close()

    findings = check_drift(target_date, db_path=db_path)
    assert any(f.check == "row_count_drift" and f.severity == "high" for f in findings)


def test_null_spike_drift(tmp_path: Path) -> None:
    """Verify check_drift flags a spike in null share."""
    db_path, con = setup_drift_test_db(tmp_path)
    seed_baseline_drift(con, n_days=10, null_share=0.01)

    # Day 11 arrives with 60% nulls
    target_date = "2020-01-11"
    con.execute(
        """
        INSERT INTO batch_profile VALUES (?, 100, '["price"]', '{"price":"float64"}', 0.0, current_timestamp)
        """,
        [target_date],
    )
    con.execute(
        """
        INSERT INTO column_profile (batch_date, "column", kind, null_share, p50)
        VALUES (?, 'price', 'numeric', 0.60, 50.0)
        """,
        [target_date],
    )
    con.close()

    findings = check_drift(target_date, db_path=db_path)
    null_findings = [f for f in findings if f.check == "null_share_spike"]
    assert len(null_findings) == 1
    assert null_findings[0].column == "price"
    assert null_findings[0].severity == "high"


def test_duplicate_row_spike_drift(tmp_path: Path) -> None:
    """Verify check_drift flags a jump in duplicate row share."""
    db_path, con = setup_drift_test_db(tmp_path)
    seed_baseline_drift(con, n_days=10, dup_share=0.02)

    # Day 11 arrives with 35% duplicate rows
    target_date = "2020-01-11"
    con.execute(
        """
        INSERT INTO batch_profile VALUES (?, 100, '["price"]', '{"price":"float64"}', 0.35, current_timestamp)
        """,
        [target_date],
    )
    con.execute(
        """
        INSERT INTO column_profile (batch_date, "column", kind, null_share, p50)
        VALUES (?, 'price', 'numeric', 0.0, 50.0)
        """,
        [target_date],
    )
    con.close()

    findings = check_drift(target_date, db_path=db_path)
    dup_findings = [f for f in findings if f.check == "duplicate_row_spike"]
    assert len(dup_findings) == 1
    assert dup_findings[0].severity == "high"


def test_median_shift_drift(tmp_path: Path) -> None:
    """Verify check_drift flags a 100x median price shift with high severity."""
    db_path, con = setup_drift_test_db(tmp_path)
    seed_baseline_drift(con, n_days=10, price_p50=50.0)

    # Day 11 arrives with price multiplied by 100 (p50 = 5000.0)
    target_date = "2020-01-11"
    con.execute(
        """
        INSERT INTO batch_profile VALUES (?, 100, '["price"]', '{"price":"float64"}', 0.0, current_timestamp)
        """,
        [target_date],
    )
    con.execute(
        """
        INSERT INTO column_profile (batch_date, "column", kind, null_share, p50)
        VALUES (?, 'price', 'numeric', 0.0, 5000.0)
        """,
        [target_date],
    )
    con.close()

    findings = check_drift(target_date, db_path=db_path)
    shift_findings = [f for f in findings if f.check == "median_shift"]
    assert len(shift_findings) == 1
    assert shift_findings[0].severity == "high"
    assert shift_findings[0].evidence["ratio"] == 100.0


def test_distribution_drift_ks(tmp_path: Path) -> None:
    """Verify check_drift detects continuous distribution shifts via KS test."""
    db_path, con = setup_drift_test_db(tmp_path)
    seed_baseline_drift(con, n_days=10, price_p50=50.0)

    # Day 11 arrives with price samples drawn from a completely different distribution (mean 500)
    target_date = "2020-01-11"
    con.execute(
        """
        INSERT INTO batch_profile VALUES (?, 100, '["price"]', '{"price":"float64"}', 0.0, current_timestamp)
        """,
        [target_date],
    )
    con.execute(
        """
        INSERT INTO column_profile (batch_date, "column", kind, null_share, p50)
        VALUES (?, 'price', 'numeric', 0.0, 500.0)
        """,
        [target_date],
    )
    samples = np.random.default_rng(99).normal(500.0, 50.0, 50).tolist()
    sample_rows = [(target_date, "price", float(v)) for v in samples]
    con.executemany('INSERT INTO column_sample VALUES (?, ?, ?)', sample_rows)
    con.close()

    findings = check_drift(target_date, db_path=db_path)
    ks_findings = [f for f in findings if f.check == "distribution_drift_ks"]
    assert len(ks_findings) == 1
    assert ks_findings[0].evidence["ks_statistic"] > 0.30
    assert ks_findings[0].evidence["p_value"] < 0.001


def test_categorical_drift_psi(tmp_path: Path) -> None:
    """Verify check_drift detects categorical shift via Population Stability Index (PSI)."""
    db_path, con = setup_drift_test_db(tmp_path)
    seed_baseline_drift(con, n_days=10, cat_shares={"credit_card": 0.80, "boleto": 0.20})

    # Day 11 arrives with voucher dominating (voucher 90%, credit_card 10%)
    target_date = "2020-01-11"
    con.execute(
        """
        INSERT INTO batch_profile VALUES (?, 100, '["payment_type"]', '{"payment_type":"object"}', 0.0, current_timestamp)
        """,
        [target_date],
    )
    con.execute(
        """
        INSERT INTO column_profile (batch_date, "column", kind, null_share, top_values)
        VALUES (?, 'payment_type', 'text', 0.0, '{"voucher": 0.90, "credit_card": 0.10}')
        """,
        [target_date],
    )
    con.close()

    findings = check_drift(target_date, db_path=db_path)
    psi_findings = [f for f in findings if f.check == "categorical_drift_psi"]
    assert len(psi_findings) == 1
    assert psi_findings[0].severity == "high"
    assert psi_findings[0].evidence["psi"] > 1.0


def test_high_cardinality_id_column_skips_psi(tmp_path: Path) -> None:
    """Verify high-cardinality ID columns (e.g. order_id) are excluded from PSI drift."""
    db_path, con = setup_drift_test_db(tmp_path)

    # Seed 10 baseline batches where order_id has 100 unique values per batch
    for day in range(1, 11):
        d_str = f"2020-01-{day:02d}"
        con.execute(
            """
            INSERT INTO batch_profile VALUES (?, 100, '["order_id"]', '{"order_id":"object"}', 0.0, current_timestamp)
            """,
            [d_str],
        )
        # 100 distinct values in 100 rows -> distinct_count / row_count = 1.0 > 0.2
        top_10 = {f"ord_{day}_{i}": 0.01 for i in range(10)}
        con.execute(
            """
            INSERT INTO column_profile (batch_date, "column", kind, null_share, distinct_count, top_values)
            VALUES (?, 'order_id', 'text', 0.0, 100, ?)
            """,
            [d_str, json.dumps(top_10)],
        )

    # Day 11 arrives with completely new unique IDs
    target_date = "2020-01-11"
    con.execute(
        """
        INSERT INTO batch_profile VALUES (?, 100, '["order_id"]', '{"order_id":"object"}', 0.0, current_timestamp)
        """,
        [target_date],
    )
    new_top_10 = {f"new_ord_{i}": 0.01 for i in range(10)}
    con.execute(
        """
        INSERT INTO column_profile (batch_date, "column", kind, null_share, distinct_count, top_values)
        VALUES (?, 'order_id', 'text', 0.0, 100, ?)
        """,
        [target_date, json.dumps(new_top_10)],
    )
    con.close()

    findings = check_drift(target_date, db_path=db_path)
    # Must NOT generate any categorical_drift_psi finding for order_id
    assert not any(f.check == "categorical_drift_psi" and f.column == "order_id" for f in findings)
