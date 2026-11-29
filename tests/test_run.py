"""Unit tests for combined detection orchestrator and incident synthesizer."""

import json
from pathlib import Path
import duckdb
import pytest

from src.detect.findings import Finding, save_findings
from src.detect.run import detect


@pytest.fixture
def run_test_db(tmp_path: Path) -> Path:
    """Set up database with tables for combined run tests."""
    db_path = tmp_path / "run_test.duckdb"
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
    con.close()
    return db_path


def test_detect_clean_batch_creates_clean_incident(run_test_db: Path) -> None:
    """Verify detect on a healthy batch yields a 'clean' incident record."""
    con = duckdb.connect(str(run_test_db))
    # Seed 10 baseline batches
    for day in range(1, 11):
        d_str = f"2020-01-{day:02d}"
        con.execute(
            "INSERT INTO batch_profile VALUES (?, 100, '[\"price\"]', '{\"price\":\"float64\"}', 0.0, current_timestamp)",
            [d_str],
        )
        con.execute(
            """
            INSERT INTO column_profile (batch_date, "column", kind, null_share, p50)
            VALUES (?, 'price', 'numeric', 0.0, 50.0)
            """,
            [d_str],
        )

    target_date = "2020-01-11"
    con.execute(
        "INSERT INTO batch_profile VALUES (?, 100, '[\"price\"]', '{\"price\":\"float64\"}', 0.0, current_timestamp)",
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

    incident = detect(target_date, db_path=run_test_db)
    assert incident is not None
    assert incident["severity"] == "clean"
    assert incident["finding_count"] == 0


def test_detect_synthesizes_highest_severity_incident(run_test_db: Path) -> None:
    """Verify incident aggregates multiple findings and adopts highest severity."""
    con = duckdb.connect(str(run_test_db))

    for day in range(1, 11):
        d_str = f"2020-01-{day:02d}"
        con.execute(
            "INSERT INTO batch_profile VALUES (?, 100, '[\"price\", \"customer_state\"]', '{\"price\":\"float64\",\"customer_state\":\"object\"}', 0.0, current_timestamp)",
            [d_str],
        )
        con.execute(
            """
            INSERT INTO column_profile (batch_date, "column", kind, null_share, p50)
            VALUES (?, 'price', 'numeric', 0.0, 50.0)
            """,
            [d_str],
        )
        con.execute(
            """
            INSERT INTO column_profile (batch_date, "column", kind, null_share, distinct_count, top_values)
            VALUES (?, 'customer_state', 'text', 0.0, 2, '{"SP":0.7,"RJ":0.3}')
            """,
            [d_str],
        )

    # Target batch has missing column (high) and unexpected column (medium)
    target_date = "2020-01-11"
    con.execute(
        "INSERT INTO batch_profile VALUES (?, 100, '[\"price\", \"new_col\"]', '{\"price\":\"float64\",\"new_col\":\"object\"}', 0.0, current_timestamp)",
        [target_date],
    )
    con.execute(
        """
        INSERT INTO column_profile (batch_date, "column", kind, null_share, p50)
        VALUES (?, 'price', 'numeric', 0.0, 50.0)
        """,
        [target_date],
    )
    con.execute(
        """
        INSERT INTO column_profile (batch_date, "column", kind, null_share, distinct_count, top_values)
        VALUES (?, 'new_col', 'text', 0.0, 2, '{"A":0.5,"B":0.5}')
        """,
        [target_date],
    )
    con.close()

    incident = detect(target_date, db_path=run_test_db)
    assert incident is not None
    assert incident["severity"] == "high"  # Highest severity
    assert "schema" in incident["layers"]
    assert "customer_state" in incident["columns"]
    assert incident["finding_count"] >= 1


def test_detect_idempotency(run_test_db: Path) -> None:
    """Verify running detect twice overwrites the incident without creating duplicates."""
    con = duckdb.connect(str(run_test_db))
    for day in range(1, 10):
        con.execute(
            "INSERT INTO batch_profile VALUES (?, 100, '[\"price\"]', '{\"price\":\"float64\"}', 0.0, current_timestamp)",
            [f"2020-01-{day:02d}"],
        )
        con.execute(
            "INSERT INTO column_profile (batch_date, \"column\", kind, null_share, p50) VALUES (?, 'price', 'numeric', 0.0, 50.0)",
            [f"2020-01-{day:02d}"],
        )
    target_date = "2020-01-10"
    con.execute(
        "INSERT INTO batch_profile VALUES (?, 100, '[\"price\"]', '{\"price\":\"float64\"}', 0.0, current_timestamp)",
        [target_date],
    )
    con.execute(
        "INSERT INTO column_profile (batch_date, \"column\", kind, null_share, p50) VALUES (?, 'price', 'numeric', 0.0, 50.0)",
        [target_date],
    )
    con.close()

    # Run detect twice
    detect(target_date, db_path=run_test_db)
    detect(target_date, db_path=run_test_db)

    con = duckdb.connect(str(run_test_db))
    try:
        count = con.execute("SELECT COUNT(*) FROM incidents WHERE batch_date = ?", [target_date]).fetchone()[0]
        assert count == 1
    finally:
        con.close()
