"""Unit tests for Detection Layer 3 (Isolation Forest ML Anomaly Detection)."""

import json
from pathlib import Path
import duckdb
import pytest

from src.detect.findings import Finding, save_findings
from src.detect.ml import CANONICAL_COLUMNS, NUMERIC_COLUMNS, check_ml


def setup_ml_test_db(tmp_path: Path) -> tuple[Path, duckdb.DuckDBPyConnection]:
    """Initialize DuckDB database with profile tables for ML testing."""
    db_path = tmp_path / "ml_test.duckdb"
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


def seed_ml_batch(
    con: duckdb.DuckDBPyConnection,
    batch_date: str,
    row_count: int = 100,
    dup_share: float = 0.01,
    null_share: float = 0.0,
    price_p50: float = 50.0,
    price_p95: float = 90.0,
) -> None:
    """Helper to insert a single profile snapshot into DuckDB."""
    con.execute(
        """
        INSERT INTO batch_profile (
            batch_date, row_count, columns, dtypes, duplicate_row_share, profiled_at
        ) VALUES (?, ?, ?, ?, ?, current_timestamp)
        """,
        [
            batch_date,
            row_count,
            json.dumps(CANONICAL_COLUMNS),
            json.dumps({col: "float64" if col in NUMERIC_COLUMNS else "object" for col in CANONICAL_COLUMNS}),
            dup_share,
        ],
    )

    for col in CANONICAL_COLUMNS:
        is_num = col in NUMERIC_COLUMNS
        p50 = price_p50 if col == "price" else (10.0 if is_num else None)
        p95 = price_p95 if col == "price" else (20.0 if is_num else None)
        con.execute(
            """
            INSERT INTO column_profile (
                batch_date, "column", kind, null_share, mean, std, min, max,
                p05, p25, p50, p75, p95, distinct_count, top_values
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                batch_date,
                col,
                "numeric" if is_num else "text",
                null_share,
                p50,
                5.0 if is_num else None,
                1.0 if is_num else None,
                p95,
                p50 * 0.5 if is_num else None,
                p50 * 0.8 if is_num else None,
                p50,
                p50 * 1.2 if is_num else None,
                p95,
                None if is_num else 5,
                None if is_num else '{"a": 0.5, "b": 0.5}',
            ],
        )


def test_ml_skips_insufficient_training_batches(tmp_path: Path) -> None:
    """Verify check_ml skips detection when fewer than 20 clean training batches exist."""
    db_path, con = setup_ml_test_db(tmp_path)

    # Seed only 10 historical batches
    for day in range(1, 11):
        seed_ml_batch(con, f"2020-01-{day:02d}")

    target_date = "2020-01-11"
    seed_ml_batch(con, target_date, row_count=5)
    con.close()

    findings = check_ml(target_date, db_path=db_path)
    assert findings == []


def test_ml_excludes_high_severity_batches_from_training(tmp_path: Path) -> None:
    """Verify batches with high-severity findings are excluded from the training set."""
    db_path, con = setup_ml_test_db(tmp_path)

    # Seed 25 batches
    for day in range(1, 26):
        seed_ml_batch(con, f"2020-01-{day:02d}")

    # Mark 8 batches with high severity findings in findings table
    tainted = [
        Finding(
            batch_date=f"2020-01-{day:02d}",
            layer="schema",
            check="missing_column",
            column="price",
            severity="high",
            score=1.0,
            message="Missing price",
            evidence={},
        )
        for day in range(1, 9)
    ]
    save_findings(tainted, db_path=db_path)

    target_date = "2020-01-26"
    seed_ml_batch(con, target_date)
    con.close()

    # Total batches = 25 - 8 tainted = 17 clean (< 20 required), so check_ml skips
    findings = check_ml(target_date, db_path=db_path)
    assert findings == []


def test_ml_detects_outlier_batch(tmp_path: Path) -> None:
    """Verify Isolation Forest flags an extreme multi-dimensional anomaly."""
    db_path, con = setup_ml_test_db(tmp_path)

    # Seed 25 clean historical batches with consistent features
    for day in range(1, 26):
        seed_ml_batch(
            con,
            f"2020-01-{day:02d}",
            row_count=100 + (day % 3),
            null_share=0.0,
            price_p50=50.0,
            price_p95=90.0,
        )

    # Day 26 has severe multi-feature drift: tiny row count, massive nulls, 100x price
    target_date = "2020-01-26"
    seed_ml_batch(
        con,
        target_date,
        row_count=5,
        dup_share=0.45,
        null_share=0.80,
        price_p50=5000.0,
        price_p95=9000.0,
    )
    con.close()

    findings = check_ml(target_date, db_path=db_path)
    assert len(findings) == 1
    f = findings[0]
    assert f.layer == "ml"
    assert f.check == "isolation_forest"
    assert f.severity == "medium"
    assert "top_features" in f.evidence
    assert len(f.evidence["top_features"]) == 3

    for driver in f.evidence["top_features"]:
        assert "feature" in driver
        assert "value" in driver
        assert "normal_range" in driver
        assert isinstance(driver["normal_range"], list)
        assert len(driver["normal_range"]) == 2
        assert driver["normal_range"][0] <= driver["normal_range"][1]


def test_ml_does_not_flag_mild_batch_above_cutoff(tmp_path: Path) -> None:
    """Verify batches with scores above the 1st percentile cutoff are not flagged."""
    db_path, con = setup_ml_test_db(tmp_path)

    # Seed 25 clean historical batches
    for day in range(1, 26):
        seed_ml_batch(
            con,
            f"2020-01-{day:02d}",
            row_count=100 + (day % 5),
            null_share=0.0,
            price_p50=50.0 + (day % 3),
            price_p95=90.0,
        )

    # Day 26 is well within normal variation
    target_date = "2020-01-26"
    seed_ml_batch(
        con,
        target_date,
        row_count=102,
        null_share=0.0,
        price_p50=51.0,
        price_p95=90.0,
    )
    con.close()

    findings = check_ml(target_date, db_path=db_path)
    assert findings == []
