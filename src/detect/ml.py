"""Machine learning anomaly detection (Detection Layer 3).

Trains an unsupervised IsolationForest model on rolling clean historical batches
(60-day window without high-severity incidents) and scores incoming batches
across multi-dimensional statistical feature vectors.
"""

import argparse
import json
from pathlib import Path
from typing import Any
import duckdb
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.config import DB_PATH
from src.detect.findings import Finding, save_findings

THRESHOLDS: dict[str, Any] = {
    "score_percentile": 1.0,  # Flag only if anomaly score < 1st percentile of training scores
    "min_clean_batches": 20,  # Minimum clean historical batches required to train
    "training_window_days": 60,  # Lookback window for training data
    "baseline_window_days": 28,  # Lookback window for baseline medians
}

CANONICAL_COLUMNS: list[str] = [
    "order_id",
    "order_item_id",
    "customer_id",
    "customer_state",
    "order_status",
    "order_purchase_timestamp",
    "product_id",
    "seller_id",
    "price",
    "freight_value",
    "payment_type",
    "payment_installments",
    "payment_value",
]

NUMERIC_COLUMNS: list[str] = [
    "price",
    "freight_value",
    "payment_installments",
    "payment_value",
]


def get_feature_names() -> list[str]:
    """Return ordered list of feature names used by the Isolation Forest."""
    names = ["log_row_count", "duplicate_row_share"]
    names.extend([f"null_share_{col}" for col in CANONICAL_COLUMNS])
    names.extend([f"p50_ratio_{col}" for col in NUMERIC_COLUMNS])
    names.extend([f"p95_ratio_{col}" for col in NUMERIC_COLUMNS])
    return names


def get_baseline_medians(
    con: duckdb.DuckDBPyConnection, batch_date: str, window_days: int = 28
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute baseline median p50 and p95 values for numeric columns over recent batches.

    Args:
        con: Active DuckDB connection.
        batch_date: Target batch date string.
        window_days: Lookback window in days (default: 28).

    Returns:
        Tuple of (dict_p50_medians, dict_p95_medians).
    """
    current_dt = pd.to_datetime(batch_date)
    min_date_str = (current_dt - pd.Timedelta(days=window_days)).strftime("%Y-%m-%d")

    base_cp_rows = con.execute(
        """
        SELECT cp."column", cp.p50, cp.p95
        FROM column_profile cp
        JOIN batch_profile bp ON cp.batch_date = bp.batch_date
        WHERE cp.batch_date < ? AND cp.batch_date >= ? AND bp.row_count >= 20
        """,
        [batch_date, min_date_str],
    ).fetchall()

    p50_vals: dict[str, list[float]] = {}
    p95_vals: dict[str, list[float]] = {}
    for col, p50, p95 in base_cp_rows:
        if col in NUMERIC_COLUMNS:
            if p50 is not None:
                p50_vals.setdefault(col, []).append(float(p50))
            if p95 is not None:
                p95_vals.setdefault(col, []).append(float(p95))

    median_p50 = {
        col: float(np.median(vals)) if vals else 1.0
        for col, vals in p50_vals.items()
    }
    median_p95 = {
        col: float(np.median(vals)) if vals else 1.0
        for col, vals in p95_vals.items()
    }
    return median_p50, median_p95


def extract_batch_features(
    con: duckdb.DuckDBPyConnection,
    batch_date: str,
    median_p50: dict[str, float],
    median_p95: dict[str, float],
) -> np.ndarray | None:
    """Extract a 23-dimensional normalized feature vector for a specific batch.

    Args:
        con: Active DuckDB connection.
        batch_date: Target batch date string.
        median_p50: Baseline median p50 lookup.
        median_p95: Baseline median p95 lookup.

    Returns:
        1D numpy array of feature values, or None if batch profile not found.
    """
    bp_row = con.execute(
        "SELECT row_count, duplicate_row_share FROM batch_profile WHERE batch_date = ?",
        [batch_date],
    ).fetchone()
    if not bp_row:
        return None

    row_count = int(bp_row[0])
    dup_share = float(bp_row[1])

    cp_rows = con.execute(
        """
        SELECT "column", null_share, p50, p95
        FROM column_profile
        WHERE batch_date = ?
        """,
        [batch_date],
    ).fetchall()

    cp_map = {
        r[0]: {
            "null_share": float(r[1]) if r[1] is not None else 0.0,
            "p50": float(r[2]) if r[2] is not None else None,
            "p95": float(r[3]) if r[3] is not None else None,
        }
        for r in cp_rows
    }

    features: list[float] = [
        float(np.log(max(row_count, 1))),
        dup_share,
    ]

    # Null shares for canonical columns (neutral value = 0.0)
    for col in CANONICAL_COLUMNS:
        col_data = cp_map.get(col)
        features.append(col_data["null_share"] if col_data else 0.0)

    # p50 ratios for numeric columns (neutral value = 1.0)
    for col in NUMERIC_COLUMNS:
        col_data = cp_map.get(col)
        base_med = median_p50.get(col, 1.0)
        if col_data and col_data["p50"] is not None and base_med > 0:
            features.append(float(col_data["p50"] / base_med))
        else:
            features.append(1.0)

    # p95 ratios for numeric columns (neutral value = 1.0)
    for col in NUMERIC_COLUMNS:
        col_data = cp_map.get(col)
        base_med = median_p95.get(col, 1.0)
        if col_data and col_data["p95"] is not None and base_med > 0:
            features.append(float(col_data["p95"] / base_med))
        else:
            features.append(1.0)

    return np.array(features, dtype=float)


def get_clean_training_batches(
    con: duckdb.DuckDBPyConnection, batch_date: str, window_days: int = 60
) -> list[str]:
    """Retrieve dates of clean batches in the 60 days before batch_date.

    Batches with high-severity schema or drift findings are excluded from training.

    Args:
        con: Active DuckDB connection.
        batch_date: Current batch date string.
        window_days: Lookback window in days (default: 60).

    Returns:
        List of qualified clean batch dates.
    """
    current_dt = pd.to_datetime(batch_date)
    min_date_str = (current_dt - pd.Timedelta(days=window_days)).strftime("%Y-%m-%d")

    # Check if findings table exists
    has_findings = (
        con.execute(
            "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'findings'"
        ).fetchone()[0]
        > 0
    )

    if has_findings:
        tainted_rows = con.execute(
            """
            SELECT DISTINCT batch_date
            FROM findings
            WHERE severity = 'high' AND layer IN ('schema', 'drift')
            """
        ).fetchall()
        tainted_dates = {r[0] for r in tainted_rows}
    else:
        tainted_dates = set()

    candidate_rows = con.execute(
        """
        SELECT batch_date
        FROM batch_profile
        WHERE batch_date < ? AND batch_date >= ? AND row_count >= 20
        ORDER BY batch_date ASC
        """,
        [batch_date, min_date_str],
    ).fetchall()

    clean_dates = [r[0] for r in candidate_rows if r[0] not in tainted_dates]
    return clean_dates


def check_ml(batch_date: str, db_path: Path | None = None) -> list[Finding]:
    """Execute Layer 3 ML Anomaly Detection using Isolation Forest.

    Args:
        batch_date: Target batch date string ('YYYY-MM-DD').
        db_path: Optional DuckDB database path (defaults to DB_PATH).

    Returns:
        List of Finding instances (empty or single isolation_forest finding).
    """
    target_db = db_path if db_path is not None else DB_PATH
    if not target_db.exists():
        return []

    con = duckdb.connect(str(target_db))
    findings: list[Finding] = []

    try:
        clean_dates = get_clean_training_batches(
            con, batch_date, window_days=THRESHOLDS["training_window_days"]
        )
        # Skip if fewer than minimum required clean training batches
        if len(clean_dates) < THRESHOLDS["min_clean_batches"]:
            return []

        median_p50, median_p95 = get_baseline_medians(
            con, batch_date, window_days=THRESHOLDS["baseline_window_days"]
        )

        # Build training matrix X_train
        training_vectors: list[np.ndarray] = []
        for d in clean_dates:
            vec = extract_batch_features(con, d, median_p50, median_p95)
            if vec is not None:
                training_vectors.append(vec)

        if len(training_vectors) < THRESHOLDS["min_clean_batches"]:
            return []

        X_train = np.vstack(training_vectors)
        today_vec = extract_batch_features(con, batch_date, median_p50, median_p95)
        if today_vec is None:
            return []

        X_today = today_vec.reshape(1, -1)

        # Train IsolationForest model
        model = IsolationForest(random_state=0, contamination="auto")
        model.fit(X_train)

        # Score training batches and compute 1st percentile cutoff
        train_scores = model.score_samples(X_train)
        cutoff = float(np.percentile(train_scores, THRESHOLDS["score_percentile"]))

        # Score today's batch
        today_score = float(model.score_samples(X_today)[0])

        # Flag only if score is lower than the 1st percentile of training batches
        if today_score < cutoff:
            feature_names = get_feature_names()
            train_mins = np.min(X_train, axis=0)
            train_maxs = np.max(X_train, axis=0)
            train_stds = np.maximum(np.std(X_train, axis=0), 1e-4)
            train_medians = np.median(X_train, axis=0)

            # Compute normalized deviation for each feature
            deviations: list[dict[str, Any]] = []
            for j, fname in enumerate(feature_names):
                val = float(today_vec[j])
                t_min = float(train_mins[j])
                t_max = float(train_maxs[j])
                std = float(train_stds[j])

                if val < t_min:
                    dist = (t_min - val) / std
                elif val > t_max:
                    dist = (val - t_max) / std
                else:
                    dist = abs(val - float(train_medians[j])) / std

                deviations.append(
                    {
                        "feature": fname,
                        "value": round(val, 4),
                        "normal_range": [round(t_min, 4), round(t_max, 4)],
                        "train_min": round(t_min, 4),
                        "train_max": round(t_max, 4),
                        "deviation": round(float(dist), 2),
                    }
                )

            deviations.sort(key=lambda d: d["deviation"], reverse=True)
            top_3 = deviations[:3]
            top_drivers = ", ".join(d["feature"] for d in top_3)

            findings.append(
                Finding(
                    batch_date=batch_date,
                    layer="ml",
                    check="isolation_forest",
                    column=None,
                    severity="medium",
                    score=round(float(today_score), 4),
                    message=(
                        f"Isolation Forest flagged batch as anomalous (score: {today_score:.4f} < "
                        f"1st percentile cutoff: {cutoff:.4f}). Top drivers: {top_drivers}."
                    ),
                    evidence={
                        "anomaly_score": round(float(today_score), 4),
                        "cutoff_threshold": round(float(cutoff), 4),
                        "score_percentile": THRESHOLDS["score_percentile"],
                        "training_batches_count": len(training_vectors),
                        "top_features": [
                            {
                                "feature": d["feature"],
                                "value": d["value"],
                                "normal_range": d["normal_range"],
                                "deviation": d["deviation"],
                            }
                            for d in top_3
                        ],
                        "top_feature_deviations": top_3,
                    },
                )
            )

        return findings
    finally:
        con.close()


def run_all_ml_checks(db_path: Path | None = None) -> list[Finding]:
    """Execute ML anomaly checks across all profiled batches in DuckDB.

    Args:
        db_path: Optional DuckDB database path (defaults to DB_PATH).

    Returns:
        List of all generated ML findings.
    """
    target_db = db_path if db_path is not None else DB_PATH
    if not target_db.exists():
        print(f"Database not found at {target_db}.")
        return []

    con = duckdb.connect(str(target_db))
    try:
        dates = [
            r[0]
            for r in con.execute(
                "SELECT batch_date FROM batch_profile ORDER BY batch_date"
            ).fetchall()
        ]
    finally:
        con.close()

    all_findings: list[Finding] = []
    for b_date in dates:
        findings = check_ml(b_date, db_path=target_db)
        save_findings(findings, db_path=target_db, batch_date=b_date, layer="ml")
        for f in findings:
            print(
                f"[{f.batch_date}] [{f.severity.upper()}] {f.check}: {f.message}"
            )
            all_findings.append(f)

    return all_findings


def main() -> None:
    """CLI runner for ML anomaly detection."""
    parser = argparse.ArgumentParser(
        description="Run Layer 3 ML Anomaly Detection on pipeline batch profiles."
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run ML detection across all profiled batches in DuckDB",
    )
    args = parser.parse_args()

    if args.all:
        print("Running Isolation Forest detection on all profiled batches...")
        findings = run_all_ml_checks()
        print(f"ML detection complete. Total findings: {len(findings)}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
