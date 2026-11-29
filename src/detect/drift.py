"""Statistical drift detection (Detection Layer 2).

Monitors data pipeline distributions against a rolling 28-day baseline window.
Detects row volume anomalies (median ratio bounds), null spikes, duplicate row jumps,
numerical median unit shifts, continuous distribution shifts (two-sample KS test),
and categorical drift (top 5 + OTHER Population Stability Index).
"""

import argparse
import json
from pathlib import Path
from typing import Any
import duckdb
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.config import DB_PATH
from src.detect.findings import Finding, save_findings

# Centralized thresholds configuration
THRESHOLDS: dict[str, Any] = {
    "baseline_days_window": 28,
    "min_baseline_batches": 7,
    "min_batch_row_count": 20,
    "row_count_ratio_lower": 0.40,
    "row_count_ratio_upper": 2.50,
    "null_share_delta": 0.10,
    "duplicate_share_delta": 0.05,
    "median_shift_upper": 5.0,
    "median_shift_lower": 0.20,
    "ks_statistic": 0.40,
    "ks_p_value": 0.001,
    "psi_drift": 0.50,
    "psi_high": 1.0,
    "psi_max_share_delta": 0.25,
    "psi_max_distinct": 50,
    "psi_max_distinct_ratio": 0.20,
}


def calculate_psi(
    today_dist: dict[str, float], baseline_dist: dict[str, float], epsilon: float = 0.0001
) -> float:
    """Calculate the Population Stability Index (PSI) between two categorical distributions.

    Args:
        today_dist: Current batch category shares.
        baseline_dist: Baseline average category shares.
        epsilon: Floor smoothing parameter preventing log(0) and division by zero.

    Returns:
        Computed PSI float value.
    """
    all_categories = set(today_dist.keys()) | set(baseline_dist.keys())
    if not all_categories:
        return 0.0

    raw_p = np.array([today_dist.get(cat, 0.0) for cat in all_categories])
    raw_q = np.array([baseline_dist.get(cat, 0.0) for cat in all_categories])

    # Apply epsilon smoothing and re-normalize to valid probability distributions
    smooth_p = np.maximum(raw_p, epsilon)
    smooth_q = np.maximum(raw_q, epsilon)
    p = smooth_p / smooth_p.sum()
    q = smooth_q / smooth_q.sum()

    psi_val = np.sum((p - q) * np.log(p / q))
    return float(psi_val)


def check_drift(batch_date: str, db_path: Path | None = None) -> list[Finding]:
    """Execute Layer 2 Statistical Drift checks against rolling 28-day baseline.

    Args:
        batch_date: Target batch date string ('YYYY-MM-DD').
        db_path: Optional DuckDB database path (defaults to DB_PATH).

    Returns:
        List of Finding instances detailing statistical drift anomalies.
    """
    target_db = db_path if db_path is not None else DB_PATH
    if not target_db.exists():
        return []

    con = duckdb.connect(str(target_db))
    findings: list[Finding] = []

    try:
        # 1. Fetch current batch profile
        bp_row = con.execute(
            "SELECT row_count, duplicate_row_share, columns FROM batch_profile WHERE batch_date = ?",
            [batch_date],
        ).fetchone()
        if not bp_row:
            return []

        curr_row_count = int(bp_row[0])
        curr_dup_share = float(bp_row[1])
        curr_columns = set(json.loads(bp_row[2]))

        # 2. Fetch qualified baseline batches within the 28 days before batch_date
        current_dt = pd.to_datetime(batch_date)
        min_date_str = (
            current_dt - pd.Timedelta(days=THRESHOLDS["baseline_days_window"])
        ).strftime("%Y-%m-%d")

        baseline_batch_rows = con.execute(
            """
            SELECT batch_date, row_count, duplicate_row_share
            FROM batch_profile
            WHERE batch_date < ? AND batch_date >= ? AND row_count >= ?
            ORDER BY batch_date DESC
            """,
            [batch_date, min_date_str, THRESHOLDS["min_batch_row_count"]],
        ).fetchall()

        # Skip detection if fewer than 7 batches meet the criteria
        if len(baseline_batch_rows) < THRESHOLDS["min_baseline_batches"]:
            return []

        baseline_dates = [r[0] for r in baseline_batch_rows]
        base_row_counts = [float(r[1]) for r in baseline_batch_rows]
        base_dup_shares = [float(r[2]) for r in baseline_batch_rows]
        base_date_to_rows = {
            r[0]: float(r[1]) for r in baseline_batch_rows
        }

        # Check 1: Row count ratio vs baseline median
        median_rows = float(np.median(base_row_counts))
        if median_rows > 0:
            row_ratio = float(curr_row_count / median_rows)
            if (
                row_ratio < THRESHOLDS["row_count_ratio_lower"]
                or row_ratio > THRESHOLDS["row_count_ratio_upper"]
            ):
                is_drop = row_ratio < THRESHOLDS["row_count_ratio_lower"]
                severity = "high" if row_ratio < 0.20 else "medium"
                score = min(1.0, round(abs(1.0 - row_ratio), 2))
                msg = (
                    f"Row count dropped to {curr_row_count} ({row_ratio:.1%} of baseline median {median_rows:.0f})."
                    if is_drop
                    else f"Row count surged to {curr_row_count} ({row_ratio:.2f}x of baseline median {median_rows:.0f})."
                )
                findings.append(
                    Finding(
                        batch_date=batch_date,
                        layer="drift",
                        check="row_count_drift",
                        column=None,
                        severity=severity,
                        score=score,
                        message=msg,
                        evidence={
                            "today_rows": curr_row_count,
                            "baseline_median": median_rows,
                            "ratio": round(row_ratio, 4),
                        },
                    )
                )

        # Check 3: Duplicate row share
        base_max_dup = max(base_dup_shares) if base_dup_shares else 0.0
        if curr_dup_share > (base_max_dup + THRESHOLDS["duplicate_share_delta"]):
            delta = curr_dup_share - base_max_dup
            severity = "high" if delta > 0.20 else "medium"
            findings.append(
                Finding(
                    batch_date=batch_date,
                    layer="drift",
                    check="duplicate_row_spike",
                    column=None,
                    severity=severity,
                    score=min(1.0, round(curr_dup_share, 2)),
                    message=f"Duplicate row share spiked to {curr_dup_share:.1%} (baseline max was {base_max_dup:.1%}).",
                    evidence={
                        "today_duplicate_share": curr_dup_share,
                        "baseline_max_duplicate_share": base_max_dup,
                        "delta": round(delta, 4),
                    },
                )
            )

        # 3. Fetch column profiles for current and baseline batches
        curr_cp_rows = con.execute(
            """
            SELECT "column", kind, null_share, p50, top_values
            FROM column_profile
            WHERE batch_date = ?
            """,
            [batch_date],
        ).fetchall()
        curr_col_stats = {
            r[0]: {
                "kind": r[1],
                "null_share": float(r[2]),
                "p50": float(r[3]) if r[3] is not None else None,
                "top_values": json.loads(r[4]) if r[4] is not None else {},
            }
            for r in curr_cp_rows
        }

        # Query baseline column stats
        placeholders = ",".join(["?"] * len(baseline_dates))
        base_cp_rows = con.execute(
            f"""
            SELECT batch_date, "column", kind, null_share, p50, distinct_count, top_values
            FROM column_profile
            WHERE batch_date IN ({placeholders})
            """,
            baseline_dates,
        ).fetchall()

        base_col_stats: dict[str, list[dict[str, Any]]] = {}
        for r in base_cp_rows:
            base_col_stats.setdefault(r[1], []).append(
                {
                    "batch_date": r[0],
                    "kind": r[2],
                    "null_share": float(r[3]),
                    "p50": float(r[4]) if r[4] is not None else None,
                    "distinct_count": int(r[5]) if r[5] is not None else 0,
                    "top_values": json.loads(r[6]) if r[6] is not None else {},
                }
            )

        # Inspect each column present today
        for col in sorted(curr_columns):
            curr_stats = curr_col_stats.get(col)
            base_hist = base_col_stats.get(col, [])
            if not curr_stats or not base_hist:
                continue

            # Skip datetime columns completely (e.g. order_purchase_timestamp)
            if (
                curr_stats["kind"] == "datetime"
                or col == "order_purchase_timestamp"
            ):
                continue

            # Check 2: Null share spike per column
            base_max_null = max(h["null_share"] for h in base_hist)
            if curr_stats["null_share"] > (
                base_max_null + THRESHOLDS["null_share_delta"]
            ):
                null_delta = curr_stats["null_share"] - base_max_null
                severity = (
                    "high"
                    if (null_delta > 0.30 or curr_stats["null_share"] >= 0.50)
                    else "medium"
                )
                findings.append(
                    Finding(
                        batch_date=batch_date,
                        layer="drift",
                        check="null_share_spike",
                        column=col,
                        severity=severity,
                        score=min(1.0, round(null_delta, 2)),
                        message=f"Column '{col}' null share jumped to {curr_stats['null_share']:.1%} (baseline max was {base_max_null:.1%}).",
                        evidence={
                            "today_null_share": curr_stats["null_share"],
                            "baseline_max_null_share": base_max_null,
                            "delta": round(null_delta, 4),
                        },
                    )
                )

            # Check 4: Median shift per numeric column
            if curr_stats["kind"] == "numeric" and curr_stats["p50"] is not None:
                base_p50s = [
                    h["p50"] for h in base_hist if h["p50"] is not None
                ]
                if base_p50s:
                    median_base_p50 = float(np.median(base_p50s))
                    if median_base_p50 != 0.0:
                        ratio = float(curr_stats["p50"] / median_base_p50)
                        if (
                            ratio > THRESHOLDS["median_shift_upper"]
                            or ratio < THRESHOLDS["median_shift_lower"]
                        ):
                            findings.append(
                                Finding(
                                    batch_date=batch_date,
                                    layer="drift",
                                    check="median_shift",
                                    column=col,
                                    severity="high",
                                    score=1.0,
                                    message=f"Median value for '{col}' shifted dramatically (ratio {ratio:.2f}x of baseline median).",
                                    evidence={
                                        "ratio": round(ratio, 4),
                                        "today_p50": curr_stats["p50"],
                                        "baseline_median_p50": median_base_p50,
                                    },
                                )
                            )

            # Check 5: Continuous distribution drift via two-sample KS test (stat > 0.40)
            if curr_stats["kind"] == "numeric":
                today_samples = [
                    r[0]
                    for r in con.execute(
                        'SELECT value FROM column_sample WHERE batch_date = ? AND "column" = ?',
                        [batch_date, col],
                    ).fetchall()
                ]
                base_samples = [
                    r[0]
                    for r in con.execute(
                        f'SELECT value FROM column_sample WHERE batch_date IN ({placeholders}) AND "column" = ?',
                        [*baseline_dates, col],
                    ).fetchall()
                ]

                if len(today_samples) >= 20 and len(base_samples) >= 20:
                    ks_res = ks_2samp(today_samples, base_samples)
                    if (
                        ks_res.statistic > THRESHOLDS["ks_statistic"]
                        and ks_res.pvalue < THRESHOLDS["ks_p_value"]
                    ):
                        severity = (
                            "high" if ks_res.statistic > 0.60 else "medium"
                        )
                        findings.append(
                            Finding(
                                batch_date=batch_date,
                                layer="drift",
                                check="distribution_drift_ks",
                                column=col,
                                severity=severity,
                                score=round(float(ks_res.statistic), 3),
                                message=f"Continuous distribution drift detected on '{col}' (KS statistic = {ks_res.statistic:.3f}, p = {ks_res.pvalue:.4e}).",
                                evidence={
                                    "ks_statistic": round(
                                        float(ks_res.statistic), 4
                                    ),
                                    "p_value": float(ks_res.pvalue),
                                },
                            )
                        )

            # Check 6: Categorical drift via Population Stability Index (PSI)
            # Groups baseline top 5 values + "OTHER"
            if curr_stats["kind"] == "text":
                distinct_counts = [
                    h.get("distinct_count", 0) for h in base_hist
                ]
                distinct_ratios = [
                    h.get("distinct_count", 0)
                    / base_date_to_rows.get(h["batch_date"], 1.0)
                    for h in base_hist
                    if base_date_to_rows.get(h["batch_date"], 0) > 0
                ]

                avg_distinct = (
                    float(np.mean(distinct_counts)) if distinct_counts else 0.0
                )
                avg_ratio = (
                    float(np.mean(distinct_ratios)) if distinct_ratios else 0.0
                )

                # Skip high-cardinality ID columns (order_id, customer_id, etc.)
                if (
                    avg_distinct > THRESHOLDS["psi_max_distinct"]
                    or avg_ratio >= THRESHOLDS["psi_max_distinct_ratio"]
                ):
                    continue

                today_top = curr_stats.get("top_values") or {}
                all_cats = set(today_top.keys())
                for h in base_hist:
                    all_cats.update(h.get("top_values", {}).keys())

                base_cat_shares: dict[str, float] = {}
                for cat in all_cats:
                    shares = [
                        h.get("top_values", {}).get(cat, 0.0) for h in base_hist
                    ]
                    base_cat_shares[cat] = float(np.mean(shares))

                # Identify baseline top 5 categories
                sorted_base_cats = sorted(
                    base_cat_shares.keys(),
                    key=lambda c: base_cat_shares[c],
                    reverse=True,
                )
                top_5_cats = set(sorted_base_cats[:5])

                # Collapse today and baseline into top 5 + "OTHER"
                today_bucketed: dict[str, float] = {}
                for cat, share in today_top.items():
                    bucket = cat if cat in top_5_cats else "OTHER"
                    today_bucketed[bucket] = (
                        today_bucketed.get(bucket, 0.0) + share
                    )

                base_bucketed: dict[str, float] = {}
                for cat, share in base_cat_shares.items():
                    bucket = cat if cat in top_5_cats else "OTHER"
                    base_bucketed[bucket] = (
                        base_bucketed.get(bucket, 0.0) + share
                    )

                psi_score = calculate_psi(today_bucketed, base_bucketed)

                # Largest absolute change in any value's share
                all_buckets = set(today_bucketed.keys()) | set(
                    base_bucketed.keys()
                )
                max_share_delta = (
                    max(
                        abs(
                            today_bucketed.get(b, 0.0)
                            - base_bucketed.get(b, 0.0)
                        )
                        for b in all_buckets
                    )
                    if all_buckets
                    else 0.0
                )

                # Flag only if PSI > 0.50 AND max share change > 0.25
                if (
                    psi_score > THRESHOLDS["psi_drift"]
                    and max_share_delta > THRESHOLDS["psi_max_share_delta"]
                ):
                    severity = (
                        "high"
                        if (
                            psi_score > THRESHOLDS["psi_high"]
                            or max_share_delta > 0.50
                        )
                        else "medium"
                    )
                    score = min(1.0, round(psi_score / 2.0, 2))
                    findings.append(
                        Finding(
                            batch_date=batch_date,
                            layer="drift",
                            check="categorical_drift_psi",
                            column=col,
                            severity=severity,
                            score=score,
                            message=f"Categorical drift on '{col}' (PSI = {psi_score:.3f}, max share delta = {max_share_delta:.1%}).",
                            evidence={
                                "psi": round(float(psi_score), 4),
                                "max_share_delta": round(
                                    float(max_share_delta), 4
                                ),
                                "top_buckets": list(all_buckets),
                            },
                        )
                    )

        return findings
    finally:
        con.close()


def run_all_drift_checks(db_path: Path | None = None) -> list[Finding]:
    """Execute drift checks across all available batch profiles in DuckDB.

    Args:
        db_path: Optional DuckDB database path (defaults to DB_PATH).

    Returns:
        List of all generated drift findings.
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
        findings = check_drift(b_date, db_path=target_db)
        save_findings(
            findings, db_path=target_db, batch_date=b_date, layer="drift"
        )
        for f in findings:
            print(
                f"[{f.batch_date}] [{f.severity.upper()}] {f.check} ({f.column or 'batch'}): {f.message}"
            )
            all_findings.append(f)

    return all_findings


def main() -> None:
    """CLI runner for statistical drift detection checks."""
    parser = argparse.ArgumentParser(
        description="Run Layer 2 Statistical Drift checks on pipeline batch profiles."
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run drift checks across all profiled batches in DuckDB",
    )
    args = parser.parse_args()

    if args.all:
        print("Running drift checks on all profiled batches...")
        findings = run_all_drift_checks()
        print(f"Drift detection complete. Total findings: {len(findings)}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
