"""Combined detection runner and incident generator.

Executes Layer 1 (Schema), Layer 2 (Drift), and Layer 3 (ML) detection checks,
aggregates findings, and synthesizes them into actionable incident records
persisted in DuckDB.
"""

import argparse
import json
from pathlib import Path
from typing import Any
import duckdb

from src.config import DB_PATH
from src.detect.drift import check_drift
from src.detect.findings import Finding, save_findings
from src.detect.ml import check_ml
from src.detect.schema import check_schema

SEVERITY_ORDER: dict[str, int] = {
    "high": 3,
    "medium": 2,
    "low": 1,
    "clean": 0,
}


def init_incidents_table(con: duckdb.DuckDBPyConnection) -> None:
    """Ensure the incidents table exists in DuckDB.

    Args:
        con: Active DuckDB connection.
    """
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS incidents (
            batch_date VARCHAR PRIMARY KEY,
            severity VARCHAR,
            layers JSON,
            columns JSON,
            summary VARCHAR,
            finding_count BIGINT,
            created_at TIMESTAMP
        );
        """
    )


def save_incident(
    con: duckdb.DuckDBPyConnection,
    batch_date: str,
    severity: str,
    layers: list[str],
    columns: list[str],
    summary: str,
    finding_count: int,
) -> None:
    """Idempotently persist an incident record for a batch date.

    Args:
        con: Active DuckDB connection.
        batch_date: Target batch date string.
        severity: Consolidated incident severity tier.
        layers: List of detection layers that fired.
        columns: List of affected column names.
        summary: Plain-English summary description.
        finding_count: Total number of findings in this incident.
    """
    con.execute("DELETE FROM incidents WHERE batch_date = ?", [batch_date])
    con.execute(
        """
        INSERT INTO incidents (
            batch_date, severity, layers, columns, summary, finding_count, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, current_timestamp)
        """,
        [
            batch_date,
            severity,
            json.dumps(layers),
            json.dumps(columns),
            summary,
            finding_count,
        ],
    )


def detect(
    batch_date: str, db_path: Path | None = None
) -> dict[str, Any] | None:
    """Run all three detection layers and synthesize findings into an incident.

    Args:
        batch_date: Date string of the batch to inspect ('YYYY-MM-DD').
        db_path: Optional DuckDB database path (defaults to DB_PATH).

    Returns:
        Incident summary dictionary, or None if batch profile does not exist.
    """
    target_db = db_path if db_path is not None else DB_PATH
    if not target_db.exists():
        return None

    # 1. Execute all detection layers and save their findings
    schema_findings = check_schema(batch_date, db_path=target_db)
    save_findings(
        schema_findings, db_path=target_db, batch_date=batch_date, layer="schema"
    )

    drift_findings = check_drift(batch_date, db_path=target_db)
    save_findings(
        drift_findings, db_path=target_db, batch_date=batch_date, layer="drift"
    )

    ml_findings = check_ml(batch_date, db_path=target_db)
    save_findings(
        ml_findings, db_path=target_db, batch_date=batch_date, layer="ml"
    )

    all_findings = schema_findings + drift_findings + ml_findings

    # 2. Merge findings into an incident
    con = duckdb.connect(str(target_db))
    try:
        init_incidents_table(con)
        con.execute("BEGIN TRANSACTION")

        if all_findings:
            # Determine highest severity
            max_rank = max(
                SEVERITY_ORDER.get(f.severity.lower(), 1) for f in all_findings
            )
            severity = [s for s, r in SEVERITY_ORDER.items() if r == max_rank][0]

            # Only schema or drift findings can make an incident "high"
            if severity == "high" and not any(
                f.layer in ("schema", "drift") and f.severity.lower() == "high"
                for f in all_findings
            ):
                severity = "medium"

            # Gather affected layers and columns
            layers = sorted(list({f.layer for f in all_findings}))
            columns = sorted(
                list({f.column for f in all_findings if f.column is not None})
            )

            # Generate short summary
            layers_str = ", ".join(layers)
            cols_str = (
                f" affecting {', '.join(columns)}" if columns else ""
            )
            summary = (
                f"{len(all_findings)} anomaly finding(s) detected across [{layers_str}] layer(s){cols_str}."
            )
            finding_count = len(all_findings)
        else:
            severity = "clean"
            layers = []
            columns = []
            summary = "No anomalies detected across schema, drift, or ML layers."
            finding_count = 0

        save_incident(
            con=con,
            batch_date=batch_date,
            severity=severity,
            layers=layers,
            columns=columns,
            summary=summary,
            finding_count=finding_count,
        )

        con.execute("COMMIT")

        return {
            "batch_date": batch_date,
            "severity": severity,
            "layers": layers,
            "columns": columns,
            "summary": summary,
            "finding_count": finding_count,
        }
    except Exception:
        con.execute("ROLLBACK")
        raise
    finally:
        con.close()


def run_all_detection(db_path: Path | None = None) -> list[dict[str, Any]]:
    """Execute detection pipeline across all profiled batches in DuckDB.

    Args:
        db_path: Optional DuckDB database path (defaults to DB_PATH).

    Returns:
        List of incident summary dictionaries.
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

    incidents: list[dict[str, Any]] = []
    for b_date in dates:
        inc = detect(b_date, db_path=target_db)
        if inc:
            incidents.append(inc)
            if inc["finding_count"] > 0:
                print(
                    f"[{inc['batch_date']}] [{inc['severity'].upper()}] Incident: {inc['summary']}"
                )

    return incidents


def main() -> None:
    """CLI runner for full multi-layer detection pipeline."""
    parser = argparse.ArgumentParser(
        description="Run multi-layer data quality detection (Schema, Drift, ML) and synthesize incidents."
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run detection across all profiled batches in DuckDB",
    )
    args = parser.parse_args()

    if args.all:
        print("Running full detection pipeline on all profiled batches...")
        incidents = run_all_detection()
        flagged = [i for i in incidents if i["finding_count"] > 0]
        print(
            f"Detection run complete. Evaluated {len(incidents)} batches; found {len(flagged)} incident(s)."
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
