"""Plain-English root-cause explanations for incidents, written by Gemini.

Gemini only explains; it never changes data. If the API fails or returns bad JSON,
a template explanation built from the findings is used instead.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timedelta

import duckdb
import pandas as pd

from src.config import DB_PATH

try:
    from src.config import active_batch_dir
except ImportError:  # older config without the helper
    from src.config import BATCHES_FAULTY_DIR

    def active_batch_dir():
        return BATCHES_FAULTY_DIR

FAULT_TYPES = ["rename_column", "drop_column", "null_spike", "unit_change",
               "duplicate_rows", "category_drift", "partial_batch", "type_change"]

IMPACT = {
    "price": ["Revenue dashboard", "Average order value"],
    "payment_value": ["Revenue dashboard", "Payments mix"],
    "payment_type": ["Payments mix"],
    "freight_value": ["Shipping cost report"],
    "customer_state": ["Regional sales map"],
    "order_status": ["Order funnel"],
}

CHECK_TO_FAULT = [("rename", "rename_column"), ("missing", "drop_column"),
                  ("dtype", "type_change"), ("median_shift", "unit_change"),
                  ("duplicate", "duplicate_rows"), ("null", "null_spike"),
                  ("categorical", "category_drift"), ("row_count", "partial_batch")]


def _rows(con: duckdb.DuckDBPyConnection, sql: str, params: list) -> list[dict]:
    """Run a query and return a list of dicts."""
    cur = con.execute(sql, params)
    names = [d[0] for d in cur.description]
    return [dict(zip(names, r)) for r in cur.fetchall()]


def gather_context(con: duckdb.DuckDBPyConnection, batch_date: str) -> dict:
    """Collect the evidence for one batch: findings, stats vs baseline, sample rows."""
    start = (datetime.fromisoformat(batch_date) - timedelta(days=28)).strftime("%Y-%m-%d")
    findings = _rows(con, 'SELECT layer, "check", "column", severity, message FROM findings '
                          'WHERE batch_date = ?', [batch_date])
    cols = sorted({f["column"] for f in findings if f["column"]})
    ctx: dict = {"batch_date": batch_date, "findings": findings, "columns": {}}
    bp = _rows(con, "SELECT row_count FROM batch_profile WHERE batch_date = ?", [batch_date])
    base_rc = _rows(con, "SELECT median(row_count) AS m FROM batch_profile "
                         "WHERE batch_date < ? AND batch_date >= ?", [batch_date, start])
    ctx["row_count_today"] = bp[0]["row_count"] if bp else None
    ctx["row_count_normal"] = base_rc[0]["m"] if base_rc else None
    for col in cols:
        today = _rows(con, 'SELECT kind, null_share, p05, p50, p95, top_values FROM column_profile '
                           'WHERE batch_date = ? AND "column" = ?', [batch_date, col])
        normal = _rows(con, 'SELECT median(null_share) AS null_share, median(p50) AS p50, '
                            'median(p95) AS p95 FROM column_profile WHERE batch_date < ? '
                            'AND batch_date >= ? AND "column" = ?', [batch_date, start, col])
        ctx["columns"][col] = {"today": today[0] if today else "column missing today",
                               "normal": normal[0] if normal else None}
    path = active_batch_dir() / f"{batch_date}.parquet"
    if path.exists():
        ctx["sample_rows"] = pd.read_parquet(path).head(5).to_dict(orient="records")
    impacted = sorted({d for c in cols for d in IMPACT.get(c, [])})
    ctx["impacted_dashboards"] = impacted or ["All dashboards built on the orders table"]
    return ctx


def build_prompt(ctx: dict) -> str:
    """Build the instruction and evidence sent to Gemini."""
    return (
        "You are a data reliability engineer. A daily batch of e-commerce orders was flagged "
        "by an automated monitor. Explain the most likely root cause using ONLY the evidence.\n\n"
        f"Evidence (JSON):\n{json.dumps(ctx, default=str)[:12000]}\n\n"
        "Return JSON only, with these keys:\n"
        '- "likely_cause": 1-2 sentences that cite the key numbers\n'
        '- "confidence": "low", "medium" or "high"\n'
        f'- "fault_category": one of {FAULT_TYPES + ["other"]}\n'
        '- "impact": 1 sentence naming the affected dashboards\n'
        '- "suggested_fix": 1-2 sentences (may include a SQL snippet)\n'
        '- "checks_to_confirm": a list of up to 3 short checks a human should do\n'
    )


def call_gemini(prompt: str) -> dict:
    """Send the prompt to Gemini and return the parsed JSON answer."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    resp = client.models.generate_content(
        model=os.environ["GEMINI_MODEL"],
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.2),
    )
    return json.loads(resp.text)


def validate(ans: dict) -> dict:
    """Make sure every key exists and the category is one we know."""
    needed = ["likely_cause", "confidence", "fault_category", "impact", "suggested_fix", "checks_to_confirm"]
    missing = [k for k in needed if k not in ans]
    if missing:
        raise ValueError(f"Gemini answer missing keys: {missing}")
    if ans["fault_category"] not in FAULT_TYPES:
        ans["fault_category"] = "other"
    return ans


def fallback(ctx: dict) -> dict:
    """Template explanation used when Gemini is unavailable."""
    top = ctx["findings"][0] if ctx["findings"] else {"check": "", "message": "No findings."}
    category = next((ft for key, ft in CHECK_TO_FAULT if key in str(top["check"])), "other")
    return {"likely_cause": top["message"], "confidence": "low", "fault_category": category,
            "impact": "Affects: " + ", ".join(ctx["impacted_dashboards"]),
            "suggested_fix": "Check the upstream source for this batch before releasing it.",
            "checks_to_confirm": ["Compare with the previous day's file", "Ask the source team"]}


def explain(batch_date: str, refresh: bool = False) -> dict:
    """Return the cached explanation for a batch, or create and store a new one."""
    with duckdb.connect(str(DB_PATH)) as con:
        con.execute("CREATE TABLE IF NOT EXISTS explanations (batch_date VARCHAR, source VARCHAR, "
                    "model VARCHAR, explanation JSON, created_at TIMESTAMP)")
        cached = con.execute("SELECT explanation FROM explanations WHERE batch_date = ?",
                             [batch_date]).fetchone()
        if cached and not refresh:
            return json.loads(cached[0])
        ctx = gather_context(con, batch_date)
        source, ans = "gemini", None
        for attempt in range(2):
            try:
                ans = validate(call_gemini(build_prompt(ctx)))
                break
            except Exception as err:  # noqa: BLE001 - any API or parsing problem
                print(f"  Gemini attempt {attempt + 1} failed for {batch_date}: {err}")
        if ans is None:
            source, ans = "fallback", fallback(ctx)
        con.execute("DELETE FROM explanations WHERE batch_date = ?", [batch_date])
        con.execute("INSERT INTO explanations VALUES (?, ?, ?, ?, ?)",
                    [batch_date, source, os.environ.get("GEMINI_MODEL", ""), json.dumps(ans), datetime.now()])
    return ans


def accuracy() -> None:
    """Compare Gemini's fault_category with the injected fault type."""
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        df = con.sql("SELECT e.batch_date, e.source, json_extract_string(e.explanation, '$.fault_category') AS predicted, "
                     "g.fault_type AS actual FROM explanations e JOIN read_csv_auto('data/ground_truth.csv') g "
                     "ON e.batch_date = g.batch_date::VARCHAR").df()
    if df.empty:
        print("No explanations for real faults yet.")
        return
    df["correct"] = df["predicted"] == df["actual"]
    print(f"Root-cause accuracy: {df['correct'].mean():.1%} on {len(df)} faults")
    print(df.groupby("actual")["correct"].agg(["mean", "count"]).round(2).to_string())


def main() -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description="Explain incidents with Gemini.")
    p.add_argument("--date", help="Explain one batch date, e.g. 2017-03-09")
    p.add_argument("--all", action="store_true", help="Explain flagged incidents")
    p.add_argument("--limit", type=int, default=30, help="Maximum incidents with --all")
    p.add_argument("--refresh", action="store_true", help="Ignore cached explanations")
    p.add_argument("--accuracy", action="store_true", help="Score categories vs ground truth")
    a = p.parse_args()
    if a.date:
        print(json.dumps(explain(a.date, a.refresh), indent=2))
    elif a.all:
        with duckdb.connect(str(DB_PATH), read_only=True) as con:
            dates = [r[0] for r in con.execute("SELECT batch_date FROM incidents WHERE severity <> 'clean' "
                                               "ORDER BY batch_date LIMIT ?", [a.limit]).fetchall()]
        for d in dates:
            ans = explain(d, a.refresh)
            print(f"{d}: [{ans['fault_category']}] {ans['likely_cause'][:110]}")
            time.sleep(4)  # stay under free-tier rate limits
    elif a.accuracy:
        accuracy()
    else:
        p.print_help()


if __name__ == "__main__":
    main()
