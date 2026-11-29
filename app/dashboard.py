"""SilentBreak dashboard: pipeline health, incidents with AI explanations, evaluation."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import duckdb  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

from src.config import DB_PATH  # noqa: E402

st.set_page_config(page_title="SilentBreak", page_icon="🛡️", layout="wide")
COLORS = {"clean": "#2e7d6b", "low": "#f2c14e", "medium": "#f29e4c", "high": "#d64545"}


@st.cache_data(ttl=60)
def q(sql: str, params: tuple = ()) -> pd.DataFrame:
    """Run a read-only query against the SilentBreak database."""
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        try:
            return con.execute(sql, list(params)).df()
        except duckdb.CatalogException:
            return pd.DataFrame()


def severity_by_date() -> pd.DataFrame:
    """Daily row counts with each day's incident severity."""
    bp = q("SELECT batch_date, row_count FROM batch_profile ORDER BY batch_date")
    inc = q("SELECT batch_date, severity FROM incidents")
    df = bp.merge(inc, on="batch_date", how="left")
    df["severity"] = df["severity"].fillna("clean")
    df["date"] = pd.to_datetime(df["batch_date"])
    return df


def page_overview() -> None:
    """Headline numbers and the health timeline."""
    st.title("SilentBreak")
    st.caption("Catches data failures that don't crash anything, explains them, and keeps dashboards honest.")
    df = severity_by_date()
    if df.empty:
        st.warning("No data yet. Run the pipeline first.")
        return
    rejected = q("SELECT COUNT(*) AS n FROM load_log WHERE status = 'rejected'")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Batches monitored", len(df))
    c2.metric("Incidents", int((df["severity"] != "clean").sum()))
    c3.metric("High severity", int((df["severity"] == "high").sum()))
    c4.metric("Batches rejected at load", int(rejected["n"].iloc[0]) if not rejected.empty else 0)
    fig = px.bar(df, x="date", y="row_count", color="severity", color_discrete_map=COLORS,
                 labels={"row_count": "Rows in batch", "date": ""}, title="Daily batches, coloured by incident severity")
    fig.update_layout(bargap=0.05, legend_title_text="", height=380)
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("Latest incidents")
    latest = df[df["severity"] != "clean"].sort_values("batch_date", ascending=False).head(10)
    st.dataframe(latest[["batch_date", "severity", "row_count"]], hide_index=True, use_container_width=True)


def show_explanation(batch_date: str) -> None:
    """Show the stored Gemini explanation, or offer to create one."""
    ex = q("SELECT source, explanation FROM explanations WHERE batch_date = ?", (batch_date,))
    if ex.empty:
        st.info("No AI explanation yet for this incident.")
        if st.button("Explain with Gemini"):
            from src.explain.llm import explain
            with st.spinner("Asking Gemini..."):
                explain(batch_date)
            st.cache_data.clear()
            st.rerun()
        return
    e = json.loads(ex["explanation"].iloc[0])
    label = "Gemini" if ex["source"].iloc[0] == "gemini" else "Template (Gemini unavailable)"
    st.markdown(f"**Likely cause** ({label}, confidence: {e['confidence']})")
    st.write(e["likely_cause"])
    a, b = st.columns(2)
    a.markdown(f"**Fault type:** `{e['fault_category']}`")
    a.markdown(f"**Impact:** {e['impact']}")
    b.markdown(f"**Suggested fix:** {e['suggested_fix']}")
    st.markdown("**Checks before releasing the batch**")
    for c in e.get("checks_to_confirm", []):
        st.markdown(f"- {c}")


def column_trend(batch_date: str, column: str) -> None:
    """Chart a column's median (or null share) around the incident date."""
    start = (datetime.fromisoformat(batch_date) - timedelta(days=45)).strftime("%Y-%m-%d")
    end = (datetime.fromisoformat(batch_date) + timedelta(days=7)).strftime("%Y-%m-%d")
    cp = q('SELECT batch_date, p50, null_share FROM column_profile WHERE "column" = ? '
           "AND batch_date BETWEEN ? AND ? ORDER BY batch_date", (column, start, end))
    if cp.empty:
        st.caption(f"No profile history for {column}.")
        return
    metric = "p50" if cp["p50"].notna().sum() > 5 else "null_share"
    cp["date"] = pd.to_datetime(cp["batch_date"])
    cp["day"] = cp["batch_date"].eq(batch_date).map({True: "incident day", False: "normal day"})
    fig = px.scatter(cp, x="date", y=metric, color="day",
                     color_discrete_map={"incident day": COLORS["high"], "normal day": "#8a8f98"},
                     title=f"{column}: {'median value' if metric == 'p50' else 'share of nulls'} per day",
                     labels={metric: "", "date": ""})
    fig.update_traces(marker_size=9)
    fig.update_layout(height=320, legend_title_text="")
    st.plotly_chart(fig, use_container_width=True)


def page_incidents() -> None:
    """Pick an incident and see its findings, explanation and evidence chart."""
    st.title("Incidents")
    inc = q("SELECT batch_date, severity FROM incidents WHERE severity <> 'clean' ORDER BY batch_date DESC")
    if inc.empty:
        st.success("No incidents.")
        return
    labels = [f"{r.batch_date}  ({r.severity})" for r in inc.itertuples()]
    choice = st.selectbox("Incident", labels)
    batch_date = choice.split()[0]
    f = q('SELECT layer, "check", "column", severity, message FROM findings WHERE batch_date = ? ORDER BY layer',
          (batch_date,))
    st.subheader("What the monitor found")
    st.dataframe(f, hide_index=True, use_container_width=True)
    st.subheader("AI root-cause explanation")
    show_explanation(batch_date)
    cols = [c for c in f["column"].dropna().unique()] if not f.empty else []
    if cols:
        st.subheader("Evidence")
        column_trend(batch_date, st.selectbox("Column", cols))


def page_evaluation() -> None:
    """Show the evaluation report against the naive baseline."""
    st.title("Evaluation")
    md = ROOT / "reports" / "evaluation.md"
    csv = ROOT / "reports" / "evaluation.csv"
    if not md.exists():
        st.warning("Run python -m src.eval.evaluate first.")
        return
    if csv.exists():
        df = pd.read_csv(csv)
        pt = df[df["level"] == "fault_type"].groupby(["fault_type", "system"], as_index=False)["recall"].mean()
        fig = px.bar(pt, x="recall", y="fault_type", color="system", barmode="group", orientation="h",
                     color_discrete_map={"SilentBreak": COLORS["clean"], "Baseline": "#b0b4bb"},
                     labels={"recall": "Share of faults caught", "fault_type": ""},
                     title="Recall by fault type: SilentBreak vs a naive checker")
        fig.update_layout(height=420, xaxis_tickformat=".0%", legend_title_text="")
        st.plotly_chart(fig, use_container_width=True)
    st.markdown(md.read_text().replace("# SilentBreak evaluation", ""))


PAGES = {"Overview": page_overview, "Incidents": page_incidents, "Evaluation": page_evaluation}
page = st.sidebar.radio("SilentBreak", list(PAGES))
st.sidebar.caption("Data pipeline monitor · portfolio project by Sampurna Pareek")
PAGES[page]()
