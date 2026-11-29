"""Evaluate SilentBreak against injected faults and a naive baseline checker.

For each seed: inject faults, rebuild the database, run the pipeline and detection,
then score SilentBreak and a naive checker against the ground truth.
Seeds 1-3 are used for reporting; seed 42 was used for tuning (no overfitting).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

import duckdb
import pandas as pd

from src.config import DB_PATH, ROOT

GROUND_TRUTH = ROOT / "data" / "ground_truth.csv"
REPORTS_DIR = ROOT / "reports"
EVAL_START = "2017-03-01"  # first date where faults can appear


def run_module(module: str, *args: object) -> None:
    """Run a project module as a subprocess and stop with its output if it fails."""
    cmd = [sys.executable, "-m", module, *[str(a) for a in args]]
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stdout[-2000:])
        print(result.stderr[-3000:])
        raise SystemExit(f"Command failed: {' '.join(cmd)}")


def build(seed: int, days: int) -> None:
    """Inject faults for one seed and rerun the full pipeline and detection."""
    run_module("src.faults.inject", "--rate", 0.25, "--seed", seed)
    run_module("src.ingest.reset_db")
    run_module("src.ingest.flow", "--days", days)
    run_module("src.detect.run", "--all")


def load_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read profiles, incidents and findings from DuckDB."""
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        bp = con.sql("SELECT batch_date, row_count, columns FROM batch_profile ORDER BY batch_date").df()
        cp = con.sql('SELECT batch_date, "column", null_share FROM column_profile').df()
        inc = con.sql("SELECT batch_date FROM incidents WHERE severity <> 'clean'").df()
        fnd = con.sql('SELECT batch_date, "column" FROM findings').df()
    return bp, cp, inc, fnd


def baseline_flags(bp: pd.DataFrame, cp: pd.DataFrame) -> set[str]:
    """Naive checker: compare each batch only with the previous one.

    Flags a batch if row count halves or doubles vs yesterday, any column has more
    than 20% nulls, or the column list differs from yesterday's.
    """
    max_null = cp.groupby("batch_date")["null_share"].max().to_dict()
    flags: set[str] = set()
    prev_count: int | None = None
    prev_cols: set[str] | None = None
    for row in bp.itertuples(index=False):
        raw = row.columns
        cols = set(json.loads(raw) if isinstance(raw, str) else raw)
        if max_null.get(row.batch_date, 0.0) > 0.20:
            flags.add(row.batch_date)
        if prev_count is not None:
            if row.row_count < 0.5 * prev_count or row.row_count > 2.0 * prev_count:
                flags.add(row.batch_date)
            if cols != prev_cols:
                flags.add(row.batch_date)
        prev_count, prev_cols = row.row_count, cols
    return flags


def score(flagged: set[str], gt: pd.DataFrame, dates: list[str],
          fnd: pd.DataFrame | None = None) -> tuple[list[dict], dict]:
    """Score flagged dates against ground truth: per fault type and overall."""
    faulty = dict(zip(gt["batch_date"], gt["fault_type"]))
    per_type = []
    for fault_type, grp in gt.groupby("fault_type"):
        caught = sum(d in flagged for d in grp["batch_date"])
        per_type.append({"fault_type": fault_type, "faults": len(grp), "caught": caught,
                         "recall": caught / len(grp)})
    tp = sum(d in flagged for d in faulty)
    fp = sum(d in flagged for d in dates if d not in faulty)
    clean = sum(d not in faulty for d in dates)
    recall = tp / len(faulty) if faulty else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    overall = {"faults": len(faulty), "caught": tp, "recall": recall, "precision": precision,
               "f1": f1, "false_alarms": fp,
               "false_alarms_per_100_clean": 100 * fp / clean if clean else 0.0}
    if fnd is not None:
        cols_by_date = fnd.groupby("batch_date")["column"].apply(lambda s: set(s.dropna()))
        with_col = gt[(gt["column"] != "") & gt["batch_date"].isin(flagged)]
        right = sum(r.column in cols_by_date.get(r.batch_date, set()) for r in with_col.itertuples())
        overall["column_accuracy"] = right / len(with_col) if len(with_col) else 0.0
    return per_type, overall


def fmt(values: pd.Series, pct: bool = True) -> str:
    """Format mean plus or minus standard deviation."""
    mean, std = values.mean(), values.std(ddof=0)
    return f"{mean:.1%} ± {std:.1%}" if pct else f"{mean:.1f} ± {std:.1f}"


def write_report(df: pd.DataFrame, seeds: list[int]) -> None:
    """Save the raw results as CSV and a readable summary as Markdown."""
    REPORTS_DIR.mkdir(exist_ok=True)
    df.to_csv(REPORTS_DIR / "evaluation.csv", index=False)
    ov = df[df["level"] == "overall"]
    lines = [
        "# SilentBreak evaluation",
        "",
        f"Seeds: {', '.join(map(str, seeds))} (thresholds were tuned on seed 42). Fault rate 25%.",
        f"Faults per seed: about {int(ov['faults'].mean())}. Values are mean ± std across seeds.",
        "",
        "## Overall",
        "",
        "| System | Recall | Precision | F1 | False alarms per 100 clean batches | Right column named |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for system in ["SilentBreak", "Baseline"]:
        s = ov[ov["system"] == system]
        col = fmt(s["column_accuracy"]) if system == "SilentBreak" else "n/a"
        lines.append(f"| {system} | {fmt(s['recall'])} | {fmt(s['precision'])} | {fmt(s['f1'])} | "
                     f"{fmt(s['false_alarms_per_100_clean'], pct=False)} | {col} |")
    pt = df[df["level"] == "fault_type"].groupby(["fault_type", "system"])["recall"].mean().unstack()
    lines += ["", "## Recall by fault type", "", "| Fault type | SilentBreak | Baseline |", "| --- | --- | --- |"]
    for fault_type, row in pt.iterrows():
        lines.append(f"| {fault_type} | {row.get('SilentBreak', 0):.0%} | {row.get('Baseline', 0):.0%} |")
    (REPORTS_DIR / "evaluation.md").write_text("\n".join(lines) + "\n")


def evaluate(seeds: list[int], days: int) -> pd.DataFrame:
    """Run the full evaluation for every seed and write the reports."""
    results: list[dict] = []
    for seed in seeds:
        print(f"Seed {seed}: injecting faults and running the pipeline (a few minutes)...", flush=True)
        build(seed, days)
        bp, cp, inc, fnd = load_tables()
        dates = [d for d in bp["batch_date"] if d >= EVAL_START]
        gt = pd.read_csv(GROUND_TRUTH, dtype=str)
        gt = gt[gt["batch_date"].isin(dates)].copy()
        gt["column"] = gt["column"].fillna("")
        systems = {"SilentBreak": set(inc["batch_date"]) & set(dates),
                   "Baseline": baseline_flags(bp, cp) & set(dates)}
        for system, flagged in systems.items():
            per_type, overall = score(flagged, gt, dates, fnd if system == "SilentBreak" else None)
            for r in per_type:
                results.append({"seed": seed, "system": system, "level": "fault_type", **r})
            results.append({"seed": seed, "system": system, "level": "overall", "fault_type": "ALL", **overall})
            print(f"  {system}: recall {overall['recall']:.1%}, precision {overall['precision']:.1%}, "
                  f"false alarms {overall['false_alarms']}")
    df = pd.DataFrame(results)
    write_report(df, seeds)
    print(f"Report written to {REPORTS_DIR / 'evaluation.md'}")
    return df


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Evaluate SilentBreak against injected faults.")
    parser.add_argument("--seeds", default="1,2,3", help="Comma-separated seeds (default 1,2,3)")
    parser.add_argument("--days", type=int, default=600, help="Days of batches to process (default all)")
    args = parser.parse_args()
    evaluate([int(s) for s in args.seeds.split(",")], args.days)


if __name__ == "__main__":
    main()
