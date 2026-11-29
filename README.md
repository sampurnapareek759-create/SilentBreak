# SilentBreak

**Catches the data failures that don't crash anything, explains them in plain English, and keeps dashboards honest.**

A renamed column, prices suddenly divided by 1000, half a column gone empty, rows counted twice: none of these break a pipeline. They load fine, and every dashboard downstream quietly shows wrong numbers. SilentBreak profiles every daily batch, compares it with what normal looks like, flags what changed, names the broken column, and asks Gemini to explain the likely cause and fix.

![Overview](docs/overview.png)

## Results

Evaluated on about 123 injected faults per run, across 3 random seeds that were **not** used for tuning (thresholds were tuned on seed 42).

| System | Recall | Precision | F1 | False alarms per 100 clean days | Right column named |
| --- | --- | --- | --- | --- | --- |
| **SilentBreak** | **94.2%** | **91.2%** | **92.7%** | **2.6** | **100%** |
| Naive checker (compares with yesterday) | 54.5% | 62.0% | 58.0% | 9.7 | n/a |

| Fault type | SilentBreak | Naive checker |
| --- | --- | --- |
| Unit change (×100, ÷1000) | 100% | 6% |
| Type change (number → text) | 100% | 10% |
| Category drift | 97% | 8% |
| Partial batch | 100% | 96% |
| Rename / drop column | 100% | 100% |
| Null spike | 91% | 100% |
| Duplicate rows | 60% | 7% |

Gemini's root-cause explanations named the correct fault type for **26 of 26** detected incidents tested.

![Evaluation](docs/evaluation.png)

## How it works

```mermaid
flowchart LR
    A[Daily batch] --> B[Fault injector<br/>for evaluation]
    B --> C[Profiler<br/>health card per batch]
    C --> D[Load into DuckDB<br/>reject schema-breaking batches]
    C --> E[Detection]
    E --> E1[Schema rules<br/>missing, renamed, retyped columns]
    E --> E2[Statistical drift<br/>median shift, KS, PSI, nulls, row count]
    E --> E3[Isolation Forest<br/>backstop]
    E1 & E2 & E3 --> F[Incident<br/>with broken column]
    F --> G[Gemini explanation<br/>cause, impact, fix]
    F --> H[Streamlit dashboard]
    G --> H
```

1. **Pipeline:** the Olist e-commerce dataset (about 112k order items) is split into 599 daily batches and loaded by a Prefect flow into DuckDB. Loading is idempotent: reloading a day never duplicates rows.
2. **Fault injector:** breaks 25% of batches in 8 realistic ways and logs exactly what it did (the ground truth).
3. **Profiler:** writes a health card for every batch (row count, null share, percentiles, top categories), before loading, so even rejected batches are profiled.
4. **Detection, in three layers:**
   - **Schema:** missing, new and retyped columns, plus rename detection (a vanished column and a new one with matching values).
   - **Statistics:** median-shift ratio (catches unit changes), Kolmogorov–Smirnov test, Population Stability Index on low-cardinality columns, null and duplicate jumps, and row count against a 28-day baseline.
   - **Isolation Forest:** trained on recent clean batches, flags only below the 1st percentile of normal scores.
5. **Explanation:** Gemini receives the findings, today's stats against normal, and sample rows, and returns JSON (cause, confidence, fault type, impact, fix, checks). Results are cached per incident, with a template fallback if the API is unavailable.

![Incident explanation](docs/incident.png)

## Design decisions

- **Measure before trusting.** Every check is scored against injected ground truth, and reported on seeds never used for tuning.
- **Cutting alert fatigue.** The first version raised 134 false alarms in 200 days, because Population Stability Index treated ID columns as categories and small daily samples made state counts noisy. Restricting it to low-cardinality columns, grouping rare values, and using a 28-day baseline cut false alarms to 4 with recall unchanged.
- **Profiles, not raw data.** Detection compares compact per-batch profiles, so it stays fast and works on any column without hand-written rules.
- **The LLM explains, it never edits data.** Explanations are cached, validated as JSON, and fall back to a template when the API fails.

## Limitations and next steps

- **Duplicate rows (60% recall):** add a key-based check, since the same `order_id` and `order_item_id` should never appear twice.
- **Seasonality:** the real Black Friday spike (November 2017) is flagged as a medium incident. Add holiday and weekday awareness.
- **Dataset-specific wiring:** detection works on any columns, but ingestion and fault injection are configured for Olist. Next: a config file per dataset and validation on a second dataset.
- **No quarantine yet:** flagged batches are reported but still loaded. Next: hold them back until a human approves a fix.

## Run it yourself

```bash
git clone https://github.com/sampurnapareek759-create/SilentBreak.git
cd SilentBreak
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # add GEMINI_API_KEY and GEMINI_MODEL
```

Download the [Olist Brazilian E-Commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) into `data/raw/`, then:

```bash
prefect server start                                 # in a second terminal
python -m src.ingest.make_batches                    # 599 daily batches
python -m src.faults.inject --rate 0.25 --seed 42    # break 25% of them
python -m src.ingest.flow --days 600                 # load + profile
python -m src.detect.run --all                       # detect incidents
python -m src.explain.llm --all --limit 30           # Gemini explanations
python -m src.eval.evaluate                          # evaluation report
streamlit run app/dashboard.py                       # dashboard
pytest                                               # tests
```

## Tech stack

Python · DuckDB · Prefect · pandas · SciPy · scikit-learn · Google Gemini API · Streamlit · Plotly · pytest

---
Built by [Sampurna Pareek](https://www.linkedin.com/in/sampurna-pareek-49063b32a), B.Tech IT, SKIT Jaipur.
