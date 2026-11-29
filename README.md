<div align="center">

# 🛡️ SilentBreak

### Your pipeline didn't crash. Your numbers are still wrong.
**SilentBreak catches silent data failures, names the broken column, and explains the cause with AI, before anyone trusts a bad dashboard.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![DuckDB](https://img.shields.io/badge/DuckDB-FFF000?logo=duckdb&logoColor=black)
![Prefect](https://img.shields.io/badge/Prefect-024DFD?logo=prefect&logoColor=white)
![scikit--learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini_API-8E75B2?logo=googlegemini&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)

| 🎯 Recall | ✅ Precision | 🔕 False alarms | 📍 Right column named | 🤖 AI root cause correct |
| :---: | :---: | :---: | :---: | :---: |
| **94%** | **91%** | **3.7× fewer** than a naive checker | **100%** | **26 / 26** |

</div>

---

## 🔍 The problem

Data pipelines rarely fail loudly. They fail **silently**: the file loads, the job is green, and the dashboard is wrong.

| What happened upstream | What the pipeline did | What the dashboard showed |
| --- | --- | --- |
| Prices sent in thousands instead of reais | Loaded fine ✅ | Revenue down **99.9%** |
| `customer_state` column dropped | Loaded fine ✅ | Regional map **empty** |
| Same rows sent twice | Loaded fine ✅ | Sales up **32%** |
| 87% of payments relabelled "voucher" | Loaded fine ✅ | Payment mix **flipped** |

SilentBreak was tested on exactly these failures, injected 120+ times per run in 8 different ways.

## ✨ What it does

1. **Learns normal:** writes a health card for every daily batch (row count, nulls, percentiles, top categories).
2. **Spots what changed,** in three layers:
   - 🧱 **Schema rules:** missing, renamed and retyped columns
   - 📊 **Statistics:** median-shift ratio, Kolmogorov–Smirnov, Population Stability Index, null and duplicate jumps, row count
   - 🌲 **Isolation Forest:** a machine-learning backstop for unusual combinations
3. **Raises an incident** that names the broken column.
4. **Explains it with Gemini:** likely cause, confidence, impacted dashboards, suggested fix, and checks before release.

## 📸 See it

| Pipeline health | AI root-cause explanation |
| :---: | :---: |
| ![Overview](docs/overview.png) | ![Incident](docs/incident.png) |
| **The evidence** | **Proof it works** |
| ![Evidence](docs/evidence.png) | ![Evaluation](docs/evaluation.png) |

## 📈 Results

Measured on 3 random seeds that were **never used for tuning** (thresholds were tuned on seed 42). About 123 faults per seed, fault rate 25%.

| | SilentBreak | Naive checker (compares with yesterday) |
| --- | :---: | :---: |
| Recall | **94.2%** | 54.5% |
| Precision | **91.2%** | 62.0% |
| F1 | **92.7%** | 58.0% |
| False alarms per 100 clean days | **2.6** | 9.7 |

| Fault type | SilentBreak | Naive checker |
| --- | :---: | :---: |
| Unit change (×100, ÷1000) | **100%** | 6% |
| Type change (number → text) | **100%** | 10% |
| Category drift | **97%** | 8% |
| Partial batch | **100%** | 96% |
| Renamed / dropped column | **100%** | 100% |
| Null spike | **91%** | 100% |
| Duplicate rows | **60%** | 7% |

## 🏗️ Architecture

```mermaid
flowchart LR
    A[Daily batch] --> P[Profiler<br/>health card]
    P --> L[DuckDB<br/>idempotent load]
    P --> D{Detection}
    D --> S[Schema rules]
    D --> T[Statistical drift]
    D --> M[Isolation Forest]
    S & T & M --> I[Incident<br/>+ broken column]
    I --> G[Gemini<br/>cause, impact, fix]
    I --> UI[Streamlit dashboard]
    G --> UI
    F[Fault injector<br/>+ ground truth] -.-> A
    F -.-> E[Evaluation<br/>precision / recall]
```

Orchestrated with **Prefect**, stored in **DuckDB**, built on the [Olist e-commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (112k order items, split into 599 daily batches).

## 🧠 Engineering decisions

- **Measured, not assumed:** every check is scored against injected ground truth, reported on unseen seeds to avoid overfitting.
- **From 134 false alarms to 4:** the first version flagged nearly every day because Population Stability Index treated ID columns as categories, and small daily samples made state counts noisy. Restricting it to low-cardinality columns, grouping rare values and using a 28-day baseline fixed this with recall unchanged.
- **Loud failures rejected, silent ones flagged:** schema-breaking batches are rejected at load with the reason logged, so the pipeline never crashes.
- **The LLM explains, it never edits data:** answers are validated JSON, cached per incident, with a template fallback when the API is down.

## 🚧 Limitations and roadmap

- [ ] **Duplicate rows (60%):** add a key-based check on `order_id` + `order_item_id`.
- [ ] **Seasonality:** the real Black Friday 2017 spike is flagged as a medium incident; add holiday and weekday awareness.
- [ ] **Any dataset:** move dataset-specific settings into a config file and validate on a second dataset.
- [ ] **Quarantine and approve-to-release:** hold flagged batches until a human approves a fix.
- [ ] **Live demo:** deploy the dashboard with a "simulate next day" button.

## ▶️ Run it

```bash
git clone https://github.com/sampurnapareek759-create/SilentBreak.git && cd SilentBreak
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env     # add GEMINI_API_KEY and GEMINI_MODEL
```

Put the Olist CSVs in `data/raw/`, start `prefect server start` in a second terminal, then:

```bash
python -m src.ingest.make_batches                   # 599 daily batches
python -m src.faults.inject --rate 0.25 --seed 42   # break 25% of them
python -m src.ingest.flow --days 600                # load + profile
python -m src.detect.run --all                      # detect incidents
python -m src.explain.llm --all --limit 30          # Gemini explanations
python -m src.eval.evaluate                         # evaluation report
streamlit run app/dashboard.py                      # dashboard
```

---

<div align="center">

Built by **[Sampurna Pareek](https://www.linkedin.com/in/sampurna-pareek-49063b32a)**, B.Tech IT, SKIT Jaipur

</div>
