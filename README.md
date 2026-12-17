# Forecasting German day-ahead electricity prices and negative-price probability

Final project for **CSCI E-116 Dynamic Modeling and Forecasting in Big Data** (Harvard Extension
School, instructor William Yu), December 2026.

The project asks four questions about the DE-LU day-ahead market:

1. **Accuracy** — how well can day-ahead prices be forecast 24 hours ahead, and which modelling
   choice actually matters?
2. **Tail** — can the probability that a given hour clears *below zero* be estimated well enough
   to act on?
3. **AI (Option A)** — can an LLM, given the same information a trader has at the auction
   deadline, compete with fitted models?
4. **Dashboard (Option B)** — can the forecasts and negative-price probabilities be delivered as
   a working interactive product, built with AI-tool assistance, that makes model behaviour
   inspectable?

All are answered on one shared evaluation protocol: a forecast origin at 12:00 local time on the
day before delivery (matching the DE auction's ~12:15 clearing), and a hold-out of the last ten
weeks — 71 daily origins, 1,704 hours (21 Sep – 30 Nov 2026).

## Headline results

| Model | MAE | RMSE | Bias |
|---|---|---|---|
| Seasonal naive 168h | 74.15 | 97.21 | −12.4 |
| LLM, price context only | 59.10 | 78.20 | +22.1 |
| LLM, + renewables | 60.72 | 77.10 | +36.8 |
| Seasonal naive 24h | 46.63 | 64.28 | −1.3 |
| SARIMAX(1,1,1) + Fourier | 45.65 | 62.50 | −29.5 |
| LightGBM, 22 features (no renewables) | 41.57 | 54.26 | −7.5 |
| **LightGBM, 26 features** | **41.51** | **52.82** | −27.0 |

**The finding the project is built around** — adding day-ahead wind/solar forecasts barely moves
overall MAE (41.57 → 41.51), but cuts the error on negative-price hours from 33.31 to 5.79
(**−83%**) and RMSE by 2.7%. Renewables are not a level predictor; they are the oversupply signal
that identifies the tail.

**LLM comparison (Option A)** — a GLM large language model is prompted at the same 71 origins
with 14 days of hourly prices as text plus calendar facts (optionally the day-ahead renewable
forecast), temperature 0, a JSON output contract, one repair retry. With no training on this
market it lands between the two naive baselines (MAE 59.10, +42% vs LightGBM); the renewable
context cuts its negative-hour error 22% (42.7 → 33.3), echoing the ablation finding, while
its level stays anchored to a generic prior. Full protocol and results in report Section 6;
raw responses cached in `data/_cache/llm/`, prompts in `output/llm_prompts_*.jsonl`.

**Dashboard (Option B)** — the forecasts and tail probabilities are packaged as a three-tab
Streamlit app (`code/dashboard.py`), built with AI-tool assistance: model forecast overlays on
price history, a negative-price probability calendar, and a model error table. Live app:
<https://assignmentfinal-inon7kazufg2t6vuqb6h8s.streamlit.app/> — it reads the saved
outputs in `output/`, exposes the classifier threshold as a live slider, and is described in
report Section 7.

**Negative-price classifier** (LightGBM + isotonic calibration, rolling-origin validation
2024–2026, 25,560 out-of-fold hours, 1,502 negatives): PR-AUC **0.539** against a base rate of
0.059 (**9.2× lift**), ROC-AUC 0.933, Brier 0.037. At a 0.3 threshold: precision 0.51,
recall 0.59.

## Data

Hourly DE-LU day-ahead prices (60,624 hours, 2020-01-01 → 2026-11-30, no missing values) and
day-ahead wind/solar generation forecasts (from 2022-01) from
[api.energy-charts.info](https://api.energy-charts.info), which republishes
Bundesnetzagentur / SMARD.de data under **CC BY 4.0**.

The ENTSO-E Transparency Platform RESTful API was requested but its approval takes up to three
working days and was still pending; the pipeline is therefore built on the mirror. Retrieval
metadata (range, timestamp, missing blocks) is recorded in `data/_manifest.json`.

## Repository layout

```
code/     pipeline modules (ingest, features, models, classifier, dashboard, report build)
data/     cached parquet panels + manifest (raw API cache is gitignored)
docs/     design, TODO, project memory, PPT specification, narration scripts
output/   predictions, metrics, figures, trained classifier, report.docx
```

## Quickstart

```bash
# 1. data (cached; ~1 h cold, instant if data/_cache exists)
python code/fetch_energy_charts.py

# 2. exploratory figures
python code/eda.py

# 3. point-forecast models on the shared origin grid
python code/train.py --models naive24,naive168,lgbm
python code/train.py --models lgbm --no-renewables --tag norenew   # ablation
python code/train.py --models sarimax

# 4. negative-price classifier with rolling-origin validation
python code/neg_price.py

# 5. LLM forecasts (Option A; needs LLM_API_KEY / LLM_BASE_URL env vars)
python code/llm_forecast.py --context price   # writes output/llm_forecasts_price.csv
python code/llm_forecast.py --context renewables

# 6. report figures + document
python code/report_figs.py
python code/report_context.py
python code/build_report.py

# 7. dashboard
python -m streamlit run code/dashboard.py
```

Python 3.9 with the packages in `requirements.txt`. The document builder additionally needs
`python-docx`.

## Report

`report.docx` at the submission root (17 pages, English) — executive summary, motivation, data, exploratory
analysis, methodology, results, classifier, dashboard, limitations, AI-tool statement, and
reproduction instructions. Every number in it is read from `output/*.csv` at build time by
`code/build_report.py`, so the prose cannot drift from the results.

## AI tool usage

The project implements **both** course AI components.

*Option A — LLM forecasts.* An LLM (GLM) generated the price forecasts compared in report
Section 6 under a protocol fixed before any result was seen — 14 days of hourly prices as text,
calendar facts, optional renewable context, temperature 0, a JSON output contract, all raw
responses (3,408 hours across two conditions) cached and auditable. The LLM's outputs were
validated and decomposed, not accepted uncritically.

*Option B — code and dashboard, built with AI-tool assistance.* An AI coding agent drafted the
ingestion, feature, model and dashboard modules and proposed the evaluation protocol; all of it
was executed and corrected, and two real bugs were found by checking numbers (a baseline that
silently degraded to 48/72-hour lags, and a horizon decomposition that returned NaN). The
Option B deliverable — the three-tab Streamlit dashboard (`code/dashboard.py`: price history with
forecast overlays, negative-price probability calendar, model error table) — was likewise
completed with AI-tool assistance: its layout, data loading and chart/table code were drafted by
the AI coding agent, then run, reviewed and corrected by hand.

## Licence and attribution

Code: MIT. Data: CC BY 4.0, © Bundesnetzagentur | SMARD.de, accessed via api.energy-charts.info.
