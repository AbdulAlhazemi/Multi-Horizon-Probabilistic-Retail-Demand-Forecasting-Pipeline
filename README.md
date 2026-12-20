# Multi-Horizon Probabilistic Retail Demand Forecasting Pipeline

> Leak-free 14-day probabilistic retail demand forecasting across 1,782 store-family time series using 2-bucket Global LightGBM quantiles, Conformalized Quantile Regression (CQR), an interactive web dashboard, and Dockerized FastAPI inference.

---

## Overview

An end-to-end probabilistic forecasting system built on the **Corporación Favorita** retail dataset (**1,782** daily store-family series across **54 stores** and **33 product categories**) that predicts **14-day unit demand** alongside calibrated **80% prediction intervals (`P10`, `P50`, `P90`)**.

Rather than treating time series like static tabular data, the pipeline enforces strict temporal integrity:
- **Calendar-gap reindexing:** Restores missing closed-store holidays (Dec 25 across 2013–2016) so weekly lag shifts align strictly with calendar days.
- **Unopened-store trimming:** Detects each store's first active sales day and removes pre-opening leading zeros.
- **Exogenous feature integrity:** Reindexes daily WTI oil prices across weekends/holidays, strictly forward-fills, and shifts oil features by `>= 7` / `>= 14` days.
- **Domain encoding:** Resolves `transferred` holidays, matches National / Regional (`state`) / Local (`city`) scopes, encodes Ecuador's semi-monthly payday cycle (15th & month-end), promotions (`onpromotion`), and the April 2016 earthquake shock window.
- **2-Bucket Direct Global LightGBM (Log-Space):** Splits the 14-day horizon into **Bucket 1 (Days 1–7, lags `>= 7d`)** and **Bucket 2 (Days 8–14, lags `>= 14d`)** across 3 quantiles (`P10`, `P50`, `P90`) trained on `log1p(sales)`—preventing recursive interval explosion with only 6 compact boosters.
- **Conformalized Quantile Regression (CQR):** Calibrates raw quantile intervals on an untouched 28-day calibration slice in log-space, achieving **80.01% empirical coverage** across 5 folds.
- **Zero-Leakage Guarantee:** Automated `pytest` future-perturbation tests corrupt future sales (`×1000 + 9999`) after cutoff and verify bit-for-bit identical Bucket 1 & Bucket 2 features (plus a negative control that proves `lag_7` leakage on Days 8–14 is caught).

---

## Architecture

```mermaid
flowchart LR
    A["Raw Favorita CSVs"] --> B["Temporal Cleaning (Reindex, Trim, Oil FFill, Holidays)"]
    B --> C["2-Bucket Feature Pipeline (B1 >= 7d, B2 >= 14d)"]
    C --> D["5-Fold Expanding-Window Backtest"]
    D --> E["Baselines: Seasonal Naive & AutoETS"]
    D --> F["6 Global LightGBM Quantiles (log1p)"]
    F --> G["CQR 80% Calibration + Monotonic Post-Processing"]
    G --> H["Dockerized FastAPI Backend + Interactive Dashboard"]
    C -.-> I["pytest Future-Perturbation Leakage Suite"]
```

---

## 5-Fold Expanding-Window Backtest Results

Evaluated across **5 non-overlapping 14-day test windows** (`2017-04-12` → `2017-08-15`) covering all **1,782** store-family series:

| Model | WAPE (%) | MASE | Pinball P10 | Pinball P50 | Pinball P90 | 80% Coverage (%) | Mean Interval Width |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Seasonal Naive (7d)** | 20.26% | 1.398 | — | 47.58 | — | — | — |
| **AutoETS (`statsforecast`)** | 16.28% | 1.164 | 16.89 | 38.12 | 26.06 | 88.44% | 336.78 |
| **Global LightGBM (Raw)** | 13.17% | 1.006 | 12.83 | 30.84 | 18.84 | 76.47% | 138.52 |
| **Global LightGBM + CQR** | **13.17%** | **1.006** | **12.52** | **30.84** | **18.49** | **80.01%** | **150.15** |

### Key Takeaways
- **35.0% WAPE reduction** vs. Seasonal Naive (`20.26% → 13.17%`) and **19.1% WAPE reduction** vs. AutoETS (`16.28% → 13.17%`).
- **Exact 80% calibration:** CQR lifted empirical coverage from **76.47% → 80.01%** while simultaneously improving both `Pinball P10` and `Pinball P90`.
- **55% sharper intervals than AutoETS** (`150.15` vs. `336.78` mean width) with tighter coverage accuracy.
- **Unseen Kaggle Leaderboard Check:** `0.41581` RMSLE on Kaggle's unseen 16-day `test.csv` (`notebooks/02_kaggle_submission.ipynb`).

---

## Inference Latency Benchmark

Measured across 100 timed `/api/v1/predict` requests (after 10 warm-up requests) assembling all 53 features + predicting all 6 LightGBM boosters + applying CQR & monotonic post-processing:

| Metric | Latency |
| :--- | :---: |
| **p50 (Median)** | **16.36 ms** |
| **p95** | **17.94 ms** |
| **p99** | **18.40 ms** |

---

## Quickstart

### 1. Run with Docker (Fastest — Backend + Interactive Frontend)
```bash
docker compose up --build
```
Open:
- **Interactive Forecast Dashboard:** http://localhost:8000
- **Swagger API Docs:** http://localhost:8000/docs
- **Healthcheck:** http://localhost:8000/health

### 2. Run Locally (Python 3.11+)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Clean raw CSVs -> Parquet
PYTHONPATH=. python scripts/prepare_data.py

# 2. Run automated leakage, calibration, monotonicity & API tests
PYTHONPATH=. pytest -v

# 3. Train production 2-bucket LightGBM models + CQR margins
PYTHONPATH=. python scripts/train_production.py

# 4. (Optional) Run full 5-fold expanding-window backtest vs Seasonal Naive & AutoETS
PYTHONPATH=. python scripts/run_backtest.py

# 5. Launch FastAPI backend + frontend dashboard
PYTHONPATH=. uvicorn src.serving.app:app --reload --port 8000

# 6. Benchmark inference latency
PYTHONPATH=. python scripts/benchmark_latency.py --n-requests 100

# 7. Launch MLflow Experiment Tracking UI (http://127.0.0.1:5000)
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

---

## Project Structure

```text
├── configs/
│   └── pipeline.yaml              # Central paths, fold cutoffs, LightGBM & CQR config
├── frontend/
│   ├── index.html                 # Interactive 14-day probabilistic forecast dashboard
│   ├── styles.css                 # Dark-slate analytics UI styling
│   └── app.js                     # Chart.js fan chart, promo what-if & CQR toggle
├── notebooks/
│   ├── 01_eda_data_audit.ipynb    # EDA, temporal audit & 2-bucket LightGBM+CQR prototype
│   └── 02_kaggle_submission.ipynb # Standalone 16-day Kaggle submission (0.41581 RMSLE)
├── scripts/
│   ├── prepare_data.py            # Raw CSVs -> cleaned Parquet & recent-history store
│   ├── run_backtest.py            # 5-fold expanding-window backtest + baselines
│   ├── train_production.py        # Exports 6 LightGBM boosters + CQR metadata.json
│   └── benchmark_latency.py       # p50 / p95 / p99 FastAPI latency benchmark
├── src/
│   ├── data/cleaning.py           # Calendar reindexing, store trimming, oil & holidays
│   ├── features/pipeline.py       # Strictly shifted 2-bucket feature pipeline
│   ├── validation/metrics.py      # WAPE, MASE, Pinball Loss, Coverage, Width
│   ├── baselines/runner.py        # Seasonal Naive (7d) & AutoETS (statsforecast)
│   ├── models/cqr.py              # Log-space CQR & monotonic post-processing
│   ├── models/lgbm_quantile.py    # 6-model trainer, predictor & artifact I/O
│   └── serving/                   # FastAPI app, Pydantic schemas & inference engine
├── tests/
│   ├── test_leakage_perturbation.py       # Future-perturbation leakage tests + negative control
│   ├── test_calibration_and_invariants.py # CQR calibration, non-negativity & monotonicity
│   └── test_api.py                        # End-to-end FastAPI contract tests
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```
