from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.features.pipeline import BUCKET_FEATURES, CAT_COLS
from src.models.lgbm_quantile import load_artifacts, predict_2bucket_system


def _sync_from_s3_if_configured(models_dir: Path, feature_store_path: Path, reports_dir: Path) -> None:
    """Optionally download artifacts from AWS S3 on container startup when S3_BUCKET is set."""
    bucket = os.getenv("S3_BUCKET")
    if not bucket:
        return
    if (models_dir / "metadata.json").exists() and feature_store_path.exists():
        return

    import boto3

    prefix = os.getenv("S3_PREFIX", "v1").strip("/")
    region = os.getenv("AWS_REGION", "us-east-1")
    s3 = boto3.client("s3", region_name=region)

    models_dir.mkdir(parents=True, exist_ok=True)
    feature_store_path.parent.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    model_files = [
        "metadata.json",
        "lgbm_b1_p10.txt", "lgbm_b1_p50.txt", "lgbm_b1_p90.txt",
        "lgbm_b2_p10.txt", "lgbm_b2_p50.txt", "lgbm_b2_p90.txt",
    ]
    for fname in model_files:
        s3.download_file(bucket, f"{prefix}/artifacts/models/{fname}", str(models_dir / fname))

    s3.download_file(bucket, f"{prefix}/processed/{feature_store_path.name}", str(feature_store_path))

    try:
        s3.download_file(bucket, f"{prefix}/artifacts/reports/backtest_summary.json", str(reports_dir / "backtest_summary.json"))
    except Exception:
        pass


class ForecastService:
    """In-memory, low-latency 14-day probabilistic forecasting service."""

    def __init__(
        self,
        models_dir: str | Path = "artifacts/models",
        feature_store_path: str | Path = "data/processed/recent_history.parquet",
        reports_dir: str | Path = "artifacts/reports",
    ) -> None:
        self.models_dir = Path(models_dir)
        self.feature_store_path = Path(feature_store_path)
        self.reports_dir = Path(reports_dir)

        _sync_from_s3_if_configured(self.models_dir, self.feature_store_path, self.reports_dir)

        self.boosters, self.cqr_margins, self.meta = load_artifacts(self.models_dir)
        self.horizon_days: int = int(self.meta.get("horizon_days", 14))
        self.last_observed_date = pd.Timestamp(self.meta["last_observed_date"])

        # Exact CategoricalDtypes matching training
        self.cat_dtypes: dict[str, pd.CategoricalDtype] = {}
        for col in CAT_COLS:
            cats = self.meta["categories"][col]
            self.cat_dtypes[col] = pd.CategoricalDtype(categories=cats)

        # Load compact recent history and pre-index per (store_nbr, family) for sub-10ms inference
        recent = pd.read_parquet(self.feature_store_path)
        recent["date"] = pd.to_datetime(recent["date"])
        recent = recent.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)

        # Latest oil features (carried forward strictly from last observed date)
        latest_oil_row = recent.sort_values("date").iloc[-1]
        self.latest_oil = {
            c: float(latest_oil_row[c]) for c in recent.columns if c.startswith("oil_")
        }

        # Precompute family-level daily log-sales series for fast fam_lag_7 / fam_lag_14 lookup
        recent["_log_sales"] = np.log1p(recent["sales"].values).astype(np.float32)
        fam_daily = (
            recent.groupby(["family", "date"], as_index=False)["_log_sales"]
            .mean()
            .sort_values(["family", "date"])
        )
        self.fam_history: dict[str, pd.Series] = {}
        for fam, grp in fam_daily.groupby("family", sort=False):
            self.fam_history[str(fam)] = grp.set_index("date")["_log_sales"]

        # Store metadata list for frontend dropdowns
        store_meta_df = (
            recent[["store_nbr", "city", "state", "type", "cluster"]]
            .drop_duplicates(subset=["store_nbr"])
            .sort_values("store_nbr")
        )
        self.stores_list = [
            {
                "store_nbr": int(r.store_nbr),
                "city": str(r.city),
                "state": str(r.state),
                "type": str(r.type),
                "cluster": int(r.cluster),
            }
            for r in store_meta_df.itertuples(index=False)
        ]
        self.store_meta_map = {s["store_nbr"]: s for s in self.stores_list}
        self.families_list = sorted(recent["family"].unique().tolist())

        # Pre-index per-series history arrays for O(1) lookup
        self.series_history: dict[tuple[int, str], pd.DataFrame] = {}
        keep_cols = ["date", "sales", "onpromotion", "_log_sales"]
        for (store_nbr, family), grp in recent.groupby(["store_nbr", "family"], sort=False):
            self.series_history[(int(store_nbr), str(family))] = grp[keep_cols].reset_index(drop=True)

    def get_backtest_summary(self) -> dict[str, Any] | None:
        summary_path = self.reports_dir / "backtest_summary.json"
        if not summary_path.exists():
            return None
        with open(summary_path, "r") as f:
            raw = json.load(f)

        def _clean_nan(obj: Any) -> Any:
            if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
                return None
            if isinstance(obj, dict):
                return {k: _clean_nan(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_clean_nan(v) for v in obj]
            return obj

        return _clean_nan(raw)

    def predict_series(
        self,
        store_nbr: int,
        family: str,
        onpromotion_override: int | None = None,
        use_cqr: bool = True,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()

        key = (int(store_nbr), str(family))
        if key not in self.series_history:
            raise ValueError(f"Unknown (store_nbr={store_nbr}, family='{family}') series.")

        hist = self.series_history[key]
        s_meta = self.store_meta_map[int(store_nbr)]
        fam_series = self.fam_history[str(family)]

        # Fast date-indexed lookups for past log-sales & zero-flags
        sales_by_date = hist.set_index("date")["_log_sales"]
        zero_by_date = (hist.set_index("date")["sales"] == 0).astype(np.float32)
        promo_by_date = np.log1p(hist.set_index("date")["onpromotion"]).astype(np.float32)

        # Default promotion count if not overridden: recent 14-day median promotion for this series
        default_promo = int(round(float(hist["onpromotion"].tail(14).median())))
        future_promo = default_promo if onpromotion_override is None else int(onpromotion_override)

        future_dates = pd.date_range(
            self.last_observed_date + pd.Timedelta(days=1),
            periods=self.horizon_days,
            freq="D",
        )

        # Extend promo series with known/override future promotions
        future_promo_log = pd.Series(
            np.full(self.horizon_days, np.log1p(future_promo), dtype=np.float32),
            index=future_dates,
        )
        full_promo_log = pd.concat([promo_by_date, future_promo_log])

        rows: list[dict[str, Any]] = []
        for h_idx, dt in enumerate(future_dates, start=1):
            bucket = 1 if h_idx <= 7 else 2
            dom = dt.day
            dow = dt.dayofweek
            doy = dt.dayofyear

            # Promo features
            p_cur = float(full_promo_log.loc[dt])
            p_lag1 = float(full_promo_log.get(dt - pd.Timedelta(days=1), p_cur))
            p_r7 = float(full_promo_log.loc[dt - pd.Timedelta(days=6) : dt].mean())
            p_r28 = float(full_promo_log.loc[dt - pd.Timedelta(days=27) : dt].mean())

            row: dict[str, Any] = {
                "date": dt,
                "horizon": h_idx,
                "bucket": bucket,
                "store_nbr": int(store_nbr),
                "family": str(family),
                "city": s_meta["city"],
                "state": s_meta["state"],
                "type": s_meta["type"],
                "cluster": s_meta["cluster"],
                "onpromotion": future_promo,
                "log_onpromotion": p_cur,
                "is_promo": int(future_promo > 0),
                "promo_lag_1": p_lag1,
                "promo_roll_mean_7": p_r7,
                "promo_roll_mean_28": p_r28,
                "promo_diff_28": p_cur - p_r28,
                "is_holiday": 0,
                "is_nat_holiday": 0,
                "is_before_nat_hol": 0,
                "is_after_nat_hol": 0,
                "is_reg_holiday": 0,
                "is_loc_holiday": 0,
                "is_work_day": 0,
                "is_payday": int((dom == 15) or dt.is_month_end),
                "is_day_after_payday": int((dom == 16) or (dom == 1)),
                "days_since_payday": int(dom - 15 if dom >= 15 else dom),
                "is_earthquake_shock": 0,
                "is_closed_day": 0,
                "is_new_year": int(dt.month == 1 and dom == 1),
                "day_of_week": dow,
                "day_of_month": dom,
                "day_of_year": doy,
                "week_of_year": int(dt.isocalendar().week),
                "month": dt.month,
                "is_weekend": int(dow >= 5),
                "doy_sin": float(np.sin(2 * np.pi * doy / 365.25)),
                "doy_cos": float(np.cos(2 * np.pi * doy / 365.25)),
                **self.latest_oil,
            }

            # Strictly shifted lags (all <= last_observed_date)
            for lag in (7, 14, 21, 28, 35, 56, 364):
                row[f"lag_{lag}"] = float(sales_by_date.get(dt - pd.Timedelta(days=lag), np.nan))

            row["dow_mean4_s7"] = float(np.nanmean([row["lag_7"], row["lag_14"], row["lag_21"], row["lag_28"]]))
            row["dow_mean4_s14"] = float(np.nanmean([row["lag_14"], row["lag_21"], row["lag_28"], row["lag_35"]]))

            for s in (7, 14):
                anchor = dt - pd.Timedelta(days=s)
                w7 = sales_by_date.loc[anchor - pd.Timedelta(days=6) : anchor]
                w14 = sales_by_date.loc[anchor - pd.Timedelta(days=13) : anchor]
                w28 = sales_by_date.loc[anchor - pd.Timedelta(days=27) : anchor]
                w56 = sales_by_date.loc[anchor - pd.Timedelta(days=55) : anchor]
                z28 = zero_by_date.loc[anchor - pd.Timedelta(days=27) : anchor]

                m7 = float(w7.mean()) if len(w7) else np.nan
                m28 = float(w28.mean()) if len(w28) else np.nan
                row[f"roll_mean_7_s{s}"] = m7
                row[f"roll_mean_14_s{s}"] = float(w14.mean()) if len(w14) else np.nan
                row[f"roll_mean_28_s{s}"] = m28
                row[f"roll_mean_56_s{s}"] = float(w56.mean()) if len(w56) else np.nan
                row[f"roll_std_28_s{s}"] = float(w28.std()) if len(w28) > 1 else 0.0
                row[f"roll_zero_28_s{s}"] = float(z28.mean()) if len(z28) else np.nan
                row[f"trend_7_28_s{s}"] = m7 - m28 if (not np.isnan(m7) and not np.isnan(m28)) else np.nan

                row[f"fam_lag_{s}"] = float(fam_series.get(anchor, np.nan))
                fw14 = fam_series.loc[anchor - pd.Timedelta(days=13) : anchor]
                row[f"fam_roll14_s{s}"] = float(fw14.mean()) if len(fw14) else np.nan

            rows.append(row)

        eval_df = pd.DataFrame(rows)
        for col in CAT_COLS:
            eval_df[col] = eval_df[col].astype(self.cat_dtypes[col])

        p10, p50, p90 = predict_2bucket_system(
            eval_df,
            self.boosters,
            cqr_margins=self.cqr_margins if use_cqr else None,
        )

        latency_ms = (time.perf_counter() - t0) * 1000.0

        recent_28 = hist.tail(28)
        history_points = [
            {
                "date": r.date.strftime("%Y-%m-%d"),
                "sales": round(float(r.sales), 2),
                "onpromotion": int(r.onpromotion),
            }
            for r in recent_28.itertuples(index=False)
        ]

        forecast_points = []
        for idx, r in enumerate(rows):
            v10 = round(float(p10[idx]), 2)
            v50 = round(float(p50[idx]), 2)
            v90 = round(float(p90[idx]), 2)
            forecast_points.append({
                "date": r["date"].strftime("%Y-%m-%d"),
                "horizon": int(r["horizon"]),
                "bucket": int(r["bucket"]),
                "p10": v10,
                "p50": v50,
                "p90": v90,
                "interval_width": round(v90 - v10, 2),
                "is_payday": bool(r["is_payday"]),
                "is_weekend": bool(r["is_weekend"]),
            })

        return {
            "store_nbr": int(store_nbr),
            "family": str(family),
            "city": s_meta["city"],
            "state": s_meta["state"],
            "store_type": s_meta["type"],
            "cluster": s_meta["cluster"],
            "cutoff_date": self.last_observed_date.strftime("%Y-%m-%d"),
            "use_cqr": use_cqr,
            "cqr_margins": {str(k): round(v, 4) for k, v in self.cqr_margins.items()},
            "latency_ms": round(latency_ms, 2),
            "total_p10": round(float(np.sum(p10)), 2),
            "total_p50": round(float(np.sum(p50)), 2),
            "total_p90": round(float(np.sum(p90)), 2),
            "mean_interval_width": round(float(np.mean(p90 - p10)), 2),
            "history": history_points,
            "forecast": forecast_points,
        }
