import numpy as np
import pandas as pd

CAT_COLS = ["store_nbr", "family", "city", "state", "type", "cluster"]

SHARED_FEATURES = [
    "store_nbr", "family", "city", "state", "type", "cluster",
    "onpromotion", "log_onpromotion", "is_promo", "promo_lag_1",
    "promo_roll_mean_7", "promo_roll_mean_28", "promo_diff_28",
    "is_holiday", "is_nat_holiday", "is_before_nat_hol", "is_after_nat_hol",
    "is_reg_holiday", "is_loc_holiday", "is_work_day",
    "is_payday", "is_day_after_payday", "days_since_payday",
    "is_earthquake_shock", "is_closed_day", "is_new_year",
    "day_of_week", "day_of_month", "day_of_year", "week_of_year", "month",
    "is_weekend", "doy_sin", "doy_cos",
]

BUCKET_FEATURES = {
    1: SHARED_FEATURES + [
        "oil_lag_7", "oil_roll28_s7", "oil_diff14_s7",
        "lag_7", "lag_14", "lag_21", "lag_28", "lag_56", "lag_364", "dow_mean4_s7",
        "roll_mean_7_s7", "roll_mean_14_s7", "roll_mean_28_s7", "roll_mean_56_s7",
        "roll_std_28_s7", "roll_zero_28_s7", "trend_7_28_s7", "fam_lag_7", "fam_roll14_s7",
    ],
    2: SHARED_FEATURES + [
        "oil_lag_14", "oil_roll28_s14", "oil_diff14_s14",
        "lag_14", "lag_21", "lag_28", "lag_35", "lag_56", "lag_364", "dow_mean4_s14",
        "roll_mean_7_s14", "roll_mean_14_s14", "roll_mean_28_s14", "roll_mean_56_s14",
        "roll_std_28_s14", "roll_zero_28_s14", "trend_7_28_s14", "fam_lag_14", "fam_roll14_s14",
    ],
}


def build_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Build strictly shifted 2-bucket features (Bucket 1 >= 7d, Bucket 2 >= 14d)."""
    out = panel.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)

    # 1. Known-in-advance calendar & cyclical encodings
    out["day_of_week"] = out["date"].dt.dayofweek.astype(np.int8)
    out["day_of_month"] = out["date"].dt.day.astype(np.int8)
    out["day_of_year"] = out["date"].dt.dayofyear.astype(np.int16)
    out["week_of_year"] = out["date"].dt.isocalendar().week.astype(np.int8)
    out["month"] = out["date"].dt.month.astype(np.int8)
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(np.int8)
    out["doy_sin"] = np.sin(2 * np.pi * out["day_of_year"] / 365.25).astype(np.float32)
    out["doy_cos"] = np.cos(2 * np.pi * out["day_of_year"] / 365.25).astype(np.float32)

    grp = out.groupby(["store_nbr", "family"], sort=False, observed=True)

    # 2. Known-in-advance promotion features
    out["log_onpromotion"] = np.log1p(out["onpromotion"]).astype(np.float32)
    out["is_promo"] = (out["onpromotion"] > 0).astype(np.int8)
    out["promo_lag_1"] = grp["log_onpromotion"].shift(1).astype(np.float32)
    out["promo_roll_mean_7"] = (
        grp["log_onpromotion"].rolling(7, min_periods=1).mean().reset_index(level=[0, 1], drop=True).astype(np.float32)
    )
    out["promo_roll_mean_28"] = (
        grp["log_onpromotion"].rolling(28, min_periods=1).mean().reset_index(level=[0, 1], drop=True).astype(np.float32)
    )
    out["promo_diff_28"] = (out["log_onpromotion"] - out["promo_roll_mean_28"]).astype(np.float32)

    # 3. Strictly past target lags in log1p space (handles NaN sales for future inference rows)
    out["_log_sales"] = np.log1p(out["sales"]).astype(np.float32)
    out["_is_zero"] = np.where(out["sales"].isna(), np.nan, (out["sales"] == 0).astype(np.float32))

    for lag in (7, 14, 21, 28, 35, 56, 364):
        out[f"lag_{lag}"] = grp["_log_sales"].shift(lag).astype(np.float32)
    for s in (7, 14):
        out[f"_z_lag_{s}"] = grp["_is_zero"].shift(s)

    # 4. Same-day-of-week 4-week rolling means
    out["dow_mean4_s7"] = out[["lag_7", "lag_14", "lag_21", "lag_28"]].mean(axis=1).astype(np.float32)
    out["dow_mean4_s14"] = out[["lag_14", "lag_21", "lag_28", "lag_35"]].mean(axis=1).astype(np.float32)

    # 5. Rolling mean, std, zero-rate & momentum strictly anchored at t-7 and t-14
    grp = out.groupby(["store_nbr", "family"], sort=False, observed=True)
    for s in (7, 14):
        lag_col = f"lag_{s}"
        z_col = f"_z_lag_{s}"
        out[f"roll_mean_7_s{s}"] = (
            grp[lag_col].rolling(7, min_periods=1).mean().reset_index(level=[0, 1], drop=True).astype(np.float32)
        )
        out[f"roll_mean_14_s{s}"] = (
            grp[lag_col].rolling(14, min_periods=1).mean().reset_index(level=[0, 1], drop=True).astype(np.float32)
        )
        out[f"roll_mean_28_s{s}"] = (
            grp[lag_col].rolling(28, min_periods=1).mean().reset_index(level=[0, 1], drop=True).astype(np.float32)
        )
        out[f"roll_mean_56_s{s}"] = (
            grp[lag_col].rolling(56, min_periods=1).mean().reset_index(level=[0, 1], drop=True).astype(np.float32)
        )
        out[f"roll_std_28_s{s}"] = (
            grp[lag_col].rolling(28, min_periods=2).std().reset_index(level=[0, 1], drop=True).astype(np.float32)
        )
        out[f"roll_zero_28_s{s}"] = (
            grp[z_col].rolling(28, min_periods=1).mean().reset_index(level=[0, 1], drop=True).astype(np.float32)
        )
        out[f"trend_7_28_s{s}"] = (out[f"roll_mean_7_s{s}"] - out[f"roll_mean_28_s{s}"]).astype(np.float32)

    # 6. Cross-store family-level lagged demand (shifted by 7 and 14)
    fam_daily = (
        out.groupby(["family", "date"], as_index=False, observed=True)["_log_sales"]
        .mean()
        .sort_values(["family", "date"])
    )
    fam_grp = fam_daily.groupby("family", sort=False, observed=True)["_log_sales"]
    for s in (7, 14):
        fam_daily[f"fam_lag_{s}"] = fam_grp.shift(s).astype(np.float32)
        fam_daily[f"fam_roll14_s{s}"] = (
            fam_daily.groupby("family", sort=False, observed=True)[f"fam_lag_{s}"]
            .rolling(14, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
            .astype(np.float32)
        )
    fam_cols = [c for c in fam_daily.columns if c.startswith("fam_")]
    out = out.merge(fam_daily[["family", "date"] + fam_cols], on=["family", "date"], how="left")

    out = out.drop(columns=["_log_sales", "_is_zero", "_z_lag_7", "_z_lag_14"])

    for col in CAT_COLS:
        out[col] = out[col].astype("category")

    return out