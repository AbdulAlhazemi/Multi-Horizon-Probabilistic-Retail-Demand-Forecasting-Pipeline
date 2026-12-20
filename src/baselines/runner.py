import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import AutoETS


def predict_seasonal_naive(eval_df: pd.DataFrame) -> np.ndarray:
    """7-day seasonal naive carry-forward from cutoff (uses lag_7 for Days 1-7, lag_14 for Days 8-14)."""
    pred = np.where(
        eval_df["bucket"].values == 1,
        np.expm1(eval_df["lag_7"].values),
        np.expm1(eval_df["lag_14"].values),
    )
    return np.maximum(0.0, pred)


def predict_autoets(
    hist_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    horizon: int = 14,
    lookback_days: int = 365,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit per-series AutoETS (season_length=7) via StatsForecast and return (p10, p50, p90)."""
    cutoff = hist_df["date"].max()
    recent = hist_df[hist_df["date"] > cutoff - pd.Timedelta(days=lookback_days)].copy()

    sf_df = pd.DataFrame({
        "unique_id": recent["store_nbr"].astype(str) + "__" + recent["family"].astype(str),
        "ds": recent["date"],
        "y": recent["sales"].astype(float),
    })

    sf = StatsForecast(models=[AutoETS(season_length=7)], freq="D", n_jobs=-1)
    fcst = sf.forecast(df=sf_df, h=horizon, level=[80]).reset_index()

    eval_keys = pd.DataFrame({
        "unique_id": eval_df["store_nbr"].astype(str) + "__" + eval_df["family"].astype(str),
        "ds": eval_df["date"].values,
    })
    merged = eval_keys.merge(fcst, on=["unique_id", "ds"], how="left")

    p10 = np.maximum(0.0, merged["AutoETS-lo-80"].fillna(0.0).values)
    p50 = np.maximum(0.0, merged["AutoETS"].fillna(0.0).values)
    p90 = np.maximum(0.0, merged["AutoETS-hi-80"].fillna(0.0).values)
    stacked = np.sort(np.vstack([p10, p50, p90]), axis=0)
    return stacked[0], stacked[1], stacked[2]