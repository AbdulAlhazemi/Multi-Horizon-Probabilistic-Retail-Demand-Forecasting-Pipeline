import numpy as np
import pandas as pd


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.sum(np.abs(y_true)))
    return float(np.sum(np.abs(y_true - y_pred)) / denom) if denom > 0 else 0.0


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, alpha: float) -> float:
    diff = y_true - y_pred
    return float(np.mean(np.maximum(alpha * diff, (alpha - 1.0) * diff)))


def compute_mase(hist_df: pd.DataFrame, eval_df: pd.DataFrame, y_pred: np.ndarray, season: int = 7) -> float:
    """Mean Absolute Scaled Error scaled by per-series in-sample seasonal naive MAE."""
    h = hist_df.sort_values(["store_nbr", "family", "date"])
    scales = (
        h.groupby(["store_nbr", "family"], observed=True)["sales"]
        .apply(lambda s: float(np.mean(np.abs(s.values[season:] - s.values[:-season]))) if len(s) > season else np.nan)
        .rename("scale")
    )
    tmp = eval_df[["store_nbr", "family", "sales"]].copy()
    tmp["abs_err"] = np.abs(tmp["sales"].values - y_pred)
    series_mae = tmp.groupby(["store_nbr", "family"], observed=True)["abs_err"].mean().to_frame("mae").join(scales)
    active = series_mae[series_mae["scale"] > 0]
    return float((active["mae"] / active["scale"]).mean())


def evaluate_predictions(
    hist_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    p50: np.ndarray,
    p10: np.ndarray | None = None,
    p90: np.ndarray | None = None,
) -> dict[str, float | None]:
    """Compute full point + probabilistic scoreboard dictionary."""
    y_true = eval_df["sales"].values
    metrics: dict[str, float | None] = {
        "wape_pct": wape(y_true, p50) * 100.0,
        "mase": compute_mase(hist_df, eval_df, p50),
        "pinball_p50": pinball_loss(y_true, p50, 0.50),
        "pinball_p10": None,
        "pinball_p90": None,
        "coverage_80_pct": None,
        "mean_width": None,
    }
    if p10 is not None and p90 is not None:
        metrics["pinball_p10"] = pinball_loss(y_true, p10, 0.10)
        metrics["pinball_p90"] = pinball_loss(y_true, p90, 0.90)
        metrics["coverage_80_pct"] = float(np.mean((y_true >= p10) & (y_true <= p90)) * 100.0)
        metrics["mean_width"] = float(np.mean(p90 - p10))
    return metrics