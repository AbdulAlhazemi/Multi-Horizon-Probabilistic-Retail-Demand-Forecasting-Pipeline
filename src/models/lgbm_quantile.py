import json
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb

from src.features.pipeline import BUCKET_FEATURES, CAT_COLS
from src.models.cqr import apply_cqr_margin, fit_cqr_margin, postprocess_quantiles


def compute_time_weights(dates: pd.Series, ref_date: pd.Timestamp, half_life_days: float = 365.0) -> np.ndarray:
    age = (ref_date - dates).dt.days.clip(lower=0)
    return np.power(0.5, age / half_life_days).values


def train_2bucket_system(
    train_df: pd.DataFrame,
    es_df: pd.DataFrame,
    calib_df: pd.DataFrame,
    lgbm_params: dict,
    quantiles: dict[str, float],
    cqr_alpha: float = 0.20,
    half_life_days: float = 365.0,
    early_stopping_rounds: int = 60,
) -> tuple[dict[tuple[int, str], lgb.Booster], dict[int, float]]:
    """Train 6 Global LightGBM quantile boosters (2 buckets x 3 quantiles) and fit CQR margins."""
    y_train_log = np.log1p(train_df["sales"].values)
    y_es_log = np.log1p(es_df["sales"].values)
    y_calib_log = np.log1p(calib_df["sales"].values)
    w_train = compute_time_weights(train_df["date"], es_df["date"].min(), half_life_days)

    boosters: dict[tuple[int, str], lgb.Booster] = {}
    cqr_margins: dict[int, float] = {}

    for bucket in (1, 2):
        feat_cols = BUCKET_FEATURES[bucket]
        calib_preds: dict[str, np.ndarray] = {}

        for q_name, alpha in quantiles.items():
            model = lgb.LGBMRegressor(objective="quantile", alpha=alpha, **lgbm_params)
            model.fit(
                train_df[feat_cols],
                y_train_log,
                sample_weight=w_train,
                eval_set=[(es_df[feat_cols], y_es_log)],
                eval_metric="quantile",
                callbacks=[lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False)],
            )
            boosters[(bucket, q_name)] = model.booster_
            calib_preds[q_name] = model.predict(calib_df[feat_cols])

        cqr_margins[bucket] = fit_cqr_margin(
            y_calib_log, calib_preds["p10"], calib_preds["p90"], alpha=cqr_alpha
        )

    return boosters, cqr_margins


def predict_2bucket_system(
    eval_df: pd.DataFrame,
    boosters: dict[tuple[int, str], lgb.Booster],
    cqr_margins: dict[int, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict non-negative, monotonically ordered (p10, p50, p90) in unit space."""
    p10_log = np.zeros(len(eval_df), dtype=float)
    p50_log = np.zeros(len(eval_df), dtype=float)
    p90_log = np.zeros(len(eval_df), dtype=float)

    for bucket in (1, 2):
        mask = (eval_df["bucket"] == bucket).values
        if not np.any(mask):
            continue
        X_b = eval_df.loc[mask, BUCKET_FEATURES[bucket]]
        b_p10 = boosters[(bucket, "p10")].predict(X_b)
        b_p50 = boosters[(bucket, "p50")].predict(X_b)
        b_p90 = boosters[(bucket, "p90")].predict(X_b)

        if cqr_margins is not None:
            b_p10, b_p90 = apply_cqr_margin(b_p10, b_p90, cqr_margins[bucket])

        p10_log[mask] = b_p10
        p50_log[mask] = b_p50
        p90_log[mask] = b_p90

    return postprocess_quantiles(p10_log, p50_log, p90_log)


def save_artifacts(
    models_dir: str | Path,
    boosters: dict[tuple[int, str], lgb.Booster],
    cqr_margins: dict[int, float],
    categories: dict[str, list],
    extra_meta: dict | None = None,
) -> None:
    """Save 6 LightGBM boosters + CQR margins & category mappings for FastAPI serving."""
    out = Path(models_dir)
    out.mkdir(parents=True, exist_ok=True)
    for (bucket, q_name), booster in boosters.items():
        booster.save_model(str(out / f"lgbm_b{bucket}_{q_name}.txt"))

    meta = {
        "cqr_margins": {str(k): float(v) for k, v in cqr_margins.items()},
        "categories": categories,
        "cat_cols": CAT_COLS,
        **(extra_meta or {}),
    }
    with open(out / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)


def load_artifacts(models_dir: str | Path) -> tuple[dict[tuple[int, str], lgb.Booster], dict[int, float], dict]:
    """Load saved LightGBM boosters, CQR margins, and metadata."""
    in_dir = Path(models_dir)
    with open(in_dir / "metadata.json", "r") as f:
        meta = json.load(f)

    boosters: dict[tuple[int, str], lgb.Booster] = {}
    for bucket in (1, 2):
        for q_name in ("p10", "p50", "p90"):
            boosters[(bucket, q_name)] = lgb.Booster(model_file=str(in_dir / f"lgbm_b{bucket}_{q_name}.txt"))

    cqr_margins = {int(k): float(v) for k, v in meta["cqr_margins"].items()}
    return boosters, cqr_margins, meta