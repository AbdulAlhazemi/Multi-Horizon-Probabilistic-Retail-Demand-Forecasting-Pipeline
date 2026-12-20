import yaml
import pandas as pd

from src.features.pipeline import CAT_COLS, build_features
from src.models.lgbm_quantile import save_artifacts, train_2bucket_system


def main() -> None:
    with open("configs/pipeline.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    print("Loading cleaned panel and building features...")
    panel = pd.read_parquet(cfg["paths"]["processed_panel"])
    df_feat = build_features(panel)

    max_date = df_feat["date"].max()
    calib_days = cfg["backtest"]["calib_days"]
    es_days = cfg["backtest"]["es_days"]

    calib_start = max_date - pd.Timedelta(days=calib_days - 1)
    es_start = calib_start - pd.Timedelta(days=es_days)
    train_start = pd.Timestamp(cfg["data"]["train_start"])

    train_df = df_feat[(df_feat["date"] >= train_start) & (df_feat["date"] < es_start)]
    es_df = df_feat[(df_feat["date"] >= es_start) & (df_feat["date"] < calib_start)]
    calib_df = df_feat[(df_feat["date"] >= calib_start) & (df_feat["date"] <= max_date)]

    print(f"Train: {train_df['date'].min().date()} -> {train_df['date'].max().date()} ({len(train_df):,} rows)")
    print(f"ES   : {es_df['date'].min().date()} -> {es_df['date'].max().date()} ({len(es_df):,} rows)")
    print(f"Calib: {calib_df['date'].min().date()} -> {calib_df['date'].max().date()} ({len(calib_df):,} rows)")

    boosters, cqr_margins = train_2bucket_system(
        train_df=train_df,
        es_df=es_df,
        calib_df=calib_df,
        lgbm_params=cfg["model"]["lgbm_params"],
        quantiles=cfg["model"]["quantiles"],
        cqr_alpha=cfg["model"]["cqr_alpha"],
        half_life_days=cfg["model"]["time_decay_half_life_days"],
        early_stopping_rounds=cfg["model"]["early_stopping_rounds"],
    )

    categories = {col: [str(x) if not isinstance(x, (int, float)) else int(x) for x in df_feat[col].cat.categories] for col in CAT_COLS}

    save_artifacts(
        models_dir=cfg["paths"]["models_dir"],
        boosters=boosters,
        cqr_margins=cqr_margins,
        categories=categories,
        extra_meta={"last_observed_date": str(max_date.date()), "horizon_days": cfg["backtest"]["horizon_days"]},
    )
    print(f"Saved 6 production boosters + metadata.json to {cfg['paths']['models_dir']}/")
    print("Production CQR margins:", {k: round(v, 4) for k, v in cqr_margins.items()})

    try:
        from src.tracking.mlflow_utils import log_production_to_mlflow
        log_production_to_mlflow(cfg, cqr_margins, cfg["paths"]["models_dir"])
        print("Logged production model bundle to MLflow.")
    except ImportError:
        pass


if __name__ == "__main__":
    main()