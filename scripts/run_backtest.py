import json
from pathlib import Path
import yaml
import pandas as pd

from src.baselines.runner import predict_autoets, predict_seasonal_naive
from src.features.pipeline import build_features
from src.models.lgbm_quantile import predict_2bucket_system, train_2bucket_system
from src.validation.metrics import evaluate_predictions


def main() -> None:
    with open("configs/pipeline.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    reports_dir = Path(cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    print("Loading cleaned panel and building 2-bucket features...")
    panel = pd.read_parquet(cfg["paths"]["processed_panel"])
    df_feat = build_features(panel)

    train_start = pd.Timestamp(cfg["data"]["train_start"])
    horizon = cfg["backtest"]["horizon_days"]
    b1_days = cfg["backtest"]["bucket1_days"]
    calib_days = cfg["backtest"]["calib_days"]
    es_days = cfg["backtest"]["es_days"]

    fold_records: list[dict] = []

    for fold_idx, cutoff_str in enumerate(cfg["backtest"]["fold_cutoffs"], start=1):
        cutoff = pd.Timestamp(cutoff_str)
        test_end = cutoff + pd.Timedelta(days=horizon)
        calib_start = cutoff - pd.Timedelta(days=calib_days - 1)
        es_start = calib_start - pd.Timedelta(days=es_days)

        print(f"\n=== Fold {fold_idx}/5 | cutoff={cutoff.date()} | test={ (cutoff + pd.Timedelta(days=1)).date() } -> {test_end.date()} ===")

        hist_df = df_feat[df_feat["date"] <= cutoff]
        train_df = df_feat[(df_feat["date"] >= train_start) & (df_feat["date"] < es_start)]
        es_df = df_feat[(df_feat["date"] >= es_start) & (df_feat["date"] < calib_start)]
        calib_df = df_feat[(df_feat["date"] >= calib_start) & (df_feat["date"] <= cutoff)]
        test_df = df_feat[(df_feat["date"] > cutoff) & (df_feat["date"] <= test_end)].copy()
        test_df["bucket"] = ((test_df["date"] - cutoff).dt.days > b1_days).astype(int) + 1

        # 1. Seasonal Naive baseline
        snaive_p50 = predict_seasonal_naive(test_df)
        fold_records.append({"fold": fold_idx, "cutoff": cutoff_str, "model": "Seasonal Naive (7d)",
                             **evaluate_predictions(hist_df, test_df, snaive_p50)})

        # 2. AutoETS baseline (with 80% intervals)
        print("  Fitting AutoETS baseline...")
        ets_p10, ets_p50, ets_p90 = predict_autoets(hist_df, test_df, horizon=horizon)
        fold_records.append({"fold": fold_idx, "cutoff": cutoff_str, "model": "AutoETS",
                             **evaluate_predictions(hist_df, test_df, ets_p50, ets_p10, ets_p90)})

        # 3. 2-Bucket Global LightGBM (Raw + CQR)
        print("  Training 6 Global LightGBM quantile models + CQR...")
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

        raw_p10, raw_p50, raw_p90 = predict_2bucket_system(test_df, boosters, cqr_margins=None)
        fold_records.append({"fold": fold_idx, "cutoff": cutoff_str, "model": "Global LightGBM (Raw)",
                             **evaluate_predictions(hist_df, test_df, raw_p50, raw_p10, raw_p90)})

        cqr_p10, cqr_p50, cqr_p90 = predict_2bucket_system(test_df, boosters, cqr_margins=cqr_margins)
        fold_records.append({"fold": fold_idx, "cutoff": cutoff_str, "model": "Global LightGBM + CQR",
                             **evaluate_predictions(hist_df, test_df, cqr_p50, cqr_p10, cqr_p90)})

        print(f"  Fold {fold_idx} CQR margins: { {k: round(v, 4) for k, v in cqr_margins.items()} }")

    folds_df = pd.DataFrame(fold_records)
    folds_df.to_csv(reports_dir / "backtest_folds.csv", index=False)

    summary_df = folds_df.groupby("model", sort=False)[
        ["wape_pct", "mase", "pinball_p10", "pinball_p50", "pinball_p90", "coverage_80_pct", "mean_width"]
    ].mean()

    snaive_wape = summary_df.loc["Seasonal Naive (7d)", "wape_pct"]
    ets_wape = summary_df.loc["AutoETS", "wape_pct"]
    lgb_wape = summary_df.loc["Global LightGBM + CQR", "wape_pct"]

    summary_payload = {
        "n_folds": len(cfg["backtest"]["fold_cutoffs"]),
        "fold_cutoffs": cfg["backtest"]["fold_cutoffs"],
        "models": summary_df.round(4).where(pd.notna(summary_df), None).to_dict(orient="index"),
        "wape_reduction_vs_snaive_pct": round((1.0 - lgb_wape / snaive_wape) * 100.0, 2),
        "wape_reduction_vs_autoets_pct": round((1.0 - lgb_wape / ets_wape) * 100.0, 2),
    }
    with open(reports_dir / "backtest_summary.json", "w") as f:
        json.dump(summary_payload, f, indent=2)

    print("\n================ 5-FOLD BACKTEST SUMMARY ================")
    print(summary_df.round(3).to_string())
    print(f"\nWAPE reduction vs Seasonal Naive : {summary_payload['wape_reduction_vs_snaive_pct']:.2f}%")
    print(f"WAPE reduction vs AutoETS        : {summary_payload['wape_reduction_vs_autoets_pct']:.2f}%")

    try:
        from src.tracking.mlflow_utils import log_backtest_to_mlflow
        log_backtest_to_mlflow(cfg, summary_payload, reports_dir)
        print("Logged 5-fold backtest runs to MLflow.")
    except ImportError:
        pass


if __name__ == "__main__":
    main()