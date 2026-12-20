from pathlib import Path
from typing import Any
import mlflow

EXPERIMENT_NAME = "favorita-probabilistic-demand-forecasting"


def setup_mlflow(tracking_uri: str = "sqlite:///mlflow.db") -> None:
    """Configure local SQLite-backed MLflow tracking store."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)


def log_model_metrics(metrics: dict[str, Any]) -> None:
    """Log non-None numeric metrics cleanly to the active MLflow run."""
    clean = {k: float(v) for k, v in metrics.items() if v is not None}
    if clean:
        mlflow.log_metrics(clean)


def log_backtest_to_mlflow(
    cfg: dict,
    summary_payload: dict,
    reports_dir: str | Path,
) -> None:
    """Log each evaluated model from the 5-fold backtest as a clean MLflow run."""
    setup_mlflow()
    reports_path = Path(reports_dir)

    shared_params = {
        "n_folds": summary_payload["n_folds"],
        "horizon_days": cfg["backtest"]["horizon_days"],
        "calib_days": cfg["backtest"]["calib_days"],
        "train_start": cfg["data"]["train_start"],
    }

    for model_name, metrics in summary_payload["models"].items():
        with mlflow.start_run(run_name=f"backtest_{model_name}"):
            mlflow.set_tag("stage", "5-fold-backtest")
            mlflow.set_tag("model_family", model_name)
            mlflow.log_params(shared_params)
            if "LightGBM" in model_name:
                mlflow.log_params({
                    "cqr_alpha": cfg["model"]["cqr_alpha"],
                    "learning_rate": cfg["model"]["lgbm_params"]["learning_rate"],
                    "num_leaves": cfg["model"]["lgbm_params"]["num_leaves"],
                    "min_child_samples": cfg["model"]["lgbm_params"]["min_child_samples"],
                    "reg_alpha": cfg["model"]["lgbm_params"]["reg_alpha"],
                    "reg_lambda": cfg["model"]["lgbm_params"]["reg_lambda"],
                })
            log_model_metrics(metrics)
            if model_name == "Global LightGBM + CQR":
                mlflow.log_metric("wape_reduction_vs_snaive_pct", summary_payload["wape_reduction_vs_snaive_pct"])
                mlflow.log_metric("wape_reduction_vs_autoets_pct", summary_payload["wape_reduction_vs_autoets_pct"])
            if (reports_path / "backtest_summary.json").exists():
                mlflow.log_artifact(str(reports_path / "backtest_summary.json"))
            if (reports_path / "backtest_folds.csv").exists():
                mlflow.log_artifact(str(reports_path / "backtest_folds.csv"))


def log_production_to_mlflow(
    cfg: dict,
    cqr_margins: dict[int, float] | dict[str, float],
    models_dir: str | Path,
    latency_report: dict | None = None,
) -> None:
    """Log the production 6-booster LightGBM + CQR bundle and latency benchmarks to MLflow."""
    setup_mlflow()
    models_path = Path(models_dir)

    with mlflow.start_run(run_name="production_2bucket_lgbm_cqr"):
        mlflow.set_tag("stage", "production")
        mlflow.log_params({
            "train_start": cfg["data"]["train_start"],
            "horizon_days": cfg["backtest"]["horizon_days"],
            "cqr_alpha": cfg["model"]["cqr_alpha"],
            "time_decay_half_life_days": cfg["model"]["time_decay_half_life_days"],
            **cfg["model"]["lgbm_params"],
        })
        for bucket, margin in cqr_margins.items():
            mlflow.log_metric(f"cqr_margin_bucket_{bucket}", float(margin))
        if latency_report:
            for k in ("mean_ms", "p50_ms", "p95_ms", "p99_ms"):
                if k in latency_report:
                    mlflow.log_metric(f"inference_latency_{k}", float(latency_report[k]))
        if models_path.exists():
            mlflow.log_artifacts(str(models_path), artifact_path="models")
