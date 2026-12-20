import json
from pathlib import Path
import yaml

from src.tracking.mlflow_utils import log_backtest_to_mlflow, log_production_to_mlflow


def main() -> None:
    with open("configs/pipeline.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    reports_dir = Path(cfg["paths"]["reports_dir"])
    models_dir = Path(cfg["paths"]["models_dir"])

    summary_path = reports_dir / "backtest_summary.json"
    if summary_path.exists():
        with open(summary_path, "r") as f:
            summary = json.load(f)
        # Clean any NaN floats before logging
        for m in summary["models"].values():
            for k, v in list(m.items()):
                if isinstance(v, float) and v != v:
                    m[k] = None
        log_backtest_to_mlflow(cfg, summary, reports_dir)
        print("Logged 4 backtest runs (Seasonal Naive, AutoETS, LightGBM Raw, LightGBM + CQR) to MLflow.")

    meta_path = models_dir / "metadata.json"
    if meta_path.exists():
        with open(meta_path, "r") as f:
            meta = json.load(f)
        latency_path = reports_dir / "latency_benchmark.json"
        latency = json.loads(latency_path.read_text()) if latency_path.exists() else None
        log_production_to_mlflow(cfg, meta["cqr_margins"], models_dir, latency_report=latency)
        print("Logged production 6-booster model bundle + latency benchmarks to MLflow.")


if __name__ == "__main__":
    main()
