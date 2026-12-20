from pathlib import Path
import yaml
import pandas as pd

from src.data.cleaning import load_raw_data, build_clean_panel


def main() -> None:
    with open("configs/pipeline.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    raw_dir = Path(cfg["paths"]["raw_dir"])
    processed_path = Path(cfg["paths"]["processed_panel"])
    feature_store_path = Path(cfg["paths"]["feature_store"])
    processed_path.parent.mkdir(parents=True, exist_ok=True)

    print("Loading raw CSVs...")
    train, stores, oil, holidays = load_raw_data(raw_dir)

    print("Building cleaned daily panel...")
    panel = build_clean_panel(
        train,
        stores,
        oil,
        holidays,
        earthquake_date=cfg["data"]["earthquake_date"],
        earthquake_window_days=cfg["data"]["earthquake_window_days"],
    )

    panel.to_parquet(processed_path, index=False)
    print(f"Saved {processed_path} ({len(panel):,} rows, {processed_path.stat().st_size / 1e6:.1f} MB)")

    # Compact recent history (last 420 days) for fast FastAPI inference
    cutoff = panel["date"].max() - pd.Timedelta(days=cfg["data"]["recent_history_days"])
    recent = panel[panel["date"] >= cutoff].reset_index(drop=True)
    recent.to_parquet(feature_store_path, index=False)
    print(f"Saved {feature_store_path} ({len(recent):,} rows, {feature_store_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()