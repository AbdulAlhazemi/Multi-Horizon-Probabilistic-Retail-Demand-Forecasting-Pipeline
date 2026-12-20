from pathlib import Path
import numpy as np
import pandas as pd


def load_raw_data(raw_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the 4 raw Favorita CSV files (intentionally excluding transactions.csv)."""
    raw_path = Path(raw_dir)
    train = pd.read_csv(raw_path / "train.csv", parse_dates=["date"])
    stores = pd.read_csv(raw_path / "stores.csv")
    oil = pd.read_csv(raw_path / "oil.csv", parse_dates=["date"])
    holidays = pd.read_csv(raw_path / "holidays_events.csv", parse_dates=["date"])
    return train, stores, oil, holidays


def build_clean_panel(
    train: pd.DataFrame,
    stores: pd.DataFrame,
    oil: pd.DataFrame,
    holidays: pd.DataFrame,
    earthquake_date: str = "2016-04-16",
    earthquake_window_days: int = 21,
) -> pd.DataFrame:
    """Enforce temporal integrity: calendar reindexing, store trimming, oil ffill, holidays & paydays."""
    # 1. Reindex full daily calendar (restores missing Dec 25 closed-store dates)
    full_dates = pd.date_range(train["date"].min(), train["date"].max(), freq="D")
    grid = pd.MultiIndex.from_product(
        [train["store_nbr"].unique(), train["family"].unique(), full_dates],
        names=["store_nbr", "family", "date"],
    ).to_frame(index=False)

    df = grid.merge(
        train[["store_nbr", "family", "date", "sales", "onpromotion"]],
        on=["store_nbr", "family", "date"],
        how="left",
    )
    df["is_closed_day"] = df["sales"].isna().astype(np.int8)
    df["sales"] = df["sales"].fillna(0.0).astype(np.float32)
    df["onpromotion"] = df["onpromotion"].fillna(0).astype(np.int32)

    # 2. Trim unopened-store leading zeros per store
    store_daily = df.groupby(["store_nbr", "date"])["sales"].sum().reset_index()
    store_open = (
        store_daily[store_daily["sales"] > 0]
        .groupby("store_nbr")["date"]
        .min()
        .rename("store_open_date")
    )
    df = df.merge(store_open, on="store_nbr", how="left")
    df = df[df["date"] >= df["store_open_date"]].drop(columns=["store_open_date"]).reset_index(drop=True)

    # 3. Daily oil prices: reindex across weekends/holidays, strictly forward-fill, and lag by 7 & 14
    oil_dates = pd.date_range(oil["date"].min(), max(oil["date"].max(), train["date"].max()), freq="D")
    oil_daily = (
        oil.sort_values("date")
        .set_index("date")
        .reindex(oil_dates)
        .rename_axis("date")
        .reset_index()
    )
    oil_daily["dcoilwtico"] = oil_daily["dcoilwtico"].ffill().bfill()
    for lag in (7, 14):
        oil_daily[f"oil_lag_{lag}"] = oil_daily["dcoilwtico"].shift(lag).bfill().astype(np.float32)
        oil_daily[f"oil_roll28_s{lag}"] = oil_daily[f"oil_lag_{lag}"].rolling(28, min_periods=1).mean().astype(np.float32)
        oil_daily[f"oil_diff14_s{lag}"] = (
            oil_daily[f"oil_lag_{lag}"] - oil_daily["dcoilwtico"].shift(lag + 14).bfill()
        ).astype(np.float32)
    oil_cols = [c for c in oil_daily.columns if c.startswith("oil_")]

    # 4. Geographic holidays (exclude transferred original dates & separate makeup workdays)
    active_hol = holidays[(~holidays["transferred"]) & (holidays["type"] != "Work Day")].copy()
    work_days = holidays[holidays["type"] == "Work Day"][["date"]].drop_duplicates().assign(is_work_day=1)

    nat_hol = active_hol[active_hol["locale"] == "National"][["date"]].drop_duplicates().assign(is_nat_holiday=1)
    nat_before = nat_hol.assign(date=nat_hol["date"] - pd.Timedelta(days=1)).rename(
        columns={"is_nat_holiday": "is_before_nat_hol"}
    )
    nat_after = nat_hol.assign(date=nat_hol["date"] + pd.Timedelta(days=1)).rename(
        columns={"is_nat_holiday": "is_after_nat_hol"}
    )
    reg_hol = (
        active_hol[active_hol["locale"] == "Regional"][["date", "locale_name"]]
        .drop_duplicates()
        .rename(columns={"locale_name": "state"})
        .assign(is_reg_holiday=1)
    )
    loc_hol = (
        active_hol[active_hol["locale"] == "Local"][["date", "locale_name"]]
        .drop_duplicates()
        .rename(columns={"locale_name": "city"})
        .assign(is_loc_holiday=1)
    )

    # 5. Merge all external tables safely (assert zero row duplication)
    rows_before = len(df)
    df = df.merge(stores, on="store_nbr", how="left")
    df = df.merge(oil_daily[["date"] + oil_cols], on="date", how="left")
    df = df.merge(nat_hol, on="date", how="left")
    df = df.merge(nat_before, on="date", how="left")
    df = df.merge(nat_after, on="date", how="left")
    df = df.merge(reg_hol, on=["date", "state"], how="left")
    df = df.merge(loc_hol, on=["date", "city"], how="left")
    df = df.merge(work_days, on="date", how="left")
    assert len(df) == rows_before, "Row count changed during merge!"

    hol_flags = [
        "is_nat_holiday", "is_before_nat_hol", "is_after_nat_hol",
        "is_reg_holiday", "is_loc_holiday", "is_work_day",
    ]
    for col in hol_flags:
        df[col] = df[col].fillna(0).astype(np.int8)
    df["is_holiday"] = ((df["is_nat_holiday"] | df["is_reg_holiday"] | df["is_loc_holiday"]) > 0).astype(np.int8)

    # 6. Semi-monthly paydays & April 2016 earthquake shock window
    dom = df["date"].dt.day
    df["is_payday"] = ((dom == 15) | df["date"].dt.is_month_end).astype(np.int8)
    df["is_day_after_payday"] = ((dom == 16) | (dom == 1)).astype(np.int8)
    df["days_since_payday"] = np.where(dom >= 15, dom - 15, dom).astype(np.int8)

    days_since_quake = (df["date"] - pd.Timestamp(earthquake_date)).dt.days
    df["is_earthquake_shock"] = (
        (days_since_quake >= 0) & (days_since_quake <= earthquake_window_days)
    ).astype(np.int8)
    df["is_new_year"] = ((df["date"].dt.month == 1) & (dom == 1)).astype(np.int8)

    assert df[oil_cols].isna().sum().sum() == 0, "Oil columns contain NaNs!"
    return df