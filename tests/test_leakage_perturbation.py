import numpy as np
import pandas as pd
import pytest

from src.features.pipeline import BUCKET_FEATURES, build_features


def _make_synthetic_panel(n_days: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2017-01-01", periods=n_days, freq="D")
    rows = []
    for store_nbr, city, state in [(1, "Quito", "Pichincha"), (2, "Guayaquil", "Guayas")]:
        for family in ["GROCERY I", "BEVERAGES"]:
            for d in dates:
                rows.append({
                    "store_nbr": store_nbr,
                    "family": family,
                    "date": d,
                    "sales": float(rng.gamma(shape=3.0, scale=20.0)),
                    "onpromotion": int(rng.integers(0, 10)),
                    "is_closed_day": 0,
                    "city": city,
                    "state": state,
                    "type": "A",
                    "cluster": 1,
                    "oil_lag_7": 50.0,
                    "oil_roll28_s7": 50.0,
                    "oil_diff14_s7": 0.5,
                    "oil_lag_14": 49.5,
                    "oil_roll28_s14": 49.5,
                    "oil_diff14_s14": -0.2,
                    "is_nat_holiday": 0,
                    "is_before_nat_hol": 0,
                    "is_after_nat_hol": 0,
                    "is_reg_holiday": 0,
                    "is_loc_holiday": 0,
                    "is_work_day": 0,
                    "is_holiday": 0,
                    "is_payday": int(d.day == 15),
                    "is_day_after_payday": int(d.day == 16),
                    "days_since_payday": int(d.day),
                    "is_earthquake_shock": 0,
                    "is_new_year": int(d.month == 1 and d.day == 1),
                })
    return pd.DataFrame(rows)


def test_future_perturbation_zero_leakage() -> None:
    """Corrupting future sales after cutoff must leave Bucket 1 (Days 1-7) & Bucket 2 (Days 8-14) bit-for-bit identical."""
    panel = _make_synthetic_panel(120)
    cutoff = panel["date"].max() - pd.Timedelta(days=14)
    bucket1_end = cutoff + pd.Timedelta(days=7)

    corrupted = panel.copy()
    corrupted.loc[corrupted["date"] > cutoff, "sales"] = corrupted.loc[corrupted["date"] > cutoff, "sales"] * 1000.0 + 9999.0

    feat_orig = build_features(panel)
    feat_corr = build_features(corrupted)

    orig_test = feat_orig[feat_orig["date"] > cutoff]
    corr_test = feat_corr[feat_corr["date"] > cutoff]

    b1_mask = orig_test["date"] <= bucket1_end
    b2_mask = orig_test["date"] > bucket1_end

    pd.testing.assert_frame_equal(
        orig_test.loc[b1_mask, BUCKET_FEATURES[1]].reset_index(drop=True),
        corr_test.loc[b1_mask, BUCKET_FEATURES[1]].reset_index(drop=True),
    )
    pd.testing.assert_frame_equal(
        orig_test.loc[b2_mask, BUCKET_FEATURES[2]].reset_index(drop=True),
        corr_test.loc[b2_mask, BUCKET_FEATURES[2]].reset_index(drop=True),
    )


def test_negative_control_catches_lag7_leakage_in_bucket2() -> None:
    """Sanity check: using lag_7 on Days 8-14 MUST be caught as leakage by the perturbation test."""
    panel = _make_synthetic_panel(120)
    cutoff = panel["date"].max() - pd.Timedelta(days=14)
    bucket1_end = cutoff + pd.Timedelta(days=7)

    corrupted = panel.copy()
    corrupted.loc[corrupted["date"] > cutoff, "sales"] += 5000.0

    feat_orig = build_features(panel)
    feat_corr = build_features(corrupted)

    b2_orig = feat_orig[feat_orig["date"] > bucket1_end]["lag_7"].reset_index(drop=True)
    b2_corr = feat_corr[feat_corr["date"] > bucket1_end]["lag_7"].reset_index(drop=True)

    with pytest.raises(AssertionError):
        pd.testing.assert_series_equal(b2_orig, b2_corr)