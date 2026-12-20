import numpy as np

from src.models.cqr import apply_cqr_margin, fit_cqr_margin, postprocess_quantiles
from src.validation.metrics import pinball_loss, wape


def test_postprocess_enforces_non_negative_and_monotonic() -> None:
    # Intentionally negative and crossed raw log-space predictions
    p10_log = np.array([3.0, -5.0, 2.5])
    p50_log = np.array([1.0, -1.0, 2.0])
    p90_log = np.array([2.0, -2.0, 1.5])

    p10, p50, p90 = postprocess_quantiles(p10_log, p50_log, p90_log)

    assert np.all(p10 >= 0.0)
    assert np.all(p10 <= p50)
    assert np.all(p50 <= p90)


def test_cqr_calibrates_undercovered_intervals() -> None:
    rng = np.random.default_rng(42)
    y_calib = rng.normal(loc=5.0, scale=1.0, size=2000)
    y_test = rng.normal(loc=5.0, scale=1.0, size=2000)

    # Deliberately overconfident (too narrow) raw interval: [4.5, 5.5] (~38% coverage)
    raw_lo = np.full(2000, 4.5)
    raw_hi = np.full(2000, 5.5)

    raw_cov = float(np.mean((y_test >= raw_lo) & (y_test <= raw_hi)))
    assert raw_cov < 0.50

    margin = fit_cqr_margin(y_calib, raw_lo, raw_hi, alpha=0.20)
    cal_lo, cal_hi = apply_cqr_margin(raw_lo, raw_hi, margin)
    cal_cov = float(np.mean((y_test >= cal_lo) & (y_test <= cal_hi)))

    assert 0.77 <= cal_cov <= 0.83


def test_wape_and_pinball_exact() -> None:
    y_true = np.array([10.0, 20.0, 30.0])
    y_pred = np.array([12.0, 18.0, 30.0])
    assert np.isclose(wape(y_true, y_pred), 4.0 / 60.0)
    assert np.isclose(pinball_loss(y_true, y_pred, 0.50), np.mean(np.abs(y_true - y_pred)) * 0.5)