import numpy as np


def postprocess_quantiles(
    p10_log: np.ndarray,
    p50_log: np.ndarray,
    p90_log: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Invert log1p, clamp to >= 0, and guarantee monotonic P10 <= P50 <= P90."""
    p10 = np.maximum(0.0, np.expm1(p10_log))
    p50 = np.maximum(0.0, np.expm1(p50_log))
    p90 = np.maximum(0.0, np.expm1(p90_log))
    stacked = np.sort(np.vstack([p10, p50, p90]), axis=0)
    return stacked[0], stacked[1], stacked[2]


def fit_cqr_margin(
    y_calib_log: np.ndarray,
    p10_calib_log: np.ndarray,
    p90_calib_log: np.ndarray,
    alpha: float = 0.20,
) -> float:
    """Compute finite-sample conformal quantile margin Q in log-space for (1 - alpha) coverage."""
    scores = np.maximum(p10_calib_log - y_calib_log, y_calib_log - p90_calib_log)
    n = len(scores)
    q_level = min(1.0, (1.0 - alpha) * (1.0 + 1.0 / n))
    return float(np.quantile(scores, q_level, method="higher"))


def apply_cqr_margin(
    p10_log: np.ndarray,
    p90_log: np.ndarray,
    margin: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Adjust log-space [P10, P90] bounds by +/- margin."""
    return p10_log - margin, p90_log + margin