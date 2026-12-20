from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from src.serving.app import app

ARTIFACTS_READY = (
    Path("artifacts/models/metadata.json").exists()
    and Path("data/processed/recent_history.parquet").exists()
)


@pytest.mark.skipif(not ARTIFACTS_READY, reason="Production artifacts not yet built.")
def test_api_health_and_predict_invariants() -> None:
    with TestClient(app) as client:
        # 1. Health check
        h = client.get("/health")
        assert h.status_code == 200
        body = h.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True
        assert body["n_series"] == 1782

        # 2. Frontend served at root + metadata & metrics endpoints
        root = client.get("/")
        assert root.status_code == 200
        assert "Multi-Horizon Retail Demand Forecasting" in root.text

        meta = client.get("/api/v1/metadata")
        assert meta.status_code == 200
        assert len(meta.json()["stores"]) == 54
        assert len(meta.json()["families"]) == 33

        metrics = client.get("/api/v1/metrics")
        assert metrics.status_code == 200

        # 3. Predict endpoint: 14 days, non-negative, strictly monotonic P10 <= P50 <= P90
        r = client.post("/api/v1/predict", json={"store_nbr": 44, "family": "GROCERY I", "use_cqr": True})
        assert r.status_code == 200
        data = r.json()
        assert len(data["forecast"]) == 14
        assert len(data["history"]) == 28
        for pt in data["forecast"]:
            assert 0.0 <= pt["p10"] <= pt["p50"] <= pt["p90"]

        # 4. Invalid series returns 404
        bad = client.post("/api/v1/predict", json={"store_nbr": 1, "family": "NON_EXISTENT"})
        assert bad.status_code == 404
