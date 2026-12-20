import argparse
import json
import time
from pathlib import Path

import numpy as np


def run_benchmark(url: str | None, n_warmup: int = 10, n_requests: int = 100) -> dict:
    sample_payloads = [
        {"store_nbr": 44, "family": "GROCERY I", "use_cqr": True},
        {"store_nbr": 1, "family": "BEVERAGES", "use_cqr": True},
        {"store_nbr": 24, "family": "DAIRY", "use_cqr": True},
        {"store_nbr": 47, "family": "PRODUCE", "use_cqr": True},
        {"store_nbr": 9, "family": "CLEANING", "use_cqr": True},
    ]

    latencies_ms: list[float] = []

    if url:
        import httpx

        with httpx.Client(base_url=url, timeout=10.0) as client:
            for i in range(n_warmup):
                r = client.post("/api/v1/predict", json=sample_payloads[i % len(sample_payloads)])
                r.raise_for_status()
            for i in range(n_requests):
                t0 = time.perf_counter()
                r = client.post("/api/v1/predict", json=sample_payloads[i % len(sample_payloads)])
                r.raise_for_status()
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    else:
        from fastapi.testclient import TestClient
        from src.serving.app import app

        with TestClient(app) as client:
            for i in range(n_warmup):
                r = client.post("/api/v1/predict", json=sample_payloads[i % len(sample_payloads)])
                assert r.status_code == 200
            for i in range(n_requests):
                t0 = time.perf_counter()
                r = client.post("/api/v1/predict", json=sample_payloads[i % len(sample_payloads)])
                assert r.status_code == 200
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies_ms)
    report = {
        "mode": f"live_http ({url})" if url else "in_process_fastapi_testclient",
        "n_warmup": n_warmup,
        "n_requests": n_requests,
        "mean_ms": round(float(np.mean(arr)), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "min_ms": round(float(np.min(arr)), 2),
        "max_ms": round(float(np.max(arr)), 2),
    }

    out_path = Path("artifacts/reports/latency_benchmark.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)

    print("================ LATENCY BENCHMARK ================")
    for k, v in report.items():
        print(f"  {k:12s}: {v}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark FastAPI /api/v1/predict latency.")
    parser.add_argument("--url", type=str, default=None, help="Live server URL (e.g. http://127.0.0.1:8000). Omit for in-process FastAPI TestClient.")
    parser.add_argument("--n-requests", type=int, default=100)
    args = parser.parse_args()
    run_benchmark(url=args.url, n_requests=args.n_requests)


if __name__ == "__main__":
    main()
