from contextlib import asynccontextmanager
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.serving.schemas import (
    BatchForecastRequest,
    BatchForecastResponse,
    ForecastRequest,
    ForecastResponse,
    HealthResponse,
)
from src.serving.service import ForecastService

FRONTEND_DIR = Path("frontend")
service: ForecastService | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global service
    service = ForecastService()
    yield
    service = None


app = FastAPI(
    title="Multi-Horizon Probabilistic Retail Demand Forecasting API",
    description="Leak-free 14-day probabilistic retail demand forecasting (P10/P50/P90) with 2-bucket Global LightGBM and CQR calibration.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


def _get_service() -> ForecastService:
    if service is None:
        raise HTTPException(status_code=503, detail="Forecasting service not initialized.")
    return service


@app.get("/", include_in_schema=False)
def serve_frontend():
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend dashboard not found.")
    return FileResponse(str(index_path))


@app.get("/health", response_model=HealthResponse)
def health():
    svc = _get_service()
    return HealthResponse(
        status="ok",
        model_loaded=True,
        last_observed_date=svc.last_observed_date.strftime("%Y-%m-%d"),
        n_series=len(svc.series_history),
        cqr_margins={str(k): round(v, 4) for k, v in svc.cqr_margins.items()},
    )


@app.get("/api/v1/metadata")
def get_metadata():
    svc = _get_service()
    return {
        "stores": svc.stores_list,
        "families": svc.families_list,
        "last_observed_date": svc.last_observed_date.strftime("%Y-%m-%d"),
        "horizon_days": svc.horizon_days,
        "cqr_margins": {str(k): round(v, 4) for k, v in svc.cqr_margins.items()},
    }


@app.get("/api/v1/metrics")
def get_metrics():
    svc = _get_service()
    summary = svc.get_backtest_summary()
    if summary is None:
        return {"available": False, "message": "Run scripts/run_backtest.py to generate 5-fold backtest metrics."}
    return {"available": True, **summary}


@app.post("/api/v1/predict", response_model=ForecastResponse)
def predict(req: ForecastRequest):
    svc = _get_service()
    try:
        result = svc.predict_series(
            store_nbr=req.store_nbr,
            family=req.family,
            onpromotion_override=req.onpromotion_override,
            use_cqr=req.use_cqr,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return ForecastResponse(**result)


@app.post("/api/v1/predict/batch", response_model=BatchForecastResponse)
def predict_batch(req: BatchForecastRequest):
    svc = _get_service()
    t0 = time.perf_counter()
    results = []
    for item in req.items:
        try:
            res = svc.predict_series(
                store_nbr=item.store_nbr,
                family=item.family,
                onpromotion_override=item.onpromotion_override,
                use_cqr=item.use_cqr,
            )
            results.append(ForecastResponse(**res))
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return BatchForecastResponse(count=len(results), total_latency_ms=total_ms, results=results)
