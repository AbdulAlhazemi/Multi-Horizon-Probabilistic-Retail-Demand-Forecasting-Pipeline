from pydantic import BaseModel, Field


class ForecastRequest(BaseModel):
    store_nbr: int = Field(..., ge=1, le=54, description="Store identifier (1 to 54)")
    family: str = Field(..., min_length=1, description="Product family name (e.g. GROCERY I)")
    onpromotion_override: int | None = Field(
        default=None,
        ge=0,
        le=1000,
        description="Optional what-if promotion count applied across the 14-day forecast horizon",
    )
    use_cqr: bool = Field(default=True, description="Apply Conformalized Quantile Regression (80% interval calibration)")


class ForecastPoint(BaseModel):
    date: str
    horizon: int
    bucket: int
    p10: float
    p50: float
    p90: float
    interval_width: float
    is_payday: bool
    is_weekend: bool


class HistoryPoint(BaseModel):
    date: str
    sales: float
    onpromotion: int


class ForecastResponse(BaseModel):
    store_nbr: int
    family: str
    city: str
    state: str
    store_type: str
    cluster: int
    cutoff_date: str
    use_cqr: bool
    cqr_margins: dict[str, float]
    latency_ms: float
    total_p10: float
    total_p50: float
    total_p90: float
    mean_interval_width: float
    history: list[HistoryPoint]
    forecast: list[ForecastPoint]


class BatchForecastRequest(BaseModel):
    items: list[ForecastRequest] = Field(..., min_length=1, max_length=200)


class BatchForecastResponse(BaseModel):
    count: int
    total_latency_ms: float
    results: list[ForecastResponse]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    last_observed_date: str
    n_series: int
    cqr_margins: dict[str, float]
