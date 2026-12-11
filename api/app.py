"""FastAPI service that serves the stored restaurant visitor forecasts.

Auth: every route except /health needs the X-API-Key header. In Azure the key
comes from Key Vault (see azure/infra/main.bicep); locally set RDA_API_KEY.
"""
from __future__ import annotations

import hmac
import logging
import os
import time
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request

from rda.service import ForecastService, LookupError_

log = logging.getLogger("rda.api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

FORECAST_PATH = Path(os.environ.get("RDA_FORECAST_PATH", "artifacts/forecast.parquet"))
svc = ForecastService(FORECAST_PATH)
app = FastAPI(title="Restaurant demand forecast API", version="1.0.0")


def require_key(x_api_key: str | None = Header(default=None)):
    expected = os.environ.get("RDA_API_KEY")
    if not expected:
        raise HTTPException(503, "service key not configured")
    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(401, "missing or wrong X-API-Key")


@app.middleware("http")
async def access_log(request: Request, call_next):
    t = time.perf_counter()
    resp = await call_next(request)
    # Log path and timing only; no keys or request bodies.
    log.info("%s %s %s %.1fms", request.method, request.url.path, resp.status_code, (time.perf_counter() - t) * 1000)
    return resp


@app.get("/health")
def health():
    return {"status": "ok", "forecast_from": str(svc.first_date.date()), "forecast_to": str(svc.last_date.date()),
            "stores": int(len(svc.stores))}


def _run(fn, *args):
    try:
        return fn(*args)
    except LookupError_ as e:
        raise HTTPException(422, str(e))


@app.get("/forecast/{store_id}", dependencies=[Depends(require_key)])
def forecast(store_id: str, date: str = Query(..., description="YYYY-MM-DD")):
    return _run(svc.forecast, store_id, date)


@app.get("/forecast/{store_id}/range", dependencies=[Depends(require_key)])
def forecast_range(store_id: str, start: str, end: str):
    return _run(svc.forecast_range, store_id, start, end)


@app.get("/staffing/{store_id}", dependencies=[Depends(require_key)])
def staffing(store_id: str, date: str, covers_per_staff: float):
    return _run(svc.plan_staffing, store_id, date, covers_per_staff)


@app.get("/stores", dependencies=[Depends(require_key)])
def stores(genre: str | None = None, prefecture: str | None = None, limit: int = 20):
    return svc.list_stores(genre, prefecture, limit)
