"""FastAPI service: zone data, model info and ESP32/DHT22 ingestion. Run: uvicorn api:app --reload"""
from typing import Optional

from fastapi import FastAPI
from pydantic import BaseModel

import core

app = FastAPI(title="Bengaluru UHI API", version="1.0")
_latest = {}


class Reading(BaseModel):
    device_id: str
    temp: float
    hum: float
    feels: Optional[float] = None


@app.get("/api/zones")
def zones():
    mode, wx = core.fetch_weather(core.ZONES)
    rows = core.analyse(core.ZONES, wx)
    return {"mode": mode, "zones": [{k: r[k] for k in ("name", "lat", "lon", "t", "f", "peak", "ri")} for r in rows]}


@app.get("/api/model")
def model():
    info = core.train()
    return {"metrics": info["metrics"], "importances": info["importances"]}


@app.post("/api/sensor")
def ingest(r: Reading):
    _latest.update(r.dict())
    return {"status": "ok"}


@app.get("/api/sensor/latest")
def latest():
    return _latest or {"status": "no data yet"}