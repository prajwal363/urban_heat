"""FastAPI service: zone data, model info and ESP32/DHT22 ingestion.
Run: uvicorn api:app --host 0.0.0.0 --port 8000   (0.0.0.0 lets the ESP32 reach it over Wi-Fi)"""
import json
import time
from collections import deque
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from pydantic import BaseModel, Field

import core

app = FastAPI(title="Bengaluru UHI API", version="1.1")
LOG = Path(__file__).with_name("sensor_log.json")  # keeps readings across restarts
_hist = deque(maxlen=300)
if LOG.exists():
    try:
        _hist.extend(json.loads(LOG.read_text()))
    except Exception:
        pass


class Reading(BaseModel):
    device_id: str
    temp: float = Field(ge=-40, le=85)   # DHT22 range; rejects garbage values
    hum: float = Field(ge=0, le=100)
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
    rec = r.model_dump() if hasattr(r, "model_dump") else r.dict()
    rec["ts"] = time.time()
    _hist.append(rec)
    try:
        LOG.write_text(json.dumps(list(_hist)))
    except Exception:
        pass
    return {"status": "ok"}


@app.get("/api/sensor/latest")
def latest():
    if not _hist:
        return {"status": "no data yet"}
    rec = dict(_hist[-1])
    rec["age_s"] = round(time.time() - rec["ts"], 1)  # seconds since the last reading
    return rec


@app.get("/api/sensor/history")
def history(limit: int = 120):
    return list(_hist)[-limit:]