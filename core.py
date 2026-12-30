"""Core service: zone data, Random Forest UHI model, weather feed, simulator.

Data provenance (keep in mind when presenting numbers):
  REAL      weather baseline (temperature, feels-like, humidity, wind) from Open-Meteo forecast
  MODELED   urban offset predicted by the Random Forest (trained on SIMULATED samples)
  ESTIMATED zone green / built-up / population values, and land cover for searched localities
"""
import math
from datetime import date, datetime, timedelta
from functools import lru_cache

import numpy as np
import requests
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

CORE = (12.9716, 77.5946)
FEATURES = ["LST", "NDVI", "NDBI", "Humidity", "Distance from core"]
# name, lat, lon, green %, built-up %, population (k/km2): approximate planning inputs
ZONES = [
    ("Majestic / KR Market", 12.9767, 77.5713, 6, 92, 20), ("Peenya Industrial", 13.0285, 77.5197, 8, 88, 6),
    ("Koramangala", 12.9352, 77.6245, 12, 85, 17), ("Indiranagar", 12.9784, 77.6408, 15, 82, 13),
    ("MG Road / CBD", 12.9755, 77.607, 20, 80, 8), ("Jayanagar", 12.925, 77.5938, 22, 78, 14),
    ("Whitefield", 12.9698, 77.75, 14, 78, 6), ("Electronic City", 12.8456, 77.6603, 16, 75, 5),
    ("JP Nagar", 12.9063, 77.5857, 24, 72, 9), ("Hebbal", 13.0358, 77.597, 20, 70, 7),
    ("Yelahanka", 13.1007, 77.5963, 25, 60, 4), ("Cubbon Park (reference)", 12.9763, 77.5929, 80, 12, 2),
    ("Malleshwaram", 13.0035, 77.5643, 20, 80, 16), ("Rajajinagar", 12.9916, 77.552, 15, 85, 16),
    ("Banashankari", 12.9255, 77.5468, 20, 80, 13), ("Marathahalli", 12.9569, 77.7011, 10, 86, 10),
    ("HSR Layout", 12.9116, 77.6389, 12, 84, 14), ("KR Puram", 13.01, 77.696, 10, 82, 8),
    ("Kengeri", 12.9177, 77.4833, 18, 75, 8), ("Devanahalli (Rural)", 13.2434, 77.7137, 35, 30, 1),
    ("Doddaballapura (Rural)", 13.2957, 77.5376, 30, 40, 2), ("Hoskote (Rural)", 13.0707, 77.7982, 32, 35, 2),
    ("Nelamangala (Rural)", 13.099, 77.391, 33, 35, 2), ("Anekal", 12.7108, 77.6955, 30, 45, 3),
]
RISK = [(27, "Comfortable", "#2e9e5b"), (32, "Caution", "#e0a800"), (41, "Extreme caution", "#e8590c"), (99, "Danger", "#c92a2a")]
# Estimated neighbourhood cooling (deg C) per intervention; scaled by built-up density
COOLING = {"trees": 0.6, "roofs": 0.5, "pavements": 0.3, "water": 0.4}


def risk(feels):
    return next((n, c) for lim, n, c in RISK if feels < lim)


def zone_kind(name):
    """'rural' | 'reference' | 'searched' | 'urban' (used for baselines and city-wide averages)."""
    if "(Rural)" in name:
        return "rural"
    if "(reference)" in name:
        return "reference"
    if "(searched)" in name:
        return "searched"
    return "urban"


def dist_km(lat, lon):
    return math.hypot((lat - CORE[0]) * 111, (lon - CORE[1]) * 108)


def land_features(green, built, air_t, rh, dist):
    """Feature vector. LST/NDVI/NDBI are proxies derived from land cover until
    real Landsat/MODIS pixel extraction is wired in."""
    g, b = green / 100, built / 100
    return [air_t + 2.5 * b - 3 * g, 0.1 + 0.7 * g, -0.2 + 0.6 * b, rh, dist]


@lru_cache(maxsize=1)
def train():
    """Random Forest trained on SIMULATED samples (physics-style UHI relation + noise).
    Metrics are on a 20% hold-out of that simulated set, not field validation."""
    rng = np.random.default_rng(42)
    n = 4000
    g = rng.uniform(5, 85, n)
    b = np.clip(100 - g * rng.uniform(0.6, 1.2, n), 10, 95)
    d, air, rh = rng.uniform(0, 45, n), rng.uniform(22, 36, n), rng.uniform(35, 95, n)
    y = 3.2 * b / 100 - 4 * g / 100 - 0.03 * d - 0.006 * (rh - 60) - 0.6 + rng.normal(0, 0.25, n)
    X = np.array([land_features(g[i], b[i], air[i], rh[i], d[i]) for i in range(n)])
    X[:, 0] += rng.normal(0, 0.6, n)  # LST retrieval noise
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    m = RandomForestRegressor(n_estimators=150, max_depth=12, random_state=42, n_jobs=-1).fit(Xtr, ytr)
    p = m.predict(Xte)
    return {
        "model": m,
        "metrics": {"R²": r2_score(yte, p), "MAE": mean_absolute_error(yte, p), "RMSE": mean_squared_error(yte, p) ** 0.5},
        "importances": dict(zip(FEATURES, m.feature_importances_)),
        "n_train": len(ytr), "n_test": len(yte),
    }


def _simulated_weather(n):
    """Deterministic daily curve used when the weather API is unreachable (identical for every zone)."""
    now = datetime.now()
    h0 = now.hour
    hours = [(h0 + k) % 24 for k in range(24)]
    t = [26 + 5 * math.sin(math.pi * (h - 9) / 12) for h in hours]
    start = datetime(now.year, now.month, now.day) - timedelta(days=1)  # yesterday 00:00 .. tomorrow 23:00
    times = [(start + timedelta(hours=k)).strftime("%Y-%m-%dT%H:00") for k in range(72)]
    all_t = [26 + 5 * math.sin(math.pi * ((k % 24) - 9) / 12) for k in range(72)]
    one = dict(rh=65, wind=8, hours=hours, labels=[f"{h:02d}:00" for h in hours], t=t, a=[x + 1.5 for x in t],
               grid_lat=None, grid_lon=None, elevation=None,
               all_times=times, all_t=all_t, all_a=[x + 1.5 for x in all_t], today=now.strftime("%Y-%m-%d"))
    return [one] * n


def fetch_weather(zones):
    """Open-Meteo forecast per zone. Returns (mode, data); falls back to simulation.
    Each item also keeps the grid cell actually used (grid_lat/grid_lon/elevation) so you can
    check which zones share the same weather cell."""
    try:
        r = requests.get("https://api.open-meteo.com/v1/forecast", timeout=8, params={
            "latitude": ",".join(str(z[1]) for z in zones), "longitude": ",".join(str(z[2]) for z in zones),
            "current": "relative_humidity_2m,wind_speed_10m", "hourly": "temperature_2m,apparent_temperature",
            "past_days": 1, "forecast_days": 2, "timezone": "Asia/Kolkata"})
        r.raise_for_status()
        raw = r.json()
        raw = raw if isinstance(raw, list) else [raw]
        out = []
        for x in raw:
            times, cur = x["hourly"]["time"], x["current"]
            s = next((i for i, t in enumerate(times) if t >= cur["time"]), 0)
            sl = slice(s, s + 24)
            out.append(dict(rh=cur["relative_humidity_2m"], wind=cur["wind_speed_10m"],
                            hours=[int(t[11:13]) for t in times[sl]], labels=[t[11:16] for t in times[sl]],
                            t=x["hourly"]["temperature_2m"][sl], a=x["hourly"]["apparent_temperature"][sl],
                            grid_lat=x.get("latitude"), grid_lon=x.get("longitude"), elevation=x.get("elevation"),
                            all_times=times, all_t=x["hourly"]["temperature_2m"], all_a=x["hourly"]["apparent_temperature"],
                            today=cur["time"][:10]))
        return "Live API", out
    except Exception:
        return "Simulation Fallback", _simulated_weather(len(zones))


def resilience(feels, green, pop):
    v = 0.5 * min(max((feels - 24) / 14, 0), 1) + 0.3 * pop / 20 + 0.2 * (1 - min(green, 100) / 100)
    return round(100 * (1 - v))


def _clean(v):
    """Fill missing (None) hourly values from the nearest neighbour so the model never sees NaN."""
    a = [None if x is None else float(x) for x in v]
    last = next((x for x in a if x is not None), 0.0)
    for i, x in enumerate(a):
        if x is None:
            a[i] = last
        else:
            last = x
    return np.array(a)


def analyse(zones, wx):
    """Per zone: final = REAL API baseline + MODELED urban offset.
    Keys added for transparency:
      api_t / api_f  real baseline now        off  modeled offset now
      uhi_model      offset minus mean rural offset (land-cover signal only)
      uhi_total      final temp minus mean rural temp (also contains weather-grid differences)
      kind, est      zone type; est=True when land cover was estimated (searched localities)"""
    model = train()["model"]
    out = []
    for (name, lat, lon, g, b, p), w in zip(zones, wx):
        d = dist_km(lat, lon)
        X = np.array([land_features(g, b, t, w["rh"], d) for t in w["t"]])
        mult = np.array([1.3 if (h < 7 or h >= 19) else 1.0 for h in w["hours"]]) * (1 - min(w["wind"], 20) / 40)
        off = np.clip(model.predict(X), -2.5, 3.5) * mult
        t, f = np.array(w["t"]) + off, np.array(w["a"]) + off
        daily, s3 = {}, None
        if w.get("all_times"):  # yesterday / today / tomorrow summaries (model offset applied to every hour)
            at, aa = _clean(w["all_t"]), _clean(w["all_a"])
            hrs = [int(x[11:13]) for x in w["all_times"]]
            mu = np.array([1.3 if (h < 7 or h >= 19) else 1.0 for h in hrs]) * (1 - min(w["wind"], 20) / 40)
            oa = np.clip(model.predict(np.array([land_features(g, b, v, w["rh"], d) for v in at])), -2.5, 3.5) * mu
            ta, fa = at + oa, aa + oa
            today = date.fromisoformat(w["today"])
            for key, dd in (("yesterday", today - timedelta(days=1)), ("today", today), ("tomorrow", today + timedelta(days=1))):
                ix = [i for i, x in enumerate(w["all_times"]) if x[:10] == dd.isoformat()]
                if ix:
                    pk = ix[int(np.argmax(fa[ix]))]
                    daily[key] = dict(date=dd.isoformat(), tmax=float(ta[ix].max()), tmin=float(ta[ix].min()),
                                      tavg=float(ta[ix].mean()), fmax=float(fa[ix].max()),
                                      peak_time=w["all_times"][pk][11:16], api_tmax=float(at[ix].max()))
            s3 = dict(labels=w["all_times"], t=ta.tolist(), f=fa.tolist())
        out.append(dict(name=name, daily=daily, series_3d=s3, lat=lat, lon=lon, green=g, built=b, pop=p, dist=d,
                        api_t=float(w["t"][0]), api_f=float(w["a"][0]), rh=w["rh"], wind=w["wind"],
                        grid_lat=w.get("grid_lat"), grid_lon=w.get("grid_lon"), elevation=w.get("elevation"),
                        t=float(t[0]), f=float(f[0]), off=float(off[0]), labels=w["labels"],
                        ser_t=t.tolist(), ser_f=f.tolist(), peak=float(f.max()), ri=resilience(float(f[0]), g, p),
                        kind=zone_kind(name), est=zone_kind(name) == "searched"))
    rural = [z for z in out if z["kind"] == "rural"]
    r_off = float(np.mean([z["off"] for z in rural])) if rural else 0.0
    r_t = float(np.mean([z["t"] for z in rural])) if rural else float(np.mean([z["t"] for z in out]))
    for z in out:
        z["uhi_model"] = z["off"] - r_off
        z["uhi_total"] = z["t"] - r_t
    return out


def simulate(z, picks):
    """Apply selected interventions to one zone -> (air temp, feels-like, cooling, resilience)."""
    drop = sum(COOLING[k] for k in picks) * (0.4 + z["built"] / 100)
    green = z["green"] + (15 if "trees" in picks else 0)
    return z["t"] - drop, z["f"] - drop, drop, resilience(z["f"] - drop, green, z["pop"])


def geocode(query):
    """Find a locality inside the Bengaluru Urban/Rural bounding box; land cover estimated from distance to core."""
    try:
        res = requests.get("https://geocoding-api.open-meteo.com/v1/search", params={"name": query, "count": 10}, timeout=6).json()
    except Exception:
        return None
    for p in res.get("results", []):
        if 12.6 < p["latitude"] < 13.6 and 77.3 < p["longitude"] < 78.0:
            d = dist_km(p["latitude"], p["longitude"])
            return (f"{p['name']} (searched)", p["latitude"], p["longitude"], round(float(np.clip(10 + 1.1 * d, 10, 45))),
                    round(float(np.clip(90 - 1.5 * d, 20, 90))), round(float(np.clip(20 - 0.8 * d, 1, 20))))
    return None