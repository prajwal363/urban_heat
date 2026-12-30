"""Streamlit dashboard: Bengaluru Urban Heat Island Prediction & Monitoring System."""
import base64
import io
import os
from datetime import datetime

import folium
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from PIL import Image
from streamlit_folium import st_folium

import core

st.set_page_config(page_title="Bengaluru UHI Monitor", page_icon="🌡️", layout="wide")
API_URL = os.getenv("UHI_API_URL", "http://127.0.0.1:8000")
ss = st.session_state
ss.setdefault("custom", [])
ss.setdefault("sel", "Koramangala")
ss.setdefault("ver", 0)
ss.setdefault("last_q", "")


def bump():
    ss.ver += 1


@st.cache_data(ttl=600, show_spinner="Fetching weather and running the model…")
def load(zones):
    mode, wx = core.fetch_weather(list(zones))
    return mode, core.analyse(list(zones), wx)


def actions(r):
    a = []
    if r["green"] < 15: a.append(f"Low green cover ({r['green']}%): plant native shade trees, target +10–15% canopy.")
    if r["built"] > 80: a.append(f"Dense built-up ({r['built']}%): cool-roof coatings and green roofs.")
    if r["pop"] >= 12: a.append("High population density: shaded bus stops, drinking-water points, cooling shelters.")
    if r["built"] < 50: a.append("Semi-rural: protect existing trees, tanks and lakes from paving.")
    return a + ["Light-coloured permeable pavements; revive nearby lakes for evaporative cooling."]


def heat_surface(res, lo, hi, w=90, h=120):
    """Inverse-distance interpolation of zone temperatures -> transparent PNG (blue = cool, red = hot)."""
    lats = np.linspace(13.35, 12.65, h)[:, None, None]
    lons = np.linspace(77.35, 77.85, w)[None, :, None]
    zl, zo, zt = (np.array([x[k] for x in res]) for k in ("lat", "lon", "t"))
    wgt = 1 / ((lats - zl) ** 2 + (lons - zo) ** 2 + 1e-4)
    f = np.clip(((wgt * zt).sum(-1) / wgt.sum(-1) - lo) / max(hi - lo, 0.1), 0, 1)
    rgba = np.stack([np.clip(f * 2, 0, 1), 1 - np.abs(2 * f - 1), np.clip(1 - f * 2, 0, 1), np.full(f.shape, 0.55)], -1)
    buf = io.BytesIO()
    Image.fromarray((rgba * 255).astype("uint8"), "RGBA").save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


OFFLINE_S = 30  # the ESP32 posts every 5 s; no reading for 30 s means offline


def fetch(path, timeout=0.8):
    try:
        return requests.get(f"{API_URL}{path}", timeout=timeout).json()
    except Exception:
        return None


@st.fragment(run_every=5)  # only this panel refreshes every 5 s, the rest of the page is untouched
def live_sensor(zone, z):
    d = fetch("/api/sensor/latest")
    if d is None:
        st.warning("Sensor API is offline. Start it with: uvicorn api:app --host 0.0.0.0 --port 8000")
        return
    if "temp" not in d:
        st.info("API is running. Waiting for the first ESP32 reading…")
        return
    online = d["age_s"] <= OFFLINE_S
    color = "#2e9e5b" if online else "#c92a2a"
    label = f"● Online · updated {d['age_s']:.0f} s ago" if online else f"● Offline · last reading {d['age_s'] / 60:.1f} min ago"
    st.markdown(f"<span style='background:{color};color:#fff;padding:3px 12px;border-radius:12px;font-size:13px'>{label}</span> "
                f"&nbsp; device <b>{d['device_id']}</b>", unsafe_allow_html=True)
    c = st.columns(5)
    c[0].metric("Sensor temp", f"{d['temp']:.1f} °C")
    c[1].metric("Humidity", f"{d['hum']:.0f} %")
    c[2].metric("Feels-like", f"{d['feels']:.1f} °C" if d.get("feels") is not None else "n/a")
    c[3].metric(f"vs model ({zone})", f"{d['temp'] - z['t']:+.1f} °C")
    c[4].metric("vs weather base (API)", f"{d['temp'] - z['api_t']:+.1f} °C")
    st.caption("Both comparisons use air temperature. A positive 'vs weather base' value is local heat the forecast grid does not see. "
               "The sensor should be shaded and ventilated, and calibrated against a reference thermometer.")
    h = fetch("/api/sensor/history?limit=120") or []
    if len(h) > 1:
        x = [datetime.fromtimestamp(p["ts"]) for p in h]
        fig = go.Figure([go.Scatter(x=x, y=[p["temp"] for p in h], name="Sensor °C", line_color="#c92a2a"),
                         go.Scatter(x=x, y=[p["hum"] for p in h], name="Humidity %", line_color="#1971c2", yaxis="y2")])
        fig.add_hline(y=z["t"], line_dash="dot", line_color="#6c757d", annotation_text=f"model: {zone}")
        fig.update_layout(height=240, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=-0.25),
                          yaxis=dict(title="°C"), yaxis2=dict(title="%", overlaying="y", side="right", showgrid=False))
        st.plotly_chart(fig, use_container_width=True)


zones = tuple(core.ZONES + ss.custom)
mode, res = load(zones)
if mode != "Live API":
    load.clear()  # never keep a fallback result in the cache: retry the live API on the next run
names = [r["name"] for r in res]
urban = [x for x in res if x["kind"] == "urban"]  # city-wide KPIs use these only
n_rural = sum(1 for x in res if x["kind"] == "rural")
base_t = float(np.mean([x["t"] for x in res if x["kind"] == "rural"]))  # rural mean temperature (display only)
if ss.sel not in names:
    ss.sel = names[0]

# ---------- header ----------
h1, h2 = st.columns([3, 2])
h1.title("Bengaluru Urban Heat Island Monitor")
h1.caption("AI-based prediction · Random Forest + weather forecast feed · SDG 11 · SDG 3")
live = mode == "Live API"
h2.markdown(
    "<div style='margin-top:1.6rem;text-align:right'>"
    f"<span style='background:{'#2e9e5b' if live else '#e0a800'};color:#fff;padding:5px 12px;border-radius:14px;font-size:13px'>● Weather: {mode}</span> "
    "<span style='background:#6c757d;color:#fff;padding:5px 12px;border-radius:14px;font-size:13px'>Urban model: simulated training</span></div>",
    unsafe_allow_html=True)

with st.expander("Model Performance & Data Sources"):
    info = core.train()
    c = st.columns(3)
    for col, (k, v) in zip(c, info["metrics"].items()):
        col.metric(k + " (hold-out)", f"{v:.3f}")
    imp = pd.Series(info["importances"]).sort_values()
    fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color="#1971c2"))
    fig.update_layout(title="Random Forest feature importances", height=260, margin=dict(l=0, r=0, t=40, b=0))
    st.plotly_chart(fig, use_container_width=True)
    cells = {(x["grid_lat"], x["grid_lon"]) for x in res if x["grid_lat"] is not None}
    st.markdown(
        "**What is real, modeled and estimated**\n"
        "- **Real:** base temperature, feels-like, humidity and wind from the Open-Meteo forecast (gridded model data, not station observations)"
        + (f"; {len(res)} zones map to {len(cells)} distinct weather grid cells, so nearby zones can share the same base value.\n" if cells else ".\n")
        + f"- **Modeled:** the urban offset from a Random Forest trained on {info['n_train']:,} *simulated* samples (evaluated on {info['n_test']:,}); "
        "metrics measure fit to the simulated relation, **not** field validation.\n"
        "- **Estimated:** zone green, built-up and population values; LST / NDVI / NDBI are proxies from land cover. "
        "Searched localities get land cover estimated from distance to the city core.")

top, daybar, kpi, alert, live_c = (st.container() for _ in range(5))
c_map, c_tbl = st.columns([3, 2])

# ---------- zone ranking (processed first so every panel reads one selection) ----------
df = pd.DataFrame([{"Zone": r["name"], "Temp °C": round(r["t"], 1), "Feels °C": round(r["f"], 1),
                    "Tomorrow max °C": round(r["daily"]["tomorrow"]["tmax"], 1) if "tomorrow" in r["daily"] else None,
                    "Base °C (API)": round(r["api_t"], 1), "UHI vs rural °C (model)": round(r["uhi_model"], 1),
                    "Risk": core.risk(r["f"])[0], "Resilience": r["ri"]} for r in res])
rank = df.sort_values("Temp °C", ascending=False).reset_index(drop=True)
with c_tbl:
    st.subheader("Zone ranking")
    ev = st.dataframe(rank, hide_index=True, height=430, on_select="rerun", selection_mode="single-row", key=f"tbl{ss.ver}")
    if ev.selection.rows:
        ss.sel = rank.loc[ev.selection.rows[0], "Zone"]

# ---------- search + selector ----------
with top:
    a, b = st.columns(2)
    q = a.text_input("Search a locality (Bengaluru Urban / Rural)", placeholder="e.g. Sarjapur, Hoskote, Yelahanka", key=f"q{ss.ver}").strip()
    if q and q != ss.last_q:
        ss.last_q = q
        hit = next((n for n in names if q.lower() in n.lower()), None)
        if hit is None:
            z = core.geocode(q)
            if z is None:
                a.error("Locality not found in Bengaluru Urban/Rural.")
            else:
                ss.custom.append(z)
                hit = z[0]
        if hit:
            ss.sel = hit
            bump()
            st.rerun()
    b.selectbox("Selected locality", names, key="sel", on_change=bump)

r = next(x for x in res if x["name"] == ss.sel)

# ---------- yesterday / today / tomorrow for the selected area ----------
def day_card(title, d, ref, ref_label, border, bg, big=False):
    rn, rc = core.risk(d["fmax"])
    delta = f"<div style='font-size:13px;margin-top:4px'>{d['tmax'] - ref['tmax']:+.1f} °C vs {ref_label} (max)</div>" if ref else ""
    return (f"<div style='border:{3 if big else 1}px solid {border};background:{bg};border-radius:12px;padding:{16 if big else 12}px'>"
            f"<div style='font-size:{15 if big else 13}px;font-weight:700;letter-spacing:.5px'>{title}</div>"
            f"<div style='color:#667;font-size:12px'>{d['date']}</div>"
            f"<div style='font-size:{36 if big else 26}px;font-weight:700;margin:4px 0'>{d['tmax']:.1f} °C</div>"
            f"<div style='font-size:13px'>max air · min {d['tmin']:.1f} · avg {d['tavg']:.1f}</div>"
            f"<div style='font-size:13px;margin:4px 0'>Peak feels-like <b>{d['fmax']:.1f} °C</b> at {d['peak_time']}</div>"
            f"<span style='background:{rc};color:#fff;padding:2px 10px;border-radius:10px;font-size:12px'>{rn}</span>{delta}</div>")


with daybar:
    dly = r["daily"]
    st.subheader(f"Yesterday · Today · Tomorrow: {r['name']}")
    if len(dly) < 3:
        st.info("Daily comparison is not available for this area right now.")
    else:
        yd, td, tm = dly["yesterday"], dly["today"], dly["tomorrow"]
        trn, trc = core.risk(tm["fmax"])
        c1, c2, c3 = st.columns([1, 1, 1.5])
        c1.markdown(day_card("YESTERDAY", yd, None, "", "#adb5bd", "#f8f9fa"), unsafe_allow_html=True)
        c2.markdown(day_card("TODAY", td, yd, "yesterday", "#1971c2", "#eef5fd"), unsafe_allow_html=True)
        c3.markdown(day_card("TOMORROW · KEY OUTLOOK", tm, td, "today", trc, trc + "22", big=True), unsafe_allow_html=True)
        advice = {"Comfortable": "No special precautions.", "Caution": "Hydrate often and limit long midday exposure.",
                  "Extreme caution": "Avoid outdoor work 12–4 pm; protect children and older adults.",
                  "Danger": "Heat-stroke risk: stay indoors in the afternoon and use cooling centres."}[trn]
        msg = (f"**Tomorrow in {r['name']}:** max {tm['tmax']:.1f} °C ({tm['tmax'] - td['tmax']:+.1f} °C vs today), "
               f"peak feels-like {tm['fmax']:.1f} °C around {tm['peak_time']}. **{trn}.** {advice}")
        (st.error if trn in ("Danger", "Extreme caution") else st.warning if trn == "Caution" else st.success)(msg)
        with st.expander("Hourly chart: yesterday, today and tomorrow"):
            s3 = r["series_3d"]
            x = pd.to_datetime(s3["labels"])
            fig = go.Figure([go.Scatter(x=x, y=s3["t"], name="Air temp °C", line_color="#e8590c"),
                             go.Scatter(x=x, y=s3["f"], name="Feels-like °C", line_color="#1971c2")])
            fig.add_vrect(x0=pd.Timestamp(tm["date"]), x1=pd.Timestamp(tm["date"]) + pd.Timedelta(hours=23), fillcolor=trc,
                          opacity=0.12, line_width=0, annotation_text="Tomorrow", annotation_position="top left")
            fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=-0.2))
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Yesterday is weather-model data, not a station observation. The urban offset is modeled and the same wind and humidity are assumed for all three days.")

# ---------- KPIs (urban zones only, so searches, rural towns and the park do not shift them) ----------
uhot = max(urban, key=lambda x: x["t"])
ucool = min(urban, key=lambda x: x["t"])
with kpi:
    k = st.columns(4)
    k[0].metric("City average (urban zones)", f"{sum(x['t'] for x in urban) / len(urban):.1f} °C")
    k[1].metric("Hottest urban zone", f"{uhot['t']:.1f} °C", uhot["name"], delta_color="off")
    k[2].metric("Spread across urban zones", f"{uhot['t'] - ucool['t']:.1f} °C", "hottest − coolest", delta_color="off")
    k[3].metric("Peak feels-like (24 h)", f"{max(x['peak'] for x in urban):.1f} °C")
with alert:
    top3 = sorted(urban, key=lambda x: -x["t"])[:3]
    st.warning("**Hotspot alert (now):** " + " · ".join(f"{x['name']} {x['t']:.1f} °C" for x in top3))
    tom = sorted([x for x in urban if "tomorrow" in x["daily"]], key=lambda x: -x["daily"]["tomorrow"]["tmax"])[:3]
    if tom:
        st.error("**Tomorrow's hottest urban zones:** " + " · ".join(f"{x['name']} {x['daily']['tomorrow']['tmax']:.1f} °C" for x in tom))

# ---------- live ground sensor ----------
sd = fetch("/api/sensor/latest", 0.6)
sensor_fresh = bool(sd) and "temp" in sd and sd.get("age_s", 1e9) <= OFFLINE_S
ss.setdefault("sensor_zone", ss.sel)
if ss.sensor_zone not in names:
    ss.sensor_zone = names[0]
with live_c:
    st.subheader("Live ground sensor (ESP32 + DHT22)")
    st.selectbox("Zone where the sensor is placed", names, key="sensor_zone")
    live_sensor(ss.sensor_zone, next(x for x in res if x["name"] == ss.sensor_zone))

# ---------- map ----------
with c_map:
    lo, hi = min(x["t"] for x in res), max(x["t"] for x in res)
    m = folium.Map(location=[r["lat"], r["lon"]], zoom_start=13, tiles="OpenStreetMap")
    folium.TileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                     attr="Esri, Maxar", name="Satellite (Esri)").add_to(m)
    folium.raster_layers.ImageOverlay(image=heat_surface(res, lo, hi), bounds=[[12.65, 77.35], [13.35, 77.85]],
                                      opacity=1, name="Predicted heat surface (relative)").add_to(m)
    for x in res:
        hue = 240 - 240 * (x["t"] - lo) / max(hi - lo, 0.1)
        rn_, rc_ = core.risk(x["f"])
        est = " <i>(est.)</i>" if x["est"] else ""
        pop = (f"<div style='font-family:sans-serif;min-width:210px'><b style='font-size:14px'>{x['name']}</b><br>"
               f"<span style='background:{rc_};color:#fff;padding:1px 8px;border-radius:8px;font-size:11px'>{rn_}</span>"
               f"<table style='font-size:12px;margin-top:6px'>"
               f"<tr><td>Weather base (API)</td><td><b>{x['api_t']:.1f} °C</b></td></tr>"
               f"<tr><td>Urban offset (model)</td><td><b>{x['off']:+.1f} °C</b></td></tr>"
               f"<tr><td>Air temp (final)</td><td><b>{x['t']:.1f} °C</b></td></tr>"
               f"<tr><td>Feels-like</td><td><b>{x['f']:.1f} °C</b></td></tr>"
               f"<tr><td>UHI vs rural (model)</td><td><b>{x['uhi_model']:+.1f} °C</b></td></tr>"
               f"<tr><td>Green / Built-up</td><td>{x['green']}% / {x['built']}%{est}</td></tr>"
               f"<tr><td>Resilience</td><td>{x['ri']}/100</td></tr></table></div>")
        folium.CircleMarker([x["lat"], x["lon"]], radius=14 if x["name"] == ss.sel else 10, color="#fff", weight=2, fill=True,
                            fill_color=f"hsl({hue:.0f},80%,50%)", fill_opacity=0.9, tooltip=x["name"],
                            popup=folium.Popup(pop, show=x["name"] == ss.sel, max_width=280)).add_to(m)
    if sensor_fresh:  # control point: ground sensor shown at its zone
        sz = next(x for x in res if x["name"] == ss.sensor_zone)
        folium.Marker([sz["lat"], sz["lon"]], icon=folium.Icon(color="black", icon="info-sign"),
                      tooltip="ESP32 ground sensor",
                      popup=f"<b>ESP32 sensor</b><br>{sd['temp']:.1f} °C · {sd['hum']:.0f} %<br>model: {sz['t']:.1f} °C<br>{sd['age_s']:.0f} s ago").add_to(m)
    folium.LayerControl().add_to(m)
    st_folium(m, height=470, use_container_width=True, key=f"map-{ss.sel}", returned_objects=[])

# ---------- where urban heat differs ----------
st.subheader("Where urban heat differs most (model, vs rural baseline)")
u = pd.DataFrame({"Zone": [x["name"] for x in res], "UHI": [x["uhi_model"] for x in res]}).sort_values("UHI")
fig = go.Figure(go.Bar(x=u["UHI"], y=u["Zone"], orientation="h",
                       marker_color=["#c92a2a" if z == ss.sel else "#e8590c" if v > 0 else "#2e9e5b" for z, v in zip(u["Zone"], u["UHI"])]))
fig.update_layout(height=max(320, 22 * len(u)), margin=dict(l=0, r=0, t=10, b=0), xaxis_title="Modeled land-cover offset: °C above (+) / below (−) rural mean")
st.plotly_chart(fig, use_container_width=True)
st.caption("Land-cover signal only. The weather-grid difference between locations is excluded, so it is not part of this chart.")

# ---------- forecast + selected area ----------
f1, f2 = st.columns(2)
with f1:
    st.subheader(f"24-hour AI forecast: {r['name']}")
    fig = go.Figure([go.Scatter(x=r["labels"], y=r["ser_t"], name="Air temp °C", line_color="#e8590c"),
                     go.Scatter(x=r["labels"], y=r["ser_f"], name="Feels-like °C", line_color="#1971c2")])
    fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, use_container_width=True)
with f2:
    st.subheader(f"Selected area: {r['name']}")
    pk = next(x for x in res if x["name"].startswith("Cubbon"))
    s = st.columns(4)
    s[0].metric("Air temp", f"{r['t']:.1f} °C")
    s[1].metric("Feels-like", f"{r['f']:.1f} °C")
    s[2].metric("Offset vs Cubbon Park (model)", f"{r['off'] - pk['off']:+.1f} °C")
    s[3].metric("Resilience", f"{r['ri']}/100")
    rn, rc = core.risk(r["f"])
    st.markdown(f"<span style='background:{rc};color:#fff;padding:2px 10px;border-radius:10px'>{rn}</span> "
                f"Green {r['green']}% · Built-up {r['built']}%{' (est.)' if r['est'] else ''} · Pop ≈ {r['pop']}k/km²", unsafe_allow_html=True)
    st.markdown(f"**Breakdown:** weather base {r['api_t']:.1f} °C (real forecast) {r['off']:+.1f} °C urban offset (model) = **{r['t']:.1f} °C**")
    st.markdown(f"**UHI vs rural (model):** {r['uhi_model']:+.1f} °C · incl. weather-grid difference: {r['uhi_total']:+.1f} °C "
                f"(rural mean {base_t:.1f} °C, {n_rural} rural zones)")
    if r["est"]:
        st.caption("Land cover for this locality is estimated from its distance to the city core, not measured.")
    st.markdown("\n".join(f"- {t}" for t in actions(r)))
    st.link_button("Open in Google Maps satellite", f"https://www.google.com/maps/@{r['lat']},{r['lon']},16z/data=!3m1!1e3")

# ---------- cooling-impact simulator ----------
st.subheader(f"Cooling-impact simulator: {r['name']}")
opts = {"trees": "Tree canopy +15%", "roofs": "Cool / white roofs", "pavements": "Cool pavements", "water": "Lake / water-body restoration"}
cc = st.columns(4)
picks = [k for (k, label), col in zip(opts.items(), cc) if col.checkbox(label, key=f"sim_{k}")]
nt, nf, drop, nri = core.simulate(r, picks)
sm = st.columns(5)
sm[0].metric("New air temp", f"{nt:.1f} °C", f"{-drop:.2f} °C" if drop else None, delta_color="inverse")
sm[1].metric("New feels-like", f"{nf:.1f} °C", f"{-drop:.2f} °C" if drop else None, delta_color="inverse")
sm[2].metric("Cooling drop", f"{drop:.2f} °C")
sm[3].metric("Resilience index", f"{nri}/100", f"{nri - r['ri']:+d}" if nri != r["ri"] else None)
sm[4].metric("Interventions", len(picks))
fig = go.Figure([go.Bar(name="Before", x=["Air temp", "Feels-like"], y=[r["t"], r["f"]], marker_color="#e8590c"),
                 go.Bar(name="After", x=["Air temp", "Feels-like"], y=[nt, nf], marker_color="#2e9e5b")])
fig.update_layout(barmode="group", height=300, yaxis_title="°C", margin=dict(l=0, r=0, t=10, b=0))
fig.update_yaxes(range=[min(r["f"], nf, r["t"], nt) - 3, max(r["f"], r["t"]) + 1])
st.plotly_chart(fig, use_container_width=True)
st.caption("Cooling figures are literature-based estimates scaled by built-up density, not measurements.")

# ---------- hardware schema ----------
with st.expander("ESP32 + DHT22 API schema"):
    st.markdown("The firmware sends one reading every 5 s. Live values appear in **Live ground sensor** near the top.")
    st.code('POST /api/sensor\n{"device_id": "esp32-01", "temp": 31.2, "hum": 54, "feels": 32.8}', language="json")

# ---------- cautions + SDG ----------
st.subheader("Cautions & SDG alignment")
c1, c2 = st.columns(2)
c1.markdown("**Health cautions: SDG 3 Good Health & Well-being**\n"
            "- Drink water every 30–45 minutes; avoid outdoor work 12–4 pm.\n"
            "- Wear light, loose, light-coloured clothing; use a cap or umbrella.\n"
            "- Check on elderly people, children, outdoor workers; never leave anyone in a parked vehicle.\n"
            "- Headache, dizziness, cramps or confusion: move to shade, cool down, seek medical help.")
c2.markdown("**Planner measures: SDG 11 Sustainable Cities · SDG 13 Climate Action**\n"
            "- Street trees, pocket forests, shaded footpaths; protect and restore lakes and tanks.\n"
            "- Cool roofs, green roofs and light permeable pavements.\n"
            "- Wind corridors between towers; reduce waste heat via public transport and efficient cooling.\n"
            "- Heat-action plans, cooling shelters and monitoring that tracks the effect of each intervention.")