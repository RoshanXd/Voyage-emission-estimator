"""Voyage Emissions Estimator — Streamlit demo.

Run with:  streamlit run app.py

Every external call (searoute, Open-Meteo marine and weather forecasts) is
wrapped in try/except with a fallback, so the app keeps working offline.

Weather: the route is split into segments, and each segment gets the forecast
wave height and wind for the hour the ship is expected to be there. Rough
conditions either add fuel (ship holds speed) or slow the ship (ship holds
engine power). Beyond the forecast range, fair weather is assumed.

Visual assets are all open source and embedded in this file: Lucide icons
(ISC licence), a hand-drawn SVG ship, Inter / Manrope fonts (SIL OFL, set in
.streamlit/config.toml) and OpenStreetMap tiles (ODbL, no API key).
"""

import math
from datetime import datetime, timedelta, timezone

import altair as alt
import folium
import pandas as pd
import requests
import streamlit as st
from streamlit_folium import st_folium

# --------------------------------------------------------------------------
# Static data
# --------------------------------------------------------------------------

# (lat, lon) at the port approach, slightly offshore so the sea route and the
# marine forecast start and end on water.
PORTS = {
    "Singapore":       {"lat": 1.22,  "lon": 103.85},
    "Port Klang":      {"lat": 2.95,  "lon": 101.30},
    "Hong Kong":       {"lat": 22.25, "lon": 114.15},
    "Shanghai":        {"lat": 30.62, "lon": 122.10},
    "Rotterdam":       {"lat": 52.00, "lon": 3.95},
    "Los Angeles":     {"lat": 33.70, "lon": -118.25},
    "Jebel Ali":       {"lat": 25.03, "lon": 55.00},
    "Busan":           {"lat": 35.05, "lon": 129.07},
    "Colombo":         {"lat": 6.95,  "lon": 79.82},
    "Tanjung Pelepas": {"lat": 1.33,  "lon": 103.54},
}

# Design speed (knots) and main-engine fuel burn at design speed (t/day).
VESSEL_PRESETS = {
    "Container ship – Feeder (1,700 TEU)":  {"design_speed": 16.0, "design_fuel": 30.0},
    "Container ship – Panamax (4,500 TEU)": {"design_speed": 18.0, "design_fuel": 80.0},
    "Container ship – ULCV (20,000 TEU)":   {"design_speed": 20.0, "design_fuel": 200.0},
    "Bulk carrier – Supramax":              {"design_speed": 14.0, "design_fuel": 30.0},
    "Bulk carrier – Capesize":              {"design_speed": 14.0, "design_fuel": 55.0},
    "Tanker – Aframax":                     {"design_speed": 14.5, "design_fuel": 45.0},
    "Tanker – VLCC":                        {"design_speed": 15.0, "design_fuel": 75.0},
    "LNG carrier (174k m³)":                {"design_speed": 19.5, "design_fuel": 110.0},
}

# IMO CO2 conversion factors Cf (t CO2 / t fuel), MEPC.308(73) / MEPC.364(79).
FUEL_TYPES = {
    "HFO (Heavy Fuel Oil)":          {"cf": 3.114, "price": 480.0},
    "VLSFO / LFO":                   {"cf": 3.151, "price": 600.0},
    "MGO / MDO (Marine Gas/Diesel)": {"cf": 3.206, "price": 780.0},
    "LNG":                           {"cf": 2.750, "price": 650.0},
    "Methanol":                      {"cf": 1.375, "price": 550.0},
    "LPG (Propane)":                 {"cf": 3.000, "price": 620.0},
}

ROUTE_DETOUR_FACTOR = 1.25  # great-circle → realistic sea distance (fallback only)
DEFAULT_HIRE_USD_DAY = 15_000.0  # indicative charter hire / daily running cost

# Weather model
MARINE_URL = "https://marine-api.open-meteo.com/v1/marine"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
# Open-Meteo's free tier counts every location in a batched request, so keep the
# point count modest and ask only for the ~10 days the marine forecast covers.
FORECAST_DAYS = 10
WEATHER_STEP_NM = 200       # route segment length (≈ 11 h of sailing at 18 kn)
MAX_WEATHER_POINTS = 40     # one batched request per source, whatever the route length

# Upper limits (exclusive) of Beaufort forces 0–11 in knots; 64 kn and above is force 12.
BEAUFORT_LIMITS_KN = [1, 4, 7, 11, 17, 22, 28, 34, 41, 48, 56, 64]
# Upper limits (inclusive) of Douglas sea states 0–8 by wave height in metres; above is 9.
DOUGLAS_LIMITS_M = [0.0, 0.1, 0.5, 1.25, 2.5, 4.0, 6.0, 9.0, 14.0]

# "Good weather" as commonly defined in charter parties: up to Beaufort 4 and Douglas 3.
GOOD_WEATHER_MAX_BEAUFORT = 4
GOOD_WEATHER_MAX_SEA_STATE = 3

# Indicative extra power needed in wind and waves (the larger of the two applies).
# Levels below the table add nothing; levels above it add 40%.
FUEL_ADDITION_BY_BEAUFORT = {5: 0.05, 6: 0.10, 7: 0.20, 8: 0.30}
FUEL_ADDITION_BY_SEA_STATE = {4: 0.05, 5: 0.10, 6: 0.20, 7: 0.30}
MAX_FUEL_ADDITION = 0.40

HOLD_SPEED = "Holds speed (burns more fuel)"
HOLD_POWER = "Holds engine power (slows down)"

# Design tokens (kept in sync with .streamlit/config.toml)
NAVY = "#0B1F33"
NAVY_2 = "#13365A"
TEAL = "#0F766E"
TEAL_LIGHT = "#14B8A6"
ORANGE = "#EA580C"
INK = "#0F172A"
MUTED = "#64748B"
GRID = "#E2E8F0"
SLATE = "#94A3B8"
# Route weather conditions (always shown with a text label as well)
CONDITION_COLOURS = {"Good": TEAL, "Moderate": "#D97706", "Rough": "#B91C1C", "No forecast": SLATE}


# --------------------------------------------------------------------------
# External calls (each with an offline fallback)
# --------------------------------------------------------------------------

def great_circle_nm(lat1, lon1, lat2, lon2):
    r_nm = 3440.065
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r_nm * math.asin(math.sqrt(a))


@st.cache_data(show_spinner=False)
def get_route(origin: str, destination: str):
    """Return (coords as [[lat, lon], ...], distance_nm, is_live)."""
    o, d = PORTS[origin], PORTS[destination]
    try:
        import searoute as sr

        route = sr.searoute([o["lon"], o["lat"]], [d["lon"], d["lat"]], units="naut")
        coords = [[lat, lon] for lon, lat in route["geometry"]["coordinates"]]
        distance = float(route["properties"]["length"])
        if not coords or distance <= 0:
            raise ValueError("empty route")
        return coords, distance, True
    except Exception:
        distance = great_circle_nm(o["lat"], o["lon"], d["lat"], d["lon"]) * ROUTE_DETOUR_FACTOR
        return [[o["lat"], o["lon"]], [d["lat"], d["lon"]]], distance, False


def sample_route(coords, distance_nm):
    """Split the route into equal segments; return (segment midpoints, segment length in nm)."""
    legs = [great_circle_nm(a[0], a[1], b[0], b[1]) for a, b in zip(coords, coords[1:])]
    total = sum(legs)
    n = min(MAX_WEATHER_POINTS, max(1, round(distance_nm / WEATHER_STEP_NM)))
    points = []
    for i in range(n):
        target, walked = (i + 0.5) / n * total, 0.0
        for k, ((lat1, lon1), (lat2, lon2)) in enumerate(zip(coords, coords[1:])):
            if walked + legs[k] >= target or k == len(legs) - 1:
                f = (target - walked) / legs[k] if legs[k] else 0.0
                if lon2 - lon1 > 180:  # crossing the date line
                    lon2 -= 360
                elif lon2 - lon1 < -180:
                    lon2 += 360
                lon = (lon1 + f * (lon2 - lon1) + 180) % 360 - 180
                points.append((round(lat1 + f * (lat2 - lat1), 2), round(lon, 2)))
                break
            walked += legs[k]
    return tuple(points), distance_nm / n


def _fetch_hourly(url, points, variable, extra=None):
    """One batched Open-Meteo request; returns [(first hour, values)] per point, or None."""
    try:
        resp = requests.get(
            url,
            params={
                "latitude": ",".join(f"{lat:.2f}" for lat, _ in points),
                "longitude": ",".join(f"{lon:.2f}" for _, lon in points),
                "hourly": variable, "forecast_days": FORECAST_DAYS, **(extra or {}),
            },
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
        data = data if isinstance(data, list) else [data]
        if len(data) != len(points):
            raise ValueError("unexpected number of locations")
        return [(d["hourly"]["time"][0], d["hourly"][variable]) for d in data]
    except Exception:
        return None


@st.cache_data(ttl=3 * 3600, show_spinner=False)
def get_route_weather(points):
    """Hourly wave height (m) and wind speed (kn) forecasts for each route point.

    Returns (waves, wind); either is None when that service could not be reached.
    """
    waves = _fetch_hourly(MARINE_URL, points, "wave_height")
    wind = _fetch_hourly(FORECAST_URL, points, "wind_speed_10m", {"wind_speed_unit": "kn"})
    return waves, wind


# --------------------------------------------------------------------------
# Formulas
# --------------------------------------------------------------------------

def daily_fuel(speed, design_speed, design_fuel, penalty=0.0):
    """Cube law: fuel/day = design_fuel × (speed / design_speed)^3, plus weather penalty."""
    return design_fuel * (speed / design_speed) ** 3 * (1 + penalty)


def voyage(distance_nm, speed, design_speed, design_fuel, cf, penalty=0.0):
    days = distance_nm / (speed * 24)
    per_day = daily_fuel(speed, design_speed, design_fuel, penalty)
    fuel = per_day * days
    return {"days": days, "daily_fuel": per_day, "fuel": fuel, "co2": fuel * cf}


def beaufort(wind_kn):
    return next((force for force, limit in enumerate(BEAUFORT_LIMITS_KN) if wind_kn < limit), 12)


def sea_state(wave_m):
    return next((state for state, limit in enumerate(DOUGLAS_LIMITS_M) if wave_m <= limit), 9)


def fuel_addition(table, level):
    if level is None or level < min(table):
        return 0.0
    return table.get(level, MAX_FUEL_ADDITION)


def forecast_at(series, i, when):
    """Forecast value for route point i at time `when`, or None outside the forecast."""
    if series is None:
        return None
    first_hour, values = series[i]
    start = datetime.fromisoformat(first_hour).replace(tzinfo=timezone.utc)
    idx = int((when - start).total_seconds() // 3600)
    return values[idx] if 0 <= idx < len(values) else None


def sail(points, segment_nm, weather, speed, base_daily_fuel, departure, mode):
    """Sail the route segment by segment through the forecast.

    Each segment takes the forecast at its midpoint for the hour the ship gets
    there. Rough weather adds fuel at constant speed (HOLD_SPEED), or cuts speed
    at constant fuel burn (HOLD_POWER): with power ∝ speed³, extra power demand
    `a` means speed falls by a factor of (1 + a)^(1/3).
    """
    waves, wind = weather
    t, rows = departure, []
    for i, (lat, lon) in enumerate(points):
        midpoint = t + timedelta(hours=segment_nm / speed / 2)
        wave = forecast_at(waves, i, midpoint)
        wind_kn = forecast_at(wind, i, midpoint) if wave is not None else None
        force = beaufort(wind_kn) if wind_kn is not None else None
        state = sea_state(wave) if wave is not None else None
        addition = max(fuel_addition(FUEL_ADDITION_BY_BEAUFORT, force),
                       fuel_addition(FUEL_ADDITION_BY_SEA_STATE, state))
        if mode == HOLD_POWER:
            seg_speed, fuel_rate = speed / (1 + addition) ** (1 / 3), base_daily_fuel
        else:
            seg_speed, fuel_rate = speed, base_daily_fuel * (1 + addition)
        hours = segment_nm / seg_speed
        if wave is None:
            condition = "No forecast"
        elif addition == 0:
            condition = "Good"
        else:
            condition = "Moderate" if addition <= 0.10 else "Rough"
        rows.append({
            "lat": lat, "lon": lon, "day": (midpoint - departure).total_seconds() / 86400,
            "wave_m": wave, "wind_kn": wind_kn, "beaufort": force, "sea_state": state,
            "addition": addition, "speed": seg_speed, "hours": hours,
            "fuel": fuel_rate * hours / 24, "condition": condition,
        })
        t += timedelta(hours=hours)
    return rows


# --------------------------------------------------------------------------
# Visual assets: Lucide icons (ISC licence) and a hand-drawn ship illustration
# --------------------------------------------------------------------------

ICONS = {
    "route": '<circle cx="6" cy="19" r="3"/><path d="M9 19h8.5a3.5 3.5 0 0 0 0-7h-11a3.5 3.5 0 0 1 0-7H15"/><circle cx="18" cy="5" r="3"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>',
    "waves": ''.join(
        f'<path d="M2 {y}c.6.5 1.2 1 2.5 1C7 {y + 1} 7 {y - 1} 9.5 {y - 1}c2.6 0 2.4 2 5 2 2.5 0 2.5-2 5-2 1.3 0 1.9.5 2.5 1"/>'
        for y in (6, 12, 18)
    ),
    "fuel": '<line x1="3" x2="15" y1="22" y2="22"/><line x1="4" x2="14" y1="9" y2="9"/><path d="M14 22V4a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v18"/><path d="M14 13h2a2 2 0 0 1 2 2v2a2 2 0 0 0 2 2a2 2 0 0 0 2-2V9.83a2 2 0 0 0-.59-1.42L18 5"/>',
    "droplet": '<path d="M12 22a7 7 0 0 0 7-7c0-2-1-3.9-3-5.5s-3.5-4-4-6.5c-.5 2.5-2 4.9-4 6.5C6 11.1 5 13 5 15a7 7 0 0 0 7 7z"/>',
    "cloud": '<path d="M17.5 19H9a7 7 0 1 1 6.71-9h1.79a4.5 4.5 0 1 1 0 9Z"/>',
    "dollar": '<line x1="12" x2="12" y1="2" y2="22"/><path d="M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/>',
    "leaf": '<path d="M11 20A7 7 0 0 1 9.8 6.1C15.5 5 17 4.48 19 2c1 2 2 4.18 2 8 0 5.5-4.78 10-10 10Z"/><path d="M2 21c0-3 1.85-5.36 5.08-6C9.5 14.52 12 13 13 12"/>',
    "ship": '<path d="M12 10.19V14"/><path d="M12 2v3"/><path d="M19 13V7a2 2 0 0 0-2-2H7a2 2 0 0 0-2 2v6"/><path d="M19.38 20A11.6 11.6 0 0 0 21 14l-8.19-3.64a2 2 0 0 0-1.62 0L3 14a11.6 11.6 0 0 0 2.81 7.76"/><path d="M2 21c.6.5 1.2 1 2.5 1 2.5 0 2.5-2 5-2 1.3 0 1.9.5 2.5 1s1.2 1 2.5 1c2.5 0 2.5-2 5-2 1.3 0 1.9.5 2.5 1"/>',
    "alert": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/><path d="M12 9v4"/><path d="M12 17h.01"/>',
    "check": '<circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/>',
    "map": '<path d="M14.1 4.6 9.9 2.4a2 2 0 0 0-1.8 0L3.6 4.7A1 1 0 0 0 3 5.6v14.2a1 1 0 0 0 1.4.9l3.7-1.9a2 2 0 0 1 1.8 0l4.2 2.2a2 2 0 0 0 1.8 0l4.5-2.3a1 1 0 0 0 .6-.9V3.6a1 1 0 0 0-1.4-.9l-3.7 1.9a2 2 0 0 1-1.8 0Z"/><path d="M15 5.8v15"/><path d="M9 2.2v15"/>',
    "chart": '<path d="M3 3v16a2 2 0 0 0 2 2h16"/><path d="m19 9-5 5-4-4-3 3"/>',
}


def icon(name: str, size: int = 20, color: str = "currentColor") -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
        f'fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        f'{ICONS[name]}</svg>'
    )


def ship_illustration() -> str:
    """Container ship on a calm sea, drawn for the header banner."""
    palette = ["#14B8A6", "#F97316", "#38BDF8", "#CBD5E1", "#FBBF24", "#0EA5E9"]
    boxes = []
    for tier, y in enumerate((106, 93, 80)):
        cols = range(7) if tier < 2 else range(1, 6)
        for c in cols:
            fill = palette[(c * 2 + tier) % len(palette)]
            boxes.append(f'<rect x="{92 + c * 24}" y="{y}" width="22" height="11" rx="1.5" fill="{fill}"/>')
    return f"""
<svg viewBox="0 0 380 190" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Container ship illustration">
{''.join(boxes)}
<rect x="268" y="66" width="34" height="51" rx="2" fill="#F8FAFC"/>
<rect x="272" y="73" width="26" height="6" rx="1" fill="{NAVY_2}"/>
<rect x="272" y="85" width="26" height="4" rx="1" fill="#94A3B8"/>
<rect x="279" y="50" width="12" height="16" rx="1.5" fill="#F97316"/>
<rect x="279" y="54" width="12" height="3" fill="{NAVY}"/>
<line x1="96" y1="80" x2="96" y2="58" stroke="#CBD5E1" stroke-width="2"/>
<path d="M58 117 H330 L312 150 H78 Z" fill="#F8FAFC"/>
<path d="M70 140 H318 L312 150 H78 Z" fill="#DC2626" opacity="0.9"/>
<path d="M58 117 H330" stroke="{NAVY_2}" stroke-width="2"/>
<path d="M0 156 Q 47 146 95 156 T 190 156 T 285 156 T 380 156" fill="none" stroke="rgba(255,255,255,0.35)" stroke-width="2"/>
<path d="M30 170 Q 70 162 110 170 T 190 170 T 270 170 T 350 170" fill="none" stroke="rgba(255,255,255,0.18)" stroke-width="2"/>
</svg>"""


# --------------------------------------------------------------------------
# UI helpers
# --------------------------------------------------------------------------

CSS = f"""
<style>
.block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1320px; }}
[data-testid="stHeader"] {{ background: transparent; }}
.num {{ font-variant-numeric: tabular-nums; }}

/* Hero banner */
.hero {{
  position: relative; overflow: hidden; border-radius: 18px; padding: 28px 32px;
  background:
    radial-gradient(circle at 1px 1px, rgba(255,255,255,0.07) 1px, transparent 0) 0 0 / 22px 22px,
    linear-gradient(120deg, {NAVY} 0%, {NAVY_2} 55%, {TEAL} 100%);
  color: #F8FAFC; display: grid; grid-template-columns: 1fr 340px; gap: 16px; align-items: center;
  box-shadow: 0 10px 30px -12px rgba(11,31,51,0.45);
}}
.hero-eyebrow {{ font-size: 0.75rem; letter-spacing: 0.14em; text-transform: uppercase; color: #5EEAD4; font-weight: 600; }}
.hero h1 {{ font-family: Manrope, sans-serif; font-size: 2.1rem; font-weight: 800; margin: 6px 0 6px; color: #FFFFFF; padding: 0; line-height: 1.15; }}
.hero p {{ color: #CBD5E1; margin: 0 0 18px; font-size: 0.98rem; max-width: 560px; }}
.route-line {{ display: flex; align-items: center; gap: 12px; flex-wrap: wrap; font-family: Manrope, sans-serif; font-weight: 700; font-size: 1.15rem; }}
.route-line .arrow {{ color: #5EEAD4; }}
.chips {{ display: flex; gap: 8px; flex-wrap: wrap; margin-top: 14px; }}
.chip {{ display: inline-flex; align-items: center; gap: 6px; font-size: 0.78rem; font-weight: 600; padding: 4px 10px;
  border-radius: 999px; background: rgba(255,255,255,0.10); border: 1px solid rgba(255,255,255,0.16); color: #E2E8F0; white-space: nowrap; }}
.chip .dot {{ width: 7px; height: 7px; border-radius: 50%; }}
.chip.live .dot {{ background: #34D399; box-shadow: 0 0 0 3px rgba(52,211,153,0.25); }}
.chip.fallback .dot {{ background: #FBBF24; box-shadow: 0 0 0 3px rgba(251,191,36,0.25); }}
.hero-art svg {{ width: 100%; height: auto; display: block; }}
@media (max-width: 900px) {{ .hero {{ grid-template-columns: 1fr; }} .hero-art {{ display: none; }} }}

/* Section headings */
.section {{ display: flex; align-items: baseline; gap: 10px; margin: 26px 0 12px; }}
.section-title {{ font-family: Manrope, sans-serif; font-size: 1.15rem; font-weight: 700; margin: 0; padding: 0; color: {INK}; }}
.section > span {{ color: {MUTED}; font-size: 0.85rem; }}

/* KPI cards */
.kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; }}
.kpi {{ background: #FFFFFF; border: 1px solid {GRID}; border-radius: 14px; padding: 16px 18px;
  box-shadow: 0 1px 2px rgba(15,23,42,0.04); }}
.kpi-top {{ display: flex; align-items: center; justify-content: space-between; }}
.kpi-icon {{ width: 36px; height: 36px; border-radius: 10px; display: grid; place-items: center; }}
.kpi-label {{ font-size: 0.78rem; font-weight: 600; letter-spacing: 0.05em; text-transform: uppercase; color: {MUTED}; margin-top: 12px; }}
.kpi-value {{ font-family: Manrope, sans-serif; font-size: 1.75rem; font-weight: 800; color: {INK}; margin-top: 2px; font-variant-numeric: tabular-nums; }}
.kpi-value .unit {{ font-size: 0.95rem; font-weight: 600; color: {MUTED}; margin-left: 4px; }}
.kpi-sub {{ font-size: 0.82rem; color: {MUTED}; margin-top: 2px; }}
.kpi.dark {{ background: linear-gradient(140deg, {NAVY} 0%, {NAVY_2} 100%); border-color: {NAVY}; }}
.kpi.dark .kpi-label {{ color: #94A3B8; }}
.kpi.dark .kpi-value {{ color: #FFFFFF; }}
.kpi.dark .kpi-value .unit, .kpi.dark .kpi-sub {{ color: #CBD5E1; }}

/* Status tags (icon + label, never colour alone) */
.tag {{ display: inline-flex; align-items: center; gap: 5px; font-size: 0.72rem; font-weight: 700; padding: 3px 8px; border-radius: 999px; }}
.tag.ok {{ background: #DCFCE7; color: #166534; }}
.tag.warn {{ background: #FEF3C7; color: #92400E; }}

/* Alert */
.alert {{ display: flex; gap: 12px; align-items: flex-start; margin-top: 16px; padding: 14px 16px; border-radius: 12px;
  background: #FFF7ED; border: 1px solid #FED7AA; color: #7C2D12; font-size: 0.93rem; }}
.alert b {{ color: #431407; }}

/* Cost split */
.cost {{ background: #FFFFFF; border: 1px solid {GRID}; border-radius: 14px; padding: 18px 20px; margin-top: 14px; }}
.cost-head {{ display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 8px; }}
.cost-total {{ font-family: Manrope, sans-serif; font-size: 1.6rem; font-weight: 800; color: {INK}; font-variant-numeric: tabular-nums; }}
.bar {{ display: flex; gap: 2px; height: 12px; margin: 14px 0 10px; }}
.bar div {{ height: 100%; }}
.bar div:first-child {{ border-radius: 6px 0 0 6px; }}
.bar div:last-child {{ border-radius: 0 6px 6px 0; }}
.legend {{ display: flex; gap: 22px; flex-wrap: wrap; font-size: 0.86rem; color: {INK}; }}
.legend i {{ display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 6px; vertical-align: -1px; }}
.legend span {{ color: {MUTED}; margin-left: 4px; }}

/* Panel headers inside bordered containers */
.panel-title {{ display: flex; align-items: center; gap: 8px; font-family: Manrope, sans-serif; font-weight: 700; font-size: 1.02rem; color: {INK}; margin-bottom: 4px; }}
.panel-sub {{ color: {MUTED}; font-size: 0.84rem; margin-bottom: 8px; }}

/* Sidebar */
.brand {{ display: flex; align-items: center; gap: 10px; padding: 4px 0 14px; border-bottom: 1px solid #1E4468; margin-bottom: 8px; }}
.brand-mark {{ width: 38px; height: 38px; border-radius: 10px; display: grid; place-items: center;
  background: linear-gradient(135deg, {TEAL_LIGHT}, {TEAL}); }}
.brand-name {{ font-family: Manrope, sans-serif; font-weight: 800; font-size: 1.02rem; color: #F8FAFC; line-height: 1.1; }}
.brand-sub {{ font-size: 0.74rem; color: #94A3B8; }}
.side-label {{ font-size: 0.72rem; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase; color: #5EEAD4; margin: 18px 0 6px; }}
.side-note {{ font-size: 0.8rem; color: #94A3B8; margin: -4px 0 12px; }}

/* Calm water vs forecast weather table */
.cmp {{ width: 100%; margin-top: 14px; border-collapse: collapse; background: #FFFFFF; border: 1px solid {GRID}; border-radius: 14px; overflow: hidden; font-size: 0.9rem; }}
.cmp th {{ text-align: right; font-size: 0.74rem; font-weight: 700; letter-spacing: 0.05em; text-transform: uppercase; color: {MUTED}; background: #F8FAFC; padding: 10px 16px; border-bottom: 1px solid {GRID}; }}
.cmp th:first-child, .cmp td:first-child {{ text-align: left; }}
.cmp td {{ text-align: right; padding: 9px 16px; border-bottom: 1px solid {GRID}; color: {INK}; font-variant-numeric: tabular-nums; }}
.cmp tr:last-child td {{ border-bottom: none; font-weight: 700; }}
.cmp .up {{ color: #9A3412; font-weight: 600; }}
.cmp .flat {{ color: {MUTED}; }}
.conditions {{ display: flex; gap: 16px; flex-wrap: wrap; font-size: 0.8rem; color: {MUTED}; margin-top: 6px; }}
.conditions i {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 5px; vertical-align: -1px; }}

.footer {{ margin-top: 30px; padding-top: 16px; border-top: 1px solid {GRID}; color: {MUTED}; font-size: 0.8rem; line-height: 1.6; }}
.footer a {{ color: {TEAL}; }}
</style>
"""


def html(markup: str):
    """Render raw HTML; lines are stripped so Markdown never treats them as code blocks."""
    st.markdown(" ".join(line.strip() for line in markup.splitlines()), unsafe_allow_html=True)


def status_chip(is_live: bool, label: str) -> str:
    cls, text = ("live", "Live") if is_live else ("fallback", "Offline fallback")
    return f'<span class="chip {cls}" title="{label}"><span class="dot"></span>{label} · {text}</span>'


def kpi(icon_name, label, value, unit, sub, tint=TEAL, bg="#E6F4F2", dark=False, tag=""):
    icon_bg = "rgba(255,255,255,0.12)" if dark else bg
    icon_fg = "#5EEAD4" if dark else tint
    return f"""
<div class="kpi{' dark' if dark else ''}">
<div class="kpi-top"><div class="kpi-icon" style="background:{icon_bg}">{icon(icon_name, 19, icon_fg)}</div>{tag}</div>
<div class="kpi-label">{label}</div>
<div class="kpi-value">{value}<span class="unit">{unit}</span></div>
<div class="kpi-sub">{sub}</div>
</div>"""


def fmt(x, decimals=0):
    return f"{x:,.{decimals}f}"


def swap_ports():
    st.session_state.origin, st.session_state.destination = (
        st.session_state.destination, st.session_state.origin,
    )


# --------------------------------------------------------------------------
# App
# --------------------------------------------------------------------------

st.set_page_config(
    page_title="Voyage Emissions Estimator",
    page_icon=":material/directions_boat:",
    layout="wide",
)
html(CSS)

port_names = list(PORTS)
st.session_state.setdefault("origin", "Singapore")
st.session_state.setdefault("destination", "Rotterdam")

with st.sidebar:
    html(f"""
<div class="brand">
<div class="brand-mark">{icon("ship", 22, "#FFFFFF")}</div>
<div><div class="brand-name">Voyage Emissions</div><div class="brand-sub">CO₂ &amp; cost estimator</div></div>
</div>""")

    html('<div class="side-label">Voyage</div>')
    origin = st.selectbox("Origin port", port_names, key="origin")
    destination = st.selectbox("Destination port", port_names, key="destination")
    st.button("Swap ports", icon=":material/swap_vert:", on_click=swap_ports, width="stretch")

    html('<div class="side-label">Vessel</div>')
    vessel = st.selectbox("Vessel type", list(VESSEL_PRESETS), index=1)
    preset = VESSEL_PRESETS[vessel]
    design_speed = preset["design_speed"]
    design_fuel = st.number_input(
        "Fuel at design speed (t/day)", min_value=1.0, value=preset["design_fuel"], step=1.0,
        key=f"design_fuel_{vessel}",
        help=f"Preset for this vessel at its design speed of {design_speed:g} kn.",
    )
    speed = st.slider(
        "Speed (knots)", min_value=8.0, max_value=24.0,
        value=float(design_speed), step=0.5, key=f"speed_{vessel}",
    )
    html(f'<div class="side-note">Design speed: {design_speed:g} kn</div>')

    html('<div class="side-label">Weather</div>')
    today = datetime.now(timezone.utc).date()
    departure_date = st.date_input(
        "Departure date (UTC)", value=today, min_value=today, max_value=today + timedelta(days=60),
        help="The marine forecast covers about 10 days ahead; later parts of the voyage assume fair weather.",
    )
    weather_mode = st.radio(
        "In rough weather, the ship…", [HOLD_SPEED, HOLD_POWER],
        help="Holding speed keeps the schedule but burns more fuel. "
             "Holding engine power keeps daily fuel steady but the ship slows down.",
    )

    html('<div class="side-label">Fuel &amp; prices</div>')
    fuel_name = st.selectbox("Fuel type", list(FUEL_TYPES))
    cf = FUEL_TYPES[fuel_name]["cf"]
    html(f'<div class="side-note">IMO CO₂ factor: <b style="color:#E2E8F0">{cf}</b> t CO₂ / t fuel</div>')
    fuel_price = st.number_input(
        "Fuel price (USD/t)", min_value=0.0, value=FUEL_TYPES[fuel_name]["price"], step=10.0,
        key=f"fuel_price_{fuel_name}",
    )
    carbon_price = st.number_input("Carbon price (USD/t CO₂)", min_value=0.0, value=80.0, step=5.0)
    hire_rate = st.number_input(
        "Daily hire (USD/day)", min_value=0.0, value=DEFAULT_HIRE_USD_DAY, step=500.0,
        help="Charter hire or daily running cost. Prices the time at sea, including weather delays.",
    )

if origin == destination:
    html(f"""
<div class="hero"><div>
<div class="hero-eyebrow">Voyage planner</div>
<h1>Voyage Emissions Estimator</h1>
<p>Pick two different ports in the sidebar to estimate a voyage.</p>
</div><div class="hero-art">{ship_illustration()}</div></div>""")
    st.stop()

with st.spinner("Computing the route and fetching the weather forecast…"):
    route_coords, distance_nm, route_live = get_route(origin, destination)
    points, segment_nm = sample_route(route_coords, distance_nm)
    weather = get_route_weather(points)
waves_live, wind_live = weather[0] is not None, weather[1] is not None

now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
departure = max(datetime.combine(departure_date, datetime.min.time(), tzinfo=timezone.utc), now)


def scenario(rows):
    hours = sum(r["hours"] for r in rows)
    fuel = sum(r["fuel"] for r in rows)
    co2 = fuel * cf
    out = {"days": hours / 24, "fuel": fuel, "co2": co2, "fuel_cost": fuel * fuel_price,
           "carbon_cost": co2 * carbon_price, "hire_cost": hours / 24 * hire_rate}
    out["total_cost"] = out["fuel_cost"] + out["carbon_cost"] + out["hire_cost"]
    return out


base_daily = daily_fuel(speed, design_speed, design_fuel)
rows = sail(points, segment_nm, weather, speed, base_daily, departure, weather_mode)
wx = scenario(rows)
calm = scenario(sail(points, segment_nm, (None, None), speed, base_daily, departure, weather_mode))
extra = {k: wx[k] - calm[k] for k in wx}

forecast_rows = [r for r in rows if r["condition"] != "No forecast"]
forecast_days = sum(r["hours"] for r in forecast_rows) / 24
hours_by_condition = {c: sum(r["hours"] for r in rows if r["condition"] == c) for c in CONDITION_COLOURS}
good_share = hours_by_condition["Good"] / (forecast_days * 24) if forecast_rows else None
worst = max(forecast_rows, key=lambda r: (r["addition"], r["wave_m"]), default=None)


def describe(r):
    text = f"waves of {r['wave_m']:.1f} m (sea state {r['sea_state']})"
    if r["wind_kn"] is not None:
        text += f" and winds of {r['wind_kn']:.0f} kn (Beaufort {r['beaufort']})"
    return text


def signed(x, decimals=0, prefix=""):
    if abs(x) < 0.5 * 10 ** -decimals:
        return f"{prefix}0"
    return f"{'+' if x > 0 else '−'}{prefix}{abs(x):,.{decimals}f}"


# Hero banner
html(f"""
<div class="hero">
<div>
<div class="hero-eyebrow">Voyage planner</div>
<h1>Voyage Emissions Estimator</h1>
<p>Sea-route distance, forecast weather, fuel burn, CO₂ and cost for a single voyage.</p>
<div class="route-line"><span>{origin}</span><span class="arrow">⟶</span><span>{destination}</span></div>
<div class="chips">
<span class="chip">{icon("ship", 14, "#5EEAD4")} {vessel}</span>
<span class="chip">{icon("droplet", 14, "#5EEAD4")} {fuel_name}</span>
<span class="chip">{icon("clock", 14, "#5EEAD4")} Departs {departure:%d %b %Y}</span>
{status_chip(route_live, "Sea route")}
{status_chip(waves_live, "Wave forecast")}
{status_chip(wind_live, "Wind forecast")}
</div>
</div>
<div class="hero-art">{ship_illustration()}</div>
</div>""")

if not waves_live:
    html(f"""
<div class="alert">{icon("alert", 20, ORANGE)}
<div><b>Weather forecast unavailable.</b> The marine forecast service could not be reached, so this estimate assumes fair weather for the whole voyage.</div>
</div>""")
elif not forecast_rows:
    html(f"""
<div class="alert">{icon("alert", 20, ORANGE)}
<div><b>No forecast for these dates.</b> The voyage falls outside the forecast range of about 10 days, so this estimate assumes fair weather for the whole voyage.</div>
</div>""")
elif worst["condition"] == "Rough":
    impact = (f"Holding speed through it adds about {fmt(extra['fuel'])} t of fuel to the voyage."
              if weather_mode == HOLD_SPEED else
              f"Holding engine power through it adds about {extra['days']:.1f} days to the voyage.")
    html(f"""
<div class="alert">{icon("alert", 20, ORANGE)}
<div><b>Rough weather is forecast on this route.</b> Conditions reach {describe(worst)} around day {worst['day']:.0f}. {impact}</div>
</div>""")

if not forecast_rows:
    weather_tag = ""
elif hours_by_condition["Rough"]:
    weather_tag = f'<span class="tag warn">{icon("alert", 12)} Rough spells</span>'
elif hours_by_condition["Moderate"]:
    weather_tag = f'<span class="tag warn">{icon("alert", 12)} Moderate seas</span>'
else:
    weather_tag = f'<span class="tag ok">{icon("check", 12)} Good</span>'

html('<div class="section"><div class="section-title">Voyage overview</div>'
     f'<span>{fmt(distance_nm)} nm at {speed:g} kn · with forecast weather</span></div>')
html('<div class="kpis">' + "".join([
    kpi("route", "Distance", fmt(distance_nm), "nm", "Shortest sea route" if route_live else "Estimated (offline)"),
    kpi("clock", "Voyage time", f"{wx['days']:.1f}", "days",
        f"{signed(extra['days'], 1)} days from weather" if extra["days"] >= 0.05 else "No weather delay",
        tint="#1D4ED8", bg="#E0EAFF"),
    kpi("waves", "Good weather on route", f"{good_share:.0%}" if good_share is not None else "—", "",
        f"of the {forecast_days:.1f} forecast days" if forecast_rows else "No forecast for these dates",
        tint="#0369A1", bg="#E0F2FE", tag=weather_tag),
    kpi("fuel", "Average daily fuel", f"{wx['fuel'] / wx['days']:.1f}", "t/day",
        f"Calm water: {base_daily:.1f} t/day at {speed:g} kn", tint="#B45309", bg="#FEF3C7"),
]) + '</div>')

html('<div class="section"><div class="section-title">Emissions &amp; cost</div>'
     f'<span>{fuel_name} · Cf {cf}</span></div>')
html('<div class="kpis">' + "".join([
    kpi("droplet", "Total fuel", fmt(wx["fuel"]), "t", f"${fuel_price:,.0f} per tonne",
        tint="#B45309", bg="#FEF3C7"),
    kpi("cloud", "CO₂ emitted", fmt(wx["co2"]), "t", f"{wx['co2'] / distance_nm:.2f} t per nm", dark=True),
    kpi("dollar", "Fuel cost", f"${fmt(wx['fuel_cost'])}", "", "Bunker spend for the voyage", tint=NAVY_2, bg="#E2E8F0"),
    kpi("leaf", "Carbon cost", f"${fmt(wx['carbon_cost'])}", "", f"at ${carbon_price:,.0f} per t CO₂"),
]) + '</div>')

total = wx["total_cost"]
shares = [(label, wx[key], colour, wx[key] / total if total else 0) for label, key, colour in (
    ("Fuel", "fuel_cost", NAVY_2), ("Carbon", "carbon_cost", TEAL_LIGHT), ("Hire", "hire_cost", SLATE))]
html(f"""
<div class="cost">
<div class="cost-head">
<div><div class="kpi-label" style="margin-top:0">Total voyage cost</div>
<div class="cost-total">${fmt(total)}</div></div>
<div class="kpi-sub">${total / max(wx['days'], 1e-9):,.0f} per day · ${total / distance_nm:,.0f} per nm · hire at ${hire_rate:,.0f}/day</div>
</div>
<div class="bar" role="img" aria-label="{', '.join(f'{label} {share:.0%}' for label, _, _, share in shares)}">
{''.join(f'<div style="width:{share * 100:.2f}%;background:{colour}"></div>' for _, _, colour, share in shares)}
</div>
<div class="legend">
{''.join(f'<div><i style="background:{colour}"></i>{label} <b class="num">${fmt(value)}</b><span>{share:.0%}</span></div>'
         for label, value, colour, share in shares)}
</div>
</div>""")

# Weather impact
html('<div class="section"><div class="section-title">Weather impact</div>'
     f'<span>Departing {departure:%d %b %Y %H:%M} UTC · forecast covers {forecast_days:.1f} of {wx["days"]:.1f} days'
     f' · ship {weather_mode.split(" (")[0].lower()}</span></div>')
html('<div class="kpis">' + "".join([
    kpi("fuel", "Extra fuel", signed(extra["fuel"]), "t",
        f"{extra['fuel'] / calm['fuel']:+.1%} vs calm water", tint="#B45309", bg="#FEF3C7"),
    kpi("cloud", "Extra CO₂", signed(extra["co2"]), "t",
        f"{signed(extra['carbon_cost'], prefix='$')} in carbon cost"),
    kpi("clock", "Extra time at sea", signed(extra["days"], 1), "days",
        "Speed held, so the schedule is unchanged" if weather_mode == HOLD_SPEED
        else f"{signed(extra['hire_cost'], prefix='$')} in hire", tint="#1D4ED8", bg="#E0EAFF"),
    kpi("dollar", "Extra voyage cost", signed(extra["total_cost"], prefix="$"), "",
        f"{extra['total_cost'] / calm['total_cost']:+.1%} on the total voyage cost", tint=NAVY_2, bg="#E2E8F0"),
]) + '</div>')


def change_cell(diff, base, decimals=0, money=False):
    if abs(diff) < 0.5 * 10 ** -decimals:
        return '<td class="flat">No change</td>'
    pct = f" ({diff / base:+.1%})" if base else ""
    return f'<td class="up">{signed(diff, decimals, "$" if money else "")}{pct}</td>'


table_rows = [
    ("Time at sea (days)", "days", 2, False), ("Fuel (t)", "fuel", 0, False), ("CO₂ (t)", "co2", 0, False),
    ("Fuel cost", "fuel_cost", 0, True), ("Carbon cost", "carbon_cost", 0, True),
    ("Hire cost", "hire_cost", 0, True), ("Total voyage cost", "total_cost", 0, True),
]
html('<table class="cmp"><tr><th>Metric</th><th>Calm water</th><th>With forecast weather</th><th>Change</th></tr>'
     + "".join(
         f'<tr><td>{label}</td><td>{"$" if money else ""}{fmt(calm[key], d)}</td>'
         f'<td>{"$" if money else ""}{fmt(wx[key], d)}</td>{change_cell(extra[key], calm[key], d, money)}</tr>'
         for label, key, d, money in table_rows)
     + '</table>')

AXIS_STYLE = dict(labelColor=MUTED, titleColor=MUTED, labelFontSize=11, titleFontSize=12, titleFontWeight=500,
                  gridColor=GRID, domainColor=GRID, tickColor=GRID)


def styled(chart, height):
    return (chart.properties(height=height).configure(font="Inter").configure_view(stroke=None)
            .configure_axis(**AXIS_STYLE).configure_axisX(grid=False)
            .configure_legend(labelColor=INK, labelFontSize=12, symbolSize=90))


def weather_chart(df, field, title, limit):
    conditions = ["Good", "Moderate", "Rough"]
    x = alt.X("Day:Q", title="Day of voyage", scale=alt.Scale(domain=[0, max(df["Day"].max(), 1)]))
    base = alt.Chart(df).encode(x=x, y=alt.Y(f"{field}:Q", title=title))
    line = base.mark_line(color=SLATE, strokeWidth=1.5)
    dots = base.mark_circle(size=80, opacity=1, stroke="white", strokeWidth=1.5).encode(
        color=alt.Color("Condition:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=conditions, range=[CONDITION_COLOURS[c] for c in conditions])),
        tooltip=[alt.Tooltip("Day:Q", format=".1f"), alt.Tooltip("Wave height (m):Q", format=".1f"),
                 "Sea state:Q", alt.Tooltip("Wind (kn):Q", format=".0f"), "Beaufort:Q", "Condition:N"],
    )
    rule_df = pd.DataFrame({field: [limit]})
    rule = alt.Chart(rule_df).mark_rule(color=MUTED, strokeDash=[4, 4]).encode(y=f"{field}:Q")
    return styled(line + rule + dots, 230)


st.write("")
if forecast_rows:
    wdf = pd.DataFrame([{
        "Day": r["day"], "Wave height (m)": r["wave_m"], "Sea state": r["sea_state"],
        "Wind (kn)": r["wind_kn"], "Beaufort": r["beaufort"], "Condition": r["condition"],
    } for r in forecast_rows])
    wave_col, wind_col = st.columns(2, gap="medium")
    with wave_col, st.container(border=True):
        html(f'<div class="panel-title">{icon("waves", 18, TEAL)} Wave height along the voyage</div>'
             '<div class="panel-sub">Forecast for the hour the ship reaches each segment. '
             'Dashed line: good-weather limit, sea state 3 (1.25 m).</div>')
        st.altair_chart(weather_chart(wdf, "Wave height (m)", "Wave height (m)", 1.25), width="stretch")
    with wind_col, st.container(border=True):
        html(f'<div class="panel-title">{icon("cloud", 18, TEAL)} Wind speed along the voyage</div>'
             '<div class="panel-sub">Forecast for the hour the ship reaches each segment. '
             'Dashed line: good-weather limit, Beaufort 4 (up to 16 kn).</div>')
        if wdf["Wind (kn)"].notna().any():
            st.altair_chart(weather_chart(wdf.dropna(subset=["Wind (kn)"]), "Wind (kn)", "Wind speed (knots)", 17),
                            width="stretch")
        else:
            st.caption("The wind forecast could not be reached, so conditions are judged on wave height only.")
    if forecast_days < wx["days"] - 0.05:
        st.caption(f"The forecast covers the first {forecast_days:.1f} days of the voyage. "
                   "The remaining days assume fair weather, so the true weather effect may be larger.")

st.write("")
map_col, chart_col = st.columns([1.15, 1], gap="medium")

with map_col, st.container(border=True):
    html(f'<div class="panel-title">{icon("map", 18, TEAL)} Route and forecast conditions</div>'
         f'<div class="panel-sub">{origin} to {destination} · {fmt(distance_nm)} nm'
         f'{"" if route_live else " · straight-line estimate"}</div>')
    mid = route_coords[len(route_coords) // 2]
    fmap = folium.Map(location=mid, zoom_start=2, tiles="OpenStreetMap", world_copy_jump=True)
    # Soften the OSM colours so the route stands out.
    fmap.get_root().header.add_child(folium.Element(
        "<style>.leaflet-tile-pane{filter:grayscale(0.55) brightness(1.04) contrast(0.95);}</style>"
    ))
    folium.PolyLine(route_coords, color="#FFFFFF", weight=7, opacity=0.9).add_to(fmap)
    folium.PolyLine(
        route_coords, color=NAVY_2, weight=3, opacity=0.8,
        dash_array=None if route_live else "8 6",
        tooltip=f"{origin} → {destination}: {fmt(distance_nm)} nm",
    ).add_to(fmap)
    for r in rows:
        tip = f"Day {r['day']:.1f}: {r['condition']}"
        if r["wave_m"] is not None:
            tip += f" · {describe(r)}"
        folium.CircleMarker(
            [r["lat"], r["lon"]], radius=5, color="#FFFFFF", weight=1.5,
            fill=True, fill_color=CONDITION_COLOURS[r["condition"]], fill_opacity=1, tooltip=tip,
        ).add_to(fmap)
    for name, colour in ((origin, NAVY_2), (destination, ORANGE)):
        p = PORTS[name]
        folium.CircleMarker(
            [p["lat"], p["lon"]], radius=7, color="#FFFFFF", weight=3,
            fill=True, fill_color=colour, fill_opacity=1, tooltip=name,
        ).add_to(fmap)
        folium.Marker(
            [p["lat"], p["lon"]],
            icon=folium.DivIcon(
                icon_size=(160, 24), icon_anchor=(-12, 12),
                html=(f'<div style="display:inline-block;font:600 12px Inter,sans-serif;color:#0F172A;'
                      f'background:#fff;border:1px solid #E2E8F0;border-radius:6px;padding:2px 7px;'
                      f'box-shadow:0 1px 3px rgba(15,23,42,.15);white-space:nowrap">{name}</div>'),
            ),
        ).add_to(fmap)
    fmap.fit_bounds(route_coords, padding=(30, 30))
    st_folium(fmap, height=400, use_container_width=True, returned_objects=[])
    html('<div class="conditions">' + "".join(
        f'<span><i style="background:{CONDITION_COLOURS[c]}"></i>{c} · {hours_by_condition[c] / 24:.1f} days</span>'
        for c in CONDITION_COLOURS if hours_by_condition[c]) + '</div>')

with chart_col, st.container(border=True):
    html(f'<div class="panel-title">{icon("chart", 18, TEAL)} CO₂ vs speed</div>'
         '<div class="panel-sub">Voyage CO₂ across speeds, in calm water and with forecast weather</div>')
    curve = []
    for s in [s / 2 for s in range(16, 49)]:  # 8.0 … 24.0 kn
        s_daily = daily_fuel(s, design_speed, design_fuel)
        for label, w in (("Calm water", (None, None)), ("With forecast weather", weather)):
            sc = scenario(sail(points, segment_nm, w, s, s_daily, departure, weather_mode))
            curve.append({"Speed (kn)": s, "CO₂ (t)": sc["co2"], "Days": sc["days"], "Scenario": label})
    df = pd.DataFrame(curve)
    scenarios = ["Calm water", "With forecast weather"]
    x = alt.X("Speed (kn):Q", scale=alt.Scale(domain=[8, 24]), title="Speed (knots)")
    y = alt.Y("CO₂ (t):Q", title="CO₂ (tonnes)", axis=alt.Axis(format=",.0f"))
    base = alt.Chart(df).encode(x=x, y=y)
    lines = base.mark_line(strokeWidth=2.5).encode(
        color=alt.Color("Scenario:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=scenarios, range=[SLATE, TEAL])),
        strokeDash=alt.StrokeDash("Scenario:N", legend=None,
                                  scale=alt.Scale(domain=scenarios, range=[[5, 4], [1, 0]])),
    )
    hover = alt.selection_point(fields=["Speed (kn)"], nearest=True, on="pointerover", empty=False)
    points_layer = base.mark_point(size=80, filled=True, stroke="white", strokeWidth=2).encode(
        color=alt.Color("Scenario:N", scale=alt.Scale(domain=scenarios, range=[SLATE, TEAL]), legend=None),
        opacity=alt.condition(hover, alt.value(1), alt.value(0)),
        tooltip=["Scenario:N", alt.Tooltip("Speed (kn):Q", format=".1f"),
                 alt.Tooltip("CO₂ (t):Q", format=",.0f"), alt.Tooltip("Days:Q", format=".1f")],
    ).add_params(hover)
    design_rule = alt.Chart(pd.DataFrame([{"Speed (kn)": design_speed}])).mark_rule(
        color=SLATE, strokeDash=[4, 4]
    ).encode(x="Speed (kn):Q")
    design_label = alt.Chart(pd.DataFrame([{"Speed (kn)": design_speed}])).mark_text(
        align="left", dx=5, y=8, color=MUTED, fontSize=11, text="Design speed",
    ).encode(x="Speed (kn):Q")
    current = alt.Chart(pd.DataFrame([{"Speed (kn)": speed, "CO₂ (t)": wx["co2"]}])).encode(
        x="Speed (kn):Q", y="CO₂ (t):Q",
    )
    current_dot = current.mark_point(size=150, filled=True, color=ORANGE, stroke="white", strokeWidth=2.5, opacity=1)
    current_label = current.mark_text(
        align="right", dx=-12, dy=-12, fontWeight=700, fontSize=12, color=INK,
    ).encode(text=alt.value(f"{speed:g} kn · {fmt(wx['co2'])} t"))
    st.altair_chart(styled(lines + design_rule + design_label + points_layer + current_dot + current_label, 360),
                    width="stretch")
    st.caption("The weather line re-runs the forecast at every speed, because a different speed puts the ship "
               "in different places at different times.")

st.write("")
summary = pd.DataFrame([
    ("Origin", origin), ("Destination", destination), ("Vessel", vessel),
    ("Departure (UTC)", f"{departure:%Y-%m-%d %H:%M}"), ("Rough-weather response", weather_mode),
    ("Speed (kn)", speed), ("Design speed (kn)", design_speed),
    ("Fuel at design speed (t/day)", design_fuel), ("Fuel type", fuel_name), ("IMO CO2 factor", cf),
    ("Fuel price (USD/t)", fuel_price), ("Carbon price (USD/t CO2)", carbon_price), ("Daily hire (USD/day)", hire_rate),
    ("Distance (nm)", round(distance_nm, 1)),
    ("Forecast coverage (days)", round(forecast_days, 2)),
    ("Good-weather share of forecast time", f"{good_share:.0%}" if good_share is not None else "n/a"),
    *[(f"{label} – calm water", round(calm[key], d)) for label, key, d, _ in table_rows],
    *[(f"{label} – with forecast weather", round(wx[key], d)) for label, key, d, _ in table_rows],
    ("Route data", "live" if route_live else "offline fallback"),
    ("Wave forecast", "live" if waves_live else "offline fallback"),
    ("Wind forecast", "live" if wind_live else "offline fallback"),
], columns=["Item", "Value"])
segments = pd.DataFrame([{
    "Segment": i + 1, "Latitude": r["lat"], "Longitude": r["lon"], "Day of voyage": round(r["day"], 2),
    "Wave height (m)": r["wave_m"], "Sea state (Douglas)": r["sea_state"],
    "Wind (kn)": None if r["wind_kn"] is None else round(r["wind_kn"], 1), "Beaufort": r["beaufort"],
    "Condition": r["condition"], "Fuel addition": f"{r['addition']:.0%}",
    "Speed (kn)": round(r["speed"], 2), "Hours": round(r["hours"], 2), "Fuel (t)": round(r["fuel"], 2),
} for i, r in enumerate(rows)])

slug = f"{origin}_{destination}".replace(" ", "_").lower()
dl_col, seg_col, info_col = st.columns([1, 1, 2], vertical_alignment="center")
dl_col.download_button(
    "Download voyage report", summary.to_csv(index=False).encode("utf-8"),
    file_name=f"voyage_{slug}.csv", mime="text/csv", type="primary", icon=":material/download:", width="stretch",
)
seg_col.download_button(
    "Download route weather", segments.to_csv(index=False).encode("utf-8"),
    file_name=f"route_weather_{slug}.csv", mime="text/csv", icon=":material/table:", width="stretch",
)
info_col.caption("The voyage report holds every input, result and data source. "
                 "The route weather file lists each segment’s forecast, condition, speed and fuel.")

with st.expander("How it's calculated", icon=":material/functions:"):
    st.markdown(
        f"""
- **Distance**: `searoute` shortest sea path (fallback: great-circle × {ROUTE_DETOUR_FACTOR}).
- **Calm-water daily fuel** (cube law): `design_fuel × (speed / design_speed)³` = {design_fuel:g} × ({speed:g} / {design_speed:g})³ = **{base_daily:.1f} t/day**.
- **Route weather**: the route is split into {len(points)} segments of about {segment_nm:,.0f} nm. Each segment takes the forecast
  wave height (Open-Meteo Marine) and wind speed (Open-Meteo Forecast) at its midpoint, for the hour the ship is expected there.
- **Conditions**: wind is converted to the Beaufort scale and waves to the Douglas sea state scale. Good weather means up to
  Beaufort {GOOD_WEATHER_MAX_BEAUFORT} and sea state {GOOD_WEATHER_MAX_SEA_STATE}, as commonly defined in charter parties.
- **Extra power in rough weather** (indicative): Beaufort 5 / sea state 4 → +5%, 6 / 5 → +10%, 7 / 6 → +20%, 8 / 7 → +30%,
  above that +{MAX_FUEL_ADDITION:.0%}. The larger of the wind and wave figures applies.
- **Ship holds speed**: the segment burns `daily fuel × (1 + extra power)`; time is unchanged.
- **Ship holds engine power**: daily fuel is unchanged, but speed falls to `speed ÷ (1 + extra power)^(1/3)`, so the segment takes longer.
- **Beyond the forecast** (about 10 days) or if the forecast is unavailable, fair weather is assumed.
- **CO₂**: `fuel × Cf` ({cf}). **Costs**: fuel × ${fuel_price:,.0f}/t, CO₂ × ${carbon_price:,.0f}/t, days × ${hire_rate:,.0f} hire.
"""
    )

html(f"""
<div class="footer">
Data: sea routes from <a href="https://github.com/genthalili/searoute-py" target="_blank">searoute</a> (Apache-2.0) ·
wave and wind forecasts from <a href="https://open-meteo.com/" target="_blank">Open-Meteo</a> (CC BY 4.0) ·
map © <a href="https://www.openstreetmap.org/copyright" target="_blank">OpenStreetMap</a> contributors ·
icons <a href="https://lucide.dev" target="_blank">Lucide</a> (ISC) · fonts Inter &amp; Manrope (SIL OFL).<br>
CO₂ factors per IMO MEPC.308(73). Vessel presets, prices, hire and the weather fuel additions are indicative defaults; adjust them in the sidebar.
</div>""")
