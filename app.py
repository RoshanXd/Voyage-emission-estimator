"""Voyage Emissions Estimator — Streamlit demo.

Run with:  streamlit run app.py

Every external call (searoute, Open-Meteo Marine API) is wrapped in try/except
with a hardcoded fallback, so the app keeps working offline.

Visual assets are all open source and embedded in this file: Lucide icons
(ISC licence), a hand-drawn SVG ship, Inter / Manrope fonts (SIL OFL, set in
.streamlit/config.toml) and OpenStreetMap tiles (ODbL, no API key).
"""

import math

import altair as alt
import folium
import pandas as pd
import requests
import streamlit as st
from streamlit_folium import st_folium

# --------------------------------------------------------------------------
# Static data
# --------------------------------------------------------------------------

# (lat, lon) at the port approach, slightly offshore so the marine API
# returns sea values. `fallback_wave_m` is a typical significant wave height.
PORTS = {
    "Singapore":       {"lat": 1.22,  "lon": 103.85,  "fallback_wave_m": 0.6},
    "Port Klang":      {"lat": 2.95,  "lon": 101.30,  "fallback_wave_m": 0.5},
    "Hong Kong":       {"lat": 22.25, "lon": 114.15,  "fallback_wave_m": 1.0},
    "Shanghai":        {"lat": 30.62, "lon": 122.10,  "fallback_wave_m": 1.2},
    "Rotterdam":       {"lat": 52.00, "lon": 3.95,    "fallback_wave_m": 1.5},
    "Los Angeles":     {"lat": 33.70, "lon": -118.25, "fallback_wave_m": 1.3},
    "Jebel Ali":       {"lat": 25.03, "lon": 55.00,   "fallback_wave_m": 0.7},
    "Busan":           {"lat": 35.05, "lon": 129.07,  "fallback_wave_m": 1.1},
    "Colombo":         {"lat": 6.95,  "lon": 79.82,   "fallback_wave_m": 1.4},
    "Tanjung Pelepas": {"lat": 1.33,  "lon": 103.54,  "fallback_wave_m": 0.5},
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

WAVE_PENALTY_THRESHOLD_M = 3.0
WAVE_PENALTY = 0.10
ROUTE_DETOUR_FACTOR = 1.25  # great-circle → realistic sea distance (fallback only)

# Design tokens (kept in sync with .streamlit/config.toml)
NAVY = "#0B1F33"
NAVY_2 = "#13365A"
TEAL = "#0F766E"
TEAL_LIGHT = "#14B8A6"
ORANGE = "#EA580C"
INK = "#0F172A"
MUTED = "#64748B"
GRID = "#E2E8F0"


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


@st.cache_data(ttl=900, show_spinner=False)
def get_wave_height(port: str):
    """Return (wave_height_m, is_live) for the port's approach."""
    p = PORTS[port]
    try:
        resp = requests.get(
            "https://marine-api.open-meteo.com/v1/marine",
            params={"latitude": p["lat"], "longitude": p["lon"], "current": "wave_height"},
            timeout=6,
        )
        resp.raise_for_status()
        value = resp.json()["current"]["wave_height"]
        if value is None:
            raise ValueError("no wave data at this point")
        return float(value), True
    except Exception:
        return p["fallback_wave_m"], False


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

    html('<div class="side-label">Fuel &amp; prices</div>')
    fuel_name = st.selectbox("Fuel type", list(FUEL_TYPES))
    cf = FUEL_TYPES[fuel_name]["cf"]
    html(f'<div class="side-note">IMO CO₂ factor: <b style="color:#E2E8F0">{cf}</b> t CO₂ / t fuel</div>')
    fuel_price = st.number_input(
        "Fuel price (USD/t)", min_value=0.0, value=FUEL_TYPES[fuel_name]["price"], step=10.0,
        key=f"fuel_price_{fuel_name}",
    )
    carbon_price = st.number_input("Carbon price (USD/t CO₂)", min_value=0.0, value=80.0, step=5.0)

if origin == destination:
    html(f"""
<div class="hero"><div>
<div class="hero-eyebrow">Voyage planner</div>
<h1>Voyage Emissions Estimator</h1>
<p>Pick two different ports in the sidebar to estimate a voyage.</p>
</div><div class="hero-art">{ship_illustration()}</div></div>""")
    st.stop()

with st.spinner("Computing route and fetching sea state…"):
    route_coords, distance_nm, route_live = get_route(origin, destination)
    wave_m, wave_live = get_wave_height(destination)

penalty = WAVE_PENALTY if wave_m > WAVE_PENALTY_THRESHOLD_M else 0.0
result = voyage(distance_nm, speed, design_speed, design_fuel, cf, penalty)
fuel_cost = result["fuel"] * fuel_price
carbon_cost = result["co2"] * carbon_price
total_cost = fuel_cost + carbon_cost

# Hero banner
html(f"""
<div class="hero">
<div>
<div class="hero-eyebrow">Voyage planner</div>
<h1>Voyage Emissions Estimator</h1>
<p>Sea-route distance, weather-adjusted fuel burn, CO₂ and cost for a single voyage.</p>
<div class="route-line"><span>{origin}</span><span class="arrow">⟶</span><span>{destination}</span></div>
<div class="chips">
<span class="chip">{icon("ship", 14, "#5EEAD4")} {vessel}</span>
<span class="chip">{icon("droplet", 14, "#5EEAD4")} {fuel_name}</span>
{status_chip(route_live, "Sea route")}
{status_chip(wave_live, "Wave data")}
</div>
</div>
<div class="hero-art">{ship_illustration()}</div>
</div>""")

if penalty:
    html(f"""
<div class="alert">{icon("alert", 20, ORANGE)}
<div><b>Heavy seas at {destination}.</b> Current wave height is {wave_m:.2f} m, above the {WAVE_PENALTY_THRESHOLD_M:.0f} m threshold, so a {WAVE_PENALTY:.0%} fuel penalty is applied to this voyage.</div>
</div>""")

wave_tag = (
    f'<span class="tag warn">{icon("alert", 12)} +{WAVE_PENALTY:.0%} fuel</span>' if penalty
    else f'<span class="tag ok">{icon("check", 12)} Normal</span>'
)

html('<div class="section"><div class="section-title">Voyage overview</div>'
     f'<span>{fmt(distance_nm)} nm at {speed:g} kn</span></div>')
html('<div class="kpis">' + "".join([
    kpi("route", "Distance", fmt(distance_nm), "nm", "Shortest sea route" if route_live else "Estimated (offline)"),
    kpi("clock", "Voyage time", f"{result['days']:.1f}", "days", f"{result['days'] * 24:,.0f} hours at sea",
        tint="#1D4ED8", bg="#E0EAFF"),
    kpi("waves", "Wave height at destination", f"{wave_m:.2f}", "m",
        f"Threshold {WAVE_PENALTY_THRESHOLD_M:.0f} m", tint="#0369A1", bg="#E0F2FE", tag=wave_tag),
    kpi("fuel", "Daily fuel", f"{result['daily_fuel']:.1f}", "t/day",
        f"{design_fuel:g} t/day at {design_speed:g} kn design", tint="#B45309", bg="#FEF3C7"),
]) + '</div>')

html('<div class="section"><div class="section-title">Emissions &amp; cost</div>'
     f'<span>{fuel_name} · Cf {cf}</span></div>')
html('<div class="kpis">' + "".join([
    kpi("droplet", "Total fuel", fmt(result["fuel"]), "t", f"${fuel_price:,.0f} per tonne",
        tint="#B45309", bg="#FEF3C7"),
    kpi("cloud", "CO₂ emitted", fmt(result["co2"]), "t", f"{result['co2'] / distance_nm:.2f} t per nm", dark=True),
    kpi("dollar", "Fuel cost", f"${fmt(fuel_cost)}", "", "Bunker spend for the voyage", tint=NAVY_2, bg="#E2E8F0"),
    kpi("leaf", "Carbon cost", f"${fmt(carbon_cost)}", "", f"at ${carbon_price:,.0f} per t CO₂"),
]) + '</div>')

fuel_share = fuel_cost / total_cost if total_cost else 0
html(f"""
<div class="cost">
<div class="cost-head">
<div><div class="kpi-label" style="margin-top:0">Total voyage cost</div>
<div class="cost-total">${fmt(total_cost)}</div></div>
<div class="kpi-sub">${total_cost / max(result['days'], 1e-9):,.0f} per day · ${total_cost / distance_nm:,.0f} per nm</div>
</div>
<div class="bar" role="img" aria-label="Fuel {fuel_share:.0%}, carbon {1 - fuel_share:.0%}">
<div style="width:{fuel_share * 100:.2f}%;background:{NAVY_2}"></div>
<div style="width:{(1 - fuel_share) * 100:.2f}%;background:{TEAL_LIGHT}"></div>
</div>
<div class="legend">
<div><i style="background:{NAVY_2}"></i>Fuel <b class="num">${fmt(fuel_cost)}</b><span>{fuel_share:.0%}</span></div>
<div><i style="background:{TEAL_LIGHT}"></i>Carbon <b class="num">${fmt(carbon_cost)}</b><span>{1 - fuel_share:.0%}</span></div>
</div>
</div>""")

st.write("")
map_col, chart_col = st.columns([1.15, 1], gap="medium")

with map_col, st.container(border=True):
    html(f'<div class="panel-title">{icon("map", 18, TEAL)} Route</div>'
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
        route_coords, color=TEAL, weight=4, opacity=1,
        dash_array=None if route_live else "8 6",
        tooltip=f"{origin} → {destination}: {fmt(distance_nm)} nm",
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

with chart_col, st.container(border=True):
    html(f'<div class="panel-title">{icon("chart", 18, TEAL)} CO₂ vs speed</div>'
         '<div class="panel-sub">Voyage CO₂ across speeds; hover for values</div>')
    speeds = [s / 2 for s in range(16, 49)]  # 8.0 … 24.0 kn
    df = pd.DataFrame(
        [{"Speed (kn)": s, "CO₂ (t)": voyage(distance_nm, s, design_speed, design_fuel, cf, penalty)["co2"],
          "Days": distance_nm / (s * 24)} for s in speeds]
    )
    tooltip = [
        alt.Tooltip("Speed (kn):Q", format=".1f"),
        alt.Tooltip("CO₂ (t):Q", format=",.0f"),
        alt.Tooltip("Days:Q", format=".1f"),
    ]
    x = alt.X("Speed (kn):Q", scale=alt.Scale(domain=[8, 24]), title="Speed (knots)")
    y = alt.Y("CO₂ (t):Q", title="CO₂ (tonnes)", axis=alt.Axis(format=",.0f"))
    base = alt.Chart(df).encode(x=x, y=y)
    area = base.mark_area(
        color=alt.Gradient(
            gradient="linear", x1=1, x2=1, y1=1, y2=0,
            stops=[alt.GradientStop(color="rgba(20,184,166,0.02)", offset=0),
                   alt.GradientStop(color="rgba(20,184,166,0.22)", offset=1)],
        )
    )
    line = base.mark_line(color=TEAL, strokeWidth=2.5)
    hover = alt.selection_point(fields=["Speed (kn)"], nearest=True, on="pointerover", empty=False)
    points = base.mark_point(size=90, filled=True, color=TEAL, stroke="white", strokeWidth=2).encode(
        opacity=alt.condition(hover, alt.value(1), alt.value(0)), tooltip=tooltip,
    ).add_params(hover)
    design_rule = alt.Chart(pd.DataFrame([{"Speed (kn)": design_speed}])).mark_rule(
        color="#94A3B8", strokeDash=[4, 4]
    ).encode(x="Speed (kn):Q")
    design_label = alt.Chart(pd.DataFrame([{"Speed (kn)": design_speed}])).mark_text(
        align="left", dx=5, y=8, color=MUTED, fontSize=11, text="Design speed",
    ).encode(x="Speed (kn):Q")
    current = alt.Chart(pd.DataFrame([{"Speed (kn)": speed, "CO₂ (t)": result["co2"]}])).encode(
        x="Speed (kn):Q", y="CO₂ (t):Q",
    )
    current_dot = current.mark_point(size=150, filled=True, color=ORANGE, stroke="white", strokeWidth=2.5, opacity=1)
    current_label = current.mark_text(
        align="right", dx=-12, dy=-12, fontWeight=700, fontSize=12, color=INK,
    ).encode(text=alt.value(f"{speed:g} kn · {fmt(result['co2'])} t"))
    chart = (
        (area + line + design_rule + design_label + points + current_dot + current_label)
        .properties(height=360)
        .configure(font="Inter")
        .configure_view(stroke=None)
        .configure_axis(
            labelColor=MUTED, titleColor=MUTED, labelFontSize=11, titleFontSize=12, titleFontWeight=500,
            gridColor=GRID, domainColor=GRID, tickColor=GRID,
        )
        .configure_axisX(grid=False)
    )
    st.altair_chart(chart, width="stretch")
    st.caption("Fuel per day scales with speed³, but slower ships sail longer, so voyage CO₂ scales roughly with speed².")

st.write("")
summary = pd.DataFrame([
    ("Origin", origin), ("Destination", destination), ("Vessel", vessel),
    ("Speed (kn)", speed), ("Design speed (kn)", design_speed),
    ("Fuel at design speed (t/day)", design_fuel), ("Fuel type", fuel_name), ("IMO CO2 factor", cf),
    ("Distance (nm)", round(distance_nm, 1)), ("Voyage time (days)", round(result["days"], 2)),
    ("Wave height at destination (m)", round(wave_m, 2)), ("Weather penalty", f"{penalty:.0%}"),
    ("Daily fuel (t/day)", round(result["daily_fuel"], 2)), ("Total fuel (t)", round(result["fuel"], 1)),
    ("CO2 emitted (t)", round(result["co2"], 1)), ("Fuel price (USD/t)", fuel_price),
    ("Carbon price (USD/t CO2)", carbon_price), ("Fuel cost (USD)", round(fuel_cost)),
    ("Carbon cost (USD)", round(carbon_cost)), ("Total cost (USD)", round(total_cost)),
    ("Route data", "live" if route_live else "offline fallback"),
    ("Wave data", "live" if wave_live else "offline fallback"),
], columns=["Item", "Value"])

dl_col, info_col = st.columns([1, 3], vertical_alignment="center")
dl_col.download_button(
    "Download voyage report",
    summary.to_csv(index=False).encode("utf-8"),
    file_name=f"voyage_{origin}_{destination}.csv".replace(" ", "_").lower(),
    mime="text/csv", type="primary", icon=":material/download:", width="stretch",
)
info_col.caption("CSV with every input, result and data source for this voyage.")

with st.expander("How it's calculated", icon=":material/functions:"):
    st.markdown(
        f"""
- **Distance**: `searoute` shortest sea path (fallback: great-circle × {ROUTE_DETOUR_FACTOR}).
- **Daily fuel** (cube law): `design_fuel × (speed / design_speed)³` = {design_fuel:g} × ({speed:g} / {design_speed:g})³
  {"× 1.10 weather penalty" if penalty else ""} = **{result['daily_fuel']:.1f} t/day**
- **Days at sea**: `distance / (speed × 24)` = {fmt(distance_nm)} / ({speed:g} × 24) = **{result['days']:.2f}**
- **Total fuel**: `daily × days` = **{fmt(result['fuel'], 1)} t**
- **CO₂**: `fuel × Cf` = {fmt(result['fuel'], 1)} × {cf} = **{fmt(result['co2'], 1)} t**
- **Costs**: fuel × ${fuel_price:,.0f}/t, CO₂ × ${carbon_price:,.0f}/t
- **Weather**: if current wave height at the destination > {WAVE_PENALTY_THRESHOLD_M:.0f} m, +{WAVE_PENALTY:.0%} fuel.
"""
    )

html(f"""
<div class="footer">
Data: sea routes from <a href="https://github.com/genthalili/searoute-py" target="_blank">searoute</a> (Apache-2.0) ·
wave height from <a href="https://open-meteo.com/en/docs/marine-weather-api" target="_blank">Open-Meteo Marine API</a> (CC BY 4.0) ·
map © <a href="https://www.openstreetmap.org/copyright" target="_blank">OpenStreetMap</a> contributors ·
icons <a href="https://lucide.dev" target="_blank">Lucide</a> (ISC) · fonts Inter &amp; Manrope (SIL OFL).<br>
CO₂ factors per IMO MEPC.308(73). Vessel presets and prices are indicative defaults; adjust them in the sidebar.
</div>""")
