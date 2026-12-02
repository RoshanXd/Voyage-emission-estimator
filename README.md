# Voyage Emissions Estimator

A Streamlit app that estimates fuel burn, CO₂ emissions and cost for a ship voyage between major ports.

- **Sea route and distance** from [`searoute`](https://github.com/genthalili/searoute-py), drawn on an OpenStreetMap map
- **Forecast weather along the whole route** from [Open-Meteo](https://open-meteo.com/) (no API key): wave height and wind for the hour the ship reaches each route segment, from a chosen departure date
- **Weather impact on every metric:** extra fuel, CO₂, time at sea and cost compared with calm water, with a choice of whether the ship holds speed (burns more fuel) or holds engine power (slows down)
- **Vessel presets**, fuel types with IMO CO₂ factors, and speed, fuel price, carbon price and daily hire inputs
- **Result cards**, a fuel, carbon and hire cost split, weather charts along the voyage, a map of forecast conditions, a CO₂-vs-speed chart, and CSV downloads of the voyage report and the route weather
- **Works offline:** if a data source fails, the app falls back (straight-line distance, or fair weather) and labels it "Offline fallback"

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
python -m pip install -U pip setuptools wheel
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501. Start the app from this folder so Streamlit picks up the theme in `.streamlit/config.toml`.

## How it's calculated

| Quantity | Formula |
|---|---|
| Calm-water daily fuel (t/day) | `fuel at design speed × (speed / design speed)³` |
| Days at sea | `distance (nm) / (speed (kn) × 24)`, summed segment by segment |
| Total fuel (t) | `daily fuel × days`, summed segment by segment |
| CO₂ (t) | `total fuel × IMO CO₂ factor` |
| Cost (USD) | `fuel × fuel price + CO₂ × carbon price + days × daily hire` |

### Weather model

The route is split into segments of about 200 nm (at most 40). Each segment takes the forecast wave height and wind speed at its midpoint, for the hour the ship is expected there.

- Wind is converted to the Beaufort scale and waves to the Douglas sea state scale. Good weather means up to Beaufort 4 and sea state 3, as commonly defined in charter parties.
- Rough weather needs extra engine power (indicative): Beaufort 5 / sea state 4 → +5%, 6 / 5 → +10%, 7 / 6 → +20%, 8 / 7 → +30%, above that +40%. The larger of the wind and wave figures applies.
- **Ship holds speed:** the segment burns `daily fuel × (1 + extra power)` and time is unchanged.
- **Ship holds engine power:** daily fuel is unchanged, but speed falls to `speed ÷ (1 + extra power)^(1/3)`, so the segment takes longer and costs more hire.
- The marine forecast covers about 10 days. Beyond that, or if the forecast is unavailable, fair weather is assumed.

Open-Meteo's free tier is rate-limited per IP address. Forecasts are cached for 3 hours, and the app falls back to fair weather if a request is refused.

IMO CO₂ factors (t CO₂ per t fuel): HFO 3.114, VLSFO/LFO 3.151, MGO/MDO 3.206, LNG 2.750, Methanol 1.375, LPG (propane) 3.000.

Vessel presets and default prices are indicative and can be edited in the sidebar.

## Data and licences

- Sea routes: searoute (Apache-2.0)
- Wave and wind forecasts: Open-Meteo (CC BY 4.0; the free API is for non-commercial use)
- Map: © OpenStreetMap contributors (ODbL)
- Icons: Lucide (ISC). Fonts: Inter and Manrope (SIL OFL)
