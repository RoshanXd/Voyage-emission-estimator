# Voyage Emissions Estimator

A Streamlit app that estimates fuel burn, CO₂ emissions and cost for a ship voyage between major ports.

- **Sea route and distance** from [`searoute`](https://github.com/genthalili/searoute-py), drawn on an OpenStreetMap map
- **Live wave height** at the destination from the [Open-Meteo Marine API](https://open-meteo.com/en/docs/marine-weather-api) (no API key). Above 3 m, a 10% fuel penalty is applied
- **Vessel presets**, fuel types with IMO CO₂ factors, and speed, fuel price and carbon price inputs
- **Result cards**, a fuel vs carbon cost split, a CO₂-vs-speed chart and a CSV report download
- **Works offline:** if either external source fails, the app uses built-in fallback values and labels them "Offline fallback"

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
| Daily fuel (t/day) | `fuel at design speed × (speed / design speed)³`, × 1.10 if wave height > 3 m |
| Days at sea | `distance (nm) / (speed (kn) × 24)` |
| Total fuel (t) | `daily fuel × days` |
| CO₂ (t) | `total fuel × IMO CO₂ factor` |
| Cost (USD) | `fuel × fuel price + CO₂ × carbon price` |

IMO CO₂ factors (t CO₂ per t fuel): HFO 3.114, VLSFO/LFO 3.151, MGO/MDO 3.206, LNG 2.750, Methanol 1.375, LPG (propane) 3.000.

Vessel presets and default prices are indicative and can be edited in the sidebar.

## Data and licences

- Sea routes: searoute (Apache-2.0)
- Wave data: Open-Meteo (CC BY 4.0; the free API is for non-commercial use)
- Map: © OpenStreetMap contributors (ODbL)
- Icons: Lucide (ISC). Fonts: Inter and Manrope (SIL OFL)
