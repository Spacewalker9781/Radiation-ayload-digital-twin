# Fake Data Dosimeter Dashboard

Floating-gate dosimeter fake-data simulator with the Python desktop dashboard.

The JavaScript/FastAPI dashboard has been archived to:
- `archive/web-dashboard-js/`

## Quick Start

### 1. Install requirements

```bash
pip install -r requirements.txt
```

Requirements are listed in `requirements.txt`:
- numpy
- matplotlib

The tests also need `pytest`: `python -m pytest tests`.

### 2. Run desktop mode

Desktop mode (default, 6 hours in 0.25 s steps):

```bash
python main.py
```

Mission mode (1 min steps, starts at the lunar dose rate with measured sensitivity and drift):

```bash
python main.py --days 14
```

## Sensor Model

- The dose is reconstructed from the measured frequency, corrected for temperature with the reference channel. Noise,
  drift, single-event effects and readout errors therefore show up in the dose, as they do on the real sensor.
- **Measured slow drift** (Settings > Simulation) adds the drift found in the zero-dose run of November 2024. It is off
  in the default mode. Scale 0.66 is the level in the linear range (a lower limit), 1 the level above it.
- **Preset** (Settings > Sensor Parameters) sets the sensitivity: `Nominal` (70 and 112 kHz/Gy), `Measured, irradiated`
  (36.2 kHz/Gy, Co-60) or `Measured, fresh` (66.3 kHz/Gy, start of the CHARM test). The measured presets also set the
  readout noise to 34 Hz per reading.
- Not included: sensitivity loss with dose, correlation between the drift of channels, and drift beyond 48 h, which is an
  extrapolation of the measured spectrum.

## Run Mode

### Desktop mode (Tkinter)

Entrypoint: `main.py` (wrapper for `fake_data_dashboard.app`).

Alternative command:

```bash
python -m fake_data_dashboard.app
```

## Project Structure

```text
.
├── main.py                     # desktop dashboard entrypoint
├── archive/
│   └── web-dashboard-js/       # archived FastAPI + JS dashboard
├── requirements.txt
├── README.md
└── fake_data_dashboard/
    ├── app.py                  # desktop app bootstrap
    ├── dashboard.py            # matplotlib UI controller
    ├── config.py
    ├── models.py
    ├── plotting/
    │   ├── formatters.py
    │   └── limits.py
    ├── simulation/
    │   ├── dosimeter.py        # simulation engine
    │   ├── drift.py            # measured slow drift
    │   └── profiles.py
```