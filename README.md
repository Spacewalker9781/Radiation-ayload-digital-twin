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

### 2. Run desktop mode

Desktop mode (default):

```bash
python fakedata.py
```

## Run Mode

### Desktop mode (matplotlib)

Entrypoint: `fakedata.py` (wrapper for `fake_data_dashboard.app`).

Alternative command:

```bash
python -m fake_data_dashboard.app
```

## Project Structure

```text
.
├── fakedata.py                 # desktop dashboard entrypoint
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
    │   └── profiles.py
```