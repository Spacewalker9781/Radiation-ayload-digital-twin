# Fake Data Dosimeter Dashboard

Floating-gate dosimeter fake-data simulator with two UIs:
- Desktop dashboard: matplotlib-based interactive view.
- Web dashboard: FastAPI backend + JavaScript frontend (Chart.js).

Both modes use the same simulation core.

## Quick Start

### 1. Install requirements

```bash
pip install -r requirements.txt
```

Requirements are listed in `requirements.txt`:
- numpy
- matplotlib
- fastapi
- uvicorn

### 2. Choose a run mode

Desktop mode:

```bash
python fakedata.py
```

Web mode:

```bash
python web_dashboard.py
```

Then open:
- http://127.0.0.1:8000

Interactive API docs:
- http://127.0.0.1:8000/docs

## Run Modes

### Desktop mode (matplotlib)

Entrypoint: `fakedata.py` (wrapper for `fake_data_dashboard.app`).

Alternative command:

```bash
python -m fake_data_dashboard.app
```

### Web mode (FastAPI + JavaScript)

Entrypoint: `web_dashboard.py` (wrapper for `fake_data_dashboard.web_app`).

Server defaults:
- Host: `127.0.0.1`
- Port: `8000`

Frontend files are served from:
- `fake_data_dashboard/web/static/index.html`
- `fake_data_dashboard/web/static/app.js`
- `fake_data_dashboard/web/static/styles.css`

## API Summary

All API routes are under `/api/*`.

- `GET /api/health` - health check.
- `GET /api/defaults` - default simulation request payload.
- `POST /api/simulate` - run a one-shot simulation.
- `GET /api/snapshot` - get current simulation snapshot.
- `GET /api/control/state` - get running/stopped control state.
- `POST /api/control/start` - start simulation (optional request payload).
- `POST /api/control/stop` - stop simulation.
- `POST /api/control/reset` - reset simulation state.

## Project Structure

```text
.
├── fakedata.py                 # desktop dashboard entrypoint
├── web_dashboard.py            # web dashboard entrypoint
├── requirements.txt
├── README.md
└── fake_data_dashboard/
    ├── app.py                  # desktop app bootstrap
    ├── web_app.py              # uvicorn launcher for web API
    ├── dashboard.py            # matplotlib UI controller
    ├── config.py
    ├── models.py
    ├── plotting/
    │   ├── formatters.py
    │   └── limits.py
    ├── simulation/
    │   ├── dosimeter.py        # simulation engine
    │   └── profiles.py
    └── web/
        ├── api.py              # FastAPI app + routes
        ├── schemas.py          # request/response models
        ├── service.py          # web simulation service layer
        └── static/
            ├── index.html      # web UI markup
            ├── app.js          # frontend logic + Chart.js rendering
            └── styles.css
```