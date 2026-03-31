"""Entrypoint to run the FastAPI-backed web dashboard."""

from __future__ import annotations

import uvicorn


def main() -> None:
    """Run the web dashboard server on localhost."""
    uvicorn.run("fake_data_dashboard.web.api:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()
