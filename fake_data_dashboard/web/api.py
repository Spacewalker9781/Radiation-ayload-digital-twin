"""FastAPI application serving simulation APIs and static web dashboard."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from .schemas import ApiError, ControlState, SimulationRequest, SimulationResult
from .service import WebSimulationService


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application."""
    app = FastAPI(title="Fake Data Dashboard API", version="0.1.0")
    service = WebSimulationService()

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        messages = []
        for error in exc.errors():
            location = ".".join(str(part) for part in error.get("loc", []))
            message = error.get("msg", "invalid value")
            messages.append(f"{location}: {message}" if location else message)
        detail = "; ".join(messages) if messages else "validation error"
        return JSONResponse(status_code=422, content={"detail": detail})

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    static_dir = Path(__file__).resolve().parent / "static"
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(static_dir / "index.html")

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/defaults", response_model=SimulationRequest)
    def defaults() -> SimulationRequest:
        return service.default_request()

    @app.post(
        "/api/simulate",
        response_model=SimulationResult,
        responses={400: {"model": ApiError}, 422: {"model": ApiError}},
    )
    def simulate(payload: SimulationRequest) -> SimulationResult:
        try:
            return service.run_once(payload)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Simulation failed: {exc}") from exc

    @app.get(
        "/api/snapshot",
        response_model=SimulationResult,
        responses={400: {"model": ApiError}, 422: {"model": ApiError}},
    )
    def snapshot() -> SimulationResult:
        try:
            return service.snapshot()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Snapshot failed: {exc}") from exc

    @app.get("/api/control/state", response_model=ControlState)
    def control_state() -> ControlState:
        return service.control_state()

    @app.post(
        "/api/control/start",
        response_model=SimulationResult,
        responses={400: {"model": ApiError}, 422: {"model": ApiError}},
    )
    def control_start(payload: SimulationRequest | None = None) -> SimulationResult:
        try:
            return service.start(payload)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Start failed: {exc}") from exc

    @app.post("/api/control/stop", response_model=ControlState)
    def control_stop() -> ControlState:
        return service.stop()

    @app.post("/api/control/reset", response_model=ControlState)
    def control_reset() -> ControlState:
        return service.reset()

    return app


app = create_app()
