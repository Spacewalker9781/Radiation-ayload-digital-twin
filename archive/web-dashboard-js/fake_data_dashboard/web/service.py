"""Service layer that adapts the existing simulator for web usage."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import time
from typing import Dict, Optional

import numpy as np

from ..config import SENSOR_CONFIGS, SimConfig
from ..simulation.dosimeter import DosimeterSimulator
from ..simulation.profiles import ProfileEngine
from .schemas import ControlState, SimulationRequest, SimulationResult

TEMP_DEFAULTS: Dict[str, float] = {
    "base": 25.0,
    "amplitude": 0.0,
    "period": 30.0,
    "phase": 0.0,
    "start": 25.0,
    "slope": 0.0,
    "clamp_min": 10.0,
    "clamp_max": 40.0,
    "center": 25.0,
    "low": 15.0,
    "high": 35.0,
    "duty": 0.5,
    "noise": 0.0,
}

DOSE_DEFAULTS: Dict[str, float] = {
    "base": 0.01,
    "amplitude": 0.0,
    "period": 30.0,
    "phase": 0.0,
    "start": 0.01,
    "slope": 0.0,
    "clamp_min": 0.0,
    "clamp_max": 2.0,
    "center": 0.01,
    "low": 0.005,
    "high": 0.02,
    "duty": 0.5,
    "noise": 0.0,
}


def _to_serializable(values: np.ndarray) -> list[Optional[float]]:
    return [float(v) if np.isfinite(v) else None for v in values]


def _range_from_series(series: list[np.ndarray], *, floor: Optional[float] = None, min_span: float = 0.0) -> dict[str, float]:
    merged = np.concatenate([np.asarray(s, dtype=float).ravel() for s in series]) if series else np.array([], dtype=float)
    finite = merged[np.isfinite(merged)]
    if finite.size == 0:
        base_min = float(floor) if floor is not None else 0.0
        return {"min": base_min, "max": base_min + max(min_span, 1.0)}

    lo = float(np.min(finite))
    hi = float(np.max(finite))
    if floor is not None:
        lo = max(float(floor), lo)

    span = max(1e-12, hi - lo)
    if min_span > 0.0 and span < min_span:
        center = (hi + lo) / 2.0
        lo = center - min_span / 2.0
        hi = center + min_span / 2.0
        if floor is not None:
            lo = max(float(floor), lo)
            hi = max(lo + min_span, hi)
        span = hi - lo

    pad = 0.12 * span
    out_min = lo - pad
    out_max = hi + pad
    if floor is not None:
        out_min = max(float(floor), out_min)
    if out_max <= out_min:
        out_max = out_min + max(min_span, 1e-6)
    return {"min": float(out_min), "max": float(out_max)}


class WebSimulationService:
    """Encapsulates simulation execution and control state for API handlers."""

    def __init__(self) -> None:
        self.base_cfg = SimConfig()
        self.profile_engine = ProfileEngine()
        self._running = False
        self._last_updated_iso: Optional[str] = None
        self._current_request = self.default_request()
        self._last_result: Optional[SimulationResult] = None
        self._run_started_mono: Optional[float] = None

    def default_request(self) -> SimulationRequest:
        req = SimulationRequest()
        req.temperature.params = dict(TEMP_DEFAULTS)
        req.dose.params = dict(DOSE_DEFAULTS)
        return req

    def control_state(self) -> ControlState:
        return ControlState(running=self._running, last_updated_iso=self._last_updated_iso)

    def set_request(self, request: SimulationRequest) -> None:
        self._current_request = request

    def start(self, request: Optional[SimulationRequest] = None) -> SimulationResult:
        if request is not None:
            self._current_request = request
        self._last_result = self.run_once(self._current_request)
        self._run_started_mono = time.monotonic()
        self._running = True
        return self._slice_result(self._last_result, 1)

    def stop(self) -> ControlState:
        self._running = False
        self._run_started_mono = None
        self._touch()
        return self.control_state()

    def reset(self) -> ControlState:
        self._running = False
        self._run_started_mono = None
        self._current_request = self.default_request()
        self._last_result = None
        self._touch()
        return self.control_state()

    def snapshot(self) -> SimulationResult:
        if self._last_result is None:
            self._last_result = self.run_once(self._current_request)
            return self._last_result

        if not self._running:
            return self._last_result

        elapsed_s = 0.0
        if self._run_started_mono is not None:
            elapsed_s = max(0.0, time.monotonic() - self._run_started_mono)
        max_points = len(self._last_result.time_hours)
        points = min(max_points, max(1, int(elapsed_s / self.base_cfg.dt) + 1))
        self._touch()
        return self._slice_result(self._last_result, points)

    def _slice_result(self, result: SimulationResult, points: int) -> SimulationResult:
        n = max(1, min(points, len(result.time_hours)))
        return SimulationResult(
            time_hours=result.time_hours[:n],
            sensors=list(result.sensors),
            reference={name: values[:n] for name, values in result.reference.items()},
            raw={name: values[:n] for name, values in result.raw.items()},
            dose_smoothed={name: values[:n] for name, values in result.dose_smoothed.items()},
            temperature=result.temperature[:n],
            dose_input_gy_s=result.dose_input_gy_s[:n],
            axis_bounds=dict(result.axis_bounds),
        )

    def run_once(self, request: SimulationRequest) -> SimulationResult:
        cfg = replace(self.base_cfg, t_total=request.duration_s, noise_std=request.noise_std)
        simulator = DosimeterSimulator(cfg, SENSOR_CONFIGS)
        simulator.noise_std = request.noise_std
        simulator.see_enabled = request.artifacts.see_enabled
        simulator.see_rate_hr = request.artifacts.see_rate_hr
        simulator.see_mag_hz = request.artifacts.see_mag_hz
        simulator.readout_enabled = request.artifacts.readout_enabled
        simulator.readout_prob = request.artifacts.readout_prob

        for sensor in SENSOR_CONFIGS:
            override = request.sensor_overrides.get(sensor.name)
            if override is None:
                continue
            if override.radiation_sensitivity is not None:
                simulator.radiation_sens[sensor.name] = override.radiation_sensitivity
            if override.temperature_sensitivity is not None:
                simulator.temperature_sens[sensor.name] = override.temperature_sensitivity

        temp_hist = np.full(len(simulator.time), np.nan)
        dose_input_hist = np.full(len(simulator.time), np.nan)

        for idx, t_sec in enumerate(simulator.time):
            temp_c = self._read_temperature(t_sec, request)
            dose_gy_s = self._read_dose_gy_s(t_sec, request)
            temp_hist[idx] = temp_c
            dose_input_hist[idx] = dose_gy_s
            simulator.step(dose_gy_s, temp_c, idx)

        result = SimulationResult(
            time_hours=[float(x) for x in (simulator.time / 3600.0)],
            sensors=[sensor.name for sensor in SENSOR_CONFIGS],
            reference={sensor.name: _to_serializable(simulator.ref_data[sensor.name]) for sensor in SENSOR_CONFIGS},
            raw={sensor.name: _to_serializable(simulator.raw_data[sensor.name]) for sensor in SENSOR_CONFIGS},
            dose_smoothed={sensor.name: _to_serializable(simulator.dose_data[sensor.name]) for sensor in SENSOR_CONFIGS},
            temperature=_to_serializable(temp_hist),
            dose_input_gy_s=_to_serializable(dose_input_hist),
            axis_bounds={
                "reference": _range_from_series([simulator.ref_data[s.name] for s in SENSOR_CONFIGS], min_span=100.0),
                "raw": _range_from_series([simulator.raw_data[s.name] for s in SENSOR_CONFIGS], min_span=100.0),
                "dose": _range_from_series([simulator.dose_data[s.name] for s in SENSOR_CONFIGS], floor=0.0, min_span=0.0005),
                "temperature": _range_from_series([temp_hist], min_span=0.5),
            },
        )
        self._last_result = result
        self._touch()
        return result

    def _read_temperature(self, t_sec: float, request: SimulationRequest) -> float:
        params = dict(TEMP_DEFAULTS)
        params.update(request.temperature.params)
        value = self.profile_engine.evaluate(request.temperature.mode, t_sec, params)
        if params["noise"] > 0.0:
            value += np.random.normal(0.0, params["noise"])
        return float(value)

    def _read_dose_gy_s(self, t_sec: float, request: SimulationRequest) -> float:
        params = dict(DOSE_DEFAULTS)
        params.update(request.dose.params)

        value_display = self.profile_engine.evaluate(request.dose.mode, t_sec, params)
        value_display = (value_display + request.dose.fine_tune) * request.dose.magnitude_scale
        value_display = max(0.0, value_display)

        if params["noise"] > 0.0:
            value_display *= max(0.0, 1.0 + np.random.normal(0.0, params["noise"]))

        if request.dose.unit == "mGy/s":
            return float(value_display * 1e-3)
        return float(value_display)

    def _touch(self) -> None:
        self._last_updated_iso = datetime.now(timezone.utc).isoformat()
