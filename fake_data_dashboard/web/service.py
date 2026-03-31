"""Service layer that adapts the existing simulator for web usage."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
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


class WebSimulationService:
    """Encapsulates simulation execution and control state for API handlers."""

    def __init__(self) -> None:
        self.base_cfg = SimConfig()
        self.profile_engine = ProfileEngine()
        self._running = False
        self._last_updated_iso: Optional[str] = None
        self._current_request = self.default_request()
        self._last_result: Optional[SimulationResult] = None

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
        self._running = True
        return self.run_once(self._current_request)

    def stop(self) -> ControlState:
        self._running = False
        self._touch()
        return self.control_state()

    def reset(self) -> ControlState:
        self._running = False
        self._current_request = self.default_request()
        self._last_result = None
        self._touch()
        return self.control_state()

    def snapshot(self) -> SimulationResult:
        if self._last_result is None:
            self._last_result = self.run_once(self._current_request)
        return self._last_result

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
