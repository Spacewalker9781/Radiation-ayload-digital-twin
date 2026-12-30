"""Core dosimeter simulation state and update routines."""

from __future__ import annotations

from typing import Dict

import numpy as np

from ..config import SimConfig
from ..models import SensorConfig
from .drift import IN_RANGE_SCALE, simulate_drift


class SensorState:
    """Mutable per-sensor runtime state for smoothing and recharge handling."""

    def __init__(self, cfg: SensorConfig, window_size: int) -> None:
        self.freq = float(cfg.start_freq)
        self.recharge_steps = 0
        self.just_recharged = False
        self.last_dose = np.nan
        self.window = np.full(window_size, np.nan, dtype=float)
        self.window_idx = 0
        self.freq_hist = np.full(4096, np.nan, dtype=float)
        self.freq_hist_idx = 0
        self.freq_hist_count = 0

    def resize_window(self, window_size: int) -> None:
        """Resize moving average window while preserving latest finite samples."""
        window_size = max(1, int(window_size))
        finite = self.window[np.isfinite(self.window)]
        keep = finite[-window_size:] if finite.size else np.array([], dtype=float)
        self.window = np.full(window_size, np.nan, dtype=float)
        if keep.size:
            self.window[: keep.size] = keep
        self.window_idx = int(keep.size % window_size)

    def push_freq(self, value: float) -> None:
        """Push one temperature-compensated measured frequency into circular history."""
        self.freq_hist[self.freq_hist_idx % len(self.freq_hist)] = value
        self.freq_hist_idx += 1
        self.freq_hist_count = min(len(self.freq_hist), self.freq_hist_count + 1)

    def freq_steps_ago(self, steps: int) -> float:
        """Return the compensated frequency from N steps ago if available."""
        if steps < 0 or self.freq_hist_count <= steps:
            return np.nan
        idx = (self.freq_hist_idx - 1 - steps) % len(self.freq_hist)
        return float(self.freq_hist[idx])

    def clear_history(self) -> None:
        """Forget earlier frequencies, so that a recharge is never read as a dose."""
        self.freq_hist_count = 0

    def append_dose(self, value: float) -> None:
        """Append one dose estimate to the moving average window."""
        self.window[self.window_idx % len(self.window)] = value
        self.window_idx += 1

    def smoothed_dose(self) -> float:
        """Return moving-average dose value for finite entries only."""
        finite = self.window[np.isfinite(self.window)]
        return float(np.mean(finite)) if finite.size else np.nan


class DosimeterSimulator:
    """Numerical simulator for raw/reference frequency and derived dose data."""

    def __init__(self, cfg: SimConfig, sensors: list[SensorConfig]) -> None:
        self.cfg = cfg
        self.sensors = sensors
        self.time = np.arange(0.0, cfg.t_total, cfg.dt)

        self.radiation_sens: Dict[str, float] = {s.name: s.radiation_sensitivity for s in sensors}
        self.temperature_sens: Dict[str, float] = {s.name: s.temperature_sensitivity for s in sensors}

        self.noise_std = cfg.noise_std
        self.see_enabled = False
        self.see_rate_hr = 2.0
        self.see_mag_hz = 1000.0
        self.see_targets: Dict[str, bool] = {s.name: True for s in sensors}
        self.readout_enabled = False
        self.readout_prob = 0.0
        self.readout_targets: Dict[str, bool] = {s.name: True for s in sensors}
        self.drift_enabled = False
        self.drift_scale = IN_RANGE_SCALE
        self.reconstruction_spacing_steps = 1
        self.reconstruction_window_points = max(1, int(cfg.moving_avg_window))

        self._allocate()

    def set_reconstruction_params(self, *, spacing_steps: int, window_points: int) -> None:
        """Update reconstruction spacing/window and reconfigure per-sensor state."""
        self.reconstruction_spacing_steps = max(1, int(spacing_steps))
        new_window = max(1, int(window_points))
        if new_window != self.reconstruction_window_points:
            self.reconstruction_window_points = new_window
            for st in self.state.values():
                st.resize_window(new_window)

    def _allocate(self) -> None:
        n = len(self.time)
        self.raw_data = {s.name: np.full(n, np.nan) for s in self.sensors}
        self.ref_data = {s.name: np.full(n, np.nan) for s in self.sensors}
        self.dose_data = {s.name: np.full(n, np.nan) for s in self.sensors}
        self.cuml_data = {s.name: np.full(n, np.nan) for s in self.sensors}
        # Seeded from the global generator, so np.random.seed() makes a run repeatable.
        rng = np.random.default_rng(np.random.randint(0, 2**31 - 1))
        self.drift_data = {s.name: simulate_drift(self.time, rng) for s in self.sensors}
        self.state = {s.name: SensorState(s, self.reconstruction_window_points) for s in self.sensors}

    def reset(self) -> None:
        """Reset all sampled outputs and internal sensor states."""
        self._allocate()

    def _prev_cuml(self, name: str, idx: int) -> float:
        if idx == 0:
            return 0.0
        prev = self.cuml_data[name][idx - 1]
        return float(prev) if np.isfinite(prev) else 0.0

    def step(self, dose_rate_gy_s: float, temperature_c: float, index: int) -> None:
        """Advance simulator by one sample for the supplied environmental inputs."""
        cfg = self.cfg
        recharge_n = max(1, int(cfg.recharge_time / cfg.dt))
        ref_shift = cfg.temp_coeff_hz_per_c * (temperature_c - cfg.temp_ref_c)

        for sensor in self.sensors:
            st = self.state[sensor.name]
            rad_sens = max(1.0, self.radiation_sens[sensor.name])
            temp_sens = self.temperature_sens[sensor.name]

            temp_shift = ref_shift * temp_sens
            ref_value = sensor.ref_base + ref_shift + np.random.normal(0.0, cfg.temp_noise_std)
            self.ref_data[sensor.name][index] = ref_value

            prev_c = self._prev_cuml(sensor.name, index)
            inc = (st.last_dose if np.isfinite(st.last_dose) else 0.0) * cfg.dt

            if st.recharge_steps > 0:
                self.raw_data[sensor.name][index] = np.nan
                self.dose_data[sensor.name][index] = st.last_dose
                self.cuml_data[sensor.name][index] = prev_c + inc
                st.append_dose(np.nan)
                st.clear_history()
                st.recharge_steps -= 1
                if st.recharge_steps == 0:
                    st.freq = cfg.max_freq - temp_shift
                    st.just_recharged = True
                continue

            if st.just_recharged:
                self.raw_data[sensor.name][index] = cfg.max_freq
                self.dose_data[sensor.name][index] = st.last_dose
                self.cuml_data[sensor.name][index] = prev_c + inc
                st.append_dose(np.nan)
                st.clear_history()
                st.just_recharged = False
                st.freq = cfg.max_freq - temp_shift
                continue

            if self.see_enabled and self.see_targets.get(sensor.name, False) and self.see_rate_hr > 0.0:
                if np.random.random() < self.see_rate_hr / 3600.0 * cfg.dt:
                    mag = np.random.exponential(self.see_mag_hz)
                    direction = -1.0 if np.random.random() < 0.8 else 1.0
                    st.freq = float(np.clip(st.freq + direction * mag, cfg.min_freq, cfg.max_freq * 1.1))

            prev_true = st.freq
            new_true = min(prev_true - dose_rate_gy_s * rad_sens * cfg.dt, prev_true)
            raw_freq = new_true + temp_shift + np.random.normal(0.0, self.noise_std)
            if self.drift_enabled:
                raw_freq += self.drift_scale * self.drift_data[sensor.name][index]

            if raw_freq <= cfg.min_freq:
                st.recharge_steps = recharge_n
                self.raw_data[sensor.name][index] = np.nan
                self.dose_data[sensor.name][index] = st.last_dose
                self.cuml_data[sensor.name][index] = prev_c + inc
                st.append_dose(np.nan)
                st.clear_history()
                continue

            if self.readout_enabled and self.readout_targets.get(sensor.name, False) and np.random.random() < self.readout_prob:
                raw_freq = ref_value + np.random.normal(0.0, self.noise_std * 0.3)

            self.raw_data[sensor.name][index] = raw_freq
            st.freq = new_true
            # Reconstruct from what the instrument sees: measured frequency, corrected with the reference channel.
            measured = raw_freq - temp_sens * (ref_value - sensor.ref_base)
            st.push_freq(measured)

            prev_for_recon = st.freq_steps_ago(self.reconstruction_spacing_steps)
            if np.isfinite(prev_for_recon):
                dt_eff = cfg.dt * self.reconstruction_spacing_steps
                dose_raw = -((measured - prev_for_recon) / dt_eff) / rad_sens
            else:
                dose_raw = np.nan
            st.append_dose(dose_raw)
            smoothed = st.smoothed_dose()
            if np.isfinite(smoothed):
                st.last_dose = smoothed

            self.dose_data[sensor.name][index] = st.last_dose
            self.cuml_data[sensor.name][index] = prev_c + (
                st.last_dose if np.isfinite(st.last_dose) else 0.0
            ) * cfg.dt
