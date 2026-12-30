"""Configuration constants and defaults for the fake data dashboard."""

from __future__ import annotations

from dataclasses import dataclass

from .models import SensorConfig


@dataclass(frozen=True)
class SimConfig:
    """Global simulation configuration for sampling and sensor behavior."""

    dt: float = 0.251
    t_total: float = 6 * 3600
    noise_std: float = 150.0
    temp_noise_std: float = 20.0
    min_freq: float = 50_000.0
    max_freq: float = 90_000.0
    recharge_time: float = 1.0
    moving_avg_window: int = 100
    temp_coeff_hz_per_c: float = -475.0
    temp_ref_c: float = 25.0


SENSOR_CONFIGS = [
    SensorConfig("S1", "S1 (outside)", "outside", 90_000, 70_000, 1.626, 70_200),
    SensorConfig("S2", "S2 (outside)", "outside", 85_000, 70_000, 1.595, 69_800),
    SensorConfig("S3", "S3 (inside)", "inside", 90_000, 112_000, 1.538, 70_500),
    SensorConfig("S4", "S4 (inside)", "inside", 85_000, 112_000, 1.462, 69_500),
]


MEASURED_SAMPLE_NOISE_HZ = 34.0
MEASURED_SAMPLE_INTERVAL_S = 0.266
LONG_RUN_DT_S = 60.0
LUNAR_DOSE_RATE_GY_S = 13.2e-6 / 3600.0

# Sensitivity in Hz/Gy for all channels; None keeps the value of each sensor in SENSOR_CONFIGS.
# Measured values: Co-60 in the linear range after about 61 Gy, and the mean of eight fresh channels at CHARM.
NOMINAL_PRESET = "Nominal"
SENSITIVITY_PRESETS: dict[str, float | None] = {
    NOMINAL_PRESET: None,
    "Measured, irradiated": 36_200.0,
    "Measured, fresh": 66_300.0,
}


def measured_noise_std(dt: float) -> float:
    """Return the measured readout noise (Hz) for one simulation step, averaged over the step."""
    return MEASURED_SAMPLE_NOISE_HZ * min(1.0, (MEASURED_SAMPLE_INTERVAL_S / dt) ** 0.5)


def long_run_config(days: float) -> SimConfig:
    """Return a configuration with 1 min steps for simulations of days to weeks."""
    if days <= 0:
        raise ValueError("days must be positive")
    noise = measured_noise_std(LONG_RUN_DT_S)
    return SimConfig(dt=LONG_RUN_DT_S, t_total=days * 86_400.0, noise_std=noise, temp_noise_std=noise)


PALETTES = {
    "Default": {
        "sensors": ["#4FC3F7", "#AED581", "#FFB74D", "#F06292"],
        "temperature": "#FFA657",
    },
    "Colorblind-safe": {
        "sensors": ["#56B4E9", "#009E73", "#E69F00", "#CC79A7"],
        "temperature": "#F0E442",
    },
    "High-contrast": {
        "sensors": ["#00E5FF", "#00FF7F", "#FFD700", "#FF4DFF"],
        "temperature": "#FFFFFF",
    },
}


BG = "#0D1117"
PANEL = "#161B22"
GRID = "#30363D"
TEXT = "#C9D1D9"
BLUE = "#58A6FF"
DIM = 0.32
