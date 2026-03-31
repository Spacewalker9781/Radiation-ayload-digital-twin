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
