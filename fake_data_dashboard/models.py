"""Shared data models for dashboard configuration and UI state."""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
from matplotlib.widgets import Slider


@dataclass(frozen=True)
class SensorConfig:
    """Physical and calibration properties for one sensor channel."""

    name: str
    label: str
    location: str
    start_freq: float
    radiation_sensitivity: float
    temperature_sensitivity: float
    ref_base: float


@dataclass
class DashboardState:
    """Mutable UI state used by the interactive dashboard."""

    active_panel: str = "graph"
    rolling_view: bool = False
    speed: float = 50.0
    palette: str = "Default"
    temp_profile: str = "Constant"
    dose_profile: str = "Constant"
    dose_unit: str = "Gy/s"
    see_enabled: bool = False
    readout_enabled: bool = False


@dataclass
class SliderRow:
    """Grouped slider row elements used in the settings panel."""

    label: plt.Text
    axis: plt.Axes
    slider: Slider
