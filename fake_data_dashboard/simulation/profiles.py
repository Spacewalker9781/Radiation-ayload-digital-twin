"""Signal profile definitions used by the dashboard input generators."""

from __future__ import annotations

from typing import Dict

import numpy as np


class ProfileEngine:
    """Evaluate named profile functions from parameter dictionaries."""

    @staticmethod
    def _triangle(phase: float, duty: float) -> float:
        duty = float(np.clip(duty, 0.05, 0.95))
        p = phase % 1.0
        if p < duty:
            return -1.0 + 2.0 * p / duty
        return 1.0 - 2.0 * (p - duty) / (1.0 - duty)

    @classmethod
    def evaluate(cls, mode: str, t_sec: float, p: Dict[str, float]) -> float:
        """Return the profile value at time in seconds for a mode and parameters."""
        m = mode.lower()
        if m == "constant":
            return p["base"]
        if m == "sinusoidal":
            period = max(0.1, p["period"]) * 60.0
            phase = np.deg2rad(p["phase"])
            return p["base"] + p["amplitude"] * np.sin(2.0 * np.pi * t_sec / period + phase)
        if m == "linear":
            value = p["start"] + p["slope"] * (t_sec / 60.0)
            lo = min(p["clamp_min"], p["clamp_max"])
            hi = max(p["clamp_min"], p["clamp_max"])
            return float(np.clip(value, lo, hi))
        if m == "zigzag":
            period = max(0.1, p["period"]) * 60.0
            tri = cls._triangle(t_sec / period, p["duty"])
            return p["center"] + p["amplitude"] * tri
        if m == "step":
            period = max(0.1, p["period"]) * 60.0
            return p["high"] if (t_sec / period) % 1.0 < p["duty"] else p["low"]
        return p.get("base", 0.0)
