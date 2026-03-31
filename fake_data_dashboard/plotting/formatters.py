"""Axis formatter helpers used by dashboard plots."""

from __future__ import annotations

from matplotlib.axes import Axes
from matplotlib.ticker import FuncFormatter


def _dose_tick_label(value: float, _pos: float) -> str:
    """Format dose ticks without additive offsets for clearer interpretation."""
    magnitude = abs(value)
    if magnitude == 0.0:
        return "0"
    if magnitude < 1e-3 or magnitude >= 1e3:
        return f"{value:.1e}"
    if magnitude < 1.0:
        return f"{value:.4f}".rstrip("0").rstrip(".")
    if magnitude < 10.0:
        return f"{value:.3f}".rstrip("0").rstrip(".")
    return f"{value:.2f}".rstrip("0").rstrip(".")


def apply_dose_axis_formatter(ax: Axes) -> None:
    """Apply a stable formatter policy that suppresses scientific offset text."""
    ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    ax.yaxis.set_major_formatter(FuncFormatter(_dose_tick_label))
    ax.yaxis.offsetText.set_visible(False)
