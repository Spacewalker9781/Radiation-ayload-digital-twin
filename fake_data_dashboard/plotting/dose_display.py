"""Dose display helpers shared by the Tk dashboard and tests."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

DOSE_UNIT = "Gy/s"

DOSE_PREFIXES: tuple[tuple[int, str], ...] = (
    (-9, "n"),
    (-6, "u"),
    (-3, "m"),
    (-2, "c"),
    (-1, "d"),
    (0, ""),
    (1, "da"),
    (2, "h"),
    (3, "k"),
    (6, "M"),
)


def dose_magnitude_factor(exponent: float) -> float:
    """Return explicit order-of-magnitude multiplier for dose display controls."""
    return 10.0 ** float(exponent)


def _compact_decimal(value: float) -> str:
    """Format with few decimals and strip trailing zeros."""
    abs_value = abs(value)
    if abs_value >= 100.0:
        digits = 0
    elif abs_value >= 10.0:
        digits = 1
    elif abs_value >= 1.0:
        digits = 2
    else:
        digits = 3
    text = f"{value:.{digits}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text if text else "0"


def format_dose_with_si(value_gy_s: float, unit_suffix: str = "") -> str:
    """Format Gy/s values using SI prefixes from nano up to mega."""
    if not np.isfinite(value_gy_s):
        return "n/a"

    magnitude = abs(value_gy_s)
    if magnitude == 0.0:
        return f"0 {DOSE_UNIT}{unit_suffix}"

    selected_exp, selected_prefix = DOSE_PREFIXES[0]
    for exp, prefix in DOSE_PREFIXES:
        if magnitude >= 10.0 ** exp:
            selected_exp, selected_prefix = exp, prefix

    scaled = value_gy_s / (10.0 ** selected_exp)
    unit = f"{selected_prefix}{DOSE_UNIT}{unit_suffix}" if selected_prefix else f"{DOSE_UNIT}{unit_suffix}"
    return f"{_compact_decimal(scaled)} {unit}"


def dose_magnitude_display(value: float) -> str:
    """Format magnitude slider value as an SI-based dose string."""
    exp = int(round(value))
    return format_dose_with_si(dose_magnitude_factor(exp))


def latest_finite_value(values: Sequence[float] | np.ndarray) -> float:
    """Return the most recent finite value from a 1D series."""
    arr = np.asarray(values, dtype=float).reshape(-1)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return float("nan")
    return float(finite[-1])


def format_dose_readout(value_gy_s: float) -> str:
    """Format one dose readout value for UI labels."""
    if not np.isfinite(value_gy_s):
        return "n/a"
    return format_dose_with_si(value_gy_s)


def format_dose_with_uncertainty(value_gy_s: float, uncertainty_gy_s: float) -> str:
    """Format dose value +/- uncertainty with one shared SI unit and compact text.

    Uncertainty is shown with one decimal digit and bounded to 0.1..9.9.
    """
    if not np.isfinite(value_gy_s):
        return "n/a"

    sigma = abs(float(uncertainty_gy_s)) if np.isfinite(uncertainty_gy_s) else float("nan")

    unit_magnitude = abs(value_gy_s)
    if np.isfinite(sigma):
        unit_magnitude = max(unit_magnitude, sigma)

    if unit_magnitude == 0.0:
        unit_magnitude = 1.0

    selected_exp, selected_prefix = DOSE_PREFIXES[0]
    for exp, prefix in DOSE_PREFIXES:
        if unit_magnitude >= 10.0 ** exp:
            selected_exp, selected_prefix = exp, prefix

    scale = 10.0 ** selected_exp
    value_scaled = value_gy_s / scale
    unit = f"{selected_prefix}{DOSE_UNIT}" if selected_prefix else DOSE_UNIT

    value_text = _compact_decimal(value_scaled)
    if not np.isfinite(sigma):
        return f"{value_text} +/- n/a {unit}"

    sigma_scaled = abs(sigma) / scale
    sigma_scaled = float(np.clip(sigma_scaled, 0.1, 9.9))
    sigma_text = f"{sigma_scaled:.1f}"
    return f"{value_text} +/- {sigma_text} {unit}"


def format_reconstructed_readout(
    latest_reconstructed: Mapping[str, float],
    uncertainties: Mapping[str, float],
    sensor_names: Sequence[str],
) -> str:
    """Format one compact reconstructed line with a single shared unit.

    The output is shaped as: `Reconstructed (<unit>): S1=v +/- u  S2=v +/- u ...`.
    """
    magnitudes: list[float] = []
    for name in sensor_names:
        value = latest_reconstructed.get(name, float("nan"))
        sigma = uncertainties.get(name, float("nan"))
        if np.isfinite(value):
            magnitudes.append(abs(value))
        if np.isfinite(sigma):
            magnitudes.append(abs(sigma))

    unit_magnitude = max(magnitudes) if magnitudes else 0.0
    if unit_magnitude == 0.0:
        unit_magnitude = 1.0

    selected_exp, selected_prefix = DOSE_PREFIXES[0]
    for exp, prefix in DOSE_PREFIXES:
        if unit_magnitude >= 10.0 ** exp:
            selected_exp, selected_prefix = exp, prefix

    scale = 10.0 ** selected_exp
    unit = f"{selected_prefix}{DOSE_UNIT}" if selected_prefix else DOSE_UNIT

    parts: list[str] = []
    for name in sensor_names:
        value = latest_reconstructed.get(name, float("nan"))
        sigma = uncertainties.get(name, float("nan"))

        if not np.isfinite(value):
            parts.append(f"{name}=n/a")
            continue

        value_text = _compact_decimal(value / scale)
        if not np.isfinite(sigma):
            sigma_text = "n/a"
        else:
            sigma_scaled = float(np.clip(abs(sigma) / scale, 0.1, 9.9))
            sigma_text = f"{sigma_scaled:.1f}"
        parts.append(f"{name}={value_text} +/- {sigma_text}")

    return f"Reconstructed ({unit}): {'  '.join(parts)}"


def latest_displayed_reconstructed_values(
    displayed_series: Sequence[Mapping[str, object]],
    sensor_names: Sequence[str],
) -> dict[str, float]:
    """Compute latest reconstructed values from already-plotted series arrays."""
    latest = {name: float("nan") for name in sensor_names}

    for idx, name in enumerate(sensor_names):
        if idx >= len(displayed_series):
            break

        y_values = displayed_series[idx].get("y")
        if y_values is None:
            continue
        try:
            latest[name] = latest_finite_value(y_values)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue

    return latest


def reconstruction_uncertainty(
    values: Sequence[float] | np.ndarray,
    *,
    tail_points: int,
) -> float:
    """Estimate one-sigma uncertainty from the recent finite tail of a series."""
    arr = np.asarray(values, dtype=float).reshape(-1)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return float("nan")

    n_tail = max(1, int(tail_points))
    tail = finite[-n_tail:]
    if tail.size <= 1:
        return 0.0
    return float(np.std(tail))


def displayed_reconstruction_uncertainties(
    displayed_series: Sequence[Mapping[str, object]],
    sensor_names: Sequence[str],
    *,
    tail_points: int,
) -> dict[str, float]:
    """Compute per-sensor reconstruction uncertainties from plotted series arrays."""
    uncertainties = {name: float("nan") for name in sensor_names}

    for idx, name in enumerate(sensor_names):
        if idx >= len(displayed_series):
            break

        y_values = displayed_series[idx].get("y")
        if y_values is None:
            continue
        try:
            uncertainties[name] = reconstruction_uncertainty(
                y_values,  # type: ignore[arg-type]
                tail_points=tail_points,
            )
        except (TypeError, ValueError):
            continue

    return uncertainties
