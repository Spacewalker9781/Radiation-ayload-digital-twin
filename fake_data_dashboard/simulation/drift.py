"""Slow sensor drift with the spectrum measured on a real FGD-03F.

Source: zero-dose Co-60 calibration-lab run of 29 Nov - 3 Dec 2024 (90 h, 1 min medians, after temperature
compensation), see "Article low dose rate FGDOS/analysis". The drift follows a power law f^-1.36. A straight-line fit
over 24 h then scatters by 120 uGy/h at 35 kHz/Gy.

Scale 1.0 is the drift measured ABOVE the linear range. Inside the range (50-90 kHz) it was 0.66 times as large, but
that is a lower limit from one channel. Beyond 48 h the spectrum is an extrapolation.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

SPECTRAL_EXPONENT = 1.36
SLOPE_RMS_24H_HZ_PER_S = 120e-6 / 3600.0 * 35e3
IN_RANGE_SCALE = 0.66

_STEP_S = 60.0
_MIN_POINTS = 2**17  # 91 days, so that slow components are present in short simulations too


@lru_cache(maxsize=4)
def _amplitudes(n: int) -> np.ndarray:
    """Return Fourier amplitudes, scaled to the measured slope scatter over 24 h."""
    freq = np.fft.rfftfreq(n, _STEP_S)
    amp = np.zeros_like(freq)
    amp[1:] = freq[1:] ** (-SPECTRAL_EXPONENT / 2.0)

    points = int(24 * 3600 / _STEP_S)
    t = np.arange(points) * _STEP_S
    t -= t.mean()
    weights = np.zeros(n)
    weights[:points] = t / np.sum(t * t)
    slope_rms = 2.0 / n * np.sqrt(np.sum((amp * np.abs(np.fft.rfft(weights))) ** 2))
    return amp * SLOPE_RMS_24H_HZ_PER_S / slope_rms


def simulate_drift(time_s: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Return one random drift trace in Hz at the given times, starting at zero."""
    time_s = np.asarray(time_s, dtype=float)
    if time_s.size == 0:
        return np.array([], dtype=float)
    elapsed = time_s - time_s[0]
    needed = int(np.ceil(elapsed[-1] / _STEP_S)) + 2
    n = max(_MIN_POINTS, 2 ** int(np.ceil(np.log2(4 * needed))))
    amp = _amplitudes(n)
    trace = np.fft.irfft(amp * (rng.normal(size=amp.size) + 1j * rng.normal(size=amp.size)), n)[:needed]
    drift = np.interp(elapsed, np.arange(needed) * _STEP_S, trace)
    return drift - drift[0]
