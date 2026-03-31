"""Helpers for robust y-axis limits when data has outliers."""

from __future__ import annotations

from typing import Iterable

import numpy as np


def robust_ylim(
    traces: Iterable[np.ndarray],
    *,
    floor: float = 0.0,
    fallback: tuple[float, float] = (0.0, 1.0),
    pad_ratio: float = 0.12,
) -> tuple[float, float]:
    """Return robust y-limits with outlier resistance and safe fallback."""
    arrays = [np.asarray(t, dtype=float).ravel() for t in traces]
    if not arrays:
        return fallback

    values = np.concatenate(arrays)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return fallback

    if finite.size < 8:
        lo = float(np.min(finite))
        hi = float(np.max(finite))
    else:
        q_lo, q_hi = np.nanpercentile(finite, [5.0, 95.0])
        median = float(np.nanmedian(finite))
        mad = float(np.nanmedian(np.abs(finite - median)))
        spread = 1.4826 * mad if mad > 0.0 else float(np.nanstd(finite))
        if spread <= 0.0:
            spread = max(abs(median), 1.0) * 0.05
        lo = min(q_lo, median - 6.0 * spread)
        hi = max(q_hi, median + 6.0 * spread)

    lo = max(float(lo), floor)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return fallback

    span = hi - lo
    pad = max(1e-12, span * pad_ratio)
    lo_out = max(floor, lo - pad)
    hi_out = hi + pad

    if not np.isfinite(lo_out) or not np.isfinite(hi_out) or hi_out <= lo_out:
        return fallback
    return lo_out, hi_out
