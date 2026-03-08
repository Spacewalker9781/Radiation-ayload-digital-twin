"""
Digital Twin – Floating Gate Dosimeter
=======================================
Simulates four FGMOS-based radiation sensors with temperature compensation,
recharge cycles, dose-rate reconstruction, and realistic environment profiles.

Architecture
------------
  SimConfig              – all tunable simulation parameters (frozen dataclass)
  SensorConfig           – per-sensor physical parameters  (frozen dataclass)
  SensorState            – mutable per-sensor run-time state
  DosimeterSimulator     – physics engine + data arrays
  EnvironmentProfile     – abstract base for T(t) + dose(t) profiles
    LunarDayProfile      – Lunar equatorial surface  (LRO CRaTER / Diviner data)
    ISSOrbitProfile      – Low Earth Orbit at ~400 km (ISS DOSTEL / MISSE data)
    MarsSurfaceProfile   – Mars equatorial surface   (Perseverance RAD / MEDA)
    DeepSpaceProfile     – Interplanetary beyond magnetosphere (MESSENGER/Voyager)
    EarthBaselineProfile – Temperate ground-level lab
  Dashboard              – Matplotlib UI with 2×2 plots + side control panel

Usage
-----
  python fakedata.py

To add a sensor : append a SensorConfig to SENSOR_CONFIGS.
To add a profile: subclass EnvironmentProfile and append to PROFILES.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button, RadioButtons, Slider


# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class SimConfig:
    dt: float               = 0.251                 # sampling interval (s)
    t_total: float          = 6 * 3600              # total simulated time (s)
    sensitivity: float      = 70_000                # Hz / Gy
    noise_std: float        = 150                   # Hz – sensor measurement noise
    temp_noise_std: float   = 20                    # Hz – reference channel noise
    min_freq: float         = 50_000                # Hz – recharge threshold
    max_freq: float         = 90_000                # Hz – post-recharge reset
    recharge_time: float    = 1.0                   # s
    moving_avg_window: int  = 100                   # samples for dose-rate smoothing
    temp_coeff_hz_per_c: float = -475.0             # Hz / °C  (= -1900/4)
    temp_ref_c: float       = 25.0                  # reference temperature (°C)
    init_dose_rate: float   = 0.327e-3 / 86400      # Gy/s  (initial slider value)
    sim_speed_init: float   = 50.0                  # default speed multiplier


@dataclass(frozen=True)
class SensorConfig:
    name: str                   # unique key      e.g. "S1"
    label: str                  # display label   e.g. "S1 (outside)"
    location: str               # "outside" | "inside"
    start_freq: float           # Hz
    sens_factor: float          # sensitivity multiplier (inside > outside)
    ref_base: float             # Hz – baseline reference frequency
    temp_ref_slope: float       # scaling of temp shift onto this sensor


SENSOR_CONFIGS: List[SensorConfig] = [
    SensorConfig("S1", "S1 (outside)", "outside", 90_000, 1.0, 70_200, 1.626),
    SensorConfig("S2", "S2 (outside)", "outside", 85_000, 1.0, 69_800, 1.595),
    SensorConfig("S3", "S3 (inside)",  "inside",  90_000, 1.6, 70_500, 1.538),
    SensorConfig("S4", "S4 (inside)",  "inside",  85_000, 1.6, 69_500, 1.462),
]


# ══════════════════════════════════════════════════════════════════════════════
# ENVIRONMENT PROFILES
# ══════════════════════════════════════════════════════════════════════════════

class EnvironmentProfile(ABC):
    """Abstract base providing temperature (°C) and dose rate (Gy/s) at time t.

    Subclasses implement `_temperature_trend` and `_dose_rate_trend` which give
    the deterministic signal.  Gaussian noise is mixed in at this level and
    scaled by `noise_mult` (0 = clean, 1 = nominal, 2 = high variability).

    `period_scale` stretches (>1) or compresses (<1) the cycle period uniformly.
    """

    name: str
    description: str
    color: str                  # accent colour used in the UI
    _default_period: float      # compressed demo period (s)
    _temp_noise_std: float      # °C  per step
    _dose_noise_frac: float     # fractional std of dose-rate noise

    @abstractmethod
    def _temperature_trend(self, t: float, period: float) -> float:
        """Deterministic temperature without noise."""

    @abstractmethod
    def _dose_rate_trend(self, t: float, period: float) -> float:
        """Deterministic dose rate without noise."""

    def temperature(self, t: float, period_scale: float = 1.0,
                    noise_mult: float = 1.0) -> float:
        trend = self._temperature_trend(t, self._default_period * period_scale)
        return trend + np.random.normal(0, self._temp_noise_std * noise_mult)

    def dose_rate(self, t: float, period_scale: float = 1.0,
                  noise_mult: float = 1.0) -> float:
        trend = self._dose_rate_trend(t, self._default_period * period_scale)
        # Multiplicative noise keeps dose rate positive
        sigma = self._dose_noise_frac * noise_mult
        return max(0.0, trend * np.exp(np.random.normal(0, sigma)))


# ─────────────────────────────────────────────────────────────────────────────

class LunarDayProfile(EnvironmentProfile):
    """Lunar equatorial surface.

    Temperature  (-173 °C night / +117 °C noon) based on LRO Diviner
    measurements.  Shape: primary sinusoid + second harmonic to reproduce
    the characteristic flat daytime peak and abrupt nightside cooling.

    Radiation    ~316 μGy/day GCR from LRO CRaTER publication.
    Bursts       Solar Particle Events (SPEs) modelled as periodic 15-min
                 pulses (real events follow a Poisson process; this gives
                 a representative demo cadence at ×12 dose multiplier).
    """
    name = "Lunar Day"
    description = "Lunar equator: −173 °C / +117 °C  |  ~316 μGy/day GCR + SPE"
    color = "#AED581"
    _default_period   = 2 * 3600.0   # compressed from 29.5-day real period
    _temp_noise_std   = 3.5
    _dose_noise_frac  = 0.04
    _SPE_INTERVAL = 5_400.0   # s between SPE events (90 min demo cadence)
    _SPE_DURATION =   900.0   # s per event
    _SPE_MULT     =    12.0   # dose rate multiplier during SPE

    def _temperature_trend(self, t, period):
        phi = 2 * np.pi * t / period
        return -28.0 + 145.0 * np.sin(phi) + 15.0 * np.sin(2 * phi + np.pi / 6)

    def _dose_rate_trend(self, t, period):
        base = 3.66e-9  # Gy/s  (~316 μGy/day)
        # Slow anti-correlation with solar activity
        slow_phi = 2 * np.pi * t / (period * 4)
        mod = 1.0 - 0.08 * np.sin(slow_phi)
        spe = self._SPE_MULT if (t % self._SPE_INTERVAL) < self._SPE_DURATION else 1.0
        return base * mod * spe


class ISSOrbitProfile(EnvironmentProfile):
    """Low Earth Orbit – ISS at ~400 km altitude.

    Temperature  Sensor-platform cycles every 92 min orbit: warm in sunlit leg,
                 cold in eclipse.  Based on ISS thermal environment and MISSE
                 passive experiment mounting temperatures.

    Radiation    ~700 μGy/day baseline (ISS DOSTEL).  South Atlantic Anomaly
                 passes (3 per day, ~15 min each) deliver ×8 dose spike.
    """
    name = "ISS / LEO"
    description = "LEO 400 km: ±28 °C per orbit  |  ~700 μGy/day + SAA ×8"
    color = "#4FC3F7"
    _default_period  = 92 * 60.0   # 92-minute orbital period
    _temp_noise_std  = 1.5
    _dose_noise_frac = 0.06
    _SAA_OFFSET_FRAC = 0.62        # SAA entry at this fraction of orbit
    _SAA_WIDTH_FRAC  = 0.15        # SAA spans this fraction of orbit
    _SAA_MULT        = 8.0

    def _temperature_trend(self, t, period):
        phi = 2 * np.pi * t / period
        return 7.0 + 22.0 * np.sin(phi) + 6.0 * np.sin(2 * phi)

    def _dose_rate_trend(self, t, period):
        base = 8.10e-9  # Gy/s  (~700 μGy/day)
        frac = (t % period) / period
        saa_end = self._SAA_OFFSET_FRAC + self._SAA_WIDTH_FRAC
        in_saa  = self._SAA_OFFSET_FRAC <= frac < saa_end
        return base * (self._SAA_MULT if in_saa else 1.0)


class MarsSurfaceProfile(EnvironmentProfile):
    """Mars equatorial surface – Jezero Crater region.

    Temperature  −80 °C (pre-dawn) to +20 °C (afternoon) per Perseverance
                 MEDA science team (Martian sol = 88 642 s ≈ 24 h 37 min).
                 Compressed to 2-hour demo period.

    Radiation    233 ± 12 μGy/day from Perseverance RAD (Hassler et al. 2021).
                 Periodic dust-storm modulation: brief temperature spike and
                 slight GCR attenuation from the thickening atmosphere.
    """
    name = "Mars Surface"
    description = "Mars equator: −80 °C / +20 °C  |  233 μGy/day (RAD)"
    color = "#FFB74D"
    _default_period   = 2 * 3600.0
    _temp_noise_std   = 2.5
    _dose_noise_frac  = 0.035
    _STORM_INTERVAL = 4 * 3600.0   # dust-storm event cadence (demo)
    _STORM_DURATION =   600.0      # duration
    _STORM_TEMP_ADD =    14.0      # °C warmer (dust absorption/reradiation)
    _STORM_DOSE_MULT =   0.82      # GCR slightly attenuated by denser atmosphere

    def _temperature_trend(self, t, period):
        phi = 2 * np.pi * t / period - np.pi / 2
        base  = -30.0 + 50.0 * np.sin(phi)
        storm = self._STORM_TEMP_ADD if (t % self._STORM_INTERVAL) < self._STORM_DURATION else 0.0
        return base + storm

    def _dose_rate_trend(self, t, period):
        base  = 2.70e-9  # Gy/s  (Perseverance RAD, ~233 μGy/day)
        slow  = 1.0 + 0.05 * np.sin(2 * np.pi * t / (period * 6))
        storm = self._STORM_DOSE_MULT if (t % self._STORM_INTERVAL) < self._STORM_DURATION else 1.0
        return base * slow * storm


class DeepSpaceProfile(EnvironmentProfile):
    """Interplanetary space beyond Earth's magnetosphere.

    Temperature  Slow thermal cycling from spacecraft spin / attitude changes.
                 Representative range for a near-Earth-orbit departure: −55 °C
                 to −10 °C, period ~1 h.

    Radiation    GCR ~1 200 μGy/day (measured by MESSENGER en-route to Mercury
                 and Voyager LECP instruments).  One large Solar Energetic
                 Particle (SEP) event at t ≈ 4.5 h, lasting 1 h, ×50 dose.
    """
    name = "Deep Space"
    description = "Interplanetary: −55 °C/−10 °C  |  ~1 200 μGy/day + SEP event"
    color = "#CE93D8"
    _default_period  = 1 * 3600.0
    _temp_noise_std  = 1.8
    _dose_noise_frac = 0.05
    _SEP_START    = 4.5 * 3600.0
    _SEP_DURATION = 1.0 * 3600.0
    _SEP_MULT     = 50.0

    def _temperature_trend(self, t, period):
        phi = 2 * np.pi * t / period
        return -33.0 + 22.0 * np.sin(phi) + 4.5 * np.cos(3 * phi)

    def _dose_rate_trend(self, t, period):
        base = 1.39e-8   # Gy/s  (~1 200 μGy/day)
        sep  = self._SEP_MULT if self._SEP_START <= t < (self._SEP_START + self._SEP_DURATION) else 1.0
        return base * sep


class EarthBaselineProfile(EnvironmentProfile):
    """Ground-level temperate lab / shielded facility.

    Temperature  Gentle daily cycle 15–25 °C (compressed to 2 h default).
    Radiation    Natural background ~2 μGy/day absorbed dose at surface
                 (UNSCEAR 2008 – global mean terrestrial + cosmic component).
    """
    name = "Earth Baseline"
    description = "Lab / ground level: 15–25 °C  |  ~2 μGy/day background"
    color = "#80CBC4"
    _default_period  = 2 * 3600.0
    _temp_noise_std  = 0.4
    _dose_noise_frac = 0.02

    def _temperature_trend(self, t, period):
        return 20.0 + 5.0 * np.sin(2 * np.pi * t / period - np.pi / 2)

    def _dose_rate_trend(self, t, period):
        return 2.31e-11  # Gy/s  (~2 μGy/day)


PROFILES: List[EnvironmentProfile] = [
    LunarDayProfile(),
    ISSOrbitProfile(),
    MarsSurfaceProfile(),
    DeepSpaceProfile(),
    EarthBaselineProfile(),
]

PROFILE_MAP: Dict[str, EnvironmentProfile] = {p.name: p for p in PROFILES}


# ══════════════════════════════════════════════════════════════════════════════
# SIMULATION ENGINE
# ══════════════════════════════════════════════════════════════════════════════

class SensorState:
    """Mutable run-time state for a single sensor."""

    def __init__(self, cfg: SensorConfig, window_size: int) -> None:
        self.freq: float = float(cfg.start_freq)
        self.recharge: int = 0
        self.just_recharged: bool = False
        self.last_dose: float = np.nan
        self.dose_window: np.ndarray = np.full(window_size, np.nan, dtype=float)
        self.dose_idx: int = 0

    def append_dose(self, value: float) -> None:
        self.dose_window[self.dose_idx % len(self.dose_window)] = value
        self.dose_idx += 1

    def smoothed_dose(self) -> float:
        finite = self.dose_window[np.isfinite(self.dose_window)]
        return float(np.mean(finite)) if finite.size else np.nan


class DosimeterSimulator:
    """Manages data arrays and per-step physics for all sensors."""

    def __init__(self, cfg: SimConfig, sensors: List[SensorConfig]) -> None:
        self.cfg = cfg
        self.sensors = sensors
        self.time = np.arange(0, cfg.t_total, cfg.dt)
        self._alloc_arrays()

    def _alloc_arrays(self) -> None:
        n = len(self.time)
        self.raw_data:  Dict[str, np.ndarray] = {s.name: np.full(n, np.nan) for s in self.sensors}
        self.ref_data:  Dict[str, np.ndarray] = {s.name: np.full(n, np.nan) for s in self.sensors}
        self.dose_data: Dict[str, np.ndarray] = {s.name: np.full(n, np.nan) for s in self.sensors}
        self.cuml_data: Dict[str, np.ndarray] = {s.name: np.full(n, np.nan) for s in self.sensors}
        self.state: Dict[str, SensorState] = {
            s.name: SensorState(s, self.cfg.moving_avg_window) for s in self.sensors
        }

    def reset(self) -> None:
        """Wipe all data and restart per-sensor states."""
        self._alloc_arrays()

    def step(self, dose_rate: float, temperature_c: float, index: int) -> None:
        """Advance simulation by one time-step for all sensors."""
        cfg = self.cfg
        recharge_samples = max(1, int(cfg.recharge_time / cfg.dt))
        temp_delta = temperature_c - cfg.temp_ref_c
        ref_temp_shift = cfg.temp_coeff_hz_per_c * temp_delta

        for s in self.sensors:
            st = self.state[s.name]
            temp_scaled_shift = ref_temp_shift * s.temp_ref_slope

            # Reference channel (temperature-only response)
            ref_noise = np.random.normal(0, cfg.temp_noise_std)
            self.ref_data[s.name][index] = s.ref_base + ref_temp_shift + ref_noise

            # Carry-forward cumulative dose
            prev_cuml = self._prev_cuml(s.name, index)
            dose_increment = (st.last_dose if np.isfinite(st.last_dose) else 0.0) * cfg.dt

            # ── Recharge cycle ────────────────────────────────────────────────
            if st.recharge > 0:
                self.raw_data[s.name][index]  = np.nan
                self.dose_data[s.name][index] = st.last_dose
                self.cuml_data[s.name][index] = prev_cuml + dose_increment
                st.append_dose(np.nan)
                st.recharge -= 1
                if st.recharge == 0:
                    st.freq = cfg.max_freq - temp_scaled_shift
                    st.just_recharged = True
                continue

            if st.just_recharged:
                self.raw_data[s.name][index]  = cfg.max_freq
                st.just_recharged = False
                st.freq = cfg.max_freq - temp_scaled_shift
                self.dose_data[s.name][index] = st.last_dose
                self.cuml_data[s.name][index] = prev_cuml + dose_increment
                st.append_dose(np.nan)
                continue

            # ── Normal measurement ─────────────────────────────────────────────
            slope    = -dose_rate * cfg.sensitivity * s.sens_factor
            prev_true = st.freq
            new_true  = min(prev_true + slope * cfg.dt, prev_true)
            raw_freq  = new_true + temp_scaled_shift + np.random.normal(0, cfg.noise_std)

            if raw_freq <= cfg.min_freq:
                st.recharge = recharge_samples
                self.raw_data[s.name][index]  = np.nan
                self.dose_data[s.name][index] = st.last_dose
                self.cuml_data[s.name][index] = prev_cuml + dose_increment
                st.append_dose(np.nan)
                continue

            self.raw_data[s.name][index] = raw_freq
            st.freq = new_true

            dose_raw = -((new_true - prev_true) / cfg.dt) / (cfg.sensitivity * s.sens_factor)
            st.append_dose(dose_raw)
            dose_smoothed = st.smoothed_dose()
            if np.isfinite(dose_smoothed):
                st.last_dose = dose_smoothed
            self.dose_data[s.name][index] = st.last_dose
            self.cuml_data[s.name][index] = prev_cuml + (
                st.last_dose if np.isfinite(st.last_dose) else 0.0
            ) * cfg.dt

    def _prev_cuml(self, name: str, index: int) -> float:
        if index == 0:
            return 0.0
        v = self.cuml_data[name][index - 1]
        return float(v) if np.isfinite(v) else 0.0


# ══════════════════════════════════════════════════════════════════════════════
# DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════

_SENSOR_COLORS = ["#4FC3F7", "#AED581", "#FFB74D", "#F06292"]

# Theme palette
_BG     = "#0D1117"   # figure background
_PANEL  = "#161B22"   # axes / widget background
_GRID   = "#30363D"   # gridlines, spines, separators
_TEXT   = "#C9D1D9"   # body text
_ACCENT = "#1F6FEB"   # slider fill
_TRACK  = "#30363D"   # slider track
_BLUE   = "#58A6FF"   # section headers
_RED    = "#FF7B7B"   # reset button label

# Side-panel geometry (figure coordinates, figure is 18 × 10 inches)
_X  = 0.748   # left edge of all side-panel elements
_XC = 0.857   # centre  (for centred text)
_W  = 0.218   # full widget width
_SH = 0.022   # standard slider height
_BH = 0.028   # standard button height

# All y-positions are BOTTOM edge of the element unless marked (text)
_Y: Dict[str, float] = {
    # Fixed header
    "title"        : 0.965,   # text centre
    # TIME WINDOW section
    "tw_head"      : 0.934,   # text centre
    "tw_btn"       : 0.898,
    "tw_win_lbl"   : 0.882,   # text centre
    "tw_win"       : 0.857,
    # INPUT MODE section
    "im_head"      : 0.826,   # text centre
    "im_btn"       : 0.791,
    # Conditional section header
    "cond_head"    : 0.762,   # text centre
    # ── PROFILE sub-section ──
    "pr_radio"     : 0.568,   # bottom of radio axes (h=0.186)
    "pr_period_lbl": 0.551,
    "pr_period"    : 0.515,
    "pr_dscale_lbl": 0.499,
    "pr_dscale"    : 0.463,
    "pr_noise_lbl" : 0.447,
    "pr_noise"     : 0.411,
    # ── MANUAL sub-section ──
    "man_dose_lbl" : 0.734,
    "man_dose"     : 0.698,
    "man_temp_lbl" : 0.672,
    "man_temp"     : 0.636,
    # SIMULATION section
    "sim_head"     : 0.375,   # text
    "sim_spd_lbl"  : 0.357,
    "sim_spd"      : 0.321,
    "sim_reset"    : 0.260,
    # LIVE READINGS section
    "info_head"    : 0.218,
    "info_t"       : 0.197,
    "info_d"       : 0.174,
    "info_c"       : 0.151,
    "info_mode"    : 0.128,
}


class Dashboard:
    """Matplotlib dashboard for the floating-gate dosimeter digital twin."""

    def __init__(self, sim: DosimeterSimulator) -> None:
        self.sim = sim
        self._profile_mode: bool = False
        self._rolling_mode: bool = False
        self._active_profile: EnvironmentProfile = PROFILES[0]
        self.sim_time: float = 0.0
        self.current_index: int = 0
        self._last_temp: float = sim.cfg.temp_ref_c
        self._last_dose: float = sim.cfg.init_dose_rate
        self._build_figure()
        self._build_side_panel()

    # ── Figure / plot area ───────────────────────────────────────────────────

    def _build_figure(self) -> None:
        plt.style.use("dark_background")
        self.fig = plt.figure(figsize=(18, 10))
        self.fig.patch.set_facecolor(_BG)
        self.fig.suptitle(
            "Floating Gate Dosimeter  ·  Digital Twin",
            fontsize=13, fontweight="bold", color="#E6EDF3", y=0.985,
        )

        # Vertical separator bar between plots and panel
        ax_sep = self.fig.add_axes([0.730, 0.02, 0.003, 0.96])
        ax_sep.set_facecolor(_GRID); ax_sep.axis("off")

        gs = gridspec.GridSpec(
            2, 2, figure=self.fig,
            top=0.94, bottom=0.06, hspace=0.46, wspace=0.30,
            left=0.05, right=0.720,
        )
        self.ax_raw  = self.fig.add_subplot(gs[0, 0])
        self.ax_ref  = self.fig.add_subplot(gs[0, 1])
        self.ax_dose = self.fig.add_subplot(gs[1, 0])
        self.ax_cuml = self.fig.add_subplot(gs[1, 1])

        for ax, title, ylabel in [
            (self.ax_raw,  "Raw Frequency",                "Frequency (Hz)"),
            (self.ax_ref,  "Reference (Temperature-Only)", "Frequency (Hz)"),
            (self.ax_dose, "Dose Rate (smoothed)",         "Dose rate (Gy/s)"),
            (self.ax_cuml, "Cumulative Dose",              "Cumulative dose (Gy)"),
        ]:
            ax.set_facecolor(_PANEL)
            ax.set_title(title, fontsize=9, color=_TEXT, pad=4)
            ax.set_ylabel(ylabel, fontsize=8, color=_TEXT)
            ax.set_xlabel("Time (hours)", fontsize=8, color=_TEXT)
            ax.tick_params(colors=_TEXT, labelsize=7)
            for spine in ax.spines.values():
                spine.set_edgecolor(_GRID)
            ax.grid(True, color=_GRID, linewidth=0.5, alpha=0.8)

        self.lines_raw  : Dict[str, plt.Line2D] = {}
        self.lines_ref  : Dict[str, plt.Line2D] = {}
        self.lines_dose : Dict[str, plt.Line2D] = {}
        self.lines_cuml : Dict[str, plt.Line2D] = {}

        for i, s in enumerate(self.sim.sensors):
            color = _SENSOR_COLORS[i % len(_SENSOR_COLORS)]
            ks = dict(linestyle="none", marker=".", markersize=2, color=color, label=s.label)
            kl = dict(linewidth=1.0, color=color, label=s.label)
            self.lines_raw[s.name],  = self.ax_raw.plot([], [], **ks)
            self.lines_ref[s.name],  = self.ax_ref.plot([], [], **ks)
            self.lines_dose[s.name], = self.ax_dose.plot([], [], **kl)
            self.lines_cuml[s.name], = self.ax_cuml.plot([], [], **kl)

        lkw = dict(fontsize=7, framealpha=0.3, loc="upper right",
                   facecolor=_PANEL, labelcolor=_TEXT)
        for ax in (self.ax_raw, self.ax_ref, self.ax_dose, self.ax_cuml):
            ax.legend(**lkw)

    # ── Side-panel helpers ───────────────────────────────────────────────────

    def _ax(self, y_bottom: float, height: float) -> plt.Axes:
        return self.fig.add_axes([_X, y_bottom, _W, height], facecolor=_PANEL)

    def _text_c(self, y: float, text: str, color: str = _BLUE,
                size: float = 8.0, weight: str = "bold") -> plt.Text:
        """Centred text in the side panel (figure coordinates)."""
        return self.fig.text(_XC, y, text, ha="center", va="center",
                             fontsize=size, fontweight=weight, color=color,
                             transform=self.fig.transFigure)

    def _text_l(self, y: float, text: str, color: str = _TEXT,
                size: float = 7.5) -> plt.Text:
        """Left-aligned label in the side panel."""
        return self.fig.text(_X, y, text, ha="left", va="center",
                             fontsize=size, color=color,
                             transform=self.fig.transFigure)

    def _slider(self, ax: plt.Axes, vmin: float, vmax: float,
                valinit: float, valstep=None) -> Slider:
        kw: dict = dict(label="", valmin=vmin, valmax=vmax, valinit=valinit,
                        color=_ACCENT, track_color=_TRACK)
        if valstep is not None:
            kw["valstep"] = valstep
        sl = Slider(ax, **kw)
        sl.valtext.set_color("#4FC3F7"); sl.valtext.set_fontsize(7)
        return sl

    def _button(self, ax: plt.Axes, label: str,
                bg: str = "#21262D", hover: str = "#388BFD") -> Button:
        btn = Button(ax, label, color=bg, hovercolor=hover)
        btn.label.set_color(_TEXT); btn.label.set_fontsize(7.5)
        return btn

    # ── Build the full side panel ─────────────────────────────────────────────

    def _build_side_panel(self) -> None:
        Y = _Y

        # ── Title ────────────────────────────────────────────────────────────
        self._text_c(Y["title"], "CONTROL PANEL", color="#E6EDF3", size=9)

        # ── TIME WINDOW ──────────────────────────────────────────────────────
        self._text_c(Y["tw_head"], "── TIME WINDOW ──")

        self._ax_rolling = self._ax(Y["tw_btn"], _BH)
        self.btn_rolling = self._button(self._ax_rolling, "Mode: Full History")
        self.btn_rolling.on_clicked(self._toggle_rolling)

        self._txt_win_lbl = self._text_l(Y["tw_win_lbl"], "Window width (min):",
                                         color="#888", size=7)
        self._ax_win = self._ax(Y["tw_win"], _SH)
        self.sl_window = self._slider(self._ax_win, 1, 120, 30, valstep=1)
        # Window slider only relevant when scrolling; dim it initially
        self._ax_win.set_alpha(0.35)
        self._txt_win_lbl.set_alpha(0.35)

        # ── INPUT MODE ───────────────────────────────────────────────────────
        self._text_c(Y["im_head"], "── INPUT MODE ──")

        self._ax_mode = self._ax(Y["im_btn"], _BH)
        self.btn_mode = self._button(self._ax_mode, "Mode: Manual  ⊙")
        self.btn_mode.on_clicked(self._toggle_mode)

        # Conditional section header (text changes on mode toggle)
        self._txt_cond_head = self._text_c(Y["cond_head"], "── MANUAL CONTROLS ──")

        # ── PROFILE sub-section ───────────────────────────────────────────────
        radio_h   = 0.186
        radio_names = [p.name for p in PROFILES]

        self._ax_radio = self._ax(Y["pr_radio"], radio_h)
        self._radio = RadioButtons(self._ax_radio, radio_names, activecolor=_BLUE)
        for lbl in self._radio.labels:
            lbl.set_fontsize(7.5); lbl.set_color(_TEXT)
        self._radio.on_clicked(self._on_profile_select)

        self._txt_period_lbl  = self._text_l(Y["pr_period_lbl"],  "Period scale ×\u00A0\u00A0(0.25→ fast,  4→ slow):")
        self._ax_period  = self._ax(Y["pr_period"],  _SH)
        self.sl_period   = self._slider(self._ax_period, 0.25, 4.0, 1.0)

        self._txt_dscale_lbl  = self._text_l(Y["pr_dscale_lbl"], "Dose scale ×\u00A0\u00A0(amplify profile dose rate):")
        self._ax_dscale  = self._ax(Y["pr_dscale"],  _SH)
        self.sl_dscale   = self._slider(self._ax_dscale, 1, 10_000, 1_000)

        self._txt_noise_lbl   = self._text_l(Y["pr_noise_lbl"],  "Noise level\u00A0\u00A0(0 = clean,  2 = high):")
        self._ax_noise   = self._ax(Y["pr_noise"],   _SH)
        self.sl_noise    = self._slider(self._ax_noise, 0.0, 2.0, 0.5)

        self._profile_axes  = [self._ax_radio, self._ax_period,
                                self._ax_dscale, self._ax_noise]
        self._profile_texts = [self._txt_period_lbl, self._txt_dscale_lbl,
                                self._txt_noise_lbl]

        # ── MANUAL sub-section ────────────────────────────────────────────────
        self._txt_dose_lbl = self._text_l(Y["man_dose_lbl"], "Dose Rate (Gy/s):")
        self._ax_dose_sl   = self._ax(Y["man_dose"], _SH)
        self.sl_dose       = self._slider(self._ax_dose_sl, 0.0, 5e-3,
                                          self.sim.cfg.init_dose_rate, valstep=1e-6)

        self._txt_temp_lbl = self._text_l(Y["man_temp_lbl"], "Temperature (°C):")
        self._ax_temp_sl   = self._ax(Y["man_temp"], _SH)
        self.sl_temp       = self._slider(self._ax_temp_sl, -10.0, 60.0,
                                          self.sim.cfg.temp_ref_c, valstep=0.1)

        self._manual_axes  = [self._ax_dose_sl, self._ax_temp_sl]
        self._manual_texts = [self._txt_dose_lbl, self._txt_temp_lbl]

        # ── SIMULATION ───────────────────────────────────────────────────────
        self._text_c(Y["sim_head"], "── SIMULATION ──")
        self._text_l(Y["sim_spd_lbl"], "Speed multiplier (×):")
        self._ax_speed = self._ax(Y["sim_spd"], _SH)
        self.sl_speed  = self._slider(self._ax_speed, 0.0, 500.0,
                                       self.sim.cfg.sim_speed_init)

        ax_reset = self.fig.add_axes([_X + 0.03, Y["sim_reset"], _W - 0.06, _BH + 0.01],
                                     facecolor=_PANEL)
        self.btn_reset = Button(ax_reset, "RESET", color="#3D1A1A", hovercolor="#7A2525")
        self.btn_reset.label.set_color(_RED)
        self.btn_reset.label.set_fontsize(8)
        self.btn_reset.label.set_fontweight("bold")
        self.btn_reset.on_clicked(self._on_reset)

        # ── LIVE READINGS ─────────────────────────────────────────────────────
        self._text_c(Y["info_head"], "── LIVE READINGS ──")
        self._txt_info_t    = self._text_l(Y["info_t"],    "T:     —", color="#FFB74D")
        self._txt_info_d    = self._text_l(Y["info_d"],    "Ḋ:     —", color="#AED581")
        self._txt_info_c    = self._text_l(Y["info_c"],    "D:     —", color="#4FC3F7")
        self._txt_info_mode = self._text_l(Y["info_mode"], "Mode: Manual",
                                           color="#CE93D8", size=7)

        # Initialise visibility
        self._set_section_visible(profile=False)

    # ── Helper: toggle section visibility ────────────────────────────────────

    def _set_section_visible(self, profile: bool) -> None:
        for ax in self._profile_axes:
            ax.set_visible(profile)
        for txt in self._profile_texts:
            txt.set_visible(profile)
        for ax in self._manual_axes:
            ax.set_visible(not profile)
        for txt in self._manual_texts:
            txt.set_visible(not profile)

    # ── Callbacks ────────────────────────────────────────────────────────────

    def _toggle_rolling(self, _) -> None:
        self._rolling_mode = not self._rolling_mode
        if self._rolling_mode:
            self.btn_rolling.label.set_text("Mode: Scrolling  ↔")
            self._ax_win.set_alpha(1.0)
            self._txt_win_lbl.set_alpha(1.0)
        else:
            self.btn_rolling.label.set_text("Mode: Full History")
            self._ax_win.set_alpha(0.35)
            self._txt_win_lbl.set_alpha(0.35)
        self.fig.canvas.draw_idle()

    def _toggle_mode(self, _) -> None:
        self._profile_mode = not self._profile_mode
        if self._profile_mode:
            self.btn_mode.label.set_text("Mode: Profile  ◈")
            self._txt_cond_head.set_text(
                f"── {self._active_profile.name.upper()} ──"
            )
            self._set_section_visible(profile=True)
        else:
            self.btn_mode.label.set_text("Mode: Manual  ⊙")
            self._txt_cond_head.set_text("── MANUAL CONTROLS ──")
            # Sync manual sliders to last profile values so there is no jump
            self.sl_temp.set_val(np.clip(self._last_temp, -10, 60))
            self.sl_dose.set_val(np.clip(self._last_dose, 0, 5e-3))
            self._set_section_visible(profile=False)
        self.fig.canvas.draw_idle()

    def _on_profile_select(self, label: str) -> None:
        self._active_profile = PROFILE_MAP[label]
        self._txt_cond_head.set_text(f"── {label.upper()} ──")
        self.fig.canvas.draw_idle()

    def _on_reset(self, _) -> None:
        self.sim.reset()
        self.sim_time = 0.0
        self.current_index = 0
        for name in (s.name for s in self.sim.sensors):
            for store in (self.lines_raw, self.lines_ref,
                          self.lines_dose, self.lines_cuml):
                store[name].set_xdata([])
                store[name].set_ydata([])
        self.fig.canvas.draw_idle()

    # ── Rendering ────────────────────────────────────────────────────────────

    def _refresh(self, idx: int) -> None:
        if self._rolling_mode:
            win = max(1, int(self.sl_window.val * 60 / self.sim.cfg.dt))
            start = max(0, idx - win)
        else:
            start = 0

        x = self.sim.time[start:idx] / 3600.0
        for s in self.sim.sensors:
            n = s.name
            self.lines_raw[n].set_xdata(x)
            self.lines_raw[n].set_ydata(self.sim.raw_data[n][start:idx])
            self.lines_ref[n].set_xdata(x)
            self.lines_ref[n].set_ydata(self.sim.ref_data[n][start:idx])
            self.lines_dose[n].set_xdata(x)
            self.lines_dose[n].set_ydata(self.sim.dose_data[n][start:idx])
            self.lines_cuml[n].set_xdata(x)
            self.lines_cuml[n].set_ydata(self.sim.cuml_data[n][start:idx])

        for ax in (self.ax_raw, self.ax_ref, self.ax_dose, self.ax_cuml):
            ax.relim()
            ax.autoscale_view()

        # Update live-readings panel
        self._txt_info_t.set_text(f"T:     {self._last_temp:+.1f} °C")
        self._txt_info_d.set_text(f"Ḋ:     {self._last_dose:.3e} Gy/s")
        avg_cuml = np.nanmean([
            self.sim.cuml_data[s.name][idx - 1] if idx > 0 else 0.0
            for s in self.sim.sensors
        ])
        self._txt_info_c.set_text(f"D:     {avg_cuml:.3e} Gy")
        mode_str = (f"Profile: {self._active_profile.name}"
                    if self._profile_mode else "Mode: Manual")
        self._txt_info_mode.set_text(mode_str)

        self.fig.canvas.draw_idle()

    # ── Main loop ─────────────────────────────────────────────────────────────

    def run(self) -> None:
        plt.ion()
        cfg = self.sim.cfg

        while plt.fignum_exists(self.fig.number):
            speed = self.sl_speed.val

            if speed > 0:
                self.sim_time = min(self.sim_time + cfg.dt * speed, self.sim.time[-1])

            target = max(0, min(int(self.sim_time / cfg.dt), len(self.sim.time) - 1))

            # Advance simulation – compute conditions PER STEP for full accuracy
            ps    = self.sl_period.val  if self._profile_mode else 1.0
            nm    = self.sl_noise.val   if self._profile_mode else 0.0
            dscl  = self.sl_dscale.val  if self._profile_mode else 1.0

            while self.current_index <= target:
                t_s = self.sim.time[self.current_index]
                if self._profile_mode:
                    self._last_temp = self._active_profile.temperature(t_s, ps, nm)
                    self._last_dose = self._active_profile.dose_rate(t_s, ps, nm) * dscl
                else:
                    self._last_dose = self.sl_dose.val
                    self._last_temp = self.sl_temp.val
                self.sim.step(self._last_dose, self._last_temp, self.current_index)
                self.current_index += 1

            self._refresh(target + 1)
            plt.pause(0.01)

        plt.ioff()


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    cfg = SimConfig()
    sim = DosimeterSimulator(cfg, SENSOR_CONFIGS)
    Dashboard(sim).run()
