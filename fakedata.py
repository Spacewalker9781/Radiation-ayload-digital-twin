"""
Digital Twin – Floating Gate Dosimeter
=======================================
Controls
--------
  Temperature  Base + optional sinusoidal modulation (amp / period / noise)
  Dose Rate    Base + optional sinusoidal modulation (amp / period / noise)

  formula:
    T(t)   = base_T + amp_T * sin(2π t / period_T)  + N(0, σ_T)
    D(t)   = max(0, base_D + amp_D * sin(2π t / period_D))  ×  (1 + N(0, σ_D))
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button, Slider


# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class SimConfig:
    dt: float                  = 0.251
    t_total: float             = 6 * 3600
    noise_std: float           = 150          # Hz  – sensor measurement noise
    temp_noise_std: float      = 20           # Hz  – reference channel noise
    min_freq: float            = 50_000
    max_freq: float            = 90_000
    recharge_time: float       = 1.0
    moving_avg_window: int     = 100
    temp_coeff_hz_per_c: float = -475.0       # Hz / °C
    temp_ref_c: float          = 25.0


@dataclass(frozen=True)
class SensorConfig:
    name: str
    label: str
    location: str
    start_freq: float
    sensitivity: float          # Hz / Gy  (individual per sensor)
    ref_base: float
    temp_ref_slope: float


SENSOR_CONFIGS: List[SensorConfig] = [
    SensorConfig("S1", "S1 (outside)", "outside", 90_000,  70_000, 70_200, 1.626),
    SensorConfig("S2", "S2 (outside)", "outside", 85_000,  70_000, 69_800, 1.595),
    SensorConfig("S3", "S3 (inside)",  "inside",  90_000, 112_000, 70_500, 1.538),
    SensorConfig("S4", "S4 (inside)",  "inside",  85_000, 112_000, 69_500, 1.462),
]


# ══════════════════════════════════════════════════════════════════════════════
# SIMULATION ENGINE
# ══════════════════════════════════════════════════════════════════════════════

class SensorState:
    def __init__(self, cfg: SensorConfig, window_size: int) -> None:
        self.freq: float          = float(cfg.start_freq)
        self.recharge: int        = 0
        self.just_recharged: bool = False
        self.last_dose: float     = np.nan
        self.dose_window          = np.full(window_size, np.nan, dtype=float)
        self.dose_idx: int        = 0

    def append_dose(self, v: float) -> None:
        self.dose_window[self.dose_idx % len(self.dose_window)] = v
        self.dose_idx += 1

    def smoothed_dose(self) -> float:
        f = self.dose_window[np.isfinite(self.dose_window)]
        return float(np.mean(f)) if f.size else np.nan


class DosimeterSimulator:
    def __init__(self, cfg: SimConfig, sensors: List[SensorConfig]) -> None:
        self.cfg     = cfg
        self.sensors = sensors
        self.time    = np.arange(0, cfg.t_total, cfg.dt)
        # Mutable runtime parameters (overridden each frame by Dashboard)
        self.sensitivities: Dict[str, float] = {s.name: s.sensitivity for s in sensors}
        self.noise_std    = cfg.noise_std     # Hz – measurement noise
        self.see_enabled  = False
        self.see_rate_hr  = 2.0               # events / simulated hour
        self.see_mag_hz   = 1_000.0           # exponential scale (Hz)
        self.glitch_enabled = False
        self.glitch_rate    = 0.0             # probability per step (0–1)
        self._alloc()

    def _alloc(self) -> None:
        n = len(self.time)
        self.raw_data  = {s.name: np.full(n, np.nan) for s in self.sensors}
        self.ref_data  = {s.name: np.full(n, np.nan) for s in self.sensors}
        self.dose_data = {s.name: np.full(n, np.nan) for s in self.sensors}
        self.cuml_data = {s.name: np.full(n, np.nan) for s in self.sensors}
        self.state     = {s.name: SensorState(s, self.cfg.moving_avg_window)
                          for s in self.sensors}

    def reset(self) -> None:
        self._alloc()

    def step(self, dose_rate: float, temperature_c: float, index: int) -> None:
        cfg        = self.cfg
        recharge_n = max(1, int(cfg.recharge_time / cfg.dt))
        ref_shift  = cfg.temp_coeff_hz_per_c * (temperature_c - cfg.temp_ref_c)

        for s in self.sensors:
            st   = self.state[s.name]
            tss  = ref_shift * s.temp_ref_slope
            sens = self.sensitivities[s.name]

            ref_val = s.ref_base + ref_shift + np.random.normal(0, cfg.temp_noise_std)
            self.ref_data[s.name][index] = ref_val

            prev_c = self._prev_cuml(s.name, index)
            inc    = (st.last_dose if np.isfinite(st.last_dose) else 0.0) * cfg.dt

            if st.recharge > 0:
                self.raw_data[s.name][index]  = np.nan
                self.dose_data[s.name][index] = st.last_dose
                self.cuml_data[s.name][index] = prev_c + inc
                st.append_dose(np.nan)
                st.recharge -= 1
                if st.recharge == 0:
                    st.freq = cfg.max_freq - tss
                    st.just_recharged = True
                continue

            if st.just_recharged:
                self.raw_data[s.name][index]  = cfg.max_freq
                st.just_recharged = False
                st.freq = cfg.max_freq - tss
                self.dose_data[s.name][index] = st.last_dose
                self.cuml_data[s.name][index] = prev_c + inc
                st.append_dose(np.nan)
                continue

            # ── Single Event Effect ───────────────────────────────────────────
            if self.see_enabled and self.see_rate_hr > 0:
                if np.random.random() < self.see_rate_hr / 3600.0 * cfg.dt:
                    mag       = np.random.exponential(self.see_mag_hz)
                    direction = -1 if np.random.random() < 0.8 else 1
                    st.freq   = float(np.clip(st.freq + direction * mag,
                                              cfg.min_freq, cfg.max_freq * 1.1))

            # ── Normal measurement ────────────────────────────────────────────
            slope     = -dose_rate * sens
            prev_true = st.freq
            new_true  = min(prev_true + slope * cfg.dt, prev_true)
            raw_freq  = new_true + tss + np.random.normal(0, self.noise_std)

            if raw_freq <= cfg.min_freq:
                st.recharge = recharge_n
                self.raw_data[s.name][index]  = np.nan
                self.dose_data[s.name][index] = st.last_dose
                self.cuml_data[s.name][index] = prev_c + inc
                st.append_dose(np.nan)
                continue

            # ── Readout glitch: electronics reads reference channel ───────────
            if self.glitch_enabled and np.random.random() < self.glitch_rate:
                raw_freq = ref_val + np.random.normal(0, self.noise_std * 0.5)

            self.raw_data[s.name][index] = raw_freq
            st.freq = new_true
            dose_raw = -((new_true - prev_true) / cfg.dt) / sens
            st.append_dose(dose_raw)
            ds = st.smoothed_dose()
            if np.isfinite(ds):
                st.last_dose = ds
            self.dose_data[s.name][index] = st.last_dose
            self.cuml_data[s.name][index] = prev_c + (
                st.last_dose if np.isfinite(st.last_dose) else 0.0
            ) * cfg.dt

    def _prev_cuml(self, name: str, idx: int) -> float:
        if idx == 0:
            return 0.0
        v = self.cuml_data[name][idx - 1]
        return float(v) if np.isfinite(v) else 0.0


# ══════════════════════════════════════════════════════════════════════════════
# DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════

_SENSOR_COLORS = ["#4FC3F7", "#AED581", "#FFB74D", "#F06292"]

_BG    = "#0D1117"
_PANEL = "#161B22"
_GRID  = "#30363D"
_TEXT  = "#C9D1D9"
_BLUE  = "#58A6FF"
_DIM   = 0.30          # alpha when a control is inactive

# Side-panel geometry
_X  = 0.748            # left edge
_XC = 0.857            # centre
_W  = 0.218            # width
_SH = 0.022            # slider height
_BH = 0.028            # button height

# Y positions – bottom edge for axes/sliders/buttons, centre for text labels
_Y: Dict[str, float] = {
    "title"       : 0.962,

    # ── SIMULATION ───────────────────────────────────────
    "S_head"      : 0.940,
    "S_spd_lbl"   : 0.917,  "S_spd_sl"  : 0.894,
    "S_roll_btn"  : 0.856,
    "S_reset"     : 0.808,  # height = _BH + 0.010 = 0.038

    # ── TEMPERATURE ──────────────────────────────────────
    "T_head"      : 0.775,
    "T_mode_btn"  : 0.743,
    "T_base_lbl"  : 0.719,  "T_base_sl" : 0.696,
    "T_amp_lbl"   : 0.673,  "T_amp_sl"  : 0.650,
    "T_per_lbl"   : 0.627,  "T_per_sl"  : 0.604,
    "T_nse_lbl"   : 0.581,  "T_nse_sl"  : 0.558,

    # ── DOSE RATE ─────────────────────────────────────────
    "D_head"      : 0.532,
    "D_mode_btn"  : 0.500,
    "D_base_lbl"  : 0.476,  "D_base_sl" : 0.453,
    "D_amp_lbl"   : 0.430,  "D_amp_sl"  : 0.407,
    "D_per_lbl"   : 0.384,  "D_per_sl"  : 0.361,
    "D_nse_lbl"   : 0.338,  "D_nse_sl"  : 0.315,

    # ── SENSOR PARAMS ─────────────────────────────────────
    "P_head"      : 0.291,
    "P_sel"       : 0.264,  # bottom of 4 selector buttons
    "P_sens_lbl"  : 0.238,  "P_sens_sl" : 0.215,
    "P_noise_lbl" : 0.190,  "P_noise_sl": 0.167,

    # ── ARTIFACTS ─────────────────────────────────────────
    "A_head"      : 0.143,
    "A_see_btn"   : 0.112,
    "A_seer_sl"   : 0.082,  # SEE rate – label shown in button / valtext
    "A_rdout_btn" : 0.050,
    "A_sev_sl"    : 0.020,  # Readout severity – no label
}


class Dashboard:

    def __init__(self, sim: DosimeterSimulator, speed_init: float = 50.0) -> None:
        self.sim           = sim
        self.speed_init    = speed_init
        self.sim_time      = 0.0
        self.current_index = 0
        self._rolling      = False
        self._T_sinus      = False
        self._D_sinus      = False
        self._SEE_on       = False
        self._glitch_on    = False
        self._sel_idx      = 0                          # selected sensor index
        self._sens_vals    = {s.name: s.sensitivity     # per-sensor live values
                              for s in sim.sensors}
        self._last_T       = sim.cfg.temp_ref_c
        self._last_D       = 1e-5
        self.temp_hist     = np.full(len(sim.time), np.nan)

        self._build_plots()
        self._build_panel()

    # ── Plots ─────────────────────────────────────────────────────────────────

    def _build_plots(self) -> None:
        plt.style.use("dark_background")
        self.fig = plt.figure(figsize=(18, 10))
        self.fig.patch.set_facecolor(_BG)
        self.fig.suptitle(
            "Floating Gate Dosimeter  ·  Digital Twin",
            fontsize=13, fontweight="bold", color="#E6EDF3", y=0.986,
        )

        sep = self.fig.add_axes([0.730, 0.02, 0.002, 0.96])
        sep.set_facecolor(_GRID); sep.axis("off")

        gs = gridspec.GridSpec(
            3, 2, figure=self.fig,
            top=0.94, bottom=0.06, hspace=0.52, wspace=0.30,
            left=0.05, right=0.718,
            height_ratios=[2, 2, 1],
        )
        # Row 0: inputs / temperature-derived
        self.ax_temp = self.fig.add_subplot(gs[0, 0])   # input temperature
        self.ax_ref  = self.fig.add_subplot(gs[0, 1])   # reference channel
        # Row 1: sensor outputs
        self.ax_raw  = self.fig.add_subplot(gs[1, 0])   # raw oscillator
        self.ax_dose = self.fig.add_subplot(gs[1, 1])   # dose rate
        # Row 2: integrated result
        self.ax_cuml = self.fig.add_subplot(gs[2, :])   # cumulative dose

        for ax, title, ylabel in [
            (self.ax_temp, "Input Temperature",            "Temperature (°C)"),
            (self.ax_ref,  "Reference (Temperature-Only)", "Frequency (Hz)"),
            (self.ax_raw,  "Raw Frequency",                "Frequency (Hz)"),
            (self.ax_dose, "Dose Rate (smoothed)",         "Dose rate (Gy/s)"),
            (self.ax_cuml, "Cumulative Dose",              "Cumulative dose (Gy)"),
        ]:
            ax.set_facecolor(_PANEL)
            ax.set_title(title, fontsize=9, color=_TEXT, pad=4)
            ax.set_ylabel(ylabel, fontsize=8, color=_TEXT)
            ax.set_xlabel("Time (hours)", fontsize=8, color=_TEXT)
            ax.tick_params(colors=_TEXT, labelsize=7)
            for sp in ax.spines.values():
                sp.set_edgecolor(_GRID)
            ax.grid(True, color=_GRID, linewidth=0.5, alpha=0.8)

        self.lines_raw  : Dict[str, plt.Line2D] = {}
        self.lines_ref  : Dict[str, plt.Line2D] = {}
        self.lines_dose : Dict[str, plt.Line2D] = {}
        self.lines_cuml : Dict[str, plt.Line2D] = {}

        for i, s in enumerate(self.sim.sensors):
            c  = _SENSOR_COLORS[i % len(_SENSOR_COLORS)]
            ks = dict(linestyle="none", marker=".", markersize=2, color=c, label=s.label)
            kl = dict(linewidth=1.0, color=c, label=s.label)
            self.lines_raw[s.name],  = self.ax_raw.plot([], [], **ks)
            self.lines_ref[s.name],  = self.ax_ref.plot([], [], **ks)
            self.lines_dose[s.name], = self.ax_dose.plot([], [], **kl)
            self.lines_cuml[s.name], = self.ax_cuml.plot([], [], **kl)

        self.line_temp, = self.ax_temp.plot([], [], linewidth=1.2,
                                            color="#FFB74D", label="T input")

        # Live readings annotation – upper-left of temperature subplot
        self._live_ann = self.ax_temp.text(
            0.01, 0.97, "",
            transform=self.ax_temp.transAxes,
            ha="left", va="top", fontsize=7.5,
            color=_TEXT, linespacing=1.7,
            bbox=dict(facecolor=_PANEL, alpha=0.75,
                      edgecolor=_GRID, boxstyle="round,pad=0.35"),
        )

        lkw = dict(fontsize=7, framealpha=0.25, loc="upper right",
                   facecolor=_PANEL, labelcolor=_TEXT)
        for ax in (self.ax_temp, self.ax_ref, self.ax_raw, self.ax_dose, self.ax_cuml):
            ax.legend(**lkw)

    # ── Panel helpers ──────────────────────────────────────────────────────────

    def _ax(self, y: float, h: float) -> plt.Axes:
        return self.fig.add_axes([_X, y, _W, h], facecolor=_PANEL)

    def _txt_c(self, y: float, s: str, color: str = _BLUE,
               size: float = 8.0, w: str = "bold") -> plt.Text:
        return self.fig.text(_XC, y, s, ha="center", va="center",
                             fontsize=size, fontweight=w, color=color,
                             transform=self.fig.transFigure)

    def _txt_l(self, y: float, s: str, color: str = _TEXT,
               size: float = 7.5) -> plt.Text:
        return self.fig.text(_X, y, s, ha="left", va="center",
                             fontsize=size, color=color,
                             transform=self.fig.transFigure)

    def _slider(self, ax: plt.Axes, lo: float, hi: float,
                init: float, step=None) -> Slider:
        kw: dict = dict(label="", valmin=lo, valmax=hi, valinit=init,
                        color="#1F6FEB", track_color=_GRID)
        if step is not None:
            kw["valstep"] = step
        sl = Slider(ax, **kw)
        sl.valtext.set_color("#4FC3F7"); sl.valtext.set_fontsize(7)
        return sl

    def _btn(self, ax: plt.Axes, label: str,
             bg: str = "#21262D", hover: str = "#388BFD") -> Button:
        b = Button(ax, label, color=bg, hovercolor=hover)
        b.label.set_color(_TEXT); b.label.set_fontsize(7.5)
        return b

    def _set_row_visible(self, ax: plt.Axes, txt: plt.Text, visible: bool) -> None:
        ax.set_alpha(1.0 if visible else _DIM)
        txt.set_alpha(1.0 if visible else _DIM)

    def _set_rows_visible(self, rows, active: bool) -> None:
        for ax, txt in rows:
            self._set_row_visible(ax, txt, active)

    # ── Build side panel ──────────────────────────────────────────────────────

    def _build_panel(self) -> None:
        Y = _Y
        self._txt_c(Y["title"], "CONTROL PANEL", color="#E6EDF3", size=9)

        # ── SIMULATION ───────────────────────────────────────────────────────
        self._txt_c(Y["S_head"], "── SIMULATION ──")

        self._txt_c(Y["S_spd_lbl"], "Speed  (×)", color=_TEXT, size=7.5, w="normal")
        self._ax_spd = self._ax(Y["S_spd_sl"], _SH)
        self.sl_spd  = self._slider(self._ax_spd, 0.0, 500.0, self.speed_init)

        self._ax_roll = self._ax(Y["S_roll_btn"], _BH)
        self.btn_roll = self._btn(self._ax_roll, "View: Full History")
        self.btn_roll.on_clicked(self._toggle_roll)

        ax_rst = self.fig.add_axes(
            [_X + 0.035, Y["S_reset"], _W - 0.070, _BH + 0.010], facecolor=_PANEL)
        self.btn_reset = Button(ax_rst, "RESET", color="#3D1A1A", hovercolor="#7A2525")
        self.btn_reset.label.set_color("#FF7B7B")
        self.btn_reset.label.set_fontsize(8)
        self.btn_reset.label.set_fontweight("bold")
        self.btn_reset.on_clicked(self._on_reset)

        # ── TEMPERATURE ──────────────────────────────────────────────────────
        self._txt_c(Y["T_head"], "── TEMPERATURE ──")

        self._ax_T_btn = self._ax(Y["T_mode_btn"], _BH)
        self.btn_T = self._btn(self._ax_T_btn, "Constant  (Amplitude = 0)")
        self.btn_T.on_clicked(self._toggle_T)

        self._txt_T_base = self._txt_l(Y["T_base_lbl"], "Base (°C):")
        self._ax_T_base  = self._ax(Y["T_base_sl"], _SH)
        self.sl_T_base   = self._slider(self._ax_T_base, -50.0, 120.0, 25.0, step=0.5)

        self._txt_T_amp  = self._txt_l(Y["T_amp_lbl"], "Amplitude (°C):")
        self._ax_T_amp   = self._ax(Y["T_amp_sl"], _SH)
        self.sl_T_amp    = self._slider(self._ax_T_amp, 0.0, 100.0, 0.0, step=0.5)

        self._txt_T_per  = self._txt_l(Y["T_per_lbl"], "Period (min):")
        self._ax_T_per   = self._ax(Y["T_per_sl"], _SH)
        self.sl_T_per    = self._slider(self._ax_T_per, 1.0, 120.0, 30.0, step=1.0)

        self._txt_T_nse  = self._txt_l(Y["T_nse_lbl"], "Noise σ (°C):")
        self._ax_T_nse   = self._ax(Y["T_nse_sl"], _SH)
        self.sl_T_nse    = self._slider(self._ax_T_nse, 0.0, 20.0, 0.0, step=0.5)

        self._T_sinus_rows = [(self._ax_T_amp, self._txt_T_amp),
                              (self._ax_T_per, self._txt_T_per)]
        self._set_rows_visible(self._T_sinus_rows, active=False)

        # ── DOSE RATE ────────────────────────────────────────────────────────
        self._txt_c(Y["D_head"], "── DOSE RATE ──")

        self._ax_D_btn = self._ax(Y["D_mode_btn"], _BH)
        self.btn_D = self._btn(self._ax_D_btn, "Constant  (Amplitude = 0)")
        self.btn_D.on_clicked(self._toggle_D)

        self._txt_D_base = self._txt_l(Y["D_base_lbl"], "Base (Gy/s):")
        self._ax_D_base  = self._ax(Y["D_base_sl"], _SH)
        self.sl_D_base   = self._slider(self._ax_D_base, 0.0, 1e-3, 1e-5, step=1e-7)

        self._txt_D_amp  = self._txt_l(Y["D_amp_lbl"], "Amplitude (Gy/s):")
        self._ax_D_amp   = self._ax(Y["D_amp_sl"], _SH)
        self.sl_D_amp    = self._slider(self._ax_D_amp, 0.0, 1e-3, 0.0, step=1e-7)

        self._txt_D_per  = self._txt_l(Y["D_per_lbl"], "Period (min):")
        self._ax_D_per   = self._ax(Y["D_per_sl"], _SH)
        self.sl_D_per    = self._slider(self._ax_D_per, 1.0, 120.0, 30.0, step=1.0)

        self._txt_D_nse  = self._txt_l(Y["D_nse_lbl"], "Noise σ (fraction):")
        self._ax_D_nse   = self._ax(Y["D_nse_sl"], _SH)
        self.sl_D_nse    = self._slider(self._ax_D_nse, 0.0, 1.0, 0.0, step=0.01)

        self._D_sinus_rows = [(self._ax_D_amp, self._txt_D_amp),
                              (self._ax_D_per, self._txt_D_per)]
        self._set_rows_visible(self._D_sinus_rows, active=False)

        # ── SENSOR PARAMS ────────────────────────────────────────────────────
        self._txt_c(Y["P_head"], "── SENSOR PARAMS ──")

        # Four sensor selector buttons in a single row
        btn_w = _W / 4
        self._sel_axes: List[plt.Axes]  = []
        self._sel_btns: List[Button]    = []
        for i, s in enumerate(self.sim.sensors):
            ax_s = self.fig.add_axes(
                [_X + i * btn_w, Y["P_sel"], btn_w, _BH * 0.85], facecolor=_PANEL)
            bg  = "#1F6FEB" if i == 0 else "#21262D"
            btn = Button(ax_s, s.name, color=bg, hovercolor="#388BFD")
            btn.label.set_color(_TEXT); btn.label.set_fontsize(7.5)
            idx = i   # capture for closure
            btn.on_clicked(lambda _, j=idx: self._on_sel_sensor(j))
            self._sel_axes.append(ax_s)
            self._sel_btns.append(btn)

        self._txt_l(Y["P_sens_lbl"], "Sensitivity (Hz/Gy):")
        self._ax_P_sens = self._ax(Y["P_sens_sl"], _SH)
        self.sl_P_sens  = self._slider(self._ax_P_sens, 10_000, 200_000,
                                       self.sim.sensors[0].sensitivity, step=1_000)
        self.sl_P_sens.on_changed(self._on_sens_changed)

        self._txt_l(Y["P_noise_lbl"], "Meas. noise σ (Hz):")
        self._ax_P_noise = self._ax(Y["P_noise_sl"], _SH)
        self.sl_P_noise  = self._slider(self._ax_P_noise, 0, 600,
                                         self.sim.cfg.noise_std, step=10)

        # ── ARTIFACTS ────────────────────────────────────────────────────────
        self._txt_c(Y["A_head"], "── ARTIFACTS ──")

        self._ax_A_see = self._ax(Y["A_see_btn"], _BH)
        self.btn_A_see = self._btn(self._ax_A_see, "SEE Events:  OFF")
        self.btn_A_see.on_clicked(self._toggle_SEE)

        # SEE rate slider (no label – button + valtext are self-explanatory)
        self._ax_A_seer = self._ax(Y["A_seer_sl"], _SH)
        self.sl_A_seer  = self._slider(self._ax_A_seer, 0.0, 20.0, 2.0, step=0.5)
        self._ax_A_seer.set_alpha(_DIM)

        self._ax_A_rdout = self._ax(Y["A_rdout_btn"], _BH)
        self.btn_A_rdout = self._btn(self._ax_A_rdout, "Readout Errors:  OFF")
        self.btn_A_rdout.on_clicked(self._toggle_glitch)

        # Readout severity slider (no label)
        self._ax_A_sev = self._ax(Y["A_sev_sl"], _SH)
        self.sl_A_sev  = self._slider(self._ax_A_sev, 0.0, 1.0, 0.05, step=0.01)
        self._ax_A_sev.set_alpha(_DIM)

    # ── Toggle helpers ────────────────────────────────────────────────────────

    def _toggle_T(self, _) -> None:
        self._T_sinus = not self._T_sinus
        active = self._T_sinus
        self.btn_T.label.set_text("Sinusoidal  ∿" if active else "Constant  (Amplitude = 0)")
        self._set_rows_visible(self._T_sinus_rows, active)
        self.fig.canvas.draw_idle()

    def _toggle_D(self, _) -> None:
        self._D_sinus = not self._D_sinus
        active = self._D_sinus
        self.btn_D.label.set_text("Sinusoidal  ∿" if active else "Constant  (Amplitude = 0)")
        self._set_rows_visible(self._D_sinus_rows, active)
        self.fig.canvas.draw_idle()

    def _toggle_roll(self, _) -> None:
        self._rolling = not self._rolling
        self.btn_roll.label.set_text(
            "View: Scrolling  ↔  (30 min)" if self._rolling else "View: Full History")
        self.fig.canvas.draw_idle()

    def _toggle_SEE(self, _) -> None:
        self._SEE_on = not self._SEE_on
        self.btn_A_see.label.set_text(
            "SEE Events:  ON  ⚡" if self._SEE_on else "SEE Events:  OFF")
        self._ax_A_seer.set_alpha(1.0 if self._SEE_on else _DIM)
        self.fig.canvas.draw_idle()

    def _toggle_glitch(self, _) -> None:
        self._glitch_on = not self._glitch_on
        self.btn_A_rdout.label.set_text(
            "Readout Errors:  ON  ✗" if self._glitch_on else "Readout Errors:  OFF")
        self._ax_A_sev.set_alpha(1.0 if self._glitch_on else _DIM)
        self.fig.canvas.draw_idle()

    def _on_sel_sensor(self, idx: int) -> None:
        self._sel_idx = idx
        # Update slider to show this sensor's current sensitivity
        self.sl_P_sens.set_val(self._sens_vals[self.sim.sensors[idx].name])
        # Highlight selected button
        for i, ax_s in enumerate(self._sel_axes):
            ax_s.set_facecolor("#1F6FEB" if i == idx else "#21262D")
        self.fig.canvas.draw_idle()

    def _on_sens_changed(self, val: float) -> None:
        name = self.sim.sensors[self._sel_idx].name
        self._sens_vals[name] = val

    def _on_reset(self, _) -> None:
        self.sim.reset()
        self.sim_time      = 0.0
        self.current_index = 0
        self.temp_hist[:]  = np.nan
        self.line_temp.set_xdata([])
        self.line_temp.set_ydata([])
        for name in (s.name for s in self.sim.sensors):
            for store in (self.lines_raw, self.lines_ref,
                          self.lines_dose, self.lines_cuml):
                store[name].set_xdata([])
                store[name].set_ydata([])
        self.fig.canvas.draw_idle()

    # ── Signal readers ────────────────────────────────────────────────────────

    def _read_temperature(self, t: float) -> float:
        amp   = self.sl_T_amp.val if self._T_sinus else 0.0
        per   = max(self.sl_T_per.val, 0.1)
        trend = self.sl_T_base.val + amp * np.sin(2 * np.pi * t / (per * 60.0))
        return trend + np.random.normal(0, self.sl_T_nse.val)

    def _read_dose(self, t: float) -> float:
        amp   = self.sl_D_amp.val if self._D_sinus else 0.0
        per   = max(self.sl_D_per.val, 0.1)
        nse   = self.sl_D_nse.val
        trend = max(0.0, self.sl_D_base.val + amp * np.sin(2 * np.pi * t / (per * 60.0)))
        if nse > 0:
            trend *= max(0.0, 1.0 + np.random.normal(0, nse))
        return trend

    # ── Render ────────────────────────────────────────────────────────────────

    def _refresh(self, idx: int) -> None:
        if self._rolling:
            win   = max(1, int(30 * 60 / self.sim.cfg.dt))   # fixed 30-min window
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

        self.line_temp.set_xdata(x)
        self.line_temp.set_ydata(self.temp_hist[start:idx])

        for ax in (self.ax_temp, self.ax_ref, self.ax_raw, self.ax_dose, self.ax_cuml):
            ax.relim(); ax.autoscale_view()

        # Live readings annotation
        avg = np.nanmean([
            self.sim.cuml_data[s.name][idx - 1] if idx > 0 else 0.0
            for s in self.sim.sensors
        ])
        flags = ""
        if self._SEE_on:    flags += "  SEE"
        if self._glitch_on: flags += "  GLITCH"
        self._live_ann.set_text(
            f"T :  {self._last_T:+.1f} °C\n"
            f"Ḋ :  {self._last_D:.3e} Gy/s\n"
            f"D :  {avg:.3e} Gy\n"
            f"t  :  {self.sim_time / 3600:.2f} h{flags}"
        )

        self.fig.canvas.draw_idle()

    # ── Main loop ─────────────────────────────────────────────────────────────

    def run(self) -> None:
        plt.ion()
        cfg = self.sim.cfg

        while plt.fignum_exists(self.fig.number):
            # Push runtime parameters into simulator each frame
            for name, val in self._sens_vals.items():
                self.sim.sensitivities[name] = val
            self.sim.noise_std      = self.sl_P_noise.val
            self.sim.see_enabled    = self._SEE_on
            self.sim.see_rate_hr    = self.sl_A_seer.val
            self.sim.glitch_enabled = self._glitch_on
            self.sim.glitch_rate    = self.sl_A_sev.val

            speed = self.sl_spd.val
            if speed > 0:
                self.sim_time = min(
                    self.sim_time + cfg.dt * speed, self.sim.time[-1]
                )

            target = max(0, min(
                int(self.sim_time / cfg.dt), len(self.sim.time) - 1
            ))

            while self.current_index <= target:
                t_s = self.sim.time[self.current_index]
                self._last_T = self._read_temperature(t_s)
                self._last_D = self._read_dose(t_s)
                self.temp_hist[self.current_index] = self._last_T
                self.sim.step(self._last_D, self._last_T, self.current_index)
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
