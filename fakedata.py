"""Digital Twin - Floating Gate Dosimeter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button, RadioButtons, Slider


@dataclass(frozen=True)
class SimConfig:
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


@dataclass(frozen=True)
class SensorConfig:
    name: str
    label: str
    location: str
    start_freq: float
    radiation_sensitivity: float
    temperature_sensitivity: float
    ref_base: float


@dataclass
class DashboardState:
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
    label: plt.Text
    axis: plt.Axes
    slider: Slider


SENSOR_CONFIGS: List[SensorConfig] = [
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


class SensorState:
    def __init__(self, cfg: SensorConfig, window_size: int) -> None:
        self.freq = float(cfg.start_freq)
        self.recharge_steps = 0
        self.just_recharged = False
        self.last_dose = np.nan
        self.window = np.full(window_size, np.nan, dtype=float)
        self.window_idx = 0

    def append_dose(self, value: float) -> None:
        self.window[self.window_idx % len(self.window)] = value
        self.window_idx += 1

    def smoothed_dose(self) -> float:
        finite = self.window[np.isfinite(self.window)]
        return float(np.mean(finite)) if finite.size else np.nan


class ProfileEngine:
    @staticmethod
    def _triangle(phase: float, duty: float) -> float:
        duty = float(np.clip(duty, 0.05, 0.95))
        p = phase % 1.0
        if p < duty:
            return -1.0 + 2.0 * p / duty
        return 1.0 - 2.0 * (p - duty) / (1.0 - duty)

    @classmethod
    def evaluate(cls, mode: str, t_sec: float, p: Dict[str, float]) -> float:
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


class DosimeterSimulator:
    def __init__(self, cfg: SimConfig, sensors: List[SensorConfig]) -> None:
        self.cfg = cfg
        self.sensors = sensors
        self.time = np.arange(0.0, cfg.t_total, cfg.dt)

        self.radiation_sens: Dict[str, float] = {s.name: s.radiation_sensitivity for s in sensors}
        self.temperature_sens: Dict[str, float] = {s.name: s.temperature_sensitivity for s in sensors}

        self.noise_std = cfg.noise_std
        self.see_enabled = False
        self.see_rate_hr = 2.0
        self.see_mag_hz = 1000.0
        self.readout_enabled = False
        self.readout_prob = 0.0

        self._allocate()

    def _allocate(self) -> None:
        n = len(self.time)
        self.raw_data = {s.name: np.full(n, np.nan) for s in self.sensors}
        self.ref_data = {s.name: np.full(n, np.nan) for s in self.sensors}
        self.dose_data = {s.name: np.full(n, np.nan) for s in self.sensors}
        self.cuml_data = {s.name: np.full(n, np.nan) for s in self.sensors}
        self.state = {s.name: SensorState(s, self.cfg.moving_avg_window) for s in self.sensors}

    def reset(self) -> None:
        self._allocate()

    def _prev_cuml(self, name: str, idx: int) -> float:
        if idx == 0:
            return 0.0
        prev = self.cuml_data[name][idx - 1]
        return float(prev) if np.isfinite(prev) else 0.0

    def step(self, dose_rate_gy_s: float, temperature_c: float, index: int) -> None:
        cfg = self.cfg
        recharge_n = max(1, int(cfg.recharge_time / cfg.dt))
        ref_shift = cfg.temp_coeff_hz_per_c * (temperature_c - cfg.temp_ref_c)

        for sensor in self.sensors:
            st = self.state[sensor.name]
            rad_sens = max(1.0, self.radiation_sens[sensor.name])
            temp_sens = self.temperature_sens[sensor.name]

            temp_shift = ref_shift * temp_sens
            ref_value = sensor.ref_base + ref_shift + np.random.normal(0.0, cfg.temp_noise_std)
            self.ref_data[sensor.name][index] = ref_value

            prev_c = self._prev_cuml(sensor.name, index)
            inc = (st.last_dose if np.isfinite(st.last_dose) else 0.0) * cfg.dt

            if st.recharge_steps > 0:
                self.raw_data[sensor.name][index] = np.nan
                self.dose_data[sensor.name][index] = st.last_dose
                self.cuml_data[sensor.name][index] = prev_c + inc
                st.append_dose(np.nan)
                st.recharge_steps -= 1
                if st.recharge_steps == 0:
                    st.freq = cfg.max_freq - temp_shift
                    st.just_recharged = True
                continue

            if st.just_recharged:
                self.raw_data[sensor.name][index] = cfg.max_freq
                self.dose_data[sensor.name][index] = st.last_dose
                self.cuml_data[sensor.name][index] = prev_c + inc
                st.append_dose(np.nan)
                st.just_recharged = False
                st.freq = cfg.max_freq - temp_shift
                continue

            if self.see_enabled and self.see_rate_hr > 0.0:
                if np.random.random() < self.see_rate_hr / 3600.0 * cfg.dt:
                    mag = np.random.exponential(self.see_mag_hz)
                    direction = -1.0 if np.random.random() < 0.8 else 1.0
                    st.freq = float(np.clip(st.freq + direction * mag, cfg.min_freq, cfg.max_freq * 1.1))

            prev_true = st.freq
            new_true = min(prev_true - dose_rate_gy_s * rad_sens * cfg.dt, prev_true)
            raw_freq = new_true + temp_shift + np.random.normal(0.0, self.noise_std)

            if raw_freq <= cfg.min_freq:
                st.recharge_steps = recharge_n
                self.raw_data[sensor.name][index] = np.nan
                self.dose_data[sensor.name][index] = st.last_dose
                self.cuml_data[sensor.name][index] = prev_c + inc
                st.append_dose(np.nan)
                continue

            if self.readout_enabled and np.random.random() < self.readout_prob:
                raw_freq = ref_value + np.random.normal(0.0, self.noise_std * 0.3)

            self.raw_data[sensor.name][index] = raw_freq
            st.freq = new_true

            dose_raw = -((new_true - prev_true) / cfg.dt) / rad_sens
            st.append_dose(dose_raw)
            smoothed = st.smoothed_dose()
            if np.isfinite(smoothed):
                st.last_dose = smoothed

            self.dose_data[sensor.name][index] = st.last_dose
            self.cuml_data[sensor.name][index] = prev_c + (
                st.last_dose if np.isfinite(st.last_dose) else 0.0
            ) * cfg.dt


class Dashboard:
    def __init__(self, sim: DosimeterSimulator) -> None:
        self.sim = sim
        self.state = DashboardState()
        self.profile = ProfileEngine()

        self.sim_time = 0.0
        self.current_idx = 0
        self.last_temp = sim.cfg.temp_ref_c
        self.last_dose = 1e-5

        self.temp_hist = np.full(len(sim.time), np.nan)
        self.dose_input_hist = np.full(len(sim.time), np.nan)

        self.graph_axes: List[plt.Axes] = []
        self.graph_texts: List[plt.Text] = []
        self.settings_axes: List[plt.Axes] = []
        self.settings_texts: List[plt.Text] = []

        self.lines_ref: Dict[str, plt.Line2D] = {}
        self.lines_raw: Dict[str, plt.Line2D] = {}
        self.lines_dose: Dict[str, plt.Line2D] = {}
        self.line_temp: plt.Line2D | None = None

        self.rad_sliders: Dict[str, Slider] = {}
        self.temp_gain_sliders: Dict[str, Slider] = {}
        self.temp_rows: Dict[str, SliderRow] = {}
        self.dose_rows: Dict[str, SliderRow] = {}

        self._build_figure()
        self._build_sidebar()
        self._build_graph_panel()
        self._build_settings_panel()
        self._apply_palette(self.state.palette)
        self._show_panel("graph")

    def _build_figure(self) -> None:
        plt.style.use("dark_background")
        self.fig = plt.figure(figsize=(19, 10))
        self.fig.patch.set_facecolor(BG)
        self.fig.text(
            0.985,
            0.985,
            "Floating Gate Dosimeter · Digital Twin",
            ha="right",
            va="top",
            fontsize=13,
            fontweight="bold",
            color="#E6EDF3",
        )

    def _panel_style(self, ax: plt.Axes, grid: bool = False) -> None:
        ax.set_facecolor(PANEL)
        for s in ax.spines.values():
            s.set_edgecolor(GRID)
        ax.tick_params(colors=TEXT, labelsize=7)
        if grid:
            ax.grid(True, color=GRID, linewidth=0.5, alpha=0.8)

    def _register_graph_axis(self, ax: plt.Axes) -> plt.Axes:
        self.graph_axes.append(ax)
        return ax

    def _register_settings_axis(self, ax: plt.Axes) -> plt.Axes:
        self.settings_axes.append(ax)
        return ax

    def _register_settings_text(self, text: plt.Text) -> plt.Text:
        self.settings_texts.append(text)
        return text

    def _slider(self, ax: plt.Axes, lo: float, hi: float, init: float, step: float | None = None) -> Slider:
        kwargs = {
            "label": "",
            "valmin": lo,
            "valmax": hi,
            "valinit": init,
            "color": "#1F6FEB",
            "track_color": GRID,
        }
        if step is not None:
            kwargs["valstep"] = step
        sl = Slider(ax, **kwargs)
        sl.valtext.set_color("#7EE787")
        sl.valtext.set_fontsize(7)
        return sl

    def _button(self, ax: plt.Axes, label: str, bg: str = "#21262D") -> Button:
        b = Button(ax, label, color=bg, hovercolor="#388BFD")
        b.label.set_color(TEXT)
        b.label.set_fontsize(7.5)
        return b

    def _configure_radio(self, rb: RadioButtons) -> None:
        for label in rb.labels:
            label.set_color(TEXT)
            label.set_fontsize(7)
        if hasattr(rb, "circles"):
            for c in rb.circles:
                c.set_facecolor(PANEL)
                c.set_edgecolor(TEXT)

    def _settings_heading(self, x: float, y: float, text: str) -> None:
        t = self.fig.text(
            x,
            y,
            text,
            transform=self.fig.transFigure,
            ha="left",
            va="center",
            fontsize=9,
            fontweight="bold",
            color=BLUE,
        )
        self._register_settings_text(t)

    def _settings_label(self, x: float, y: float, text: str, size: float = 7.2) -> plt.Text:
        t = self.fig.text(
            x,
            y,
            text,
            transform=self.fig.transFigure,
            ha="left",
            va="center",
            fontsize=size,
            color=TEXT,
        )
        return self._register_settings_text(t)

    def _settings_slider_row(
        self,
        x: float,
        y: float,
        w: float,
        label: str,
        lo: float,
        hi: float,
        init: float,
        step: float | None = None,
    ) -> SliderRow:
        lbl = self._settings_label(x, y + 0.019, label)
        ax = self._register_settings_axis(self.fig.add_axes([x, y, w, 0.016], facecolor=PANEL))
        sl = self._slider(ax, lo, hi, init, step)
        return SliderRow(lbl, ax, sl)

    def _set_row_visible(self, row: SliderRow, visible: bool) -> None:
        row.axis.set_visible(visible)
        row.label.set_visible(visible)

    def _set_row_alpha(self, row: SliderRow, enabled: bool) -> None:
        row.axis.set_alpha(1.0 if enabled else DIM)
        row.label.set_alpha(1.0 if enabled else DIM)

    def _build_sidebar(self) -> None:
        side = self.fig.add_axes([0.02, 0.05, 0.13, 0.90], facecolor=PANEL)
        self._panel_style(side)
        side.set_xticks([])
        side.set_yticks([])
        side.text(0.10, 0.96, "PANELS", transform=side.transAxes, ha="left", va="top", fontsize=9, color=BLUE, fontweight="bold")

        self.ax_nav_graph = self.fig.add_axes([0.035, 0.84, 0.10, 0.055], facecolor=BLUE)
        self.btn_nav_graph = self._button(self.ax_nav_graph, "GRAPH", bg=BLUE)
        self.btn_nav_graph.label.set_color("#FFFFFF")
        self.btn_nav_graph.label.set_fontweight("bold")
        self.btn_nav_graph.on_clicked(self._on_nav_graph)

        self.ax_nav_settings = self.fig.add_axes([0.035, 0.77, 0.10, 0.055], facecolor="#21262D")
        self.btn_nav_settings = self._button(self.ax_nav_settings, "SETTINGS")
        self.btn_nav_settings.on_clicked(self._on_nav_settings)

    def _set_nav_active(self, panel: str) -> None:
        graph_active = panel == "graph"

        self.ax_nav_graph.set_facecolor(BLUE if graph_active else "#21262D")
        self.btn_nav_graph.color = BLUE if graph_active else "#21262D"
        self.btn_nav_graph.label.set_color("#FFFFFF" if graph_active else TEXT)
        self.btn_nav_graph.label.set_fontweight("bold" if graph_active else "normal")

        self.ax_nav_settings.set_facecolor(BLUE if not graph_active else "#21262D")
        self.btn_nav_settings.color = BLUE if not graph_active else "#21262D"
        self.btn_nav_settings.label.set_color("#FFFFFF" if not graph_active else TEXT)
        self.btn_nav_settings.label.set_fontweight("bold" if not graph_active else "normal")

    def _build_graph_panel(self) -> None:
        self.ax_legend = self._register_graph_axis(self.fig.add_axes([0.18, 0.88, 0.62, 0.07], facecolor=PANEL))
        self._panel_style(self.ax_legend)
        self.ax_legend.set_xticks([])
        self.ax_legend.set_yticks([])

        self.ax_palette = self._register_graph_axis(self.fig.add_axes([0.82, 0.88, 0.15, 0.07], facecolor=PANEL))
        self._panel_style(self.ax_palette)
        self.ax_palette.set_title("Colors", fontsize=8, color=TEXT, pad=1)
        self.rb_palette = RadioButtons(self.ax_palette, ("Default", "Colorblind-safe", "High-contrast"), active=0)
        self._configure_radio(self.rb_palette)
        self.rb_palette.on_clicked(self._on_palette_changed)

        gs = self.fig.add_gridspec(2, 2, left=0.18, right=0.97, top=0.86, bottom=0.45, hspace=0.24, wspace=0.20)
        self.ax_ref = self._register_graph_axis(self.fig.add_subplot(gs[0, 0]))
        self.ax_raw = self._register_graph_axis(self.fig.add_subplot(gs[0, 1], sharex=self.ax_ref))
        self.ax_dose = self._register_graph_axis(self.fig.add_subplot(gs[1, 0], sharex=self.ax_ref))
        self.ax_temp = self._register_graph_axis(self.fig.add_subplot(gs[1, 1], sharex=self.ax_ref))

        self._style_plot(self.ax_ref, "Reference Channel", "Frequency (Hz)", False)
        self._style_plot(self.ax_raw, "Raw Oscillator Frequency", "Frequency (Hz)", False)
        self._style_plot(self.ax_dose, "Dose Rate (Smoothed)", "Dose rate (Gy/s)", True)
        self._style_plot(self.ax_temp, "Input Temperature", "Temperature (°C)", True)

        for i, sensor in enumerate(self.sim.sensors):
            c = self._sensor_color(i)
            self.lines_ref[sensor.name], = self.ax_ref.plot([], [], linestyle="none", marker=".", markersize=2, color=c)
            self.lines_raw[sensor.name], = self.ax_raw.plot([], [], linestyle="none", marker=".", markersize=2, color=c)
            self.lines_dose[sensor.name], = self.ax_dose.plot([], [], linewidth=1.0, color=c)

        self.line_temp, = self.ax_temp.plot([], [], linewidth=1.2, color=self._temperature_color())

        self.ax_status = self._register_graph_axis(self.fig.add_axes([0.18, 0.08, 0.79, 0.31], facecolor=PANEL))
        self._panel_style(self.ax_status)
        self.ax_status.set_xticks([])
        self.ax_status.set_yticks([])
        self.ax_status.text(0.01, 0.96, "ACTIVE PARAMETERS", transform=self.ax_status.transAxes, ha="left", va="top", fontsize=8, color=BLUE, fontweight="bold")

        self.status_cols: Dict[str, plt.Text] = {}
        for x, key, title in [
            (0.01, "simulation", "Simulation"),
            (0.22, "sensor", "Sensor Parameters"),
            (0.43, "temperature", "Temperature Profile"),
            (0.63, "dose", "Dose Profile"),
            (0.82, "artifacts", "Artifacts"),
        ]:
            self.ax_status.text(x, 0.84, title, transform=self.ax_status.transAxes, ha="left", va="top", fontsize=7, color="#8B949E", fontweight="bold")
            self.status_cols[key] = self.ax_status.text(x, 0.80, "", transform=self.ax_status.transAxes, ha="left", va="top", fontsize=7.1, color=TEXT, linespacing=1.5, family="monospace")

        self._draw_legend_strip()

    def _style_plot(self, ax: plt.Axes, title: str, y: str, show_x: bool) -> None:
        self._panel_style(ax, grid=True)
        ax.set_title(title, fontsize=9, color=TEXT, pad=4)
        ax.set_ylabel(y, fontsize=8, color=TEXT)
        ax.set_xlabel("Time (hours)" if show_x else "", fontsize=8, color=TEXT)

    def _sensor_color(self, idx: int) -> str:
        colors = PALETTES[self.state.palette]["sensors"]
        return colors[idx % len(colors)]

    def _temperature_color(self) -> str:
        return PALETTES[self.state.palette]["temperature"]

    def _draw_legend_strip(self) -> None:
        self.ax_legend.cla()
        self._panel_style(self.ax_legend)
        self.ax_legend.set_xticks([])
        self.ax_legend.set_yticks([])
        self.ax_legend.text(0.015, 0.72, "Legend", transform=self.ax_legend.transAxes, ha="left", va="center", fontsize=8, color=BLUE, fontweight="bold")

        x = 0.015
        y = 0.32
        for i, sensor in enumerate(self.sim.sensors):
            self.ax_legend.text(x, y, "■", transform=self.ax_legend.transAxes, ha="left", va="center", fontsize=11, color=self._sensor_color(i))
            self.ax_legend.text(x + 0.022, y, sensor.name, transform=self.ax_legend.transAxes, ha="left", va="center", fontsize=8, color=TEXT)
            x += 0.12

        self.ax_legend.text(x + 0.02, y, "■", transform=self.ax_legend.transAxes, ha="left", va="center", fontsize=11, color=self._temperature_color())
        self.ax_legend.text(x + 0.042, y, "Temperature", transform=self.ax_legend.transAxes, ha="left", va="center", fontsize=8, color=TEXT)
        self.ax_legend.text(0.98, 0.72, f"Palette: {self.state.palette}", transform=self.ax_legend.transAxes, ha="right", va="center", fontsize=7, color="#8B949E")

    def _build_settings_panel(self) -> None:
        c1_x, c2_x, c3_x, cw = 0.185, 0.445, 0.705, 0.23

        self._settings_heading(c1_x, 0.93, "SETTINGS")

        self._settings_heading(c1_x, 0.90, "Simulation")
        self.row_speed = self._settings_slider_row(c1_x, 0.84, cw, "Speed (×)", 0.0, 500.0, 50.0)

        ax_view = self._register_settings_axis(self.fig.add_axes([c1_x, 0.79, cw, 0.030], facecolor=PANEL))
        self.btn_view = self._button(ax_view, "View: Full History")
        self.btn_view.on_clicked(self._toggle_view)

        ax_reset = self._register_settings_axis(self.fig.add_axes([c1_x + 0.03, 0.748, cw - 0.06, 0.034], facecolor=PANEL))
        self.btn_reset = Button(ax_reset, "RESET", color="#3D1A1A", hovercolor="#7A2525")
        self.btn_reset.label.set_color("#FF7B7B")
        self.btn_reset.label.set_fontsize(8)
        self.btn_reset.label.set_fontweight("bold")
        self.btn_reset.on_clicked(self._on_reset)

        self._settings_heading(c1_x, 0.71, "Sensor Parameters")
        self._settings_label(c1_x + 0.075, 0.688, "Radiation (Hz/Gy)", size=6.8)
        self._settings_label(c1_x + 0.165, 0.688, "Temperature gain", size=6.8)

        for idx, sensor in enumerate(self.sim.sensors):
            y = 0.652 - idx * 0.055
            self._settings_label(c1_x, y + 0.008, sensor.name, size=7.5)

            ax_rad = self._register_settings_axis(self.fig.add_axes([c1_x + 0.075, y, 0.075, 0.015], facecolor=PANEL))
            ax_tmp = self._register_settings_axis(self.fig.add_axes([c1_x + 0.165, y, 0.075, 0.015], facecolor=PANEL))

            self.rad_sliders[sensor.name] = self._slider(ax_rad, 10_000.0, 220_000.0, sensor.radiation_sensitivity, 1_000.0)
            self.temp_gain_sliders[sensor.name] = self._slider(ax_tmp, 0.50, 2.50, sensor.temperature_sensitivity, 0.01)

        self.row_noise = self._settings_slider_row(c1_x, 0.43, cw, "Global measurement noise σ (Hz)", 0.0, 600.0, self.sim.cfg.noise_std, 5.0)

        self._settings_heading(c1_x, 0.385, "Artifacts")
        ax_see = self._register_settings_axis(self.fig.add_axes([c1_x, 0.35, cw, 0.030], facecolor=PANEL))
        self.btn_see = self._button(ax_see, "SEE Events: OFF")
        self.btn_see.on_clicked(self._toggle_see)

        self.row_see_rate = self._settings_slider_row(c1_x, 0.315, cw, "SEE event rate (/hr)", 0.0, 20.0, 2.0, 0.5)
        self.row_see_mag = self._settings_slider_row(c1_x, 0.280, cw, "SEE magnitude scale (Hz)", 50.0, 5000.0, 1000.0, 10.0)

        ax_readout = self._register_settings_axis(self.fig.add_axes([c1_x, 0.245, cw, 0.030], facecolor=PANEL))
        self.btn_readout = self._button(ax_readout, "Readout errors: OFF")
        self.btn_readout.on_clicked(self._toggle_readout)

        self.row_readout_prob = self._settings_slider_row(c1_x, 0.210, cw, "Readout error probability", 0.0, 0.05, 0.005, 0.0005)

        self._settings_heading(c2_x, 0.90, "Temperature")
        self._settings_label(c2_x, 0.885, "Profile")
        ax_t_mode = self._register_settings_axis(self.fig.add_axes([c2_x, 0.79, cw, 0.09], facecolor=PANEL))
        self.rb_temp_mode = RadioButtons(ax_t_mode, ("Constant", "Sinusoidal", "Linear", "Zigzag", "Step"), active=0)
        self._configure_radio(self.rb_temp_mode)
        self.rb_temp_mode.on_clicked(self._on_temp_mode)

        self.temp_rows = {
            "base": self._settings_slider_row(c2_x, 0.74, cw, "Base (°C)", -50.0, 120.0, 25.0, 0.5),
            "amplitude": self._settings_slider_row(c2_x, 0.706, cw, "Amplitude (°C)", 0.0, 80.0, 0.0, 0.5),
            "period": self._settings_slider_row(c2_x, 0.672, cw, "Period (min)", 1.0, 240.0, 30.0, 1.0),
            "phase": self._settings_slider_row(c2_x, 0.638, cw, "Phase (deg)", -180.0, 180.0, 0.0, 1.0),
            "start": self._settings_slider_row(c2_x, 0.604, cw, "Start (°C)", -50.0, 120.0, 25.0, 0.5),
            "slope": self._settings_slider_row(c2_x, 0.570, cw, "Slope (°C/min)", -2.0, 2.0, 0.0, 0.01),
            "clamp_min": self._settings_slider_row(c2_x, 0.536, cw, "Clamp min (°C)", -50.0, 120.0, 10.0, 0.5),
            "clamp_max": self._settings_slider_row(c2_x, 0.502, cw, "Clamp max (°C)", -50.0, 120.0, 40.0, 0.5),
            "center": self._settings_slider_row(c2_x, 0.468, cw, "Center (°C)", -50.0, 120.0, 25.0, 0.5),
            "low": self._settings_slider_row(c2_x, 0.434, cw, "Low level (°C)", -50.0, 120.0, 15.0, 0.5),
            "high": self._settings_slider_row(c2_x, 0.400, cw, "High level (°C)", -50.0, 120.0, 35.0, 0.5),
            "duty": self._settings_slider_row(c2_x, 0.366, cw, "Duty/Symmetry", 0.10, 0.90, 0.50, 0.01),
            "noise": self._settings_slider_row(c2_x, 0.332, cw, "Noise σ (°C)", 0.0, 20.0, 0.0, 0.1),
        }

        self._settings_heading(c3_x, 0.90, "Dose Rate")
        self._settings_label(c3_x, 0.885, "Unit")
        ax_d_unit = self._register_settings_axis(self.fig.add_axes([c3_x, 0.84, cw, 0.045], facecolor=PANEL))
        self.rb_dose_unit = RadioButtons(ax_d_unit, ("Gy/s", "mGy/s"), active=0)
        self._configure_radio(self.rb_dose_unit)
        self.rb_dose_unit.on_clicked(self._on_dose_unit)

        self.row_dose_mag = self._settings_slider_row(c3_x, 0.79, cw, "Magnitude scale", 0.0001, 100.0, 0.001, 0.0001)
        self.row_dose_fine = self._settings_slider_row(c3_x, 0.756, cw, "Fine tuning (selected unit)", -5.0, 5.0, 0.0, 0.01)

        self._settings_label(c3_x, 0.742, "Profile")
        ax_d_mode = self._register_settings_axis(self.fig.add_axes([c3_x, 0.65, cw, 0.085], facecolor=PANEL))
        self.rb_dose_mode = RadioButtons(ax_d_mode, ("Constant", "Sinusoidal", "Linear", "Zigzag", "Step"), active=0)
        self._configure_radio(self.rb_dose_mode)
        self.rb_dose_mode.on_clicked(self._on_dose_mode)

        self.dose_rows = {
            "base": self._settings_slider_row(c3_x, 0.610, cw, "Base (unit/s)", 0.0, 50.0, 0.01, 0.01),
            "amplitude": self._settings_slider_row(c3_x, 0.578, cw, "Amplitude (unit/s)", 0.0, 50.0, 0.0, 0.01),
            "period": self._settings_slider_row(c3_x, 0.546, cw, "Period (min)", 1.0, 240.0, 30.0, 1.0),
            "phase": self._settings_slider_row(c3_x, 0.514, cw, "Phase (deg)", -180.0, 180.0, 0.0, 1.0),
            "start": self._settings_slider_row(c3_x, 0.482, cw, "Start (unit/s)", 0.0, 50.0, 0.01, 0.01),
            "slope": self._settings_slider_row(c3_x, 0.450, cw, "Slope (unit/s/min)", -5.0, 5.0, 0.0, 0.01),
            "clamp_min": self._settings_slider_row(c3_x, 0.418, cw, "Clamp min (unit/s)", 0.0, 50.0, 0.0, 0.01),
            "clamp_max": self._settings_slider_row(c3_x, 0.386, cw, "Clamp max (unit/s)", 0.0, 50.0, 2.0, 0.01),
            "center": self._settings_slider_row(c3_x, 0.354, cw, "Center (unit/s)", 0.0, 50.0, 0.01, 0.01),
            "low": self._settings_slider_row(c3_x, 0.322, cw, "Low level (unit/s)", 0.0, 50.0, 0.005, 0.005),
            "high": self._settings_slider_row(c3_x, 0.290, cw, "High level (unit/s)", 0.0, 50.0, 0.02, 0.005),
            "duty": self._settings_slider_row(c3_x, 0.258, cw, "Duty/Symmetry", 0.10, 0.90, 0.50, 0.01),
            "noise": self._settings_slider_row(c3_x, 0.226, cw, "Noise σ (fraction)", 0.0, 1.0, 0.0, 0.01),
        }

        ax_help = self._register_settings_axis(self.fig.add_axes([0.185, 0.05, 0.75, 0.14], facecolor=PANEL))
        self._panel_style(ax_help)
        ax_help.set_xticks([])
        ax_help.set_yticks([])
        ax_help.text(0.01, 0.92, "Controls & Simulation Guide", transform=ax_help.transAxes, ha="left", va="top", fontsize=8, color=BLUE, fontweight="bold")
        ax_help.text(
            0.01,
            0.78,
            "- Simulation: speed controls simulated time; reset clears all histories and states.\n"
            "- Sensor Parameters: per-sensor radiation and temperature sensitivity; noise is global.\n"
            "- Temperature and Dose Rate: choose profile and tune only relevant parameters.\n"
            "- Dose UI can switch between Gy/s and mGy/s; internal unit remains Gy/s.\n"
            "- Artifacts: SEE adds random jumps; readout errors emulate wrong-channel reads.\n"
            "Recommended start: Constant temperature + Constant dose, low noise, artifacts OFF.",
            transform=ax_help.transAxes,
            ha="left",
            va="top",
            fontsize=7.1,
            color=TEXT,
            linespacing=1.5,
        )

        self._update_temp_rows()
        self._update_dose_rows()
        self._update_artifacts_style()

    def _update_temp_rows(self) -> None:
        visible = {
            "Constant": {"base", "noise"},
            "Sinusoidal": {"base", "amplitude", "period", "phase", "noise"},
            "Linear": {"start", "slope", "clamp_min", "clamp_max", "noise"},
            "Zigzag": {"center", "amplitude", "period", "duty", "noise"},
            "Step": {"low", "high", "period", "duty", "noise"},
        }[self.state.temp_profile]
        for key, row in self.temp_rows.items():
            self._set_row_visible(row, key in visible)

    def _update_dose_rows(self) -> None:
        visible = {
            "Constant": {"base", "noise"},
            "Sinusoidal": {"base", "amplitude", "period", "phase", "noise"},
            "Linear": {"start", "slope", "clamp_min", "clamp_max", "noise"},
            "Zigzag": {"center", "amplitude", "period", "duty", "noise"},
            "Step": {"low", "high", "period", "duty", "noise"},
        }[self.state.dose_profile]
        for key, row in self.dose_rows.items():
            self._set_row_visible(row, key in visible)

    def _update_artifacts_style(self) -> None:
        self.btn_see.label.set_text("SEE Events: ON" if self.state.see_enabled else "SEE Events: OFF")
        self.btn_readout.label.set_text("Readout errors: ON" if self.state.readout_enabled else "Readout errors: OFF")
        self._set_row_alpha(self.row_see_rate, self.state.see_enabled)
        self._set_row_alpha(self.row_see_mag, self.state.see_enabled)
        self._set_row_alpha(self.row_readout_prob, self.state.readout_enabled)

    def _on_nav_graph(self, _) -> None:
        self._show_panel("graph")

    def _on_nav_settings(self, _) -> None:
        self._show_panel("settings")

    def _show_panel(self, panel: str) -> None:
        show_graph = panel == "graph"
        for ax in self.graph_axes:
            ax.set_visible(show_graph)
        for txt in self.graph_texts:
            txt.set_visible(show_graph)
        for ax in self.settings_axes:
            ax.set_visible(not show_graph)
        for txt in self.settings_texts:
            txt.set_visible(not show_graph)

        self.state.active_panel = panel
        self._set_nav_active(panel)
        self.fig.canvas.draw_idle()

    def _on_palette_changed(self, label: str) -> None:
        if label in PALETTES:
            self.state.palette = label
            self._apply_palette(label)
            self.fig.canvas.draw_idle()

    def _apply_palette(self, name: str) -> None:
        if name not in PALETTES:
            return
        for i, sensor in enumerate(self.sim.sensors):
            c = self._sensor_color(i)
            self.lines_ref[sensor.name].set_color(c)
            self.lines_raw[sensor.name].set_color(c)
            self.lines_dose[sensor.name].set_color(c)
        if self.line_temp is not None:
            self.line_temp.set_color(self._temperature_color())
        self._draw_legend_strip()

    def _toggle_view(self, _) -> None:
        self.state.rolling_view = not self.state.rolling_view
        self.btn_view.label.set_text("View: Rolling 30 min" if self.state.rolling_view else "View: Full History")
        self.fig.canvas.draw_idle()

    def _toggle_see(self, _) -> None:
        self.state.see_enabled = not self.state.see_enabled
        self._update_artifacts_style()
        self.fig.canvas.draw_idle()

    def _toggle_readout(self, _) -> None:
        self.state.readout_enabled = not self.state.readout_enabled
        self._update_artifacts_style()
        self.fig.canvas.draw_idle()

    def _on_temp_mode(self, label: str) -> None:
        self.state.temp_profile = label
        self._update_temp_rows()
        self.fig.canvas.draw_idle()

    def _on_dose_mode(self, label: str) -> None:
        self.state.dose_profile = label
        self._update_dose_rows()
        self.fig.canvas.draw_idle()

    def _dose_scale(self, unit: str) -> float:
        return 1.0 if unit == "Gy/s" else 1e-3

    def _on_dose_unit(self, label: str) -> None:
        if label == self.state.dose_unit:
            return

        old = self._dose_scale(self.state.dose_unit)
        new = self._dose_scale(label)
        factor = old / new

        for key in ["base", "amplitude", "start", "slope", "clamp_min", "clamp_max", "center", "low", "high"]:
            sl = self.dose_rows[key].slider
            sl.set_val(float(np.clip(sl.val * factor, sl.valmin, sl.valmax)))

        fine = self.row_dose_fine.slider
        fine.set_val(float(np.clip(fine.val * factor, fine.valmin, fine.valmax)))

        self.state.dose_unit = label
        self.fig.canvas.draw_idle()

    def _on_reset(self, _) -> None:
        self.sim.reset()
        self.sim_time = 0.0
        self.current_idx = 0
        self.last_temp = self.sim.cfg.temp_ref_c
        self.last_dose = 1e-5
        self.temp_hist[:] = np.nan
        self.dose_input_hist[:] = np.nan

        for sensor in self.sim.sensors:
            for store in (self.lines_ref, self.lines_raw, self.lines_dose):
                store[sensor.name].set_xdata([])
                store[sensor.name].set_ydata([])
        if self.line_temp is not None:
            self.line_temp.set_xdata([])
            self.line_temp.set_ydata([])

        self.fig.canvas.draw_idle()

    def _temp_params(self) -> Dict[str, float]:
        return {k: row.slider.val for k, row in self.temp_rows.items()}

    def _dose_params(self) -> Dict[str, float]:
        return {k: row.slider.val for k, row in self.dose_rows.items()}

    def _read_temp(self, t_sec: float) -> float:
        p = self._temp_params()
        value = self.profile.evaluate(self.state.temp_profile, t_sec, p)
        if p["noise"] > 0.0:
            value += np.random.normal(0.0, p["noise"])
        return value

    def _read_dose_gy_s(self, t_sec: float) -> float:
        p = self._dose_params()
        value_display = self.profile.evaluate(self.state.dose_profile, t_sec, p)
        value_display = (value_display + self.row_dose_fine.slider.val) * self.row_dose_mag.slider.val
        value_display = max(0.0, value_display)
        if p["noise"] > 0.0:
            value_display *= max(0.0, 1.0 + np.random.normal(0.0, p["noise"]))
        return value_display * self._dose_scale(self.state.dose_unit)

    def _push_runtime(self) -> None:
        self.state.speed = self.row_speed.slider.val
        self.sim.noise_std = self.row_noise.slider.val

        for sensor in self.sim.sensors:
            self.sim.radiation_sens[sensor.name] = self.rad_sliders[sensor.name].val
            self.sim.temperature_sens[sensor.name] = self.temp_gain_sliders[sensor.name].val

        self.sim.see_enabled = self.state.see_enabled
        self.sim.see_rate_hr = self.row_see_rate.slider.val
        self.sim.see_mag_hz = self.row_see_mag.slider.val
        self.sim.readout_enabled = self.state.readout_enabled
        self.sim.readout_prob = self.row_readout_prob.slider.val

    def _summary_sim(self, idx: int) -> str:
        avg_cuml = np.nanmean([self.sim.cuml_data[s.name][idx - 1] if idx > 0 else 0.0 for s in self.sim.sensors])
        view = "rolling 30 min" if self.state.rolling_view else "full history"
        return (
            f"speed: {self.state.speed:.1f}×\n"
            f"time: {self.sim_time / 3600.0:.2f} h\n"
            f"view: {view}\n"
            f"T live: {self.last_temp:+.2f} °C\n"
            f"D live: {self.last_dose:.3e} Gy/s\n"
            f"cum avg: {avg_cuml:.3e} Gy"
        )

    def _summary_sensors(self) -> str:
        lines = []
        for sensor in self.sim.sensors:
            lines.append(
                f"{sensor.name}: rad={self.rad_sliders[sensor.name].val / 1000.0:6.1f}k  temp={self.temp_gain_sliders[sensor.name].val:4.2f}"
            )
        lines.append(f"noise: σ={self.row_noise.slider.val:.1f} Hz")
        return "\n".join(lines)

    def _summary_temp(self) -> str:
        p = self._temp_params()
        mode = self.state.temp_profile
        if mode == "Constant":
            return f"mode: constant\nbase: {p['base']:+.1f} °C\nnoise: σ={p['noise']:.2f} °C"
        if mode == "Sinusoidal":
            return (
                f"mode: sinusoidal\nbase: {p['base']:+.1f} °C\namp: {p['amplitude']:.1f} °C\n"
                f"period: {p['period']:.1f} min\nphase: {p['phase']:.0f}°\nnoise: σ={p['noise']:.2f} °C"
            )
        if mode == "Linear":
            lo, hi = sorted((p["clamp_min"], p["clamp_max"]))
            return (
                f"mode: linear\nstart: {p['start']:+.1f} °C\nslope: {p['slope']:+.2f} °C/min\n"
                f"clamp: [{lo:.1f}, {hi:.1f}] °C\nnoise: σ={p['noise']:.2f} °C"
            )
        if mode == "Zigzag":
            return (
                f"mode: zigzag\ncenter: {p['center']:+.1f} °C\namp: {p['amplitude']:.1f} °C\n"
                f"period: {p['period']:.1f} min\nsymmetry: {p['duty']:.2f}\nnoise: σ={p['noise']:.2f} °C"
            )
        return (
            f"mode: step\nlow/high: {p['low']:.1f}/{p['high']:.1f} °C\n"
            f"period: {p['period']:.1f} min\nduty: {p['duty']:.2f}\nnoise: σ={p['noise']:.2f} °C"
        )

    def _summary_dose(self) -> str:
        p = self._dose_params()
        mode = self.state.dose_profile
        unit = self.state.dose_unit

        if mode == "Constant":
            core = f"base: {p['base']:.3f} {unit}"
        elif mode == "Sinusoidal":
            core = (
                f"base: {p['base']:.3f} {unit}\namp: {p['amplitude']:.3f} {unit}\n"
                f"period: {p['period']:.1f} min\nphase: {p['phase']:.0f}°"
            )
        elif mode == "Linear":
            lo, hi = sorted((p["clamp_min"], p["clamp_max"]))
            core = (
                f"start: {p['start']:.3f} {unit}\nslope: {p['slope']:+.3f} {unit}/min\n"
                f"clamp: [{lo:.3f}, {hi:.3f}] {unit}"
            )
        elif mode == "Zigzag":
            core = (
                f"center: {p['center']:.3f} {unit}\namp: {p['amplitude']:.3f} {unit}\n"
                f"period: {p['period']:.1f} min\nsymmetry: {p['duty']:.2f}"
            )
        else:
            core = (
                f"low/high: {p['low']:.3f}/{p['high']:.3f} {unit}\n"
                f"period: {p['period']:.1f} min\nduty: {p['duty']:.2f}"
            )

        return (
            f"mode: {mode.lower()}\n{core}\n"
            f"magnitude: ×{self.row_dose_mag.slider.val:.4f}\n"
            f"fine: {self.row_dose_fine.slider.val:+.3f} {unit}\n"
            f"noise: σ={p['noise']:.2f}"
        )

    def _summary_artifacts(self) -> str:
        return (
            f"SEE: {'ON' if self.state.see_enabled else 'OFF'}\n"
            f"rate: {self.row_see_rate.slider.val:.1f}/hr\n"
            f"mag: {self.row_see_mag.slider.val:.0f} Hz\n"
            f"readout: {'ON' if self.state.readout_enabled else 'OFF'}\n"
            f"p(err): {self.row_readout_prob.slider.val:.4f}"
        )

    def _update_status(self, idx: int) -> None:
        self.status_cols["simulation"].set_text(self._summary_sim(idx))
        self.status_cols["sensor"].set_text(self._summary_sensors())
        self.status_cols["temperature"].set_text(self._summary_temp())
        self.status_cols["dose"].set_text(self._summary_dose())
        self.status_cols["artifacts"].set_text(self._summary_artifacts())

    def _refresh(self, idx: int) -> None:
        if self.state.rolling_view:
            win = max(1, int(30.0 * 60.0 / self.sim.cfg.dt))
            start = max(0, idx - win)
        else:
            start = 0

        x = self.sim.time[start:idx] / 3600.0

        for sensor in self.sim.sensors:
            name = sensor.name
            self.lines_ref[name].set_xdata(x)
            self.lines_ref[name].set_ydata(self.sim.ref_data[name][start:idx])
            self.lines_raw[name].set_xdata(x)
            self.lines_raw[name].set_ydata(self.sim.raw_data[name][start:idx])
            self.lines_dose[name].set_xdata(x)
            self.lines_dose[name].set_ydata(self.sim.dose_data[name][start:idx])

        if self.line_temp is not None:
            self.line_temp.set_xdata(x)
            self.line_temp.set_ydata(self.temp_hist[start:idx])

        if self.state.active_panel == "graph":
            for ax in (self.ax_ref, self.ax_raw, self.ax_dose, self.ax_temp):
                ax.relim()
                ax.autoscale_view()
            self._update_status(idx)

        self.fig.canvas.draw_idle()

    def run(self) -> None:
        plt.ion()
        cfg = self.sim.cfg

        while plt.fignum_exists(self.fig.number):
            self._push_runtime()

            if self.state.speed > 0.0:
                self.sim_time = min(self.sim_time + cfg.dt * self.state.speed, self.sim.time[-1])

            target = max(0, min(int(self.sim_time / cfg.dt), len(self.sim.time) - 1))

            while self.current_idx <= target:
                t_sec = self.sim.time[self.current_idx]
                self.last_temp = self._read_temp(t_sec)
                self.last_dose = self._read_dose_gy_s(t_sec)

                self.temp_hist[self.current_idx] = self.last_temp
                self.dose_input_hist[self.current_idx] = self.last_dose

                self.sim.step(self.last_dose, self.last_temp, self.current_idx)
                self.current_idx += 1

            self._refresh(target + 1)
            plt.pause(0.01)

        plt.ioff()


if __name__ == "__main__":
    cfg = SimConfig()
    simulator = DosimeterSimulator(cfg, SENSOR_CONFIGS)
    Dashboard(simulator).run()
