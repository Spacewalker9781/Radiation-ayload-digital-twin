"""Interactive matplotlib dashboard for floating-gate dosimeter simulation."""

from __future__ import annotations

from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button, RadioButtons, Slider

from .config import BG, BLUE, DIM, GRID, PALETTES, PANEL, TEXT
from .models import DashboardState, SliderRow
from .plotting.formatters import apply_dose_axis_formatter
from .plotting.limits import robust_ylim
from .simulation.dosimeter import DosimeterSimulator
from .simulation.profiles import ProfileEngine


class Dashboard:
    """Main UI controller for simulator configuration, execution, and plotting."""

    SETTINGS_SHARED_SECTION = "shared"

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

        self.graph_axes: list[plt.Axes] = []
        self.graph_texts: list[plt.Text] = []
        self.settings_axes: list[plt.Axes] = []
        self.settings_texts: list[plt.Text] = []
        self.settings_axis_sections: Dict[plt.Axes, str] = {}
        self.settings_text_sections: Dict[plt.Text, str] = {}
        self.settings_row_visible: Dict[plt.Axes, bool] = {}
        self.settings_row_labels: Dict[plt.Axes, plt.Text] = {}
        self.settings_row_sections: Dict[plt.Axes, str] = {}
        self.settings_tab_axes: Dict[str, plt.Axes] = {}
        self.settings_tab_buttons: Dict[str, Button] = {}
        self.settings_active_section = "core"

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
        self.fig = plt.figure(figsize=(19.0, 10.8))
        self.fig.patch.set_facecolor(BG)
        self.fig.text(
            0.965,
            0.985,
            "Floating Gate Dosimeter · Digital Twin",
            ha="right",
            va="top",
            fontsize=12,
            fontweight="bold",
            color="#E6EDF3",
        )

    def _panel_style(self, ax: plt.Axes, grid: bool = False) -> None:
        ax.set_facecolor(PANEL)
        for s in ax.spines.values():
            s.set_edgecolor(GRID)
        ax.tick_params(colors=TEXT, labelsize=7.5)
        if grid:
            ax.grid(True, color=GRID, linewidth=0.5, alpha=0.8)

    def _register_graph_axis(self, ax: plt.Axes) -> plt.Axes:
        self.graph_axes.append(ax)
        return ax

    def _register_settings_axis(self, ax: plt.Axes, section: str = "core") -> plt.Axes:
        self.settings_axes.append(ax)
        self.settings_axis_sections[ax] = section
        return ax

    def _register_settings_text(self, text: plt.Text, section: str = "core") -> plt.Text:
        self.settings_texts.append(text)
        self.settings_text_sections[text] = section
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
        b.label.set_fontsize(7.8)
        return b

    def _configure_radio(self, rb: RadioButtons) -> None:
        for label in rb.labels:
            label.set_color(TEXT)
            label.set_fontsize(8)
            label.set_fontweight("medium")
        if hasattr(rb, "circles"):
            for c in rb.circles:
                c.set_radius(0.045)
                c.set_facecolor(PANEL)
                c.set_edgecolor(TEXT)
                c.set_linewidth(1.0)
        rb.ax.tick_params(left=False, labelleft=False, bottom=False, labelbottom=False)

    def _settings_heading(self, x: float, y: float, text: str, section: str = "core") -> None:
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
        self._register_settings_text(t, section)

    def _settings_label(self, x: float, y: float, text: str, size: float = 7.4, section: str = "core") -> plt.Text:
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
        return self._register_settings_text(t, section)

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
        section: str = "core",
    ) -> SliderRow:
        slider_h = 0.022
        label_offset = 0.026
        lbl = self._settings_label(x, y + label_offset, label, section=section)
        ax = self._register_settings_axis(self.fig.add_axes([x, y, w, slider_h], facecolor=PANEL), section=section)
        sl = self._slider(ax, lo, hi, init, step)
        row = SliderRow(lbl, ax, sl)
        self.settings_row_visible[ax] = True
        self.settings_row_labels[ax] = lbl
        self.settings_row_sections[ax] = section
        return row

    def _settings_columns(self) -> tuple[float, float, float, float]:
        left = 0.182
        right = 0.939
        gap = 0.026
        width = (right - left - 2 * gap) / 3.0
        c1_x = left
        c2_x = c1_x + width + gap
        c3_x = c2_x + width + gap
        return c1_x, c2_x, c3_x, width

    def _set_row_visible(self, row: SliderRow, visible: bool) -> None:
        self.settings_row_visible[row.axis] = visible
        self._sync_settings_visibility()

    def _set_row_alpha(self, row: SliderRow, enabled: bool) -> None:
        row.axis.set_alpha(1.0 if enabled else DIM)
        row.label.set_alpha(1.0 if enabled else DIM)

    def _is_settings_section_visible(self, section: str) -> bool:
        if self.state.active_panel != "settings":
            return False
        return section == self.SETTINGS_SHARED_SECTION or section == self.settings_active_section

    def _sync_settings_visibility(self) -> None:
        for ax in self.settings_axes:
            section = self.settings_axis_sections.get(ax, "core")
            ax.set_visible(self._is_settings_section_visible(section))

        for txt in self.settings_texts:
            section = self.settings_text_sections.get(txt, "core")
            txt.set_visible(self._is_settings_section_visible(section))

        for axis, base_visible in self.settings_row_visible.items():
            section = self.settings_row_sections.get(axis, "core")
            visible = self._is_settings_section_visible(section) and base_visible
            axis.set_visible(visible)
            label = self.settings_row_labels.get(axis)
            if label is not None:
                label.set_visible(visible)

    def _add_settings_tab(self, x: float, y: float, w: float, h: float, section: str, label: str) -> None:
        ax = self._register_settings_axis(self.fig.add_axes([x, y, w, h], facecolor="#21262D"), section=self.SETTINGS_SHARED_SECTION)
        btn = self._button(ax, label)
        btn.label.set_fontsize(8.3)
        btn.on_clicked(lambda _, sec=section: self._set_settings_section(sec))
        self.settings_tab_axes[section] = ax
        self.settings_tab_buttons[section] = btn

    def _set_settings_section(self, section: str) -> None:
        if section == self.settings_active_section:
            return
        self.settings_active_section = section
        self._update_settings_tabs()
        self._sync_settings_visibility()
        self.fig.canvas.draw_idle()

    def _update_settings_tabs(self) -> None:
        for section, ax in self.settings_tab_axes.items():
            active = section == self.settings_active_section
            btn = self.settings_tab_buttons[section]
            ax.set_facecolor(BLUE if active else "#21262D")
            btn.color = BLUE if active else "#21262D"
            btn.label.set_color("#FFFFFF" if active else TEXT)
            btn.label.set_fontweight("bold" if active else "normal")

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
        graph_left, graph_right = 0.18, 0.945
        header_y, header_h = 0.855, 0.095
        header_gap = 0.014
        palette_w = 0.165
        legend_w = (graph_right - graph_left) - palette_w - header_gap

        self.ax_legend = self._register_graph_axis(self.fig.add_axes([graph_left, header_y, legend_w, header_h], facecolor=PANEL))
        self._panel_style(self.ax_legend)
        self.ax_legend.set_xticks([])
        self.ax_legend.set_yticks([])

        palette_x = graph_left + legend_w + header_gap
        self.ax_palette = self._register_graph_axis(self.fig.add_axes([palette_x, header_y, palette_w, header_h], facecolor=PANEL))
        self._panel_style(self.ax_palette)
        self.ax_palette.set_title("Palette", fontsize=8, color=TEXT, pad=2)
        self.rb_palette = RadioButtons(self.ax_palette, ("Default", "Colorblind-safe", "High-contrast"), active=0)
        self._configure_radio(self.rb_palette)
        self.rb_palette.on_clicked(self._on_palette_changed)

        gs = self.fig.add_gridspec(2, 2, left=graph_left, right=graph_right, top=0.815, bottom=0.43, hspace=0.36, wspace=0.26)
        self.ax_ref = self._register_graph_axis(self.fig.add_subplot(gs[0, 0]))
        self.ax_raw = self._register_graph_axis(self.fig.add_subplot(gs[0, 1], sharex=self.ax_ref))
        self.ax_dose = self._register_graph_axis(self.fig.add_subplot(gs[1, 0], sharex=self.ax_ref))
        self.ax_temp = self._register_graph_axis(self.fig.add_subplot(gs[1, 1], sharex=self.ax_ref))

        self._style_plot(self.ax_ref, "Reference Channel", "Frequency (Hz)", False)
        self._style_plot(self.ax_raw, "Raw Oscillator Frequency", "Frequency (Hz)", False)
        self._style_plot(self.ax_dose, "Dose Rate (Smoothed)", "Dose rate (Gy/s)", True)
        self._style_plot(self.ax_temp, "Input Temperature", "Temperature (°C)", True)
        self.ax_ref.tick_params(axis="x", labelbottom=False)
        self.ax_raw.tick_params(axis="x", labelbottom=False)
        apply_dose_axis_formatter(self.ax_dose)

        for i, sensor in enumerate(self.sim.sensors):
            c = self._sensor_color(i)
            self.lines_ref[sensor.name], = self.ax_ref.plot([], [], linestyle="none", marker=".", markersize=2, color=c)
            self.lines_raw[sensor.name], = self.ax_raw.plot([], [], linestyle="none", marker=".", markersize=2, color=c)
            self.lines_dose[sensor.name], = self.ax_dose.plot([], [], linewidth=1.0, color=c)

        self.line_temp, = self.ax_temp.plot([], [], linewidth=1.2, color=self._temperature_color())

        self.ax_status = self._register_graph_axis(self.fig.add_axes([graph_left, 0.08, graph_right - graph_left, 0.30], facecolor=PANEL))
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
        self.ax_legend.text(0.015, 0.74, "Legend", transform=self.ax_legend.transAxes, ha="left", va="center", fontsize=8, color=BLUE, fontweight="bold")

        sensor_count = max(1, len(self.sim.sensors))
        x = 0.015
        y = 0.34
        max_sensor_width = 0.68
        step = min(0.17, max_sensor_width / sensor_count)
        for i, sensor in enumerate(self.sim.sensors):
            self.ax_legend.text(x, y, "■", transform=self.ax_legend.transAxes, ha="left", va="center", fontsize=11, color=self._sensor_color(i))
            self.ax_legend.text(x + 0.021, y, sensor.name, transform=self.ax_legend.transAxes, ha="left", va="center", fontsize=7.6, color=TEXT)
            x += step

        temp_x = min(0.76, x + 0.01)
        self.ax_legend.text(temp_x, y, "■", transform=self.ax_legend.transAxes, ha="left", va="center", fontsize=11, color=self._temperature_color())
        self.ax_legend.text(temp_x + 0.022, y, "Temperature", transform=self.ax_legend.transAxes, ha="left", va="center", fontsize=7.8, color=TEXT)
        self.ax_legend.text(0.985, 0.74, f"Palette: {self.state.palette}", transform=self.ax_legend.transAxes, ha="right", va="center", fontsize=7.2, color="#8B949E")

    def _build_settings_panel(self) -> None:
        c1_x, c2_x, c3_x, cw = self._settings_columns()

        self._settings_heading(c1_x, 0.94, "SETTINGS", section=self.SETTINGS_SHARED_SECTION)

        tab_y = 0.892
        tab_h = 0.037
        tab_w = (cw * 3.0 + 0.052 - 3 * 0.012) / 4.0
        tab_x0 = c1_x
        self._add_settings_tab(tab_x0 + 0 * (tab_w + 0.012), tab_y, tab_w, tab_h, "core", "Core")
        self._add_settings_tab(tab_x0 + 1 * (tab_w + 0.012), tab_y, tab_w, tab_h, "temperature", "Temperature")
        self._add_settings_tab(tab_x0 + 2 * (tab_w + 0.012), tab_y, tab_w, tab_h, "dose", "Dose")
        self._add_settings_tab(tab_x0 + 3 * (tab_w + 0.012), tab_y, tab_w, tab_h, "artifacts", "Artifacts")
        self._update_settings_tabs()

        self._settings_heading(c1_x, 0.85, "Simulation", section="core")
        self.row_speed = self._settings_slider_row(c1_x, 0.796, cw, "Speed (×)", 0.0, 500.0, 50.0, section="core")

        ax_view = self._register_settings_axis(self.fig.add_axes([c1_x, 0.748, cw, 0.036], facecolor=PANEL), section="core")
        self.btn_view = self._button(ax_view, "View: Full History")
        self.btn_view.on_clicked(self._toggle_view)

        ax_reset = self._register_settings_axis(self.fig.add_axes([c1_x + 0.03, 0.698, cw - 0.06, 0.038], facecolor=PANEL), section="core")
        self.btn_reset = Button(ax_reset, "RESET", color="#3D1A1A", hovercolor="#7A2525")
        self.btn_reset.label.set_color("#FF7B7B")
        self.btn_reset.label.set_fontsize(8)
        self.btn_reset.label.set_fontweight("bold")
        self.btn_reset.on_clicked(self._on_reset)

        self._settings_heading(c1_x, 0.665, "Sensor Parameters", section="core")
        self._settings_label(c1_x + 0.075, 0.642, "Radiation (Hz/Gy)", size=6.9, section="core")
        self._settings_label(c1_x + 0.165, 0.642, "Temperature gain", size=6.9, section="core")

        for idx, sensor in enumerate(self.sim.sensors):
            y = 0.603 - idx * 0.058
            self._settings_label(c1_x, y + 0.010, sensor.name, size=7.6, section="core")

            ax_rad = self._register_settings_axis(self.fig.add_axes([c1_x + 0.075, y, 0.075, 0.017], facecolor=PANEL), section="core")
            ax_tmp = self._register_settings_axis(self.fig.add_axes([c1_x + 0.165, y, 0.075, 0.017], facecolor=PANEL), section="core")

            self.rad_sliders[sensor.name] = self._slider(ax_rad, 10_000.0, 220_000.0, sensor.radiation_sensitivity, 1_000.0)
            self.temp_gain_sliders[sensor.name] = self._slider(ax_tmp, 0.50, 2.50, sensor.temperature_sensitivity, 0.01)

        self.row_noise = self._settings_slider_row(c1_x, 0.374, cw, "Global measurement noise σ (Hz)", 0.0, 600.0, self.sim.cfg.noise_std, 5.0, section="core")

        self._settings_heading(c1_x, 0.85, "Artifacts", section="artifacts")
        ax_see = self._register_settings_axis(self.fig.add_axes([c1_x, 0.796, cw, 0.036], facecolor=PANEL), section="artifacts")
        self.btn_see = self._button(ax_see, "SEE Events: OFF")
        self.btn_see.on_clicked(self._toggle_see)

        self.row_see_rate = self._settings_slider_row(c1_x, 0.742, cw, "SEE event rate (/hr)", 0.0, 20.0, 2.0, 0.5, section="artifacts")
        self.row_see_mag = self._settings_slider_row(c1_x, 0.688, cw, "SEE magnitude scale (Hz)", 50.0, 5000.0, 1000.0, 10.0, section="artifacts")

        ax_readout = self._register_settings_axis(self.fig.add_axes([c1_x, 0.632, cw, 0.036], facecolor=PANEL), section="artifacts")
        self.btn_readout = self._button(ax_readout, "Readout errors: OFF")
        self.btn_readout.on_clicked(self._toggle_readout)

        self.row_readout_prob = self._settings_slider_row(c1_x, 0.578, cw, "Readout error probability", 0.0, 0.05, 0.005, 0.0005, section="artifacts")

        self._settings_heading(c2_x, 0.85, "Temperature", section="temperature")
        self._settings_label(c2_x, 0.835, "Profile", section="temperature")
        ax_t_mode = self._register_settings_axis(self.fig.add_axes([c2_x, 0.725, cw, 0.10], facecolor=PANEL), section="temperature")
        self.rb_temp_mode = RadioButtons(ax_t_mode, ("Constant", "Sinusoidal", "Linear", "Zigzag", "Step"), active=0)
        self._configure_radio(self.rb_temp_mode)
        self.rb_temp_mode.on_clicked(self._on_temp_mode)

        temp_start = 0.67
        temp_step = 0.040
        self.temp_rows = {
            "base": self._settings_slider_row(c2_x, temp_start - 0 * temp_step, cw, "Base (°C)", -50.0, 120.0, 25.0, 0.5, section="temperature"),
            "amplitude": self._settings_slider_row(c2_x, temp_start - 1 * temp_step, cw, "Amplitude (°C)", 0.0, 80.0, 0.0, 0.5, section="temperature"),
            "period": self._settings_slider_row(c2_x, temp_start - 2 * temp_step, cw, "Period (min)", 1.0, 240.0, 30.0, 1.0, section="temperature"),
            "phase": self._settings_slider_row(c2_x, temp_start - 3 * temp_step, cw, "Phase (deg)", -180.0, 180.0, 0.0, 1.0, section="temperature"),
            "start": self._settings_slider_row(c2_x, temp_start - 4 * temp_step, cw, "Start (°C)", -50.0, 120.0, 25.0, 0.5, section="temperature"),
            "slope": self._settings_slider_row(c2_x, temp_start - 5 * temp_step, cw, "Slope (°C/min)", -2.0, 2.0, 0.0, 0.01, section="temperature"),
            "clamp_min": self._settings_slider_row(c2_x, temp_start - 6 * temp_step, cw, "Clamp min (°C)", -50.0, 120.0, 10.0, 0.5, section="temperature"),
            "clamp_max": self._settings_slider_row(c2_x, temp_start - 7 * temp_step, cw, "Clamp max (°C)", -50.0, 120.0, 40.0, 0.5, section="temperature"),
            "center": self._settings_slider_row(c2_x, temp_start - 8 * temp_step, cw, "Center (°C)", -50.0, 120.0, 25.0, 0.5, section="temperature"),
            "low": self._settings_slider_row(c2_x, temp_start - 9 * temp_step, cw, "Low level (°C)", -50.0, 120.0, 15.0, 0.5, section="temperature"),
            "high": self._settings_slider_row(c2_x, temp_start - 10 * temp_step, cw, "High level (°C)", -50.0, 120.0, 35.0, 0.5, section="temperature"),
            "duty": self._settings_slider_row(c2_x, temp_start - 11 * temp_step, cw, "Duty/Symmetry", 0.10, 0.90, 0.50, 0.01, section="temperature"),
            "noise": self._settings_slider_row(c2_x, temp_start - 12 * temp_step, cw, "Noise σ (°C)", 0.0, 20.0, 0.0, 0.1, section="temperature"),
        }

        self._settings_heading(c3_x, 0.85, "Dose Rate", section="dose")
        self._settings_label(c3_x, 0.835, "Unit", section="dose")
        ax_d_unit = self._register_settings_axis(self.fig.add_axes([c3_x, 0.774, cw, 0.05], facecolor=PANEL), section="dose")
        self.rb_dose_unit = RadioButtons(ax_d_unit, ("Gy/s", "mGy/s"), active=0)
        self._configure_radio(self.rb_dose_unit)
        self.rb_dose_unit.on_clicked(self._on_dose_unit)

        self.row_dose_mag = self._settings_slider_row(c3_x, 0.716, cw, "Magnitude scale", 0.0001, 100.0, 0.001, 0.0001, section="dose")
        self.row_dose_fine = self._settings_slider_row(c3_x, 0.662, cw, "Fine tuning (selected unit)", -5.0, 5.0, 0.0, 0.01, section="dose")

        self._settings_label(c3_x, 0.649, "Profile", section="dose")
        ax_d_mode = self._register_settings_axis(self.fig.add_axes([c3_x, 0.553, cw, 0.09], facecolor=PANEL), section="dose")
        self.rb_dose_mode = RadioButtons(ax_d_mode, ("Constant", "Sinusoidal", "Linear", "Zigzag", "Step"), active=0)
        self._configure_radio(self.rb_dose_mode)
        self.rb_dose_mode.on_clicked(self._on_dose_mode)

        dose_start = 0.498
        dose_step = 0.038
        self.dose_rows = {
            "base": self._settings_slider_row(c3_x, dose_start - 0 * dose_step, cw, "Base (unit/s)", 0.0, 50.0, 0.01, 0.01, section="dose"),
            "amplitude": self._settings_slider_row(c3_x, dose_start - 1 * dose_step, cw, "Amplitude (unit/s)", 0.0, 50.0, 0.0, 0.01, section="dose"),
            "period": self._settings_slider_row(c3_x, dose_start - 2 * dose_step, cw, "Period (min)", 1.0, 240.0, 30.0, 1.0, section="dose"),
            "phase": self._settings_slider_row(c3_x, dose_start - 3 * dose_step, cw, "Phase (deg)", -180.0, 180.0, 0.0, 1.0, section="dose"),
            "start": self._settings_slider_row(c3_x, dose_start - 4 * dose_step, cw, "Start (unit/s)", 0.0, 50.0, 0.01, 0.01, section="dose"),
            "slope": self._settings_slider_row(c3_x, dose_start - 5 * dose_step, cw, "Slope (unit/s/min)", -5.0, 5.0, 0.0, 0.01, section="dose"),
            "clamp_min": self._settings_slider_row(c3_x, dose_start - 6 * dose_step, cw, "Clamp min (unit/s)", 0.0, 50.0, 0.0, 0.01, section="dose"),
            "clamp_max": self._settings_slider_row(c3_x, dose_start - 7 * dose_step, cw, "Clamp max (unit/s)", 0.0, 50.0, 2.0, 0.01, section="dose"),
            "center": self._settings_slider_row(c3_x, dose_start - 8 * dose_step, cw, "Center (unit/s)", 0.0, 50.0, 0.01, 0.01, section="dose"),
            "low": self._settings_slider_row(c3_x, dose_start - 9 * dose_step, cw, "Low level (unit/s)", 0.0, 50.0, 0.005, 0.005, section="dose"),
            "high": self._settings_slider_row(c3_x, dose_start - 10 * dose_step, cw, "High level (unit/s)", 0.0, 50.0, 0.02, 0.005, section="dose"),
            "duty": self._settings_slider_row(c3_x, dose_start - 11 * dose_step, cw, "Duty/Symmetry", 0.10, 0.90, 0.50, 0.01, section="dose"),
            "noise": self._settings_slider_row(c3_x, dose_start - 12 * dose_step, cw, "Noise σ (fraction)", 0.0, 1.0, 0.0, 0.01, section="dose"),
        }

        help_left = c1_x
        help_right = c3_x + cw
        ax_help = self._register_settings_axis(self.fig.add_axes([help_left, 0.05, help_right - help_left, 0.11], facecolor=PANEL), section="core")
        self._panel_style(ax_help)
        ax_help.set_xticks([])
        ax_help.set_yticks([])
        ax_help.text(0.01, 0.92, "Controls & Simulation Guide", transform=ax_help.transAxes, ha="left", va="top", fontsize=8, color=BLUE, fontweight="bold")
        ax_help.text(
            0.01,
            0.75,
            "- Simulation: speed controls simulated time; reset clears all histories and states.\n"
            "- Sensor Parameters: per-sensor radiation and temperature sensitivity; noise is global.\n"
            "- Temperature and Dose Rate: choose profile and tune only relevant parameters.\n"
            "- Dose UI can switch between Gy/s and mGy/s; internal unit remains Gy/s.\n"
            "- Artifacts: SEE adds random jumps; readout errors emulate wrong-channel reads.\n"
            "Recommended start: Constant temperature + Constant dose, low noise, artifacts OFF.",
            transform=ax_help.transAxes,
            ha="left",
            va="top",
            fontsize=7.05,
            color=TEXT,
            linespacing=1.45,
        )

        self._update_temp_rows()
        self._update_dose_rows()
        self._update_artifacts_style()
        self._sync_settings_visibility()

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

        self.state.active_panel = panel
        self._set_nav_active(panel)
        self._sync_settings_visibility()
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
            for ax in (self.ax_ref, self.ax_raw, self.ax_temp):
                ax.relim()
                ax.autoscale_view()

            dose_traces = [self.sim.dose_data[s.name][start:idx] for s in self.sim.sensors]
            y_lo, y_hi = robust_ylim(dose_traces, floor=-np.inf, fallback=(0.0, 1e-4))
            self.ax_dose.set_ylim(y_lo, y_hi)
            self.ax_dose.set_xlim(left=float(x[0]) if x.size else 0.0, right=float(x[-1]) if x.size else 1.0)
            apply_dose_axis_formatter(self.ax_dose)

            self._update_status(idx)

        self.fig.canvas.draw_idle()

    def run(self) -> None:
        """Run the interactive UI loop until the dashboard window closes."""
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
