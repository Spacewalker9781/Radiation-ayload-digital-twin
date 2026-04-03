"""Tkinter-based desktop dashboard with behavior parity and improved usability."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Callable, Dict

import numpy as np

from .config import BG, BLUE, GRID, PALETTES, PANEL, SENSOR_CONFIGS, TEXT
from .simulation.dosimeter import DosimeterSimulator
from .simulation.profiles import ProfileEngine


def _fmt_num(value: float) -> str:
    if abs(value) >= 10000:
        return f"{value:,.0f}"
    if abs(value) >= 100:
        return f"{value:,.2f}"
    if abs(value) >= 1:
        return f"{value:,.3f}"
    return f"{value:.3e}"


class LineChartCanvas(tk.Canvas):
    """Lightweight chart canvas with line/scatter rendering and numeric axes."""

    def __init__(self, master: tk.Misc, title: str, y_label: str) -> None:
        super().__init__(master, bg=PANEL, highlightthickness=1, highlightbackground=GRID)
        self.title = title
        self.y_label = y_label
        self.series: list[dict] = []
        self.max_line_points = 2200
        self.max_scatter_points = 1100
        self.bind("<Configure>", lambda _: self.redraw())

    def set_series(self, series: list[dict]) -> None:
        self.series = series
        self.redraw()

    @staticmethod
    def _segments(xs: np.ndarray, ys: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        finite = np.isfinite(xs) & np.isfinite(ys)
        if not np.any(finite):
            return []
        idx = np.where(finite)[0]
        if idx.size == 0:
            return []

        cuts = np.where(np.diff(idx) > 1)[0]
        out: list[tuple[np.ndarray, np.ndarray]] = []
        start = 0
        for cut in cuts:
            part = idx[start : cut + 1]
            if part.size >= 2:
                out.append((xs[part], ys[part]))
            start = cut + 1
        part = idx[start:]
        if part.size >= 2:
            out.append((xs[part], ys[part]))
        return out

    def _collect_bounds(self) -> tuple[float, float, float, float] | None:
        xs_all: list[np.ndarray] = []
        ys_all: list[np.ndarray] = []
        for item in self.series:
            xs = item["x"]
            ys = item["y"]
            finite = np.isfinite(xs) & np.isfinite(ys)
            if np.any(finite):
                xs_all.append(xs[finite])
                ys_all.append(ys[finite])

        if not xs_all:
            return None

        x = np.concatenate(xs_all)
        y = np.concatenate(ys_all)

        xmin = float(np.min(x))
        xmax = float(np.max(x))
        ymin = float(np.min(y))
        ymax = float(np.max(y))

        if xmax <= xmin:
            xmax = xmin + 1e-6
        if ymax <= ymin:
            span = max(1.0, abs(ymin) * 0.05)
            ymin -= span
            ymax += span

        ypad = (ymax - ymin) * 0.12
        ymin -= ypad
        ymax += ypad
        return xmin, xmax, ymin, ymax

    @staticmethod
    def _format_time_tick(hours_value: float, span_hours: float) -> str:
        if span_hours <= 0.4:
            total_seconds = max(0, int(round(hours_value * 3600.0)))
            mins = total_seconds // 60
            secs = total_seconds % 60
            return f"{mins:02d}:{secs:02d}"
        if span_hours <= 6.0:
            total_minutes = max(0, int(round(hours_value * 60.0)))
            hrs = total_minutes // 60
            mins = total_minutes % 60
            return f"{hrs:02d}:{mins:02d}"
        return f"{hours_value:.1f}h"

    @staticmethod
    def _minmax_decimate(px: np.ndarray, py: np.ndarray, max_points: int) -> tuple[np.ndarray, np.ndarray]:
        if px.size <= max_points or max_points < 8:
            return px, py

        buckets = max(1, max_points // 2)
        edges = np.linspace(0, px.size, buckets + 1, dtype=int)
        keep: list[int] = [0]

        for i in range(buckets):
            start = edges[i]
            end = edges[i + 1]
            if end - start <= 0:
                continue
            y_part = py[start:end]
            if y_part.size == 0:
                continue

            min_idx = start + int(np.argmin(y_part))
            max_idx = start + int(np.argmax(y_part))
            if min_idx <= max_idx:
                keep.extend([min_idx, max_idx])
            else:
                keep.extend([max_idx, min_idx])

        keep.append(px.size - 1)
        idx = np.array(sorted(set(keep)), dtype=int)
        return px[idx], py[idx]

    def redraw(self) -> None:
        self.delete("all")

        w = max(1, self.winfo_width())
        h = max(1, self.winfo_height())
        left, right, top, bottom = 74, 12, 28, 50
        pw = max(1, w - left - right)
        ph = max(1, h - top - bottom)

        self.create_text(10, 12, text=self.title, anchor="w", fill=TEXT, font=("Segoe UI", 10, "bold"))
        y_label_x = max(14, left - 48)
        self.create_text(y_label_x, top + ph / 2, text=self.y_label, anchor="center", fill="#9AA4B2", angle=90, font=("Segoe UI", 8))
        self.create_text(left + pw // 2, h - 4, text="Time (simulation hours)", anchor="s", fill="#9AA4B2", font=("Segoe UI", 8))
        self.create_rectangle(left, top, left + pw, top + ph, outline=GRID)

        bounds = self._collect_bounds()
        if bounds is None:
            return
        xmin, xmax, ymin, ymax = bounds

        self.create_text(left - 8, top, text=_fmt_num(ymax), anchor="e", fill="#9AA4B2", font=("Consolas", 8))
        self.create_text(left - 8, top + ph / 2, text=_fmt_num((ymax + ymin) / 2.0), anchor="e", fill="#9AA4B2", font=("Consolas", 8))
        self.create_text(left - 8, top + ph, text=_fmt_num(ymin), anchor="e", fill="#9AA4B2", font=("Consolas", 8))
        self.create_line(left, top + ph / 2, left + pw, top + ph / 2, fill=GRID, dash=(2, 3))

        tick_count = max(3, min(6, pw // 140))
        span_hours = xmax - xmin
        for i in range(tick_count + 1):
            frac = i / tick_count
            x_tick = left + frac * pw
            t_value = xmin + frac * span_hours
            self.create_line(x_tick, top + ph, x_tick, top + ph + 4, fill=GRID)
            self.create_text(
                x_tick,
                top + ph + 8,
                text=self._format_time_tick(t_value, span_hours),
                anchor="n",
                fill="#9AA4B2",
                font=("Consolas", 8),
            )

        def map_x(values: np.ndarray) -> np.ndarray:
            return left + (values - xmin) / (xmax - xmin) * pw

        def map_y(values: np.ndarray) -> np.ndarray:
            return top + (1.0 - (values - ymin) / (ymax - ymin)) * ph

        for item in self.series:
            xs = item["x"]
            ys = item["y"]
            color = item["color"]
            kind = item.get("kind", "line")

            if kind == "scatter":
                finite = np.isfinite(xs) & np.isfinite(ys)
                if not np.any(finite):
                    continue
                xs_f = xs[finite]
                ys_f = ys[finite]
                px = map_x(xs_f)
                py = map_y(ys_f)
                stride = max(1, px.size // max(200, self.max_scatter_points))
                for xpt, ypt in zip(px[::stride], py[::stride]):
                    self.create_oval(xpt - 1, ypt - 1, xpt + 1, ypt + 1, fill=color, outline=color)
                continue

            for xseg, yseg in self._segments(xs, ys):
                px = map_x(xseg)
                py = map_y(yseg)
                px, py = self._minmax_decimate(px, py, max(300, self.max_line_points))
                points = np.column_stack([px, py]).ravel().tolist()
                self.create_line(points, fill=color, width=1.5)


class TkDashboard:
    """Tkinter dashboard preserving previous simulation behavior with cleaner UX."""

    TEMP_VISIBLE = {
        "constant": {"base", "noise"},
        "sinusoidal": {"base", "amplitude", "period", "phase", "noise"},
        "linear": {"start", "slope", "clamp_min", "clamp_max", "noise"},
        "zigzag": {"center", "amplitude", "period", "duty", "noise"},
        "step": {"low", "high", "period", "duty", "noise"},
    }
    DOSE_VISIBLE = {
        "constant": {"base", "noise"},
        "sinusoidal": {"base", "amplitude", "period", "phase", "noise"},
        "linear": {"start", "slope", "clamp_min", "clamp_max", "noise"},
        "zigzag": {"center", "amplitude", "period", "duty", "noise"},
        "step": {"low", "high", "period", "duty", "noise"},
    }

    def __init__(self, sim: DosimeterSimulator) -> None:
        self.sim = sim
        self.profile = ProfileEngine()

        self.running = False
        self.current_idx = 0
        self.after_id: str | None = None

        self.temp_hist = np.full(len(sim.time), np.nan)
        self.dose_input_hist = np.full(len(sim.time), np.nan)

        self.root = tk.Tk()
        self.root.title("Floating Gate Dosimeter")
        self.root.geometry("1540x940")
        self.root.configure(bg=BG)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.status_text = tk.StringVar(value="Stopped")
        self.feedback_text = tk.StringVar(value="Ready")
        self.palette_name = tk.StringVar(value="Default")
        self.rolling_view = tk.BooleanVar(value=False)
        self.base_temp_coeff_hz_per_c = abs(self.sim.cfg.temp_coeff_hz_per_c)

        self.speed_value = tk.DoubleVar(value=50.0)
        self.noise_value = tk.DoubleVar(value=150.0)

        self.see_enabled = tk.BooleanVar(value=False)
        self.see_rate = tk.DoubleVar(value=2.0)
        self.see_mag = tk.DoubleVar(value=1000.0)
        self.readout_enabled = tk.BooleanVar(value=False)
        self.readout_prob = tk.DoubleVar(value=0.005)
        self.see_targets = {s.name: tk.BooleanVar(value=True) for s in SENSOR_CONFIGS}
        self.readout_targets = {s.name: tk.BooleanVar(value=True) for s in SENSOR_CONFIGS}

        self.temp_mode = tk.StringVar(value="constant")
        self.dose_mode = tk.StringVar(value="constant")
        self.dose_unit = tk.StringVar(value="Gy/s")
        self._last_dose_unit = "Gy/s"
        self.dose_mag = tk.DoubleVar(value=0.001)
        self.dose_fine = tk.DoubleVar(value=0.0)
        self.graph_window_mode = tk.StringVar(value="Auto")
        self.plot_quality = tk.StringVar(value="Balanced")
        self.plot_point_budget = tk.DoubleVar(value=2200.0)

        self.temp_params: Dict[str, tk.DoubleVar] = {
            "base": tk.DoubleVar(value=25.0),
            "amplitude": tk.DoubleVar(value=0.0),
            "period": tk.DoubleVar(value=30.0),
            "phase": tk.DoubleVar(value=0.0),
            "start": tk.DoubleVar(value=25.0),
            "slope": tk.DoubleVar(value=0.0),
            "clamp_min": tk.DoubleVar(value=10.0),
            "clamp_max": tk.DoubleVar(value=40.0),
            "center": tk.DoubleVar(value=25.0),
            "low": tk.DoubleVar(value=15.0),
            "high": tk.DoubleVar(value=35.0),
            "duty": tk.DoubleVar(value=0.5),
            "noise": tk.DoubleVar(value=0.0),
        }
        self.dose_params: Dict[str, tk.DoubleVar] = {
            "base": tk.DoubleVar(value=0.01),
            "amplitude": tk.DoubleVar(value=0.0),
            "period": tk.DoubleVar(value=30.0),
            "phase": tk.DoubleVar(value=0.0),
            "start": tk.DoubleVar(value=0.01),
            "slope": tk.DoubleVar(value=0.0),
            "clamp_min": tk.DoubleVar(value=0.0),
            "clamp_max": tk.DoubleVar(value=2.0),
            "center": tk.DoubleVar(value=0.01),
            "low": tk.DoubleVar(value=0.005),
            "high": tk.DoubleVar(value=0.02),
            "duty": tk.DoubleVar(value=0.5),
            "noise": tk.DoubleVar(value=0.0),
        }

        self.rad_values = {s.name: tk.DoubleVar(value=s.radiation_sensitivity) for s in SENSOR_CONFIGS}
        self.temp_gain_values = {
            s.name: tk.DoubleVar(value=self.base_temp_coeff_hz_per_c * s.temperature_sensitivity)
            for s in SENSOR_CONFIGS
        }

        self.temp_rows: Dict[str, tk.Frame] = {}
        self.dose_rows: Dict[str, tk.Frame] = {}
        self._row_refreshers: list[Callable[[], None]] = []

        self.chart_ref: LineChartCanvas
        self.chart_raw: LineChartCanvas
        self.chart_dose: LineChartCanvas
        self.chart_temp: LineChartCanvas
        self.summary_label: tk.Label
        self.legend_sensor_labels: list[tk.Label] = []
        self.legend_temp_label: tk.Label | None = None

        self._build_ui()
        self.plot_point_budget.trace_add("write", lambda *_: (not self.running) and self._refresh_graphs())

    def _set_feedback(self, text: str) -> None:
        self.feedback_text.set(text)

    def _label(self, master: tk.Misc, text: str, *, fg: str = TEXT, bold: bool = False) -> tk.Label:
        font = ("Segoe UI", 10, "bold") if bold else ("Segoe UI", 10)
        return tk.Label(master, text=text, bg=PANEL, fg=fg, font=font)

    def _create_scale_row(
        self,
        master: tk.Misc,
        text: str,
        var: tk.DoubleVar,
        lo: float,
        hi: float,
        *,
        res: float = 0.01,
        feedback_key: str,
        unit: str = "",
        help_text: str = "",
        unit_provider: Callable[[], str] | None = None,
    ) -> tk.Frame:
        row = tk.Frame(master, bg=PANEL)
        row.pack(fill="x", pady=(0, 4))

        top = tk.Frame(row, bg=PANEL)
        top.pack(fill="x")
        tk.Label(top, text=text, bg=PANEL, fg=TEXT, font=("Segoe UI", 10)).pack(side="left")
        value_lbl = tk.Label(top, text="", bg=PANEL, fg="#7EE787", font=("Consolas", 9))
        value_lbl.pack(side="right")

        def _effective_unit() -> str:
            if unit_provider is not None:
                return unit_provider()
            return unit

        def _fmt_with_unit(value: float) -> str:
            current_unit = _effective_unit().strip()
            if not current_unit:
                return _fmt_num(value)
            return f"{_fmt_num(value)} {current_unit}"

        def _refresh_value_label() -> None:
            value_lbl.configure(text=_fmt_with_unit(var.get()))

        _refresh_value_label()
        self._row_refreshers.append(_refresh_value_label)

        def on_change(_value: str) -> None:
            _refresh_value_label()
            self._set_feedback(f"{feedback_key} -> {_fmt_with_unit(var.get())}")

        scale = tk.Scale(
            row,
            variable=var,
            from_=lo,
            to=hi,
            resolution=res,
            orient="horizontal",
            bg=PANEL,
            fg=TEXT,
            troughcolor=GRID,
            highlightthickness=0,
            bd=0,
            activebackground=BLUE,
            length=250,
            command=on_change,
        )
        scale.pack(fill="x")
        if help_text:
            tk.Label(row, text=help_text, bg=PANEL, fg="#9AA4B2", font=("Segoe UI", 8)).pack(anchor="w", pady=(0, 1))
        return row

    def _refresh_row_value_labels(self) -> None:
        for refresh in self._row_refreshers:
            refresh()

    def _create_collapsible_panel(
        self,
        parent: tk.Misc,
        title: str,
        *,
        expanded: bool = True,
        padx: int = 10,
        pady: int = 10,
    ) -> tuple[tk.Frame, tk.Frame]:
        shell = tk.Frame(parent, bg=PANEL, highlightthickness=1, highlightbackground=GRID, padx=padx, pady=pady)
        header = tk.Frame(shell, bg=PANEL)
        header.pack(fill="x")

        body = tk.Frame(shell, bg=PANEL)
        state = {"open": expanded}

        button = tk.Button(
            header,
            text="",
            bg=PANEL,
            fg=BLUE,
            activebackground=PANEL,
            activeforeground=BLUE,
            bd=0,
            font=("Segoe UI", 10, "bold"),
            padx=0,
            pady=0,
            anchor="w",
        )
        button.pack(side="left", anchor="w")

        def sync_label() -> None:
            marker = "▼" if state["open"] else "▶"
            button.configure(text=f"{marker} {title}")

        def toggle() -> None:
            state["open"] = not state["open"]
            if state["open"]:
                body.pack(fill="both", expand=True, pady=(6, 0))
            else:
                body.pack_forget()
            sync_label()

        button.configure(command=toggle)
        sync_label()
        if expanded:
            body.pack(fill="both", expand=True, pady=(6, 0))
        return shell, body

    def _make_scrollable_settings(self, parent: tk.Frame) -> tk.Frame:
        shell = tk.Frame(parent, bg=BG)
        shell.pack(fill="both", expand=True)

        canvas = tk.Canvas(shell, bg=BG, highlightthickness=0)
        vbar = tk.Scrollbar(shell, orient="vertical", command=canvas.yview, width=14)
        hbar = tk.Scrollbar(shell, orient="horizontal", command=canvas.xview, width=14)
        canvas.configure(yscrollcommand=vbar.set, xscrollcommand=hbar.set)

        vbar.pack(side="right", fill="y")
        hbar.pack(side="bottom", fill="x")
        canvas.pack(side="left", fill="both", expand=True)

        body = tk.Frame(canvas, bg=BG)
        window_id = canvas.create_window((0, 0), window=body, anchor="nw")

        def on_body_configure(_event) -> None:
            canvas.configure(scrollregion=canvas.bbox("all"))

        def on_canvas_configure(event) -> None:
            canvas.itemconfigure(window_id, width=event.width)

        body.bind("<Configure>", on_body_configure)
        canvas.bind("<Configure>", on_canvas_configure)

        def on_wheel(event) -> None:
            step = -1 if event.delta > 0 else 1
            canvas.yview_scroll(step, "units")

        canvas.bind("<MouseWheel>", on_wheel)
        return body

    def _sync_artifact_targets(self) -> None:
        self.sim.see_targets = {name: bool(var.get()) for name, var in self.see_targets.items()}
        self.sim.readout_targets = {name: bool(var.get()) for name, var in self.readout_targets.items()}

    def _set_all_targets(self, *, see: bool | None = None, readout: bool | None = None) -> None:
        for sensor in SENSOR_CONFIGS:
            if see is not None:
                self.see_targets[sensor.name].set(see)
            if readout is not None:
                self.readout_targets[sensor.name].set(readout)
        self._sync_artifact_targets()

    def _set_targets_by_location(self, location: str) -> None:
        for sensor in SENSOR_CONFIGS:
            enabled = sensor.location == location
            self.see_targets[sensor.name].set(enabled)
            self.readout_targets[sensor.name].set(enabled)
        self._sync_artifact_targets()
        self._set_feedback(f"Artifact targets -> {location}")

    def _refresh_palette_visuals(self) -> None:
        palette = PALETTES[self.palette_name.get()]
        for i, lbl in enumerate(self.legend_sensor_labels):
            lbl.configure(fg=palette["sensors"][i])
        if self.legend_temp_label is not None:
            self.legend_temp_label.configure(fg=palette["temperature"])
        if not self.running:
            self._refresh_graphs()

    def _on_dose_unit_changed(self) -> None:
        old_unit = self._last_dose_unit
        new_unit = self.dose_unit.get()
        if old_unit == new_unit:
            return

        factor = 1000.0 if old_unit == "Gy/s" and new_unit == "mGy/s" else 0.001
        scaled_keys = (
            "base",
            "amplitude",
            "start",
            "slope",
            "clamp_min",
            "clamp_max",
            "center",
            "low",
            "high",
        )
        for key in scaled_keys:
            self.dose_params[key].set(self.dose_params[key].get() * factor)
        self.dose_fine.set(self.dose_fine.get() * factor)

        self._last_dose_unit = new_unit
        self._refresh_row_value_labels()
        self._set_feedback(f"Dose unit -> {new_unit} (values rescaled to preserve physical dose)")
        if not self.running:
            self._refresh_graphs()

    def _on_graph_window_changed(self) -> None:
        self._set_feedback(f"Graph window -> {self.graph_window_mode.get()}")
        if not self.running:
            self._refresh_graphs()

    def _on_plot_quality_changed(self) -> None:
        quality = self.plot_quality.get()
        if quality == "Fast":
            self.plot_point_budget.set(1200.0)
        elif quality == "Detail":
            self.plot_point_budget.set(4200.0)
        else:
            self.plot_point_budget.set(2200.0)
        self._set_feedback(f"Plot quality -> {quality}")
        if not self.running:
            self._refresh_graphs()

    def _build_ui(self) -> None:
        title = tk.Label(
            self.root,
            text="Floating Gate Dosimeter Dashboard",
            bg=BG,
            fg="#E6EDF3",
            font=("Segoe UI", 24, "bold"),
        )
        title.pack(anchor="w", padx=14, pady=(10, 8))

        notebook = ttk.Notebook(self.root)
        notebook.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        graph_tab = tk.Frame(notebook, bg=BG)
        settings_tab = tk.Frame(notebook, bg=BG)
        notebook.add(graph_tab, text="Graph")
        notebook.add(settings_tab, text="Settings")

        self._build_graph_tab(graph_tab)
        self._build_settings_tab(settings_tab)

    def _build_graph_tab(self, parent: tk.Frame) -> None:
        toolbar = tk.Frame(parent, bg=PANEL, highlightthickness=1, highlightbackground=GRID)
        toolbar.pack(fill="x", pady=(0, 8))

        def btn(text: str, cmd) -> None:
            tk.Button(
                toolbar,
                text=text,
                command=cmd,
                bg="#21262D",
                fg=TEXT,
                activebackground=BLUE,
                activeforeground="#FFFFFF",
                bd=0,
                padx=10,
                pady=6,
            ).pack(side="left", padx=(8, 0), pady=8)

        btn("Start", self.start)
        btn("Pause", self.pause)
        btn("Reset", self.reset)

        tk.Label(toolbar, text="Simulation speed (x realtime)", bg=PANEL, fg=TEXT, font=("Segoe UI", 10)).pack(side="left", padx=(14, 0))
        tk.Scale(
            toolbar,
            variable=self.speed_value,
            from_=1.0,
            to=200.0,
            resolution=1.0,
            orient="horizontal",
            bg=PANEL,
            fg=TEXT,
            troughcolor=GRID,
            highlightthickness=0,
            bd=0,
            activebackground=BLUE,
            length=220,
            command=lambda _v: self._set_feedback(f"Simulation speed -> {self.speed_value.get():.1f}x realtime"),
        ).pack(side="left", padx=(6, 12))
        tk.Label(
            toolbar,
            text="Higher values advance simulation time faster per update.",
            bg=PANEL,
            fg="#9AA4B2",
            font=("Segoe UI", 8),
        ).pack(side="left", padx=(0, 8))

        tk.Checkbutton(
            toolbar,
            text="Follow Latest (30 min)",
            variable=self.rolling_view,
            bg=PANEL,
            fg=TEXT,
            selectcolor=PANEL,
            activebackground=PANEL,
            activeforeground=TEXT,
            command=lambda: (
                self._set_feedback("View -> Follow latest 30 min" if self.rolling_view.get() else "View -> Auto"),
                (not self.running) and self._refresh_graphs(),
            ),
        ).pack(side="left")

        graph_ctrl = tk.Frame(toolbar, bg=PANEL)
        graph_ctrl.pack(side="left", padx=(12, 0))

        tk.Label(graph_ctrl, text="Window", bg=PANEL, fg=TEXT, font=("Segoe UI", 9)).pack(side="left", padx=(0, 4))
        window_box = ttk.Combobox(
            graph_ctrl,
            textvariable=self.graph_window_mode,
            values=["Auto", "Full", "2 h", "1 h", "30 min", "10 min"],
            width=8,
            state="readonly",
        )
        window_box.pack(side="left", padx=(0, 8))
        window_box.bind("<<ComboboxSelected>>", lambda _e: self._on_graph_window_changed())

        tk.Label(graph_ctrl, text="Quality", bg=PANEL, fg=TEXT, font=("Segoe UI", 9)).pack(side="left", padx=(0, 4))
        quality_box = ttk.Combobox(
            graph_ctrl,
            textvariable=self.plot_quality,
            values=["Fast", "Balanced", "Detail"],
            width=9,
            state="readonly",
        )
        quality_box.pack(side="left", padx=(0, 8))
        quality_box.bind("<<ComboboxSelected>>", lambda _e: self._on_plot_quality_changed())

        tk.Label(graph_ctrl, text="Palette", bg=PANEL, fg=TEXT, font=("Segoe UI", 9)).pack(side="left", padx=(0, 4))
        palette_box = ttk.Combobox(
            graph_ctrl,
            textvariable=self.palette_name,
            values=list(PALETTES.keys()),
            width=10,
            state="readonly",
        )
        palette_box.pack(side="left")
        palette_box.bind(
            "<<ComboboxSelected>>",
            lambda _e: (self._set_feedback(f"Palette -> {self.palette_name.get()}"), self._refresh_palette_visuals()),
        )

        tk.Label(toolbar, textvariable=self.status_text, bg=PANEL, fg="#7EE787", font=("Segoe UI", 10, "bold")).pack(
            side="right", padx=12
        )

        feedback = tk.Frame(parent, bg=PANEL, highlightthickness=1, highlightbackground=GRID)
        feedback.pack(fill="x", pady=(0, 8))
        tk.Label(feedback, text="Last change:", bg=PANEL, fg=BLUE, font=("Segoe UI", 10, "bold")).pack(side="left", padx=10, pady=6)
        tk.Label(feedback, textvariable=self.feedback_text, bg=PANEL, fg=TEXT, font=("Consolas", 10)).pack(side="left", padx=(0, 10))

        legend = tk.Frame(parent, bg=PANEL, highlightthickness=1, highlightbackground=GRID)
        legend.pack(fill="x", pady=(0, 8))
        tk.Label(legend, text="Legend", bg=PANEL, fg=BLUE, font=("Segoe UI", 10, "bold")).pack(side="left", padx=10)
        self.legend_sensor_labels = []
        for i, sensor in enumerate(SENSOR_CONFIGS):
            c = PALETTES[self.palette_name.get()]["sensors"][i]
            label = tk.Label(legend, text=sensor.name, bg=PANEL, fg=c, font=("Segoe UI", 10, "bold"))
            label.pack(side="left", padx=16)
            self.legend_sensor_labels.append(label)
        self.legend_temp_label = tk.Label(
            legend,
            text="Temperature",
            bg=PANEL,
            fg=PALETTES[self.palette_name.get()]["temperature"],
            font=("Segoe UI", 10, "bold"),
        )
        self.legend_temp_label.pack(side="left", padx=16)

        charts = tk.Frame(parent, bg=BG)
        charts.pack(fill="both", expand=True)
        charts.grid_columnconfigure(0, weight=1)
        charts.grid_columnconfigure(1, weight=1)
        charts.grid_rowconfigure(0, weight=1)
        charts.grid_rowconfigure(1, weight=1)

        self.chart_ref = LineChartCanvas(charts, "Reference Channel", "Frequency (Hz)")
        self.chart_raw = LineChartCanvas(charts, "Raw Oscillator Frequency", "Frequency (Hz)")
        self.chart_dose = LineChartCanvas(charts, "Dose Rate (Smoothed)", "Dose rate (Gy/s)")
        self.chart_temp = LineChartCanvas(charts, "Input Temperature", "Temperature (degC)")

        self.chart_ref.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)
        self.chart_raw.grid(row=0, column=1, sticky="nsew", padx=6, pady=6)
        self.chart_dose.grid(row=1, column=0, sticky="nsew", padx=6, pady=6)
        self.chart_temp.grid(row=1, column=1, sticky="nsew", padx=6, pady=6)

        summary = tk.Frame(parent, bg=PANEL, highlightthickness=1, highlightbackground=GRID)
        summary.pack(fill="x", pady=(8, 0))
        self.summary_label = tk.Label(summary, bg=PANEL, fg=TEXT, justify="left", font=("Consolas", 10))
        self.summary_label.pack(anchor="w", padx=10, pady=8)

    def _build_settings_tab(self, parent: tk.Frame) -> None:
        body = self._make_scrollable_settings(parent)

        top = tk.Frame(body, bg=BG)
        top.pack(fill="both", expand=True)

        left_shell, left = self._create_collapsible_panel(top, "Simulation and Sensors", expanded=True)
        mid_shell, mid = self._create_collapsible_panel(top, "Temperature", expanded=True)
        right_shell, right = self._create_collapsible_panel(top, "Dose", expanded=True)
        left_shell.pack(side="left", fill="both", expand=True, padx=6, pady=6)
        mid_shell.pack(side="left", fill="both", expand=True, padx=6, pady=6)
        right_shell.pack(side="left", fill="both", expand=True, padx=6, pady=6)

        sim_shell, sim_section = self._create_collapsible_panel(left, "Simulation", expanded=True, padx=0, pady=0)
        sim_shell.pack(fill="x")
        self._create_scale_row(
            sim_section,
            "Global measurement noise sigma (Hz)",
            self.noise_value,
            0.0,
            600.0,
            res=5.0,
            feedback_key="Noise",
            unit="Hz",
            help_text="Sensor noise standard deviation applied to all channels.",
        )

        sensors_shell, sensors_section = self._create_collapsible_panel(left, "Sensor Parameters", expanded=True, padx=0, pady=0)
        sensors_shell.pack(fill="x", pady=(8, 0))
        for sensor in SENSOR_CONFIGS:
            self._label(sensors_section, sensor.name, bold=True).pack(anchor="w", pady=(4, 0))
            self._create_scale_row(
                sensors_section,
                "Radiation (Hz/Gy)",
                self.rad_values[sensor.name],
                10000.0,
                220000.0,
                res=1000.0,
                feedback_key=f"{sensor.name} rad",
                unit="Hz/Gy",
            )
            self._create_scale_row(
                sensors_section,
                "Temperature sensitivity (Hz/°C)",
                self.temp_gain_values[sensor.name],
                200.0,
                1500.0,
                res=1.0,
                feedback_key=f"{sensor.name} temp Hz/°C",
                unit="Hz/°C",
            )

        temp_shell, temp_section = self._create_collapsible_panel(mid, "Temperature Profile", expanded=True, padx=0, pady=0)
        temp_shell.pack(fill="x")
        mode_row = tk.Frame(temp_section, bg=PANEL)
        mode_row.pack(fill="x", pady=(0, 6))

        def on_temp_mode() -> None:
            self._apply_temp_mode_visibility()
            self._set_feedback(f"Temp mode -> {self.temp_mode.get()}")
            if not self.running:
                self._refresh_graphs()

        tk.Label(mode_row, text="Profile:", bg=PANEL, fg=TEXT).pack(side="left")
        temp_mode_display = tk.StringVar(value=self.temp_mode.get().title())
        temp_mode_box = ttk.Combobox(
            mode_row,
            textvariable=temp_mode_display,
            values=["Constant", "Sinusoidal", "Linear", "Zigzag", "Step"],
            width=14,
            state="readonly",
        )
        temp_mode_box.pack(side="left", padx=(8, 0))
        temp_mode_box.bind(
            "<<ComboboxSelected>>",
            lambda _e: (self.temp_mode.set(temp_mode_display.get().lower()), on_temp_mode()),
        )

        self.temp_rows["base"] = self._create_scale_row(temp_section, "Base (degC)", self.temp_params["base"], -50.0, 120.0, res=0.5, feedback_key="Temp base", unit="degC", help_text="Baseline ambient temperature for the selected profile.")
        self.temp_rows["amplitude"] = self._create_scale_row(temp_section, "Amplitude (degC)", self.temp_params["amplitude"], 0.0, 80.0, res=0.5, feedback_key="Temp amplitude", unit="degC", help_text="Peak variation around the profile center or base.")
        self.temp_rows["period"] = self._create_scale_row(temp_section, "Period (min)", self.temp_params["period"], 1.0, 240.0, res=1.0, feedback_key="Temp period", unit="min")
        self.temp_rows["phase"] = self._create_scale_row(temp_section, "Phase (deg)", self.temp_params["phase"], -180.0, 180.0, res=1.0, feedback_key="Temp phase", unit="deg")
        self.temp_rows["start"] = self._create_scale_row(temp_section, "Start (degC)", self.temp_params["start"], -50.0, 120.0, res=0.5, feedback_key="Temp start", unit="degC")
        self.temp_rows["slope"] = self._create_scale_row(temp_section, "Slope (degC/min)", self.temp_params["slope"], -2.0, 2.0, res=0.01, feedback_key="Temp slope", unit="degC/min", help_text="Rate of temperature change per simulation minute.")
        self.temp_rows["clamp_min"] = self._create_scale_row(temp_section, "Clamp min (degC)", self.temp_params["clamp_min"], -50.0, 120.0, res=0.5, feedback_key="Temp clamp min", unit="degC")
        self.temp_rows["clamp_max"] = self._create_scale_row(temp_section, "Clamp max (degC)", self.temp_params["clamp_max"], -50.0, 120.0, res=0.5, feedback_key="Temp clamp max", unit="degC")
        self.temp_rows["center"] = self._create_scale_row(temp_section, "Center (degC)", self.temp_params["center"], -50.0, 120.0, res=0.5, feedback_key="Temp center", unit="degC")
        self.temp_rows["low"] = self._create_scale_row(temp_section, "Low level (degC)", self.temp_params["low"], -50.0, 120.0, res=0.5, feedback_key="Temp low", unit="degC")
        self.temp_rows["high"] = self._create_scale_row(temp_section, "High level (degC)", self.temp_params["high"], -50.0, 120.0, res=0.5, feedback_key="Temp high", unit="degC")
        self.temp_rows["duty"] = self._create_scale_row(temp_section, "Duty cycle", self.temp_params["duty"], 0.1, 0.9, res=0.01, feedback_key="Temp duty", unit="ratio", help_text="Controls low-vs-high duration for step and zigzag profiles.")
        self.temp_rows["noise"] = self._create_scale_row(temp_section, "Noise sigma (degC)", self.temp_params["noise"], 0.0, 20.0, res=0.1, feedback_key="Temp noise", unit="degC", help_text="Random variation added on top of the temperature profile.")

        dose_shell, dose_section = self._create_collapsible_panel(right, "Dose Rate", expanded=True, padx=0, pady=0)
        dose_shell.pack(fill="x")
        dose_mode_row = tk.Frame(dose_section, bg=PANEL)
        dose_mode_row.pack(fill="x", pady=(0, 6))

        def on_dose_mode() -> None:
            self._apply_dose_mode_visibility()
            self._set_feedback(f"Dose mode -> {self.dose_mode.get()}")
            if not self.running:
                self._refresh_graphs()

        tk.Label(dose_mode_row, text="Profile:", bg=PANEL, fg=TEXT).pack(side="left")
        dose_mode_display = tk.StringVar(value=self.dose_mode.get().title())
        dose_mode_box = ttk.Combobox(
            dose_mode_row,
            textvariable=dose_mode_display,
            values=["Constant", "Sinusoidal", "Linear", "Zigzag", "Step"],
            width=14,
            state="readonly",
        )
        dose_mode_box.pack(side="left", padx=(8, 0))
        dose_mode_box.bind(
            "<<ComboboxSelected>>",
            lambda _e: (self.dose_mode.set(dose_mode_display.get().lower()), on_dose_mode()),
        )

        unit_row = tk.Frame(dose_section, bg=PANEL)
        unit_row.pack(fill="x", pady=(0, 6))
        tk.Label(unit_row, text="Unit:", bg=PANEL, fg=TEXT).pack(side="left")
        unit_box = ttk.Combobox(unit_row, textvariable=self.dose_unit, values=["Gy/s", "mGy/s"], width=8, state="readonly")
        unit_box.pack(side="left", padx=8)
        unit_box.bind("<<ComboboxSelected>>", lambda _e: self._on_dose_unit_changed())

        self._create_scale_row(
            dose_section,
            "Profile gain",
            self.dose_mag,
            0.0001,
            100.0,
            res=0.0001,
            feedback_key="Dose gain",
            unit="x",
            help_text="Gain applied to the generated profile before output offset.",
        )
        self._create_scale_row(
            dose_section,
            "Output offset",
            self.dose_fine,
            -5.0,
            5.0,
            res=0.01,
            feedback_key="Dose offset",
            unit_provider=lambda: self.dose_unit.get(),
            help_text="Small additive offset after profile gain.",
        )

        self.dose_rows["base"] = self._create_scale_row(dose_section, "Base (unit/s)", self.dose_params["base"], 0.0, 50.0, res=0.01, feedback_key="Dose base", unit_provider=lambda: self.dose_unit.get(), help_text="Baseline dose rate before profile shaping.")
        self.dose_rows["amplitude"] = self._create_scale_row(dose_section, "Amplitude (unit/s)", self.dose_params["amplitude"], 0.0, 50.0, res=0.01, feedback_key="Dose amplitude", unit_provider=lambda: self.dose_unit.get(), help_text="Peak variation added around base or center.")
        self.dose_rows["period"] = self._create_scale_row(dose_section, "Period (min)", self.dose_params["period"], 1.0, 240.0, res=1.0, feedback_key="Dose period", unit="min")
        self.dose_rows["phase"] = self._create_scale_row(dose_section, "Phase (deg)", self.dose_params["phase"], -180.0, 180.0, res=1.0, feedback_key="Dose phase", unit="deg")
        self.dose_rows["start"] = self._create_scale_row(dose_section, "Start (unit/s)", self.dose_params["start"], 0.0, 50.0, res=0.01, feedback_key="Dose start", unit_provider=lambda: self.dose_unit.get())
        self.dose_rows["slope"] = self._create_scale_row(dose_section, "Slope (unit/s/min)", self.dose_params["slope"], -5.0, 5.0, res=0.01, feedback_key="Dose slope", unit_provider=lambda: f"{self.dose_unit.get()}/min", help_text="Rate of dose-rate change per simulation minute.")
        self.dose_rows["clamp_min"] = self._create_scale_row(dose_section, "Clamp min (unit/s)", self.dose_params["clamp_min"], 0.0, 50.0, res=0.01, feedback_key="Dose clamp min", unit_provider=lambda: self.dose_unit.get())
        self.dose_rows["clamp_max"] = self._create_scale_row(dose_section, "Clamp max (unit/s)", self.dose_params["clamp_max"], 0.0, 50.0, res=0.01, feedback_key="Dose clamp max", unit_provider=lambda: self.dose_unit.get())
        self.dose_rows["center"] = self._create_scale_row(dose_section, "Center (unit/s)", self.dose_params["center"], 0.0, 50.0, res=0.01, feedback_key="Dose center", unit_provider=lambda: self.dose_unit.get())
        self.dose_rows["low"] = self._create_scale_row(dose_section, "Low level (unit/s)", self.dose_params["low"], 0.0, 50.0, res=0.005, feedback_key="Dose low", unit_provider=lambda: self.dose_unit.get())
        self.dose_rows["high"] = self._create_scale_row(dose_section, "High level (unit/s)", self.dose_params["high"], 0.0, 50.0, res=0.005, feedback_key="Dose high", unit_provider=lambda: self.dose_unit.get())
        self.dose_rows["duty"] = self._create_scale_row(dose_section, "Duty cycle", self.dose_params["duty"], 0.1, 0.9, res=0.01, feedback_key="Dose duty", unit="ratio", help_text="Controls low-vs-high duration for step and zigzag profiles.")
        self.dose_rows["noise"] = self._create_scale_row(dose_section, "Relative noise (sigma)", self.dose_params["noise"], 0.0, 1.0, res=0.01, feedback_key="Dose noise", unit="fraction", help_text="Multiplicative random noise on the generated dose signal.")

        artifact_shell, artifact_panel = self._create_collapsible_panel(body, "Artifacts (independent from dose profile)", expanded=False)
        artifact_shell.pack(fill="x", padx=6, pady=(0, 6))

        artifact_top = tk.Frame(artifact_panel, bg=PANEL)
        artifact_top.pack(fill="x")

        left_controls = tk.Frame(artifact_top, bg=PANEL)
        left_controls.pack(side="left", fill="x", expand=True)

        tk.Checkbutton(
            left_controls,
            text="Enable SEE events",
            variable=self.see_enabled,
            bg=PANEL,
            fg=TEXT,
            selectcolor=PANEL,
            activebackground=PANEL,
            activeforeground=TEXT,
            command=lambda: self._set_feedback("SEE events -> ON" if self.see_enabled.get() else "SEE events -> OFF"),
        ).pack(anchor="w")
        self._create_scale_row(
            left_controls,
            "SEE rate (/hr)",
            self.see_rate,
            0.0,
            20.0,
            res=0.5,
            feedback_key="SEE rate",
            unit="/hr",
            help_text="Average number of SEE events per hour when enabled.",
        )
        self._create_scale_row(left_controls, "SEE magnitude (Hz)", self.see_mag, 50.0, 5000.0, res=10.0, feedback_key="SEE mag", unit="Hz")

        tk.Checkbutton(
            left_controls,
            text="Enable readout errors",
            variable=self.readout_enabled,
            bg=PANEL,
            fg=TEXT,
            selectcolor=PANEL,
            activebackground=PANEL,
            activeforeground=TEXT,
            command=lambda: self._set_feedback("Readout errors -> ON" if self.readout_enabled.get() else "Readout errors -> OFF"),
        ).pack(anchor="w", pady=(6, 0))
        self._create_scale_row(
            left_controls,
            "Readout error probability",
            self.readout_prob,
            0.0,
            0.05,
            res=0.0005,
            feedback_key="Readout p",
            unit="fraction",
            help_text="Probability of a readout fault on each update step.",
        )

        right_targets = tk.Frame(artifact_top, bg=PANEL)
        right_targets.pack(side="left", fill="both", expand=True, padx=(18, 0))

        self._label(right_targets, "Artifact targets per sensor", fg=BLUE, bold=True).pack(anchor="w", pady=(0, 4))

        quick = tk.Frame(right_targets, bg=PANEL)
        quick.pack(fill="x", pady=(0, 6))

        def quick_btn(text: str, cmd) -> None:
            tk.Button(
                quick,
                text=text,
                command=cmd,
                bg="#21262D",
                fg=TEXT,
                activebackground=BLUE,
                activeforeground="#FFFFFF",
                bd=0,
                padx=8,
                pady=4,
                font=("Segoe UI", 9),
            ).pack(side="left", padx=(0, 6))

        quick_btn("All ON", lambda: (self._set_all_targets(see=True, readout=True), self._set_feedback("Artifact targets -> all")))
        quick_btn("All OFF", lambda: (self._set_all_targets(see=False, readout=False), self._set_feedback("Artifact targets -> none")))
        quick_btn("Outside", lambda: self._set_targets_by_location("outside"))
        quick_btn("Inside", lambda: self._set_targets_by_location("inside"))

        target_header = tk.Frame(right_targets, bg=PANEL)
        target_header.pack(fill="x")
        tk.Label(target_header, text="Sensor", bg=PANEL, fg="#9AA4B2", font=("Segoe UI", 9, "bold"), width=9, anchor="w").pack(side="left")
        tk.Label(target_header, text="SEE", bg=PANEL, fg="#9AA4B2", font=("Segoe UI", 9, "bold"), width=7).pack(side="left")
        tk.Label(target_header, text="Readout", bg=PANEL, fg="#9AA4B2", font=("Segoe UI", 9, "bold"), width=10).pack(side="left")

        target_rows = tk.Frame(right_targets, bg=PANEL)
        target_rows.pack(fill="x")

        for sensor in SENSOR_CONFIGS:
            row = tk.Frame(target_rows, bg=PANEL)
            row.pack(fill="x", pady=(0, 2))
            tk.Label(row, text=sensor.name, bg=PANEL, fg=TEXT, font=("Segoe UI", 10), width=9, anchor="w").pack(side="left")
            tk.Checkbutton(
                row,
                variable=self.see_targets[sensor.name],
                fg=TEXT,
                font=("Segoe UI", 10),
                bg=PANEL,
                selectcolor=PANEL,
                activebackground=PANEL,
                command=lambda n=sensor.name: self._set_feedback(
                    f"SEE target {n} -> {'ON' if self.see_targets[n].get() else 'OFF'}"
                ),
            ).pack(side="left", padx=(8, 18))
            tk.Checkbutton(
                row,
                variable=self.readout_targets[sensor.name],
                fg=TEXT,
                font=("Segoe UI", 10),
                bg=PANEL,
                selectcolor=PANEL,
                activebackground=PANEL,
                command=lambda n=sensor.name: self._set_feedback(
                    f"Readout target {n} -> {'ON' if self.readout_targets[n].get() else 'OFF'}"
                ),
            ).pack(side="left")

        # Keep simulator target maps in sync immediately, even when paused.
        for sensor in SENSOR_CONFIGS:
            self.see_targets[sensor.name].trace_add("write", lambda *_: self._sync_artifact_targets())
            self.readout_targets[sensor.name].trace_add("write", lambda *_: self._sync_artifact_targets())

        self._apply_temp_mode_visibility()
        self._apply_dose_mode_visibility()
        self._sync_artifact_targets()

    def _apply_temp_mode_visibility(self) -> None:
        visible = self.TEMP_VISIBLE[self.temp_mode.get()]
        for key, row in self.temp_rows.items():
            if key in visible:
                row.pack(fill="x", pady=(0, 4))
            else:
                row.pack_forget()

    def _apply_dose_mode_visibility(self) -> None:
        visible = self.DOSE_VISIBLE[self.dose_mode.get()]
        for key, row in self.dose_rows.items():
            if key in visible:
                row.pack(fill="x", pady=(0, 4))
            else:
                row.pack_forget()

    def _dose_scale(self) -> float:
        return 1.0 if self.dose_unit.get() == "Gy/s" else 1e-3

    def _window_seconds_from_mode(self) -> float | None:
        mode = self.graph_window_mode.get()
        if mode == "Full":
            return None
        if mode == "2 h":
            return 2.0 * 3600.0
        if mode == "1 h":
            return 1.0 * 3600.0
        if mode == "30 min":
            return 30.0 * 60.0
        if mode == "10 min":
            return 10.0 * 60.0

        if self.rolling_view.get():
            return 30.0 * 60.0

        # Auto mode keeps a bounded window to avoid progressive lag as history grows.
        speed = self.speed_value.get()
        if speed < 80.0:
            return 2.0 * 3600.0
        if speed < 120.0:
            return 90.0 * 60.0
        if speed < 170.0:
            return 45.0 * 60.0
        return 20.0 * 60.0

    def _slice_indices(self) -> np.ndarray:
        if self.current_idx <= 0:
            return np.array([], dtype=int)

        window_sec = self._window_seconds_from_mode()
        if window_sec is None:
            return np.arange(0, self.current_idx, dtype=int)

        latest_t = self.sim.time[self.current_idx - 1]
        start_t = max(0.0, latest_t - window_sec)
        start_idx = int(np.searchsorted(self.sim.time, start_t))
        return np.arange(start_idx, self.current_idx, dtype=int)

    def _push_runtime(self) -> None:
        self.sim.noise_std = float(self.noise_value.get())
        self.sim.see_enabled = bool(self.see_enabled.get())
        self.sim.see_rate_hr = float(self.see_rate.get())
        self.sim.see_mag_hz = float(self.see_mag.get())
        self.sim.readout_enabled = bool(self.readout_enabled.get())
        self.sim.readout_prob = float(self.readout_prob.get())
        self._sync_artifact_targets()

        for sensor in SENSOR_CONFIGS:
            self.sim.radiation_sens[sensor.name] = float(self.rad_values[sensor.name].get())
            self.sim.temperature_sens[sensor.name] = float(self.temp_gain_values[sensor.name].get()) / self.base_temp_coeff_hz_per_c

    def _temp_value(self, t_sec: float) -> float:
        params = {k: v.get() for k, v in self.temp_params.items()}
        value = self.profile.evaluate(self.temp_mode.get(), t_sec, params)
        if params["noise"] > 0.0:
            value += np.random.normal(0.0, params["noise"])
        return float(value)

    def _dose_gy_s(self, t_sec: float) -> float:
        params = {k: v.get() for k, v in self.dose_params.items()}
        value_display = self.profile.evaluate(self.dose_mode.get(), t_sec, params)
        value_display = value_display * self.dose_mag.get() + self.dose_fine.get()
        value_display = max(0.0, value_display)
        if params["noise"] > 0.0:
            value_display *= max(0.0, 1.0 + np.random.normal(0.0, params["noise"]))
        return float(value_display * self._dose_scale())

    def _step_simulation(self) -> None:
        if self.current_idx >= len(self.sim.time):
            self.running = False
            self.status_text.set("Finished")
            return

        self._push_runtime()
        steps = max(1, int(self.speed_value.get() / 12.0))

        for _ in range(steps):
            if self.current_idx >= len(self.sim.time):
                break
            t_sec = float(self.sim.time[self.current_idx])
            temp_c = self._temp_value(t_sec)
            dose_gy_s = self._dose_gy_s(t_sec)

            self.temp_hist[self.current_idx] = temp_c
            self.dose_input_hist[self.current_idx] = dose_gy_s
            self.sim.step(dose_gy_s, temp_c, self.current_idx)
            self.current_idx += 1

    def _series_for_sensor_map(
        self,
        indices: np.ndarray,
        data_map: Dict[str, np.ndarray],
        *,
        kind: str,
        hide_recharge: bool = False,
        y_scale: float = 1.0,
        max_source_points: int | None = None,
    ) -> list[dict]:
        if max_source_points is not None and indices.size > max_source_points:
            stride = max(1, indices.size // max_source_points)
            indices = indices[::stride]
        x = self.sim.time[indices] / 3600.0 if indices.size else np.array([], dtype=float)
        out: list[dict] = []
        palette = PALETTES[self.palette_name.get()]

        for i, sensor in enumerate(SENSOR_CONFIGS):
            y = data_map[sensor.name][indices].copy() if indices.size else np.array([], dtype=float)
            if hide_recharge and y.size:
                y[y >= self.sim.cfg.max_freq * 0.999] = np.nan
            if y_scale != 1.0 and y.size:
                y = y * y_scale
            out.append({"x": x, "y": y, "color": palette["sensors"][i], "kind": kind})
        return out

    @staticmethod
    def _latest_finite(values: np.ndarray) -> float:
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            return float("nan")
        return float(finite[-1])

    @staticmethod
    def _target_list(targets: Dict[str, bool]) -> str:
        enabled = [name for name, on in targets.items() if on]
        return ",".join(enabled) if enabled else "none"

    def _refresh_graphs(self) -> None:
        indices = self._slice_indices()
        line_budget = max(800, int(self.plot_point_budget.get()))
        scatter_budget = max(400, line_budget // 2)
        source_budget = max(1200, line_budget * 3)
        for chart in (self.chart_ref, self.chart_raw, self.chart_dose, self.chart_temp):
            chart.max_line_points = line_budget
            chart.max_scatter_points = scatter_budget

        self.chart_ref.set_series(self._series_for_sensor_map(indices, self.sim.ref_data, kind="scatter", max_source_points=source_budget))
        self.chart_raw.set_series(self._series_for_sensor_map(indices, self.sim.raw_data, kind="scatter", hide_recharge=True, max_source_points=source_budget))
        dose_display_scale = 1.0 if self.dose_unit.get() == "Gy/s" else 1e3
        dose_display_unit = "Gy/s" if self.dose_unit.get() == "Gy/s" else "mGy/s"
        self.chart_dose.title = f"Dose Rate ({self.dose_mode.get().title()})"
        self.chart_dose.y_label = f"Dose rate ({dose_display_unit})"
        self.chart_dose.set_series(
            self._series_for_sensor_map(indices, self.sim.dose_data, kind="line", y_scale=dose_display_scale, max_source_points=source_budget)
        )

        temp_indices = indices
        if temp_indices.size > source_budget:
            stride = max(1, temp_indices.size // source_budget)
            temp_indices = temp_indices[::stride]
        x = self.sim.time[temp_indices] / 3600.0 if temp_indices.size else np.array([], dtype=float)
        y_t = self.temp_hist[temp_indices] if temp_indices.size else np.array([], dtype=float)
        self.chart_temp.set_series([
            {"x": x, "y": y_t, "color": PALETTES[self.palette_name.get()]["temperature"], "kind": "line"}
        ])

        time_h = self.sim.time[self.current_idx - 1] / 3600.0 if self.current_idx > 0 else 0.0
        latest_raw_s1 = self._latest_finite(self.sim.raw_data[SENSOR_CONFIGS[0].name][: self.current_idx])
        latest_dose_s1 = self._latest_finite(self.sim.dose_data[SENSOR_CONFIGS[0].name][: self.current_idx])

        raw_txt = _fmt_num(latest_raw_s1) if np.isfinite(latest_raw_s1) else "n/a"
        dose_txt = _fmt_num(latest_dose_s1 * dose_display_scale) if np.isfinite(latest_dose_s1) else "n/a"

        self.summary_label.configure(
            text=(
                f"state: {'running' if self.running else 'stopped'}\n"
                f"time: {time_h:.2f} h  speed: {self.speed_value.get():.1f}x  palette: {self.palette_name.get()}\n"
                f"temp mode: {self.temp_mode.get()}  dose mode: {self.dose_mode.get()}  dose unit: {self.dose_unit.get()}  view: {self.graph_window_mode.get()} ({'follow latest' if self.rolling_view.get() else 'standard'})\n"
                f"S1 raw latest: {raw_txt} Hz  S1 dose latest: {dose_txt} {dose_display_unit}\n"
                f"SEE: {'ON' if self.see_enabled.get() else 'OFF'} [{self._target_list(self.sim.see_targets)}]  "
                f"Readout: {'ON' if self.readout_enabled.get() else 'OFF'} [{self._target_list(self.sim.readout_targets)}]"
            )
        )

    def _tick(self) -> None:
        if self.running:
            self._step_simulation()
            self._refresh_graphs()
        self.after_id = self.root.after(80, self._tick)

    def start(self) -> None:
        self.running = True
        self.status_text.set("Running")
        self._set_feedback("Simulation started")

    def pause(self) -> None:
        self.running = False
        self.status_text.set("Paused")
        self._set_feedback("Simulation paused")

    def reset(self) -> None:
        self.running = False
        self.status_text.set("Stopped")
        self.current_idx = 0
        self.sim.reset()
        self.temp_hist[:] = np.nan
        self.dose_input_hist[:] = np.nan
        self._refresh_graphs()
        self._set_feedback("Simulation reset")

    def _on_close(self) -> None:
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None
        self.root.destroy()

    def run(self) -> None:
        self._refresh_graphs()
        self.after_id = self.root.after(80, self._tick)
        self.root.mainloop()
