"""Tkinter-based desktop dashboard with behavior parity and improved usability."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Dict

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

    def redraw(self) -> None:
        self.delete("all")

        w = max(1, self.winfo_width())
        h = max(1, self.winfo_height())
        left, right, top, bottom = 60, 12, 28, 34
        pw = max(1, w - left - right)
        ph = max(1, h - top - bottom)

        self.create_text(10, 12, text=self.title, anchor="w", fill=TEXT, font=("Segoe UI", 10, "bold"))
        self.create_text(12, h // 2, text=self.y_label, anchor="w", fill="#9AA4B2", angle=90, font=("Segoe UI", 8))
        self.create_text(left + pw // 2, h - 12, text="Time (hours)", anchor="s", fill="#9AA4B2", font=("Segoe UI", 8))
        self.create_rectangle(left, top, left + pw, top + ph, outline=GRID)

        bounds = self._collect_bounds()
        if bounds is None:
            return
        xmin, xmax, ymin, ymax = bounds

        self.create_text(left - 4, top, text=_fmt_num(ymax), anchor="e", fill="#9AA4B2", font=("Consolas", 8))
        self.create_text(left - 4, top + ph, text=_fmt_num(ymin), anchor="e", fill="#9AA4B2", font=("Consolas", 8))
        self.create_text(left, top + ph + 12, text=f"{xmin:.2f}", anchor="w", fill="#9AA4B2", font=("Consolas", 8))
        self.create_text(left + pw, top + ph + 12, text=f"{xmax:.2f}", anchor="e", fill="#9AA4B2", font=("Consolas", 8))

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
                stride = max(1, px.size // 1500)
                for xpt, ypt in zip(px[::stride], py[::stride]):
                    self.create_oval(xpt - 1, ypt - 1, xpt + 1, ypt + 1, fill=color, outline=color)
                continue

            for xseg, yseg in self._segments(xs, ys):
                px = map_x(xseg)
                py = map_y(yseg)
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
        self.dose_mag = tk.DoubleVar(value=0.001)
        self.dose_fine = tk.DoubleVar(value=0.0)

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

        self.chart_ref: LineChartCanvas
        self.chart_raw: LineChartCanvas
        self.chart_dose: LineChartCanvas
        self.chart_temp: LineChartCanvas
        self.summary_label: tk.Label

        self._build_ui()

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
    ) -> tk.Frame:
        row = tk.Frame(master, bg=PANEL)
        row.pack(fill="x", pady=(0, 4))

        top = tk.Frame(row, bg=PANEL)
        top.pack(fill="x")
        tk.Label(top, text=text, bg=PANEL, fg=TEXT, font=("Segoe UI", 10)).pack(side="left")
        value_lbl = tk.Label(top, text=_fmt_num(var.get()), bg=PANEL, fg="#7EE787", font=("Consolas", 9))
        value_lbl.pack(side="right")

        def on_change(_value: str) -> None:
            value_lbl.configure(text=_fmt_num(var.get()))
            self._set_feedback(f"{feedback_key} -> {_fmt_num(var.get())}")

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
        return row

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

        canvas.bind_all("<MouseWheel>", on_wheel)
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

        tk.Label(toolbar, text="Speed", bg=PANEL, fg=TEXT, font=("Segoe UI", 10)).pack(side="left", padx=(14, 0))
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
            command=lambda _v: self._set_feedback(f"Speed -> {self.speed_value.get():.1f}x"),
        ).pack(side="left", padx=(6, 12))

        tk.Checkbutton(
            toolbar,
            text="Rolling 30 min",
            variable=self.rolling_view,
            bg=PANEL,
            fg=TEXT,
            selectcolor=PANEL,
            activebackground=PANEL,
            activeforeground=TEXT,
            command=lambda: self._set_feedback(
                "View -> Rolling 30 min" if self.rolling_view.get() else "View -> Full history"
            ),
        ).pack(side="left")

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
        for i, sensor in enumerate(SENSOR_CONFIGS):
            c = PALETTES[self.palette_name.get()]["sensors"][i]
            tk.Label(legend, text=sensor.name, bg=PANEL, fg=c, font=("Segoe UI", 10, "bold")).pack(side="left", padx=16)
        tk.Label(legend, text="Temperature", bg=PANEL, fg=PALETTES[self.palette_name.get()]["temperature"], font=("Segoe UI", 10, "bold")).pack(
            side="left", padx=16
        )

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

        left = tk.Frame(top, bg=PANEL, highlightthickness=1, highlightbackground=GRID, padx=10, pady=10)
        mid = tk.Frame(top, bg=PANEL, highlightthickness=1, highlightbackground=GRID, padx=10, pady=10)
        right = tk.Frame(top, bg=PANEL, highlightthickness=1, highlightbackground=GRID, padx=10, pady=10)
        left.pack(side="left", fill="both", expand=True, padx=6, pady=6)
        mid.pack(side="left", fill="both", expand=True, padx=6, pady=6)
        right.pack(side="left", fill="both", expand=True, padx=6, pady=6)

        self._label(left, "Simulation", fg=BLUE, bold=True).pack(anchor="w", pady=(0, 4))
        self._create_scale_row(left, "Global measurement noise sigma (Hz)", self.noise_value, 0.0, 600.0, res=5.0, feedback_key="Noise")

        self._label(left, "Sensor Parameters", fg=BLUE, bold=True).pack(anchor="w", pady=(8, 4))
        for sensor in SENSOR_CONFIGS:
            self._label(left, sensor.name, bold=True).pack(anchor="w", pady=(4, 0))
            self._create_scale_row(left, "Radiation (Hz/Gy)", self.rad_values[sensor.name], 10000.0, 220000.0, res=1000.0, feedback_key=f"{sensor.name} rad")
            self._create_scale_row(
                left,
                "Temperature sensitivity (Hz/°C)",
                self.temp_gain_values[sensor.name],
                200.0,
                1500.0,
                res=1.0,
                feedback_key=f"{sensor.name} temp Hz/°C",
            )

        self._label(mid, "Temperature", fg=BLUE, bold=True).pack(anchor="w", pady=(0, 4))
        mode_row = tk.Frame(mid, bg=PANEL)
        mode_row.pack(fill="x", pady=(0, 6))

        def on_temp_mode() -> None:
            self._apply_temp_mode_visibility()
            self._set_feedback(f"Temp mode -> {self.temp_mode.get()}")
            if not self.running:
                self._refresh_graphs()

        for mode in ("constant", "sinusoidal", "linear", "zigzag", "step"):
            tk.Radiobutton(
                mode_row,
                text=mode.title(),
                value=mode,
                variable=self.temp_mode,
                bg=PANEL,
                fg=TEXT,
                selectcolor=PANEL,
                activebackground=PANEL,
                activeforeground=TEXT,
                command=on_temp_mode,
            ).pack(side="left", padx=(0, 6))

        self.temp_rows["base"] = self._create_scale_row(mid, "Base (degC)", self.temp_params["base"], -50.0, 120.0, res=0.5, feedback_key="Temp base")
        self.temp_rows["amplitude"] = self._create_scale_row(mid, "Amplitude (degC)", self.temp_params["amplitude"], 0.0, 80.0, res=0.5, feedback_key="Temp amplitude")
        self.temp_rows["period"] = self._create_scale_row(mid, "Period (min)", self.temp_params["period"], 1.0, 240.0, res=1.0, feedback_key="Temp period")
        self.temp_rows["phase"] = self._create_scale_row(mid, "Phase (deg)", self.temp_params["phase"], -180.0, 180.0, res=1.0, feedback_key="Temp phase")
        self.temp_rows["start"] = self._create_scale_row(mid, "Start (degC)", self.temp_params["start"], -50.0, 120.0, res=0.5, feedback_key="Temp start")
        self.temp_rows["slope"] = self._create_scale_row(mid, "Slope (degC/min)", self.temp_params["slope"], -2.0, 2.0, res=0.01, feedback_key="Temp slope")
        self.temp_rows["clamp_min"] = self._create_scale_row(mid, "Clamp min (degC)", self.temp_params["clamp_min"], -50.0, 120.0, res=0.5, feedback_key="Temp clamp min")
        self.temp_rows["clamp_max"] = self._create_scale_row(mid, "Clamp max (degC)", self.temp_params["clamp_max"], -50.0, 120.0, res=0.5, feedback_key="Temp clamp max")
        self.temp_rows["center"] = self._create_scale_row(mid, "Center (degC)", self.temp_params["center"], -50.0, 120.0, res=0.5, feedback_key="Temp center")
        self.temp_rows["low"] = self._create_scale_row(mid, "Low level (degC)", self.temp_params["low"], -50.0, 120.0, res=0.5, feedback_key="Temp low")
        self.temp_rows["high"] = self._create_scale_row(mid, "High level (degC)", self.temp_params["high"], -50.0, 120.0, res=0.5, feedback_key="Temp high")
        self.temp_rows["duty"] = self._create_scale_row(mid, "Duty/symmetry", self.temp_params["duty"], 0.1, 0.9, res=0.01, feedback_key="Temp duty")
        self.temp_rows["noise"] = self._create_scale_row(mid, "Noise sigma (degC)", self.temp_params["noise"], 0.0, 20.0, res=0.1, feedback_key="Temp noise")

        self._label(right, "Dose Rate", fg=BLUE, bold=True).pack(anchor="w", pady=(0, 4))
        dose_mode_row = tk.Frame(right, bg=PANEL)
        dose_mode_row.pack(fill="x", pady=(0, 6))

        def on_dose_mode() -> None:
            self._apply_dose_mode_visibility()
            self._set_feedback(f"Dose mode -> {self.dose_mode.get()}")
            if not self.running:
                self._refresh_graphs()

        for mode in ("constant", "sinusoidal", "linear", "zigzag", "step"):
            tk.Radiobutton(
                dose_mode_row,
                text=mode.title(),
                value=mode,
                variable=self.dose_mode,
                bg=PANEL,
                fg=TEXT,
                selectcolor=PANEL,
                activebackground=PANEL,
                activeforeground=TEXT,
                command=on_dose_mode,
            ).pack(side="left", padx=(0, 6))

        unit_row = tk.Frame(right, bg=PANEL)
        unit_row.pack(fill="x", pady=(0, 6))
        tk.Label(unit_row, text="Unit:", bg=PANEL, fg=TEXT).pack(side="left")
        unit_box = ttk.Combobox(unit_row, textvariable=self.dose_unit, values=["Gy/s", "mGy/s"], width=8, state="readonly")
        unit_box.pack(side="left", padx=8)
        unit_box.bind(
            "<<ComboboxSelected>>",
            lambda _e: (
                self._set_feedback(f"Dose unit -> {self.dose_unit.get()}"),
                (not self.running) and self._refresh_graphs(),
            ),
        )

        self._create_scale_row(right, "Magnitude scale", self.dose_mag, 0.0001, 100.0, res=0.0001, feedback_key="Dose magnitude")
        self._create_scale_row(right, "Fine tuning", self.dose_fine, -5.0, 5.0, res=0.01, feedback_key="Dose fine")

        self.dose_rows["base"] = self._create_scale_row(right, "Base (unit/s)", self.dose_params["base"], 0.0, 50.0, res=0.01, feedback_key="Dose base")
        self.dose_rows["amplitude"] = self._create_scale_row(right, "Amplitude (unit/s)", self.dose_params["amplitude"], 0.0, 50.0, res=0.01, feedback_key="Dose amplitude")
        self.dose_rows["period"] = self._create_scale_row(right, "Period (min)", self.dose_params["period"], 1.0, 240.0, res=1.0, feedback_key="Dose period")
        self.dose_rows["phase"] = self._create_scale_row(right, "Phase (deg)", self.dose_params["phase"], -180.0, 180.0, res=1.0, feedback_key="Dose phase")
        self.dose_rows["start"] = self._create_scale_row(right, "Start (unit/s)", self.dose_params["start"], 0.0, 50.0, res=0.01, feedback_key="Dose start")
        self.dose_rows["slope"] = self._create_scale_row(right, "Slope (unit/s/min)", self.dose_params["slope"], -5.0, 5.0, res=0.01, feedback_key="Dose slope")
        self.dose_rows["clamp_min"] = self._create_scale_row(right, "Clamp min (unit/s)", self.dose_params["clamp_min"], 0.0, 50.0, res=0.01, feedback_key="Dose clamp min")
        self.dose_rows["clamp_max"] = self._create_scale_row(right, "Clamp max (unit/s)", self.dose_params["clamp_max"], 0.0, 50.0, res=0.01, feedback_key="Dose clamp max")
        self.dose_rows["center"] = self._create_scale_row(right, "Center (unit/s)", self.dose_params["center"], 0.0, 50.0, res=0.01, feedback_key="Dose center")
        self.dose_rows["low"] = self._create_scale_row(right, "Low level (unit/s)", self.dose_params["low"], 0.0, 50.0, res=0.005, feedback_key="Dose low")
        self.dose_rows["high"] = self._create_scale_row(right, "High level (unit/s)", self.dose_params["high"], 0.0, 50.0, res=0.005, feedback_key="Dose high")
        self.dose_rows["duty"] = self._create_scale_row(right, "Duty/symmetry", self.dose_params["duty"], 0.1, 0.9, res=0.01, feedback_key="Dose duty")
        self.dose_rows["noise"] = self._create_scale_row(right, "Noise sigma (fraction)", self.dose_params["noise"], 0.0, 1.0, res=0.01, feedback_key="Dose noise")

        palette_row = tk.Frame(right, bg=PANEL)
        palette_row.pack(anchor="w", pady=(8, 0))
        tk.Label(palette_row, text="Palette:", bg=PANEL, fg=TEXT).pack(side="left")
        palette_box = ttk.Combobox(
            palette_row,
            textvariable=self.palette_name,
            values=list(PALETTES.keys()),
            width=16,
            state="readonly",
        )
        palette_box.pack(side="left", padx=8)
        palette_box.bind("<<ComboboxSelected>>", lambda _e: self._set_feedback(f"Palette -> {self.palette_name.get()}"))

        artifact_panel = tk.Frame(body, bg=PANEL, highlightthickness=1, highlightbackground=GRID, padx=10, pady=10)
        artifact_panel.pack(fill="x", padx=6, pady=(0, 6))

        self._label(artifact_panel, "Artifacts (independent from dose profile)", fg=BLUE, bold=True).pack(anchor="w", pady=(0, 6))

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
        self._create_scale_row(left_controls, "SEE rate (/hr)", self.see_rate, 0.0, 20.0, res=0.5, feedback_key="SEE rate")
        self._create_scale_row(left_controls, "SEE magnitude (Hz)", self.see_mag, 50.0, 5000.0, res=10.0, feedback_key="SEE mag")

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
        self._create_scale_row(left_controls, "Readout error probability", self.readout_prob, 0.0, 0.05, res=0.0005, feedback_key="Readout p")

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

    def _slice_indices(self) -> np.ndarray:
        if self.current_idx <= 0:
            return np.array([], dtype=int)
        if not self.rolling_view.get():
            return np.arange(0, self.current_idx, dtype=int)

        latest_t = self.sim.time[self.current_idx - 1]
        start_t = max(0.0, latest_t - 1800.0)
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
        value_display = (value_display + self.dose_fine.get()) * self.dose_mag.get()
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
    ) -> list[dict]:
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

        self.chart_ref.set_series(self._series_for_sensor_map(indices, self.sim.ref_data, kind="scatter"))
        self.chart_raw.set_series(self._series_for_sensor_map(indices, self.sim.raw_data, kind="scatter", hide_recharge=True))
        dose_display_scale = 1.0 if self.dose_unit.get() == "Gy/s" else 1e3
        dose_display_unit = "Gy/s" if self.dose_unit.get() == "Gy/s" else "mGy/s"
        self.chart_dose.title = f"Dose Rate ({self.dose_mode.get().title()})"
        self.chart_dose.y_label = f"Dose rate ({dose_display_unit})"
        self.chart_dose.set_series(
            self._series_for_sensor_map(indices, self.sim.dose_data, kind="line", y_scale=dose_display_scale)
        )

        x = self.sim.time[indices] / 3600.0 if indices.size else np.array([], dtype=float)
        y_t = self.temp_hist[indices] if indices.size else np.array([], dtype=float)
        self.chart_temp.set_series([
            {"x": x, "y": y_t, "color": PALETTES[self.palette_name.get()]["temperature"], "kind": "line"}
        ])

        time_h = self.sim.time[self.current_idx - 1] / 3600.0 if self.current_idx > 0 else 0.0
        latest_raw_s1 = self._latest_finite(self.sim.raw_data[SENSOR_CONFIGS[0].name][: self.current_idx])
        latest_dose_s1 = self._latest_finite(self.sim.dose_data[SENSOR_CONFIGS[0].name][: self.current_idx])

        raw_txt = _fmt_num(latest_raw_s1) if np.isfinite(latest_raw_s1) else "n/a"
        dose_txt = _fmt_num(latest_dose_s1) if np.isfinite(latest_dose_s1) else "n/a"

        self.summary_label.configure(
            text=(
                f"state: {'running' if self.running else 'stopped'}\n"
                f"time: {time_h:.2f} h  speed: {self.speed_value.get():.1f}x  palette: {self.palette_name.get()}\n"
                f"temp mode: {self.temp_mode.get()}  dose mode: {self.dose_mode.get()}  dose unit: {self.dose_unit.get()}\n"
                f"S1 raw latest: {raw_txt} Hz  S1 dose latest: {dose_txt} Gy/s\n"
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
