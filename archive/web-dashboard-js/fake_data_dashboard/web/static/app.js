const SENSOR_COLORS = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"];

const stateEl = document.getElementById("control-state");
const errorEl = document.getElementById("error-text");
const durationInput = document.getElementById("duration");
const noiseInput = document.getElementById("noise-std");
const tempBaseInput = document.getElementById("temp-base");
const doseBaseInput = document.getElementById("dose-base");
let pollTimer = null;
let pollInFlight = false;

const charts = {
  reference: createLineChart("reference-chart", "Frequency (Hz)"),
  raw: createLineChart("raw-chart", "Frequency (Hz)"),
  dose: createLineChart("dose-chart", "Dose rate (Gy/s)"),
  temperature: createLineChart("temperature-chart", "Temperature (degC)", true),
};

function normalizeErrorDetail(body, fallback) {
  if (!body || body.detail == null) {
    return fallback;
  }
  if (typeof body.detail === "string") {
    return body.detail;
  }
  if (Array.isArray(body.detail)) {
    return body.detail
      .map((entry) => {
        if (typeof entry === "string") {
          return entry;
        }
        if (entry && typeof entry.msg === "string") {
          return entry.msg;
        }
        return JSON.stringify(entry);
      })
      .join("; ");
  }
  return JSON.stringify(body.detail);
}

async function apiFetch(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    const message = normalizeErrorDetail(body, `Request failed (${response.status})`);
    throw new Error(message);
  }
  return response.json();
}

function createLineChart(canvasId, yTitle, singleSeries = false) {
  const canvas = document.getElementById(canvasId);
  return new Chart(canvas, {
    type: "line",
    data: { labels: [], datasets: [] },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      normalized: true,
      parsing: false,
      plugins: { legend: { display: !singleSeries } },
      scales: {
        x: {
          type: "linear",
          title: { display: true, text: "Time (hours)" },
          ticks: {
            callback(value) {
              return Number(value).toFixed(2);
            },
            maxTicksLimit: 8,
          },
        },
        y: { title: { display: true, text: yTitle } },
      },
      elements: { line: { borderWidth: 1.5 }, point: { radius: 0 } },
    },
  });
}

function toPoints(labels, values) {
  const points = [];
  const count = Math.min(labels.length, values.length);
  for (let i = 0; i < count; i += 1) {
    if (values[i] == null || labels[i] == null) {
      continue;
    }
    const x = Number(labels[i]);
    const y = Number(values[i]);
    if (Number.isFinite(x) && Number.isFinite(y)) {
      points.push({ x, y });
    }
  }
  return points;
}

function toDatasets(seriesMap, sensors, labels) {
  return sensors.map((sensorName, index) => ({
    label: sensorName,
    data: toPoints(labels, seriesMap[sensorName] || []),
    borderColor: SENSOR_COLORS[index % SENSOR_COLORS.length],
    backgroundColor: SENSOR_COLORS[index % SENSOR_COLORS.length],
    spanGaps: true,
  }));
}

function collectYValues(datasets) {
  const values = [];
  datasets.forEach((dataset) => {
    (dataset.data || []).forEach((point) => {
      if (point && Number.isFinite(point.y)) {
        values.push(point.y);
      }
    });
  });
  return values;
}

function applyRobustYScale(chart, values, floor = null, minSpan = 0.0) {
  if (!values.length) {
    chart.options.scales.y.min = undefined;
    chart.options.scales.y.max = undefined;
    return;
  }

  const sorted = [...values].sort((a, b) => a - b);
  const p = (ratio) => {
    const idx = Math.min(sorted.length - 1, Math.max(0, Math.floor((sorted.length - 1) * ratio)));
    return sorted[idx];
  };

  const p5 = p(0.05);
  const p95 = p(0.95);
  let min = Number.isFinite(p5) ? p5 : sorted[0];
  let max = Number.isFinite(p95) ? p95 : sorted[sorted.length - 1];

  if (!Number.isFinite(min) || !Number.isFinite(max) || max <= min) {
    min = sorted[0];
    max = sorted[sorted.length - 1];
  }

  let span = Math.max(1e-12, max - min);
  if (minSpan > 0.0 && span < minSpan) {
    const center = (max + min) / 2;
    min = center - minSpan / 2;
    max = center + minSpan / 2;
    span = minSpan;
  }
  const pad = span * 0.15;
  let outMin = min - pad;
  let outMax = max + pad;

  if (floor !== null) {
    outMin = Math.max(floor, outMin);
  }

  if (!Number.isFinite(outMin) || !Number.isFinite(outMax) || outMax <= outMin) {
    chart.options.scales.y.min = undefined;
    chart.options.scales.y.max = undefined;
    return;
  }

  chart.options.scales.y.min = outMin;
  chart.options.scales.y.max = outMax;
}

function applyFixedBounds(chart, bounds) {
  if (!bounds || !Number.isFinite(bounds.min) || !Number.isFinite(bounds.max) || bounds.max <= bounds.min) {
    return false;
  }
  chart.options.scales.y.min = Number(bounds.min);
  chart.options.scales.y.max = Number(bounds.max);
  return true;
}

function updateCharts(payload) {
  const labels = payload.time_hours;
  const bounds = payload.axis_bounds || {};

  charts.reference.data.labels = [];
  charts.reference.data.datasets = toDatasets(payload.reference, payload.sensors, labels);
  if (!applyFixedBounds(charts.reference, bounds.reference)) {
    applyRobustYScale(charts.reference, collectYValues(charts.reference.data.datasets), null, 100.0);
  }
  charts.reference.update();

  charts.raw.data.labels = [];
  charts.raw.data.datasets = toDatasets(payload.raw, payload.sensors, labels);
  if (!applyFixedBounds(charts.raw, bounds.raw)) {
    applyRobustYScale(charts.raw, collectYValues(charts.raw.data.datasets), null, 100.0);
  }
  charts.raw.update();

  charts.dose.data.labels = [];
  charts.dose.data.datasets = toDatasets(payload.dose_smoothed, payload.sensors, labels);
  if (!applyFixedBounds(charts.dose, bounds.dose)) {
    applyRobustYScale(charts.dose, collectYValues(charts.dose.data.datasets), 0.0, 0.0005);
  }
  charts.dose.update();

  charts.temperature.data.labels = [];
  charts.temperature.data.datasets = [
    {
      label: "Temperature",
      data: toPoints(labels, payload.temperature || []),
      borderColor: "#d89b42",
      backgroundColor: "#d89b42",
      spanGaps: true,
    },
  ];
  if (!applyFixedBounds(charts.temperature, bounds.temperature)) {
    applyRobustYScale(charts.temperature, collectYValues(charts.temperature.data.datasets), null, 0.5);
  }
  charts.temperature.update();
}

function setError(message) {
  errorEl.textContent = message || "";
}

function setStateLabel(isRunning) {
  stateEl.textContent = isRunning ? "Running" : "Stopped";
}

function stopPolling() {
  if (pollTimer !== null) {
    clearInterval(pollTimer);
    pollTimer = null;
  }
}

function startPolling() {
  if (pollTimer !== null) {
    return;
  }
  pollTimer = setInterval(async () => {
    if (pollInFlight) {
      return;
    }
    pollInFlight = true;
    try {
      await loadSnapshot();
    } finally {
      pollInFlight = false;
    }
  }, 1200);
}

async function refreshState() {
  const status = await apiFetch("/api/control/state");
  setStateLabel(status.running);
  if (status.running) {
    startPolling();
  } else {
    stopPolling();
  }
}

async function loadSnapshot() {
  try {
    setError("");
    const snapshot = await apiFetch("/api/snapshot");
    updateCharts(snapshot);
    await refreshState();
  } catch (error) {
    setError(error.message);
  }
}

async function startSimulation() {
  try {
    setError("");
    const payload = {
      duration_s: Number(durationInput.value || 1800),
      noise_std: Number(noiseInput?.value || 150.0),
      temperature: { mode: "constant", params: { base: Number(tempBaseInput?.value || 25.0), noise: 0.0 } },
      dose: { mode: "constant", params: { base: Number(doseBaseInput?.value || 0.01), noise: 0.0 }, unit: "Gy/s", magnitude_scale: 1.0, fine_tune: 0.0 },
      artifacts: { see_enabled: false, see_rate_hr: 2.0, see_mag_hz: 1000.0, readout_enabled: false, readout_prob: 0.0 },
      sensor_overrides: {},
    };
    const result = await apiFetch("/api/control/start", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    updateCharts(result);
    await refreshState();
  } catch (error) {
    setError(error.message);
  }
}

async function stopSimulation() {
  try {
    setError("");
    const status = await apiFetch("/api/control/stop", { method: "POST" });
    setStateLabel(status.running);
    stopPolling();
  } catch (error) {
    setError(error.message);
  }
}

async function resetSimulation() {
  try {
    setError("");
    const status = await apiFetch("/api/control/reset", { method: "POST" });
    setStateLabel(status.running);
    stopPolling();
    await loadSnapshot();
  } catch (error) {
    setError(error.message);
  }
}

document.getElementById("start-btn").addEventListener("click", startSimulation);
document.getElementById("refresh-btn").addEventListener("click", loadSnapshot);
document.getElementById("stop-btn").addEventListener("click", stopSimulation);
document.getElementById("reset-btn").addEventListener("click", resetSimulation);

loadSnapshot();
