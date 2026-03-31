const SENSOR_COLORS = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"];

const stateEl = document.getElementById("control-state");
const errorEl = document.getElementById("error-text");
const durationInput = document.getElementById("duration");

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
        x: { title: { display: true, text: "Time (hours)" } },
        y: { title: { display: true, text: yTitle } },
      },
      elements: { line: { borderWidth: 1.5 }, point: { radius: 0 } },
    },
  });
}

function toDatasets(seriesMap, sensors) {
  return sensors.map((sensorName, index) => ({
    label: sensorName,
    data: seriesMap[sensorName],
    borderColor: SENSOR_COLORS[index % SENSOR_COLORS.length],
    backgroundColor: SENSOR_COLORS[index % SENSOR_COLORS.length],
    spanGaps: true,
  }));
}

function updateCharts(payload) {
  const labels = payload.time_hours;

  charts.reference.data.labels = labels;
  charts.reference.data.datasets = toDatasets(payload.reference, payload.sensors);
  charts.reference.update();

  charts.raw.data.labels = labels;
  charts.raw.data.datasets = toDatasets(payload.raw, payload.sensors);
  charts.raw.update();

  charts.dose.data.labels = labels;
  charts.dose.data.datasets = toDatasets(payload.dose_smoothed, payload.sensors);
  charts.dose.update();

  charts.temperature.data.labels = labels;
  charts.temperature.data.datasets = [
    {
      label: "Temperature",
      data: payload.temperature,
      borderColor: "#d89b42",
      backgroundColor: "#d89b42",
      spanGaps: true,
    },
  ];
  charts.temperature.update();
}

function setError(message) {
  errorEl.textContent = message || "";
}

function setStateLabel(isRunning) {
  stateEl.textContent = isRunning ? "Running" : "Stopped";
}

async function refreshState() {
  const status = await apiFetch("/api/control/state");
  setStateLabel(status.running);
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
      temperature: { mode: "constant", params: { base: 25.0, noise: 0.0 } },
      dose: { mode: "constant", params: { base: 0.01, noise: 0.0 }, unit: "Gy/s", magnitude_scale: 0.001, fine_tune: 0.0 },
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
  } catch (error) {
    setError(error.message);
  }
}

async function resetSimulation() {
  try {
    setError("");
    const status = await apiFetch("/api/control/reset", { method: "POST" });
    setStateLabel(status.running);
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
