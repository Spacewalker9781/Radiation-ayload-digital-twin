"""The reconstructed dose must come from the measured signal, including noise, temperature and drift."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fake_data_dashboard.config import SENSOR_CONFIGS, SimConfig, long_run_config, measured_noise_std
from fake_data_dashboard.simulation.dosimeter import DosimeterSimulator
from fake_data_dashboard.simulation.drift import SLOPE_RMS_24H_HZ_PER_S, SPECTRAL_EXPONENT, simulate_drift

NAMES = [s.name for s in SENSOR_CONFIGS]


def _run(noise=0.0, ref_noise=0.0, dose=1e-3, temp=lambda t: 25.0, t_total=300.0, window=100, spacing=1):
    np.random.seed(1)
    cfg = SimConfig(t_total=t_total, noise_std=noise, temp_noise_std=ref_noise, moving_avg_window=window)
    sim = DosimeterSimulator(cfg, SENSOR_CONFIGS)
    sim.set_reconstruction_params(spacing_steps=spacing, window_points=window)
    for i, t in enumerate(sim.time):
        sim.step(dose, temp(t), i)
    return sim


def test_noise_reaches_the_reconstructed_dose_with_the_expected_size() -> None:
    noise, window, start = 150.0, 100, 200
    sim = _run(noise=noise, t_total=2000.0, window=window)
    for sensor in SENSOR_CONFIGS:
        dose = sim.dose_data[sensor.name][start:]
        # The mean of successive differences reduces to (last - first) / (window * dt).
        expected = np.sqrt(2.0) * noise / (window * sim.cfg.dt) / sensor.radiation_sensitivity
        assert np.nanstd(dose) == pytest.approx(expected, rel=0.15)
        assert np.nanmean(dose) == pytest.approx(1e-3, abs=0.2 * expected)


def test_noise_free_reconstruction_is_exact() -> None:
    sim = _run()
    for name in NAMES:
        assert np.nanmax(np.abs(sim.dose_data[name][200:] - 1e-3)) < 1e-9


def test_temperature_change_is_corrected_with_the_reference_channel() -> None:
    sim = _run(temp=lambda t: 25.0 + t / 60.0)
    for name in NAMES:
        assert np.nanmax(np.abs(sim.dose_data[name][200:] - 1e-3)) < 1e-9


@pytest.mark.parametrize("spacing", [1, 5, 20])
def test_recharge_is_not_read_as_dose(spacing: int) -> None:
    sim = _run(dose=0.05, window=20, spacing=spacing)
    for name in NAMES:
        assert np.any(sim.raw_data[name] == sim.cfg.max_freq), "the test needs at least one recharge"
        finite = sim.dose_data[name][np.isfinite(sim.dose_data[name])]
        assert finite == pytest.approx(np.full(finite.size, 0.05), rel=1e-6)


def test_drift_matches_the_measured_slope_scatter() -> None:
    rng = np.random.default_rng(3)
    rms = {}
    for hours in (4, 24, 48):
        t = np.arange(hours * 60) * 60.0
        weights = (t - t.mean()) / np.sum((t - t.mean()) ** 2)
        rms[hours] = np.sqrt(np.mean([np.dot(weights, simulate_drift(t, rng)) ** 2 for _ in range(400)]))
    assert rms[24] == pytest.approx(SLOPE_RMS_24H_HZ_PER_S, rel=0.12)
    # Measured in the zero-dose run: 491 uGy/h over 4 h and 72 uGy/h over 48 h, at 35 kHz/Gy.
    assert rms[4] * 3600 / 35e3 * 1e6 == pytest.approx(491, rel=0.2)
    assert rms[48] * 3600 / 35e3 * 1e6 == pytest.approx(72, rel=0.2)
    assert 1.0 < SPECTRAL_EXPONENT < 2.0


def test_drift_is_off_by_default_and_scales_linearly() -> None:
    def raw(enabled: bool, scale: float) -> np.ndarray:
        np.random.seed(5)
        cfg = SimConfig(dt=60.0, t_total=86_400.0, noise_std=0.0, temp_noise_std=0.0)
        sim = DosimeterSimulator(cfg, SENSOR_CONFIGS)
        assert sim.drift_enabled is False
        sim.drift_enabled, sim.drift_scale = enabled, scale
        for i, _ in enumerate(sim.time):
            sim.step(0.0, cfg.temp_ref_c, i)
        return sim.raw_data["S1"]

    off, one, two = raw(False, 1.0), raw(True, 1.0), raw(True, 2.0)
    good = np.isfinite(one) & np.isfinite(two)
    assert np.ptp(off[np.isfinite(off)]) == 0.0
    assert np.ptp(one[good]) > 10.0
    assert (two - off)[good] == pytest.approx(2.0 * (one - off)[good])


def test_long_run_config() -> None:
    cfg = long_run_config(14)
    assert cfg.t_total / cfg.dt == pytest.approx(14 * 1440)
    assert cfg.noise_std == pytest.approx(measured_noise_std(60.0))
    assert measured_noise_std(0.251) == pytest.approx(34.0)
    with pytest.raises(ValueError):
        long_run_config(0)
