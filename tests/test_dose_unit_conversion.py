import pytest
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fake_data_dashboard.config import SENSOR_CONFIGS, SimConfig
from fake_data_dashboard.simulation.dosimeter import DosimeterSimulator
from fake_data_dashboard.simulation.profiles import ProfileEngine
from fake_data_dashboard.tk_dashboard import (
    DOSE_UNIT,
    dose_magnitude_factor,
)


@pytest.mark.parametrize(
    "exp, expected",
    [
        (-3, 1e-3),
        (0, 1.0),
        (2, 1e2),
    ],
)
def test_dose_magnitude_factor(exp: float, expected: float) -> None:
    assert dose_magnitude_factor(exp) == pytest.approx(expected)


def test_dose_unit_is_fixed_to_gy_per_second() -> None:
    assert DOSE_UNIT == "Gy/s"


def test_profile_engine_linear_respects_clamps() -> None:
    params = {
        "start": 1.0,
        "slope": 5.0,
        "clamp_min": 0.0,
        "clamp_max": 2.0,
    }
    value = ProfileEngine.evaluate("linear", t_sec=120.0, p=params)
    assert value == pytest.approx(2.0)


def test_simulator_zero_dose_keeps_raw_frequency_stable() -> None:
    cfg = SimConfig(dt=0.25, t_total=3.0, noise_std=0.0, temp_noise_std=0.0)
    sim = DosimeterSimulator(cfg, SENSOR_CONFIGS)

    for i, _ in enumerate(sim.time):
        sim.step(0.0, cfg.temp_ref_c, i)

    for sensor in SENSOR_CONFIGS:
        raw = sim.raw_data[sensor.name]
        finite = raw[np.isfinite(raw)]
        assert finite.size > 0
        assert np.allclose(finite, sensor.start_freq)


def test_reconstruction_params_are_clamped_and_preserved_after_reset() -> None:
    cfg = SimConfig(dt=0.25, t_total=10.0, noise_std=0.0, temp_noise_std=0.0, moving_avg_window=8)
    sim = DosimeterSimulator(cfg, SENSOR_CONFIGS)

    sim.set_reconstruction_params(spacing_steps=0, window_points=0)
    assert sim.reconstruction_spacing_steps == 1
    assert sim.reconstruction_window_points == 1
    for state in sim.state.values():
        assert len(state.window) == 1

    sim.set_reconstruction_params(spacing_steps=4, window_points=12)
    assert sim.reconstruction_spacing_steps == 4
    assert sim.reconstruction_window_points == 12

    sim.reset()
    for state in sim.state.values():
        assert len(state.window) == 12


def test_positive_dose_generates_non_negative_reconstructed_output() -> None:
    cfg = SimConfig(dt=0.25, t_total=6.0, noise_std=0.0, temp_noise_std=0.0)
    sim = DosimeterSimulator(cfg, SENSOR_CONFIGS)

    for i, _ in enumerate(sim.time):
        sim.step(0.01, cfg.temp_ref_c, i)

    for sensor in SENSOR_CONFIGS:
        dose = sim.dose_data[sensor.name]
        finite = dose[np.isfinite(dose)]
        assert finite.size > 0
        assert np.all(finite >= 0.0)
