import pytest
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fake_data_dashboard.config import SENSOR_CONFIGS, SimConfig
from fake_data_dashboard.plotting.dose_display import (
    DOSE_UNIT,
    displayed_reconstruction_uncertainties,
    dose_magnitude_factor,
    format_dose_readout,
    format_reconstructed_readout,
    format_dose_with_uncertainty,
    format_dose_with_si,
    latest_displayed_reconstructed_values,
    reconstruction_uncertainty,
)
from fake_data_dashboard.simulation.dosimeter import DosimeterSimulator
from fake_data_dashboard.simulation.profiles import ProfileEngine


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


@pytest.mark.parametrize(
    "value, expected",
    [
        (0.0, "0 Gy/s"),
        (1e-6, "1 uGy/s"),
        (2.5e-3, "2.5 mGy/s"),
        (3.2, "3.2 Gy/s"),
        (2500.0, "2.5 kGy/s"),
        (1e8, "100 MGy/s"),
        (1e12, "1000000 MGy/s"),
    ],
)
def test_format_dose_with_si_uses_compact_prefixes(value: float, expected: str) -> None:
    assert format_dose_with_si(value) == expected


@pytest.mark.parametrize("value", [1e-12, 1e-9, 4.2e-6, 7.5e3, 1e8, 1e12])
def test_format_dose_readout_avoids_scientific_notation_for_supported_range(value: float) -> None:
    assert "e" not in format_dose_readout(value).lower()


def test_latest_displayed_reconstructed_values_are_taken_from_plotted_series() -> None:
    displayed_series = [
        {"x": np.array([0.0, 1.0, 2.0]), "y": np.array([np.nan, 0.10, 0.20])},
        {"x": np.array([0.0, 1.0]), "y": np.array([np.nan, np.nan])},
        {"x": np.array([0.0, 1.0, 2.0]), "y": np.array([0.05, 0.15, np.nan])},
    ]
    sensor_names = ["S1", "S2", "S3", "S4"]

    latest = latest_displayed_reconstructed_values(displayed_series, sensor_names)

    assert latest["S1"] == pytest.approx(0.20)
    assert np.isnan(latest["S2"])
    assert latest["S3"] == pytest.approx(0.15)
    assert np.isnan(latest["S4"])


def test_summary_and_reconstructed_labels_can_share_one_latest_value_source() -> None:
    displayed_series = [{"x": np.array([0.0, 1.0]), "y": np.array([0.01, 0.03])}]
    sensor_names = ["S1"]

    latest = latest_displayed_reconstructed_values(displayed_series, sensor_names)
    s1_value = format_dose_readout(latest["S1"])
    reconstructed_text = f"S1={format_dose_readout(latest['S1'])}"

    assert reconstructed_text == f"S1={s1_value}"


def test_reconstruction_uncertainty_uses_recent_finite_tail() -> None:
    values = np.array([np.nan, 0.10, 0.20, 0.40])
    sigma = reconstruction_uncertainty(values, tail_points=2)
    assert sigma == pytest.approx(0.10)


def test_displayed_reconstruction_uncertainties_follow_plotted_series() -> None:
    displayed_series = [
        {"x": np.array([0.0, 1.0, 2.0, 3.0]), "y": np.array([np.nan, 0.10, 0.20, 0.40])},
        {"x": np.array([0.0]), "y": np.array([0.25])},
        {"x": np.array([0.0, 1.0]), "y": np.array([np.nan, np.nan])},
    ]
    sensor_names = ["S1", "S2", "S3", "S4"]

    uncertainties = displayed_reconstruction_uncertainties(
        displayed_series,
        sensor_names,
        tail_points=2,
    )

    assert uncertainties["S1"] == pytest.approx(0.10)
    assert uncertainties["S2"] == pytest.approx(0.0)
    assert np.isnan(uncertainties["S3"])
    assert np.isnan(uncertainties["S4"])


@pytest.mark.parametrize(
    "value, uncertainty, expected",
    [
        (0.0123, 0.00056, "1.23 +/- 0.1 cGy/s"),
        (2.8e-5, 3.4e-6, "28 +/- 3.4 uGy/s"),
        (0.0, 0.0, "0 +/- 0.1 Gy/s"),
    ],
)
def test_format_dose_with_uncertainty_uses_one_shared_unit(
    value: float,
    uncertainty: float,
    expected: str,
) -> None:
    assert format_dose_with_uncertainty(value, uncertainty) == expected


def test_format_dose_with_uncertainty_sigma_uses_one_decimal_digit() -> None:
    text = format_dose_with_uncertainty(0.0123, 0.00056)
    sigma_text = text.split("+/-", maxsplit=1)[1].strip().split(" ", maxsplit=1)[0]
    assert sigma_text == "0.1"


def test_format_dose_with_uncertainty_caps_sigma_at_point_one_in_display_unit() -> None:
    text = format_dose_with_uncertainty(1.0, 0.9)
    assert text == "1 +/- 0.9 Gy/s"


def test_format_dose_with_uncertainty_caps_sigma_at_nine_point_nine_in_display_unit() -> None:
    text = format_dose_with_uncertainty(1000.0, 50000.0)
    assert text == "1 +/- 9.9 kGy/s"


def test_format_reconstructed_readout_uses_single_unit_for_all_sensors() -> None:
    latest = {"S1": 0.010, "S2": 0.011}
    uncertainties = {"S1": 0.0002, "S2": 0.0003}
    text = format_reconstructed_readout(latest, uncertainties, ["S1", "S2"])
    assert text.startswith("Reconstructed (")
    assert "S1=1 +/- 0.1" in text
    assert "S2=1.1 +/- 0.1" in text
    assert text.count("cGy/s") <= 1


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
