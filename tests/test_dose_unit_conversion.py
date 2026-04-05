import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fake_data_dashboard.tk_dashboard import (
    dose_magnitude_factor,
    dose_display_scale_for_unit,
    dose_unit_change_factor,
    dose_unit_to_gy_scale,
)


@pytest.mark.parametrize(
    "unit, expected",
    [
        ("Gy/s", 1.0),
        ("mGy/s", 1e-3),
    ],
)
def test_dose_unit_to_gy_scale(unit: str, expected: float) -> None:
    assert dose_unit_to_gy_scale(unit) == pytest.approx(expected)


@pytest.mark.parametrize(
    "unit, expected",
    [
        ("Gy/s", 1.0),
        ("mGy/s", 1e3),
    ],
)
def test_dose_display_scale_for_unit(unit: str, expected: float) -> None:
    assert dose_display_scale_for_unit(unit) == pytest.approx(expected)


def test_dose_unit_change_factor_roundtrip_identity() -> None:
    gy_to_mgy = dose_unit_change_factor("Gy/s", "mGy/s")
    mgy_to_gy = dose_unit_change_factor("mGy/s", "Gy/s")
    assert gy_to_mgy == pytest.approx(1000.0)
    assert mgy_to_gy == pytest.approx(0.001)
    assert gy_to_mgy * mgy_to_gy == pytest.approx(1.0)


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


def test_unit_switch_changes_physical_value_for_same_slider_number() -> None:
    # Same slider number interpreted in different units should change physical Gy/s.
    display_value = 0.0125

    physical_in_gy_mode = display_value * dose_unit_to_gy_scale("Gy/s")
    physical_in_mgy_mode = display_value * dose_unit_to_gy_scale("mGy/s")

    assert physical_in_gy_mode == pytest.approx(1000.0 * physical_in_mgy_mode)
    assert dose_display_scale_for_unit("mGy/s") == pytest.approx(1000.0)


def test_number_and_magnitude_compose_final_display_value() -> None:
    profile_plus_trim = 2.5
    exp = -3
    display_value = profile_plus_trim * dose_magnitude_factor(exp)

    assert display_value == pytest.approx(2.5e-3)
