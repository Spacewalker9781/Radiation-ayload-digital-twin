import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fake_data_dashboard.config import SENSOR_CONFIGS
from fake_data_dashboard.simulation.dosimeter import SensorState
from fake_data_dashboard.simulation.profiles import ProfileEngine


def _base_profile_params() -> dict[str, float]:
    return {
        "base": 1.0,
        "amplitude": 2.0,
        "period": 10.0,
        "phase": 0.0,
        "start": 1.0,
        "slope": 0.5,
        "clamp_min": 0.0,
        "clamp_max": 5.0,
        "center": 2.0,
        "low": 1.0,
        "high": 4.0,
        "duty": 0.5,
        "noise": 0.0,
    }


@pytest.mark.parametrize(
    "mode, t_sec, expected",
    [
        ("constant", 123.0, 1.0),
        ("sinusoidal", 150.0, 3.0),
        ("step", 0.0, 4.0),
    ],
)
def test_profile_engine_known_points(mode: str, t_sec: float, expected: float) -> None:
    params = _base_profile_params()
    value = ProfileEngine.evaluate(mode, t_sec, params)
    assert value == pytest.approx(expected)


def test_profile_engine_unknown_mode_falls_back_to_base() -> None:
    params = _base_profile_params()
    assert ProfileEngine.evaluate("unknown", 0.0, params) == pytest.approx(params["base"])


def test_sensor_state_resize_window_keeps_latest_finite_values() -> None:
    sensor_cfg = SENSOR_CONFIGS[0]
    st = SensorState(sensor_cfg, window_size=5)

    for value in [1.0, np.nan, 2.0, 3.0, 4.0]:
        st.append_dose(value)

    st.resize_window(3)
    finite = st.window[np.isfinite(st.window)]
    assert finite.tolist() == pytest.approx([2.0, 3.0, 4.0])


def test_sensor_state_freq_history_returns_steps_ago() -> None:
    sensor_cfg = SENSOR_CONFIGS[0]
    st = SensorState(sensor_cfg, window_size=4)

    for value in [10.0, 11.0, 12.0, 13.0]:
        st.push_true_freq(value)

    assert st.freq_steps_ago(0) == pytest.approx(13.0)
    assert st.freq_steps_ago(2) == pytest.approx(11.0)
    assert np.isnan(st.freq_steps_ago(8))
