"""Pydantic schemas for web simulation requests and responses."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


ProfileMode = Literal["constant", "sinusoidal", "linear", "zigzag", "step"]
DoseUnit = Literal["Gy/s", "mGy/s"]


class ProfileInput(BaseModel):
    """Profile configuration used for temperature and dose generation."""

    mode: ProfileMode = "constant"
    params: Dict[str, float] = Field(default_factory=dict)

    @field_validator("mode", mode="before")
    @classmethod
    def normalize_mode(cls, value: str) -> str:
        return value.lower() if isinstance(value, str) else value


class DoseProfileInput(ProfileInput):
    """Dose profile with unit conversion and output scaling controls."""

    unit: DoseUnit = "Gy/s"
    magnitude_scale: float = Field(default=1.0, ge=0.0001, le=100.0)
    fine_tune: float = Field(default=0.0, ge=-5.0, le=5.0)


class ArtifactsInput(BaseModel):
    """Optional simulation artifacts that emulate non-ideal behavior."""

    see_enabled: bool = False
    see_rate_hr: float = Field(default=2.0, ge=0.0, le=20.0)
    see_mag_hz: float = Field(default=1000.0, ge=50.0, le=5000.0)
    readout_enabled: bool = False
    readout_prob: float = Field(default=0.0, ge=0.0, le=0.05)


class SensorOverrides(BaseModel):
    """Per-sensor optional override values."""

    radiation_sensitivity: Optional[float] = Field(default=None, ge=10000.0, le=220000.0)
    temperature_sensitivity: Optional[float] = Field(default=None, ge=0.5, le=2.5)


class SimulationRequest(BaseModel):
    """Request payload used to run one simulation batch."""

    duration_s: float = Field(default=1800.0, ge=10.0, le=24 * 3600.0)
    noise_std: float = Field(default=150.0, ge=0.0, le=600.0)
    temperature: ProfileInput = Field(default_factory=ProfileInput)
    dose: DoseProfileInput = Field(default_factory=DoseProfileInput)
    artifacts: ArtifactsInput = Field(default_factory=ArtifactsInput)
    sensor_overrides: Dict[str, SensorOverrides] = Field(default_factory=dict)


class ControlState(BaseModel):
    """Server-side execution state for web controls."""

    running: bool
    last_updated_iso: Optional[str] = None


class SimulationResult(BaseModel):
    """Serializable simulation result for frontend chart rendering."""

    time_hours: List[float]
    sensors: List[str]
    reference: Dict[str, List[Optional[float]]]
    raw: Dict[str, List[Optional[float]]]
    dose_smoothed: Dict[str, List[Optional[float]]]
    temperature: List[Optional[float]]
    dose_input_gy_s: List[Optional[float]]
    axis_bounds: Dict[str, Dict[str, float]] = Field(default_factory=dict)


class ApiError(BaseModel):
    """Consistent API error payload."""

    detail: str
