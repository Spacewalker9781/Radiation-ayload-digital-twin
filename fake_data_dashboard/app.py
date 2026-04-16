"""Application entrypoint for the fake data dashboard."""

from __future__ import annotations

from .config import SENSOR_CONFIGS, SimConfig
from .simulation.dosimeter import DosimeterSimulator
from .tk_dashboard import TkDashboard


def main() -> None:
    """Create simulator and launch dashboard UI."""
    cfg = SimConfig()
    simulator = DosimeterSimulator(cfg, SENSOR_CONFIGS)
    TkDashboard(simulator).run()


if __name__ == "__main__":
    main()
