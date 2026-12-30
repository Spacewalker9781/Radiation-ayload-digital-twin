"""Application entrypoint for the fake data dashboard."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from .config import SENSOR_CONFIGS, SimConfig, long_run_config
from .simulation.dosimeter import DosimeterSimulator
from .tk_dashboard import TkDashboard


def main(argv: Sequence[str] | None = None) -> None:
    """Create simulator and launch dashboard UI."""
    parser = argparse.ArgumentParser(description="Floating gate dosimeter simulator (synthetic data).")
    parser.add_argument("--days", type=float, help="simulate this many days in 1 min steps, for example 14")
    args = parser.parse_args(argv)
    if args.days is not None and args.days <= 0:
        parser.error("--days must be positive")
    cfg = SimConfig() if args.days is None else long_run_config(args.days)
    simulator = DosimeterSimulator(cfg, SENSOR_CONFIGS)
    TkDashboard(simulator).run()


if __name__ == "__main__":
    main()
