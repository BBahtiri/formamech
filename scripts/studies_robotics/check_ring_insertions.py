"""Slip and jam check on 300 real insertions of copper rings (Franka Panda, ATI Nano25).

Data: Simonič and Majcen Horvat, "Copper Rings Insertion Attempts Dataset",
doi:10.5281/zenodo.6364950, CC-BY-4.0. The robot pushes a ring into one of four slots, with the
target off by 0 to 3 mm. Nothing of it is in this repository: download ``insertion-dataset.zip``,
unpack it and run

    python scripts/studies_robotics/check_ring_insertions.py <folder>/kd-feb4

The files have no time column; the samples are taken as 100 Hz. They say nothing about which
insertions went well either, so this shows how the check's answers follow the misalignment, not
how often they are right.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from piginot.robotics.bridges import SimulatorWrenchTrace
from piginot.robotics.contact_log import ContactLogSettings, check_contact_log

RATE_HZ = 100.0


def _table(path: Path, columns: int) -> np.ndarray:
    return np.loadtxt(path, delimiter=",", dtype=np.float64)[:, :columns]


def _insertion(force_file: Path) -> SimulatorWrenchTrace:
    run = force_file.name.removeprefix("ft_tool_")
    wrench = _table(force_file, 6)
    tool = 1000.0 * _table(force_file.with_name(f"x_{run}"), 3)
    command = 1000.0 * _table(force_file.with_name(f"x_ref_{run}"), 3)
    n = min(len(wrench), len(tool), len(command))
    return SimulatorWrenchTrace(
        source_simulator="ati_nano25",
        body_name="tool",
        times_s=np.arange(n) / RATE_HZ,
        forces_n=wrench[:n, :3],
        torques_n_mm=1000.0 * wrench[:n, 3:],
        peak_force_n=float(np.linalg.norm(wrench[:n, :3], axis=1).max()),
        peak_torque_n_mm=float(1000.0 * np.linalg.norm(wrench[:n, 3:], axis=1).max()),
        trace_sha256="",
        positions_mm=tool[:n],
        commanded_mm=command[:n],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, help="the unpacked kd-feb4 folder")
    parser.add_argument("--friction-mu", type=float, default=0.6)
    parser.add_argument("--jam-behind-mm", type=float, default=2.0)
    args = parser.parse_args()
    settings = ContactLogSettings(
        friction_mu=args.friction_mu, jam_behind_mm=args.jam_behind_mm, tare_s=0.5
    )
    rows: dict[int, list[tuple[float, bool, bool]]] = defaultdict(list)
    for file in sorted(args.folder.glob("*/*/ft_tool_*.csv")):
        doc = check_contact_log(_insertion(file), settings)
        behind = max((e["behind_mm"] for e in doc["jam"]["events"]), default=0.0)
        off_mm = int(file.parent.name[-1])
        rows[off_mm].append(
            (behind, doc["jam"]["jam_count"] > 0, doc["slip"]["one_surface"])
        )
    print("| Target off by | Insertions | Median behind | Jams | Slip can be told |")
    print("|---|---|---|---|---|")
    for off_mm, runs in sorted(rows.items()):
        behind, jams, clear = (np.asarray(c) for c in zip(*runs, strict=True))
        print(
            f"| {off_mm} mm | {len(runs)} | {np.median(behind):.1f} mm "
            f"| {int(jams.sum())} ({jams.mean():.0%}) | {int(clear.sum())} ({clear.mean():.0%}) |"
        )


if __name__ == "__main__":
    main()
