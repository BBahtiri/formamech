"""Mesh study of the 3D IPC contact solver against Hertz (sphere on flat).

Runs :func:`piginot.fem.ipc_hertz_check.run_hertz_check` at one indentation on a
sequence of meshes, and an indentation sweep on one mesh to fit the force
exponent, then writes a JSON summary. Takes about ten minutes on four CPU cores.

    python scripts/verify_ipc_hertz.py --out docs/assets/validation/ipc_hertz_check.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from piginot.fem.ipc_hertz_check import HertzCheckConfig, run_hertz_check

MESHES = ((6, 4), (8, 5), (10, 6), (14, 8), (20, 10))
SWEEP_MESH = (14, 8)
SWEEP_MM = (0.05, 0.1, 0.2)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="JSON file to write")
    parser.add_argument("--indentation-mm", type=float, default=0.1)
    args = parser.parse_args(argv)
    study = []
    for nb, ni in MESHES:
        cfg = HertzCheckConfig(block_cells=nb, indenter_cells=ni)
        doc = run_hertz_check((args.indentation_mm,), cfg).document()
        study.append(doc)
        p = doc["points"][0]
        print(f"{nb:>3} x {ni:<3} F/F_hertz = {p['force_ratio']:.3f} ({p['reason']})")
    nb, ni = SWEEP_MESH
    sweep = run_hertz_check(
        SWEEP_MM, HertzCheckConfig(block_cells=nb, indenter_cells=ni)
    ).document()
    print(f"exponent on {nb} x {ni}: {sweep['fitted_exponent']} (Hertz 1.5)")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"mesh_study": study, "sweep": sweep}, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
