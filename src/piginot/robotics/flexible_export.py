"""Write a part's reduced flexible body next to the robot's URDF, MJCF and USD files.

URDF, MJCF and OpenUSD have no flexible bodies: the part is rigid there, or on six springs. The
Craig-Bampton body from ``robotics.reduce_flexible_part`` goes beside them as plain files that a
multibody tool with superelements reads:

* ``<stem>.flexible_part.stiffness.csv`` and ``.mass.csv``: the reduced matrices in SI, ordered
  as Simscape Multibody's Reduced Order Flexible Solid expects (per interface frame
  ``Tx Ty Tz Rx Ry Rz``, mount first, then the tool, then the modal coordinates);
* ``<stem>.flexible_part.m``: a MATLAB script that loads them with the frame origins and the
  damping ratio into a struct for that block's parameters;
* ``<stem>.flexible_part.json``: the same body with its check, units and provenance.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from piginot.contracts.canonical import canonical_json_bytes


def _csv(matrix: Any) -> bytes:
    rows = np.asarray(matrix, dtype=np.float64)
    if (
        rows.ndim != 2
        or rows.shape[0] != rows.shape[1]
        or not np.all(np.isfinite(rows))
    ):
        raise ValueError("the reduced matrices must be square and finite")
    return "".join(",".join(repr(float(v)) for v in row) + "\n" for row in rows).encode(
        "ascii"
    )


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_flexible_part(
    body: Mapping[str, Any],
    output_dir: Path,
    *,
    stem: str,
    part_link: str,
    parent_link: str,
    damping_ratio: float,
) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    """Write the body's files; return the file records, a manifest summary and a note."""
    if str(body.get("verdict")) != "REDUCED":
        raise ValueError(
            "the saved flexible body did not pass its frequency check (ESCALATED); run "
            "robotics.reduce_flexible_part again with a lower cutoff or more modes"
        )
    k_csv = _csv(body["stiffness"])
    m_csv = _csv(body["mass"])
    n_modes = int(body["n_modes"])
    if (
        len(k_csv.splitlines()) != 12 + n_modes
        or len(m_csv.splitlines()) != 12 + n_modes
    ):
        raise ValueError("the reduced matrices do not match the body's number of modes")
    base = f"{stem}.flexible_part"
    mount = [float(v) for v in body["mount_origin_m"]]
    tool = [float(v) for v in body["tool_origin_m"]]

    def row(v: list[float]) -> str:
        return " ".join(repr(x) for x in v)

    script = (
        f"% Reduced flexible body of the part on link {part_link}, from FormaMech\n"
        f"% (Craig-Bampton, 2 rigid interfaces and {n_modes} modes, SI units).\n"
        "% For Simscape Multibody's Reduced Order Flexible Solid: Number of Frames 2,\n"
        f"% frame 1 is the mount (connect it to {parent_link}), frame 2 the tool.\n"
        "% Origins are in the part's link frame. Damping: Uniform Modal.\n"
        "here = fileparts(mfilename('fullpath'));\n"
        f"formamech_part.origins = [{row(mount)}; {row(tool)}];\n"
        f"formamech_part.stiffness = readmatrix(fullfile(here, '{base}.stiffness.csv'));\n"
        f"formamech_part.mass = readmatrix(fullfile(here, '{base}.mass.csv'));\n"
        f"formamech_part.damping_ratio = {float(damping_ratio)!r};\n"
    ).encode("ascii")
    summary: dict[str, Any] = {
        "part_link": part_link,
        "mount_link": parent_link,
        "coordinates": list(body["coordinates"]),
        "n_modes": n_modes,
        "mount_origin_m": mount,
        "tool_origin_m": tool,
        "first_frequencies_hz": [
            float(m["frequency_hz"]) for m in body.get("clamped_modes", [])
        ][:6],
        "lumped_frequencies_hz": [
            float(v) for v in body.get("lumped_frequencies_hz", [])
        ],
        "cutoff_hz": float(body["cutoff_hz"]),
        "damping_ratio": float(damping_ratio),
        "flexible_body_sha256": str(body.get("receipt_sha256", "")),
    }
    record = {**dict(body), "export": summary}
    doc = canonical_json_bytes(record)
    files: list[dict[str, Any]] = []
    for suffix, fmt, data in (
        (".stiffness.csv", "csv", k_csv),
        (".mass.csv", "csv", m_csv),
        (".m", "matlab", script),
        (".json", "json", doc),
    ):
        (output_dir / f"{base}{suffix}").write_bytes(data)
        files.append({"format": fmt, "path": f"{base}{suffix}", "sha256": _sha(data)})
    note = (
        f"{part_link}: URDF, MJCF and USD have no flexible bodies, so the part is carried there "
        f"as a rigid body (or on its springs); its reduced flexible body ({n_modes} modes up to "
        f"{float(body['cutoff_hz']):g} Hz) is in {base}.m for Simscape Multibody"
    )
    return files, summary, note


__all__ = ("write_flexible_part",)
