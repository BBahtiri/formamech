"""The sensor twin on a real structure: the SUM4Re reclaimed IPE 200 beam.

Runs the product path, the same capabilities the Workbench, the CLI and MCP use:

1. ``cad.import_3d`` of the beam (the Study 3 geometry: IPE 200, two stub columns,
   three jack pads, prop footplates), ``cad.set_design_brief_3d`` with the left
   column foot clamped and the right one a pin (y and z held).
2. ``identify.calibrate_sensor_twin_3d`` on test 1, with and without the prop, the
   jack load cells as the known loads. Test 1 puts the jacks on one after another,
   so the twin learns how each jack reaches each fibre channel.
3. ``identify.reconstruct_from_sensors_3d`` on tests 2 and 3, which the calibration
   never saw, twice per moment:

   * open: any of the three jacks, prop in or out;
   * known setup: the supports and the jacks in use are stated, the twin finds how
     much each pushes.

The load cells are the truth; the twin never sees them. Data: J. C. Jiménez
Fernández and M. Ezquerro, SUM4Re FOS steel beam dataset, Zenodo
doi:10.5281/zenodo.22686007, CC-BY-4.0. The workbook is fetched on first use (or
put it in ``.formamech-runs/datasets/sum4re-fos-steel-beam/``).

    python scripts/studies_3d/sum4re_sensor_twin_check.py --blind-frames 10
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import study3_digital_twin_3d as s3  # noqa: E402

from piginot.harness import FormaMechAgentHarness, HarnessBudget  # noqa: E402
from piginot.identify.contracts import SensorReading  # noqa: E402
from piginot.identify.sensors import (  # noqa: E402
    second_difference_sigma,
    write_gage_table,
)
from piginot.ui.workbench_3d import Workbench3DWorkspace  # noqa: E402

# Fibre-optic channels on the underside of the bottom flange. Study 3 placed them
# from test 1, which here only calibrates; each reads over 420 mm of fibre.
CHANNELS = ("CH4", "CH5", "CH7", "CH8")
CHANNEL_X_MM = (490.0, 1440.0, 2620.0, 3830.0)
CHANNEL_LENGTH_MM = 420.0
PAD_AREA_MM2 = s3.PAD_W * s3.B_FLANGE
STEEL = {
    "name": "reclaimed S275",
    "youngs_modulus_mpa": s3.E_STEEL_MPA,
    "poisson_ratio": s3.NU_STEEL,
    "density_g_per_cm3": 7.85,
    "allowable_von_mises_mpa": 275.0,
}


def _ok(env: Any) -> dict[str, Any]:
    if not env.ok:
        raise RuntimeError(
            f"{env.capability}: {env.error_message} {env.recovery_hint or ''}"
        )
    return dict(env.result)


def _moments(loads_kn: np.ndarray, count: int) -> np.ndarray:
    """``count`` moments spread over the part of a test with more than 3 kN on the beam."""
    loaded = np.nonzero(loads_kn.sum(axis=1) > 3.0)[0]
    return loaded[np.linspace(0, len(loaded) - 1, count).round().astype(int)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--calibration-frames", type=int, default=60, help="per test-1 sheet"
    )
    ap.add_argument("--blind-frames", type=int, default=10, help="per test-2/3 sheet")
    ap.add_argument("--mesh-size-mm", type=float, default=64.0)
    ap.add_argument(
        "--root", type=Path, default=Path(".formamech-runs/sum4re-sensor-twin")
    )
    ap.add_argument("--summary", type=Path, default=None)
    a = ap.parse_args()
    t0 = time.perf_counter()

    if not s3.DATASET_XLSX.is_file():
        from fetch_open_source_3d_datasets import fetch_sum4re

        fetch_sum4re()
    sha = hashlib.sha256(s3.DATASET_XLSX.read_bytes()).hexdigest()
    data = s3.load_sum4re_excel(s3.DATASET_XLSX)

    root = a.root.resolve()
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    s3.build_sum4re_step(root / "beam.step")
    h = FormaMechAgentHarness(
        root,
        budget=HarnessBudget(
            max_fem_solves=5000, max_dofs=500_000, max_training_epochs=1
        ),
    )
    _ok(
        h.invoke(
            "cad.import_3d",
            {
                "step_path": "beam.step",
                "workspace_dir": "beam",
                "mesh_size_mm": a.mesh_size_mm,
                "element_type": "tet10",
            },
        )
    )
    mesh = Workbench3DWorkspace(root / "beam").load_mesh()
    assert mesh is not None
    roles = s3.identify_beam_faces(mesh)
    foot, pin, wings = roles["left_base"], roles["right_pin"][0], roles["right_prop"]
    pads = [roles["c1_pad"][0], roles["c2_pad"][0], roles["c3_pad"][0]]
    without_prop = {"clamped_faces": list(foot), "supported_faces": [f"{pin}:yz"]}
    with_prop = {
        "clamped_faces": list(foot),
        "supported_faces": [f"{pin}:yz", *(f"{w}:z" for w in wings)],
    }
    _ok(
        h.invoke(
            "cad.set_design_brief_3d",
            {
                "workspace_dir": "beam",
                "faces": [
                    *({"face_tag": t, "role": "clamped"} for t in foot),
                    {"face_tag": pin, "role": "supported", "fixed": ["y", "z"]},
                    *(
                        {
                            "face_tag": p,
                            "role": "loaded",
                            "pressure_mpa": 1.0e4 / PAD_AREA_MM2,
                        }
                        for p in pads
                    ),
                ],
                "material": STEEL,
                "safety_factor_target": 1.5,
            },
        )
    )

    def readings_file(sheet: str, row: int) -> str:
        arr = data[sheet]
        strain = arr[:, 3:]
        sigma = [
            max(second_difference_sigma(list(strain[:, j])) or 0.0, 0.2)
            for j in range(4)
        ]
        readings = [
            SensorReading(
                CHANNELS[j],
                "strain",
                (CHANNEL_X_MM[j], 0.0, 0.0),
                (1.0, 0.0, 0.0),
                float(strain[row, j]) * 1.0e-6,
                sigma[j] * 1.0e-6,
                CHANNEL_LENGTH_MM,
            )
            for j in range(4)
        ]
        rel = f"beam/readings/{sheet.replace(' ', '_')}_{row}.csv"
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        write_gage_table(
            root / rel,
            readings,
            comment=f"SUM4Re {sheet}, row {row} (CC-BY-4.0, doi:10.5281/zenodo.22686007)",
        )
        return rel

    cases = []
    for prop in (True, False):
        sheet = f"{'CON' if prop else 'SIN'} PUNTALES TEST1"
        for row in _moments(data[sheet][:, :3], a.calibration_frames):
            jacks = data[sheet][row, :3]
            cases.append(
                {
                    "readings_path": readings_file(sheet, int(row)),
                    "loads": [
                        {
                            "face_tag": p,
                            "pressure_mpa": max(float(f), 0.0) * 1000.0 / PAD_AREA_MM2,
                        }
                        for p, f in zip(pads, jacks, strict=True)
                    ],
                    **(with_prop if prop else without_prop),
                    "test": "TEST1",
                }
            )
    cal = _ok(
        h.invoke(
            "identify.calibrate_sensor_twin_3d",
            {"workspace_dir": "beam", "cases": cases},
        )
    )
    print(
        f"calibration on test 1: scale {cal['response_scale']:.4f}, model error "
        f"{cal['model_error_fraction']:.4f} ({cal['readings']} readings) "
        f"[{time.perf_counter() - t0:.0f} s]",
        flush=True,
    )

    rows: list[dict[str, Any]] = []
    for sheet in (
        "CON PUNTALES TEST2",
        "CON PUNTALES TEST3",
        "SIN PUNTALES TEST2",
        "SIN PUNTALES TEST3",
    ):
        prop = sheet.startswith("CON")
        used = pads[:2] if "TEST2" in sheet else pads[1:]
        held = with_prop if prop else without_prop
        for row in _moments(data[sheet][:, :3], a.blind_frames):
            rel = readings_file(sheet, int(row))
            jacks = [float(v) for v in data[sheet][row, :3]]
            for scenario, extra in (
                (
                    "open",
                    {
                        "candidate_load_faces": pads,
                        "max_loaded_faces": 3,
                        "alternative_supports": [
                            with_prop["clamped_faces"] + with_prop["supported_faces"]
                        ],
                    },
                ),
                (
                    "known setup",
                    {**held, "candidate_load_faces": used, "max_loaded_faces": 2},
                ),
            ):
                r = _ok(
                    h.invoke(
                        "identify.reconstruct_from_sensors_3d",
                        {
                            "workspace_dir": "beam",
                            "readings_path": rel,
                            "draws": 40,
                            **extra,
                        },
                    )
                )
                chosen = next(c for c in r["candidates"] if c["selected"])
                upper = {
                    u["face_tag"]: u["upper_90_n"]
                    for u in r["estimate"]["unloaded_candidate_faces"]
                }
                est = {
                    ld["face_tag"]: (
                        ld["pressure_mpa"] * PAD_AREA_MM2 / 1000.0,
                        ld["pressure_std_mpa"] * PAD_AREA_MM2 / 1000.0,
                    )
                    for ld in r["estimate"]["loads"]
                    if ld["kind"] == "pressure"
                }
                rows.append(
                    {
                        "sheet": sheet,
                        "row": int(row),
                        "scenario": scenario,
                        "verdict": r["verdict"],
                        "jacks_kn": jacks,
                        "loaded_faces": chosen["load_faces"],
                        "held_faces": chosen["clamped_faces"],
                        "true_held": held["clamped_faces"] + held["supported_faces"],
                        "estimate_kn": est,
                        "unloaded_upper_kn": {
                            k: (None if v is None else v / 1000.0)
                            for k, v in upper.items()
                        },
                        "support_warning": any(
                            "supports apart" in w for w in r["warnings"]
                        ),
                        "reason": (r["reasons"] or [""])[0],
                    }
                )
        print(f"{sheet} [{time.perf_counter() - t0:.0f} s]", flush=True)

    summary: dict[str, Any] = {
        "dataset": "SUM4Re FOS steel beam, doi:10.5281/zenodo.22686007, CC-BY-4.0",
        "dataset_sha256": sha,
        "mesh_size_mm": a.mesh_size_mm,
        "nodes": len(mesh.nodes),
        "calibration": {
            k: cal[k]
            for k in (
                "response_scale",
                "model_error_fraction",
                "model_error_fraction_without_scale",
                "readings",
                "influence_error_fraction",
                "influence_error_by_sensor",
                "between_test_scale",
                "between_test_scale_source",
            )
        }
        | {
            "per_sensor": {
                p["sensor_id"]: p["model_error_fraction"] for p in cal["per_sensor"]
            },
            "learned_load_sensor_pairs": sum(
                len(item["factors"]) for item in cal["influence"]
            ),
        },
        "blind": {},
    }
    for scenario in ("open", "known setup"):
        group = [x for x in rows if x["scenario"] == scenario]
        ident = [x for x in group if x["verdict"] == "IDENTIFIED"]
        wrong, wrong_support, errs, inside, total = 0, 0, [], [], []
        for x in ident:
            truth = {p: max(f, 0.0) for p, f in zip(pads, x["jacks_kn"], strict=True)}
            pushing = sorted(p for p, f in truth.items() if f > 0.5)
            if sorted(x["loaded_faces"]) != pushing:
                wrong += 1
            if sorted(x["held_faces"]) != sorted(x["true_held"]):
                wrong_support += 1
            for p, f in truth.items():
                if p in x["estimate_kn"]:
                    m, s = x["estimate_kn"][p]
                    errs.append(m - f)
                    inside.append(abs(m - f) <= 1.645 * s)
                elif f > 0.5:
                    # A jack the answer leaves out: inside if the "up to" load the
                    # readings still allow on that pad covers it.
                    up = x["unloaded_upper_kn"].get(p)
                    errs.append(-f)
                    inside.append(up is not None and f <= up)
            total.append(
                abs(sum(m for m, _ in x["estimate_kn"].values()) - sum(truth.values()))
                / sum(truth.values())
            )
        summary["blind"][scenario] = {
            "moments": len(group),
            "verdicts": dict(collections.Counter(x["verdict"] for x in group)),
            "identified_with_wrong_jacks": wrong,
            "identified_with_wrong_prop_state": wrong_support,
            "jack_load_rms_error_kn": float(np.sqrt(np.mean(np.square(errs))))
            if errs
            else None,
            "total_load_median_relative_error": float(np.median(total))
            if total
            else None,
            "true_jack_load_inside_90_band": [int(sum(inside)), len(inside)],
            "top_reasons": collections.Counter(
                x["reason"][:120] for x in group if x["verdict"] != "IDENTIFIED"
            ).most_common(3),
        }
    print(json.dumps(summary["blind"], indent=2))
    if a.summary is not None:
        a.summary.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
