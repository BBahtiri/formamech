"""Peak stress against a published value, and a tested beam in the credibility table.

* A double-notched S380 specimen (M. Braun et al., CC-BY-4.0, zenodo 6020696): the part check
  follows the peak stress onto finer meshes. Its published stress concentration factor is 3.1.
* The SUM4Re reclaimed steel beam with measured strains (CC-BY-4.0, zenodo 22686007): the sensor
  twin of ``scripts/studies_3d/sum4re_sensor_twin_check.py`` is calibrated on them, then the part
  check runs. The credibility table has to count the test for the beam, and none for the specimen.
"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import data, shapes
from .fatigue import STEEL, _face
from .report import Run

#: Of the factors of ASME V&V 40 that only a test of the real part can answer.
TEST_GROUPS = ("Validation: test", "Validation: comparison", "Applicability")
PUBLISHED_KT = 3.1
KT_SHARE = 0.1


@dataclass(frozen=True)
class Inputs:
    mesh_size_mm: float
    width_mm: float
    beam: bool
    peak_check: str = "auto"


def real_inputs(files: dict[str, Path]) -> Inputs:
    return Inputs(mesh_size_mm=2.0, width_mm=8.0, beam=True)


def small_inputs(folder: Path) -> Inputs:
    return Inputs(mesh_size_mm=4.0, width_mm=8.0, beam=False, peak_check="never")


def _tests_counted(table: dict[str, Any]) -> list[str]:
    """The factors about tests that have any evidence."""
    return [
        f["id"]
        for f in table["factors"]
        if f["group"] in TEST_GROUPS
        and any(status != "NONE" for status in f["status"].values())
    ]


def _table(run: Run, workspace: str) -> dict[str, Any]:
    result = run.call("governance.credibility_table_3d", {"workspace_dir": workspace})
    return result.get("table") or result.get("credibility_table") or result


def _principal_over_von_mises(workspace: Path) -> float:
    """The largest principal stress at the notch root over the von Mises stress there.

    The part check reports von Mises only, the published factor is that of the largest principal
    stress, and in the middle of a wide notch the two differ. Both are read from the displacements
    the check solved, with the element and the nodal average of the solver.
    """
    import numpy as np

    from piginot.fem.backend_3d import CellType3D, _tet_quadrature, _tet_shape_grads_ref

    mesh = json.loads((workspace / "geometry_3d" / "mesh_3d.json").read_text("utf-8"))
    nodes, cells = np.array(mesh["nodes"]), np.array(mesh["cells"])
    u = np.load(workspace / "results_3d" / "part_check_fields.npz")[
        "nodal_displacement"
    ]
    points, weights = _tet_quadrature(CellType3D.TET10)
    reference = _tet_shape_grads_ref(CellType3D.TET10, points)
    jacobian = np.einsum("eni,qnj->eqij", nodes[cells], reference)
    gradient = np.einsum("qnj,eqji->eqni", reference, np.linalg.inv(jacobian))
    strain = np.einsum("eni,eqnj->eqij", u[cells], gradient)
    strain = 0.5 * (strain + np.swapaxes(strain, -1, -2))
    e, nu = STEEL["youngs_modulus_mpa"], STEEL["poisson_ratio"]
    mu, lam = e / 2 / (1 + nu), e * nu / (1 + nu) / (1 - 2 * nu)
    trace = np.trace(strain, axis1=-1, axis2=-2)[..., None, None]
    stress = lam * trace * np.eye(3) + 2 * mu * strain
    volume = np.abs(np.linalg.det(jacobian)) * weights[None, :]

    def at_nodes(values: Any) -> Any:
        of_cell = (values * volume).sum(1) / volume.sum(1)
        per_node = np.repeat(volume.sum(1), cells.shape[1])
        total = np.bincount(
            cells.ravel(), np.repeat(of_cell, cells.shape[1]) * per_node, len(nodes)
        )
        return total / np.maximum(
            np.bincount(cells.ravel(), per_node, len(nodes)), 1e-12
        )

    dev = stress - np.trace(stress, axis1=-1, axis2=-2)[..., None, None] / 3 * np.eye(3)
    von_mises = at_nodes(np.sqrt(1.5 * (dev**2).sum((-1, -2))))
    principal = at_nodes(np.linalg.eigvalsh(stress)[..., -1])
    root = (np.abs(nodes[:, 0]) < 0.8) & (np.abs(np.abs(nodes[:, 2]) - 4.0) < 0.6)
    return float(principal[root].max() / von_mises[root].max())


def _specimen(run: Run, inputs: Inputs) -> None:
    run.upload(
        shapes.double_notched(
            run.root / "uploads" / "notched.step",
            radius=0.5,
            opening_deg=135.0,
            width=inputs.width_mm,
        )
    )
    run.call(
        "cad.import_3d",
        {
            "step_path": "uploads/notched.step",
            "workspace_dir": "specimen",
            "mesh_size_mm": inputs.mesh_size_mm,
        },
    )
    faces = run.call("cad.list_faces_3d", {"workspace_dir": "specimen"})["faces"]
    force = 100.0 * inputs.width_mm * 8.0  # 100 MPa on the net section
    run.call(
        "cad.set_design_brief_3d",
        {
            "workspace_dir": "specimen",
            "faces": [
                {"face_tag": _face(faces, 0, -30.0)[0], "role": "clamped"},
                {
                    "face_tag": _face(faces, 0, 30.0)[0],
                    "role": "loaded",
                    "force_n": [force, 0.0, 0.0],
                },
            ],
            "material": STEEL,
            "safety_factor_target": 1.2,
        },
    )
    check = run.call(
        "certify.check_part_3d",
        {"workspace_dir": "specimen", "peak_check": inputs.peak_check},
    )
    peak = check.get("peak_stress") or {}
    nominal = next(s for s in check["scenarios"] if s["name"] == "nominal")
    factor = nominal["stress_for_sf_mpa"] / 100.0
    run.numbers["specimen"] = {
        "verdict": check["verdict"],
        "peak_status": peak.get("status"),
        "von_mises_over_nominal": factor,
        "published_factor": PUBLISHED_KT,
        "meshes": [[m["nodes"], m["stress_mpa"]] for m in peak.get("on_meshes") or ()],
    }
    run.check(
        "the peak stress of the notch holds on finer meshes",
        peak.get("status") == "HOLDS",
        peak.get("status"),
        "HOLDS",
    )
    ratio = _principal_over_von_mises(run.root / "specimen")
    run.numbers["specimen"]["largest_principal_over_nominal"] = factor * ratio
    run.check(
        "largest principal stress of the notch against the published factor",
        abs(factor * ratio / PUBLISHED_KT - 1.0) <= KT_SHARE,
        {"calculated": factor * ratio, "published": PUBLISHED_KT},
        f"within {KT_SHARE:.0%}",
    )
    table = _table(run, "specimen")
    counted = _tests_counted(table)
    run.check(
        "no test of the part is claimed where there is none",
        not counted,
        counted,
        "no factor about tests has evidence",
        needs_real=False,
    )


def _beam(run: Run) -> None:
    study = data.REPO_ROOT / "scripts" / "studies_3d" / "sum4re_sensor_twin_check.py"
    summary = run.root / "sum4re_summary.json"
    subprocess.run(
        [
            sys.executable,
            str(study),
            "--root",
            str(run.root / "sum4re"),
            "--calibration-frames",
            "20",
            "--blind-frames",
            "4",
            "--summary",
            str(summary),
        ],
        check=True,
        cwd=data.REPO_ROOT,
    )
    measured = json.loads(summary.read_text(encoding="utf-8"))
    blind = measured["blind"]["known setup"]
    run.numbers["beam"] = {
        "dataset_sha256": measured["dataset_sha256"],
        "model_error_fraction": measured["calibration"]["model_error_fraction"],
        "blind": {
            name: {
                k: v[k]
                for k in (
                    "moments",
                    "verdicts",
                    "total_load_median_relative_error",
                    "identified_with_wrong_jacks",
                )
            }
            for name, v in measured["blind"].items()
        },
    }
    error = blind["total_load_median_relative_error"]
    run.check(
        "total jack load of the beam found from its strains",
        error is not None and error <= KT_SHARE,
        error,
        f"median error at most {KT_SHARE:.0%} with the setup known",
    )
    run.call(
        "certify.check_part_3d", {"workspace_dir": "sum4re/beam", "peak_check": "never"}
    )
    table = _table(run, "sum4re/beam")
    counted = _tests_counted(table)
    run.numbers["beam"]["test_factors_with_evidence"] = counted
    run.check(
        "the credibility table counts the test of the beam",
        bool(counted),
        counted,
        "at least one factor about tests has evidence",
    )


def run(run: Run, inputs: Inputs) -> None:
    _specimen(run, inputs)
    if inputs.beam:
        _beam(run)
