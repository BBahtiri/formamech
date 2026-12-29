"""A printed robot part from its CAD file to the passport.

The mounting plate of the SO-101 arm (STEP, Apache-2.0) is held at its four screws and loaded on
its raised seat. The run checks it, rounds the sharp inner corners, lightens and reshapes it,
takes over the lighter versions, checks them again and writes the credibility table.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .report import Run, faces_with

# The size limit that the Workbench and the CLI give a user.
MAX_DOFS = 150_000

PLA = {
    "name": "PLA, printed (typical)",
    "youngs_modulus_mpa": 3500.0,
    "poisson_ratio": 0.36,
    "density_g_per_cm3": 1.24,
    "allowable_von_mises_mpa": 40.0,
}


@dataclass(frozen=True)
class Inputs:
    step: Path
    mesh_size_mm: float
    pressure_mpa: float
    clamped: Callable[[dict[str, Any]], bool]
    loaded: Callable[[dict[str, Any]], bool]
    reductions_pct: tuple[float, ...] = (20.0, 40.0)


def real_inputs(files: dict[str, Path]) -> Inputs:
    return Inputs(
        step=files["so101/WaveShare_Mounting_Plate_SO101.step"],
        mesh_size_mm=3.0,
        pressure_mpa=0.15,
        clamped=lambda f: (
            f["kind"] == "cylindrical" and abs(abs(f["centroid_mm"][0]) - 18.5) < 0.5
        ),
        loaded=lambda f: f["kind"] == "planar" and "z_max" in f.get("bbox_sides", ()),
    )


def small_inputs(folder: Path) -> Inputs:
    """A plate with a raised seat, held at its ends: the same steps in minutes."""
    import gmsh

    path = folder / "seat.step"
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        occ = gmsh.model.occ
        plate = occ.addBox(-20.0, -10.0, 0.0, 40.0, 20.0, 4.0)
        seat = occ.addBox(-6.0, -6.0, 4.0, 12.0, 12.0, 4.0)
        occ.fuse([(3, plate)], [(3, seat)])
        occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    return Inputs(
        step=path,
        mesh_size_mm=6.0,
        pressure_mpa=0.3,
        clamped=lambda f: (
            f["kind"] == "planar" and abs(abs(f["centroid_mm"][0]) - 20.0) < 0.1
        ),
        loaded=lambda f: f["kind"] == "planar" and "z_max" in f.get("bbox_sides", ()),
        reductions_pct=(20.0,),
    )


def _peak(check: dict[str, Any]) -> str:
    return str((check.get("peak_stress") or {}).get("status"))


def _summary(check: dict[str, Any]) -> dict[str, Any]:
    nominal = next(s for s in check["scenarios"] if s["name"] == "nominal")
    return {
        "verdict": check["verdict"],
        "safety_factor": nominal["safety_factor"],
        "mass_g": check["part"]["mass_g"],
        "peak": _peak(check),
        "sharp_corners_too_sharp": sum(
            c["radius_mm"] > check["requirement"]["corner_radius_mm"]
            for c in check.get("sharp_corners") or ()
        ),
    }


def _brief_kept(
    run: Run, workspace: str, before: dict[str, tuple[int, float]], step: str
) -> None:
    faces = run.call("cad.list_faces_3d", {"workspace_dir": workspace})["faces"]
    after = {role: faces_with(faces, role) for role in before}
    same = all(
        after[role][0] >= 1
        and abs(after[role][1] - before[role][1]) <= 0.02 * before[role][1]
        for role in before
    )
    run.check(
        f"supports and loads survive {step}",
        same,
        {role: [after[role][0], round(after[role][1], 1)] for role in after},
        "same clamped and loaded area within 2%",
        needs_real=False,
    )


def run(run: Run, inputs: Inputs) -> None:
    step = run.upload(inputs.step)
    run.call(
        "cad.import_3d",
        {
            "step_path": step,
            "workspace_dir": "part",
            "mesh_size_mm": inputs.mesh_size_mm,
        },
    )
    faces = run.call("cad.list_faces_3d", {"workspace_dir": "part"})["faces"]
    roles = [
        {"face_tag": f["face_tag"], "role": "clamped"}
        for f in faces
        if inputs.clamped(f)
    ] + [
        {
            "face_tag": f["face_tag"],
            "role": "loaded",
            "pressure_mpa": inputs.pressure_mpa,
        }
        for f in faces
        if inputs.loaded(f)
    ]
    run.call(
        "cad.set_design_brief_3d",
        {
            "workspace_dir": "part",
            "faces": roles,
            "material": PLA,
            "safety_factor_target": 2.0,
        },
    )
    faces = run.call("cad.list_faces_3d", {"workspace_dir": "part"})["faces"]
    before = {role: faces_with(faces, role) for role in ("clamped", "loaded")}
    run.numbers["brief"] = {role: list(v) for role, v in before.items()}

    first = run.call("certify.check_part_3d", {"workspace_dir": "part"})
    run.numbers["as_drawn"] = _summary(first)
    checks = [("as drawn", first)]

    if run.numbers["as_drawn"]["sharp_corners_too_sharp"]:
        left = []
        # A check after rounding can name corners that the first one did not need to, so round
        # what it names once more, as a user would.
        for _ in range(2):
            run.call("design.round_corners_3d", {"workspace_dir": "part"})
            _brief_kept(run, "part", before, "rounding the corners")
            second = run.call("certify.check_part_3d", {"workspace_dir": "part"})
            left.append(_summary(second)["sharp_corners_too_sharp"])
            if not left[-1]:
                break
        run.numbers["rounded"] = _summary(second)
        run.numbers["corners_too_sharp_after_each_rounding"] = left
        checks.append(("rounded", second))
        run.check(
            "no corner is drawn too sharp after rounding",
            left[-1] == 0,
            left,
            "none left after at most two roundings",
            needs_real=False,
        )
    current = checks[-1][1]

    for capability, label, extra in (
        (
            "design.lighten_part_3d",
            "lighter",
            {"reductions_pct": list(inputs.reductions_pct)},
        ),
        ("design.reshape_part_3d", "reshaped", {}),
    ):
        check = f"a {label} version that passes is lighter than the part"
        ranking, why = run.attempt(capability, {"workspace_dir": "part", **extra})
        if ranking is None:
            run.check(check, False, why, f"below {current['part']['mass_g']:.3f} g")
            continue
        versions = [
            {
                k: c.get(k)
                for k in (
                    "candidate_id",
                    "source",
                    "verdict",
                    "mass_g",
                    "safety_factor",
                )
            }
            for c in ranking["candidates"]
        ]
        run.numbers[f"{label}_versions"] = versions
        ours = [
            c
            for c in ranking["candidates"]
            if c["source"] != "current"
            and c["verdict"] == "PASS"
            and c["mass_g"] < current["part"]["mass_g"]
        ]
        run.check(
            check,
            bool(ours),
            None if not ours else round(min(c["mass_g"] for c in ours), 3),
            f"below {current['part']['mass_g']:.3f} g",
        )
        if not ours:
            continue
        best = min(ours, key=lambda c: c["mass_g"])
        run.call(
            "design.adopt_candidate_3d",
            {
                "workspace_dir": "part",
                "candidate_id": best["candidate_id"],
                "target_workspace_dir": label,
            },
        )
        _brief_kept(run, label, before, f"taking over the {label} version")
        again = run.call("certify.check_part_3d", {"workspace_dir": label})
        run.numbers[label] = _summary(again)
        checks.append((label, again))
        run.check(
            f"the {label} part meets the brief in a separate solve",
            again["verdict"] == "PASS",
            again["verdict"],
            "PASS",
        )

    run.check(
        "the safety factor holds on finer meshes in every check",
        all(_peak(check) == "HOLDS" for _, check in checks),
        {name: _peak(check) for name, check in checks},
        "HOLDS",
    )
    final = checks[-1][0]
    table = run.call(
        "governance.credibility_table_3d",
        {"workspace_dir": "part" if final in ("as drawn", "rounded") else final},
    )
    run.numbers["credibility"] = table.get("summary") or table.get("counts")
    run.check(
        "the credibility table and the passport are written",
        bool(table),
        sorted(table)[:12],
        "a table comes back",
        needs_real=False,
    )
