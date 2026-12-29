"""Fatigue life and breaking load against tests of real specimens.

Four published test series, each built from its stated dimensions and loaded as in the test:

* smooth 6061-T6 bars (CC-BY-4.0, zenodo 24818850): cycles to failure at four stresses,
* a double-notched S380 flat bar (M. Braun et al., zenodo 6020696): cycles to crack and break,
* 7075-T651 lugs on a pin (M. Brown 2012, in zenodo 24139404): cycles to separation,
* notched mortar beams in three-point bending (CARPIUC, zenodo 3233491): the breaking load.

A calculated life is compared with the median of the tests at the same load. The planned limit is
a factor of 3, and 20% for the breaking load.
"""

from __future__ import annotations

import csv
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import data, shapes
from .report import Run

LIFE_FACTOR = 3.0
BREAKING_SHARE = 0.2
STEEL = {
    "name": "QStE380",
    "youngs_modulus_mpa": 210_000.0,
    "poisson_ratio": 0.3,
    "density_g_per_cm3": 7.85,
    "allowable_von_mises_mpa": 389.6,
}
UTS_STEEL_MPA = 523.8  # estimated in the dataset from the measured hardness
UTS_AL6061_MPA = 313.0  # stated in the dataset
LOAD_RATIO_AL = 0.1
LUG = {"hole": 9.13, "outer": 18.26, "length": 60.0, "thickness": 6.35}
MORTAR = {
    "name": "mortar (CARPIUC, NF EN 196-1)",
    "youngs_modulus_mpa": 20_030.0,
    "poisson_ratio": 0.2,
    "density_g_per_cm3": 2.3,
    "allowable_von_mises_mpa": 4.1,
}
#: As in the published check of this beam (scripts/verify_crack_growth.py): the strength in
#: bending and the softening of concrete.
MORTAR_STRENGTH_MPA = 4.1
MORTAR_ENERGY_N_PER_MM = 0.1146
#: The nodes to start the second run with, which the first one asks for.
MORTAR_NODES = 40_000


@dataclass(frozen=True)
class Inputs:
    aluminium: dict[float, list[int]]  # peak stress (MPa) -> cycles to failure
    steel: dict[float, list[float]]  # nominal range (MPa) -> cycles to failure
    steel_crack: dict[
        float, list[float]
    ]  # nominal range (MPa) -> cycles to a small crack
    lugs: dict[float, list[int]]  # peak pin load (kN) -> cycles to separation
    mortar_peaks_n: list[float]
    mesh: dict[str, float]


def _notched_rows(path: Path, series: int) -> list[dict[str, Any]]:
    import openpyxl

    book = openpyxl.load_workbook(path, data_only=True, read_only=True)
    rows = list(book["data"].iter_rows(values_only=True))
    names = [str(n).strip() for n in rows[0]]
    return [dict(zip(names, row, strict=True)) for row in rows[1:] if row[0] == series]


def real_inputs(files: dict[str, Path]) -> Inputs:
    aluminium: dict[float, list[int]] = {}
    with files["al6061/constant_amplitude_specimens.csv"].open(
        encoding="utf-8"
    ) as handle:
        for row in csv.DictReader(handle):
            aluminium.setdefault(float(row["sigma_max_mpa"]), []).append(
                int(row["cycles_to_failure"])
            )
    steel: dict[float, list[float]] = {}
    crack: dict[float, list[float]] = {}
    for row in _notched_rows(
        data.paths("stress")["notched/notched_specimens.xlsx"], 21
    ):
        level = float(row["Nominal stress range at notch section [MPa]"])
        if not row["Runout"]:
            steel.setdefault(level, []).append(float(row["N_f"]))
            if row["N_sci_exp"]:
                crack.setdefault(level, []).append(float(row["N_sci_exp"]))
    lugs: dict[float, list[int]] = {}
    with files["lugs/brown2012_lives.csv"].open(encoding="utf-8") as handle:
        lines = [line for line in handle if not line.startswith("#")]
    for row in csv.DictReader(lines):
        if row["fit"] == "loose" and row["runout"] == "0":
            lugs.setdefault(float(row["P_max_kN"]), []).append(int(row["N"]))

    sys.path.insert(0, str(data.REPO_ROOT / "scripts" / "studies_3d"))
    import fetch_open_source_3d_datasets as studies
    from study4_phase_field_3d import load_carpiuc_3pb_coupons

    studies.fetch_carpiuc()
    peaks = [c["peak_force_n"] for c in load_carpiuc_3pb_coupons(studies.CARPIUC_DIR)]
    return Inputs(
        aluminium=aluminium,
        steel={level: steel[level] for level in (250.0, 312.5)},
        steel_crack=crack,
        lugs={load: lugs[load] for load in (20.0, 12.0)},
        mortar_peaks_n=peaks,
        mesh={"bar": 2.0, "notched": 2.0, "lug": 3.0, "beam": 12.0},
    )


def small_inputs(folder: Path) -> Inputs:
    """One load level of each series on coarse meshes. The measured numbers stand in only."""
    return Inputs(
        aluminium={204.0: [551_689]},
        steel={},
        steel_crack={},
        lugs={20.0: [18_000]},
        mortar_peaks_n=[],
        mesh={"bar": 4.0, "lug": 5.0},
    )


def _face(faces: list[dict[str, Any]], axis: int, at: float) -> list[str]:
    """The flat faces whose centre lies at ``at`` along ``axis``."""
    return [
        f["face_tag"]
        for f in faces
        if f["kind"] == "planar" and abs(f["centroid_mm"][axis] - at) < 0.01
    ]


def _within(run: Run, name: str, calculated: float | None, measured: float) -> None:
    ratio = None if not calculated else measured / calculated
    run.check(
        name,
        ratio is not None and 1.0 / LIFE_FACTOR <= ratio <= LIFE_FACTOR,
        {
            "calculated": calculated,
            "measured_median": measured,
            "measured_over_calculated": ratio,
        },
        f"within a factor of {LIFE_FACTOR:g}",
    )


def _cycles_in_check(run: Run, workspace: str) -> tuple[float | None, dict[str, Any]]:
    check = run.call(
        "certify.check_part_3d",
        {"workspace_dir": workspace},
    )
    nominal = next(s for s in check["scenarios"] if s["name"] == "nominal")
    return nominal.get("cycles_until_crack"), nominal


def _aluminium(run: Run, inputs: Inputs) -> None:
    """A smooth bar 8 x 4 mm: the stress is the same everywhere, as in the test section."""
    run.upload(shapes.bar(run.root / "uploads" / "bar.step", 40.0, 8.0, 4.0))
    run.call(
        "cad.import_3d",
        {
            "step_path": "uploads/bar.step",
            "workspace_dir": "bar",
            "mesh_size_mm": inputs.mesh["bar"],
        },
    )
    faces = run.call("cad.list_faces_3d", {"workspace_dir": "bar"})["faces"]
    held = [
        {"face_tag": _face(faces, axis, at)[0], "role": "supported", "fixed": [name]}
        for axis, at, name in ((0, -20.0, "x"), (1, -4.0, "y"), (2, -2.0, "z"))
    ]
    for stress, cycles in sorted(inputs.aluminium.items()):
        measured = statistics.median(cycles)
        run.call(
            "cad.set_design_brief_3d",
            {
                "workspace_dir": "bar",
                "faces": [
                    *held,
                    {
                        "face_tag": _face(faces, 0, 20.0)[0],
                        "role": "loaded",
                        "force_n": [stress * 32.0, 0.0, 0.0],
                    },
                ],
                "material": {"preset": "aluminium-6061-t6"},
                "load_cycles": {
                    "planned_cycles": measured,
                    "load_ratio": LOAD_RATIO_AL,
                    "alloy_family": "aluminium",
                    "ultimate_tensile_mpa": UTS_AL6061_MPA,
                },
                "safety_factor_target": 1.0,
            },
        )
        calculated, nominal = _cycles_in_check(run, "bar")
        run.numbers[f"6061 at {stress:g} MPa"] = {
            "measured": sorted(cycles),
            "calculated": calculated,
            "peak_stress_mpa": nominal["stress_for_sf_mpa"],
        }
        _within(
            run, f"life of a smooth 6061-T6 bar at {stress:g} MPa", calculated, measured
        )


def _steel(run: Run, inputs: Inputs) -> None:
    """Fully reversed tension: the force of the brief is the highest one of a cycle."""
    if not inputs.steel:
        return
    run.upload(
        shapes.double_notched(
            run.root / "uploads" / "notched.step", radius=0.5, opening_deg=135.0
        )
    )
    run.call(
        "cad.import_3d",
        {
            "step_path": "uploads/notched.step",
            "workspace_dir": "notched",
            "mesh_size_mm": inputs.mesh["notched"],
        },
    )
    faces = run.call("cad.list_faces_3d", {"workspace_dir": "notched"})["faces"]
    for level, cycles in sorted(inputs.steel.items()):
        force = 0.5 * level * 64.0
        run.call(
            "cad.set_design_brief_3d",
            {
                "workspace_dir": "notched",
                "faces": [
                    {"face_tag": _face(faces, 0, -30.0)[0], "role": "clamped"},
                    {
                        "face_tag": _face(faces, 0, 30.0)[0],
                        "role": "loaded",
                        "force_n": [force, 0.0, 0.0],
                    },
                ],
                "material": STEEL,
                "safety_factor_target": 1.0,
            },
        )
        measured = statistics.median(cycles)
        life = run.call(
            "multiphysics.solve_fatigue_life_3d",
            {
                "workspace_dir": "notched",
                "load_ratio": -1.0,
                "planned_cycles": measured,
                "alloy_family": "steel",
                "ultimate_tensile_mpa": UTS_STEEL_MPA,
                # Typical of a structural steel; the datasheet of the data set has none.
                "fracture_toughness_kic_mpa_sqrt_m": 100.0,
            },
        )
        run.numbers[f"S380 at {level:g} MPa range"] = {
            "measured_to_failure": sorted(cycles),
            "measured_to_small_crack": sorted(inputs.steel_crack.get(level, [])),
            "cycles_until_crack": life["findings"]["cycles_until_crack"],
            "cycles_to_break": life["findings"]["cycles_to_break"],
            "stress_where_it_starts_mpa": life["findings"]["stress_at_start_mpa"],
            "over_nominal": life["findings"]["stress_at_start_mpa"] / (0.5 * level),
        }
        _within(
            run,
            f"life of a notched S380 bar at {level:g} MPa nominal range",
            life["findings"]["cycles_to_break"],
            measured,
        )


def _lugs(run: Run, inputs: Inputs) -> None:
    run.upload(shapes.lug(run.root / "uploads" / "lug.step", **LUG))
    run.call(
        "cad.import_3d",
        {
            "step_path": "uploads/lug.step",
            "workspace_dir": "lug",
            "mesh_size_mm": inputs.mesh["lug"],
        },
    )
    faces = run.call("cad.list_faces_3d", {"workspace_dir": "lug"})["faces"]
    pressed = [
        f["face_tag"]
        for f in faces
        if f["kind"] == "cylindrical"
        and f["centroid_mm"][0] > 0.1
        and abs(f["area_mm2"] - 3.14159 * LUG["hole"] * LUG["thickness"]) < 2.0
    ]
    end = _face(faces, 0, -LUG["length"])
    for load, cycles in sorted(inputs.lugs.items()):
        measured = statistics.median(cycles)
        run.call(
            "cad.set_design_brief_3d",
            {
                "workspace_dir": "lug",
                "faces": [
                    {"face_tag": end[0], "role": "clamped"},
                    {
                        "face_tag": pressed[0],
                        "role": "loaded",
                        "force_n": [load * 1000.0, 0.0, 0.0],
                        "pin": True,
                    },
                ],
                "material": {"preset": "aluminium-7075-t6"},
                "load_cycles": {"planned_cycles": measured, "load_ratio": 0.05},
                "safety_factor_target": 1.0,
            },
        )
        calculated, nominal = _cycles_in_check(run, "lug")
        run.numbers[f"7075 lug at {load:g} kN"] = {
            "measured": sorted(cycles),
            "calculated": calculated,
            "peak_stress_mpa": nominal["stress_for_sf_mpa"],
        }
        _within(run, f"life of a 7075-T651 lug at {load:g} kN", calculated, measured)


def _mortar(run: Run, inputs: Inputs) -> None:
    if not inputs.mortar_peaks_n:
        return
    run.upload(shapes.notched_beam(run.root / "uploads" / "beam.step", pad=2.0))
    run.call(
        "cad.import_3d",
        {
            "step_path": "uploads/beam.step",
            "workspace_dir": "beam",
            "mesh_size_mm": inputs.mesh["beam"],
        },
    )
    faces = run.call("cad.list_faces_3d", {"workspace_dir": "beam"})["faces"]
    at = {
        (round(f["centroid_mm"][0]), round(f["centroid_mm"][1])): f["face_tag"]
        for f in faces
        if f["kind"] == "planar" and abs(f["area_mm2"] - 2.0 * 70.0) < 1.0
    }
    run.call(
        "cad.set_design_brief_3d",
        {
            "workspace_dir": "beam",
            "faces": [
                {
                    "face_tag": at[(0, 35)],
                    "role": "loaded",
                    "force_n": [0.0, -1000.0, 0.0],
                },
                {"face_tag": at[(-125, -35)], "role": "clamped"},
                {"face_tag": at[(125, -35)], "role": "supported", "fixed": ["y", "z"]},
            ],
            "material": MORTAR,
            "safety_factor_target": 1.0,
        },
    )
    measured = statistics.mean(inputs.mortar_peaks_n)
    arguments = {
        "workspace_dir": "beam",
        "fracture_toughness_gc_n_per_mm": MORTAR_ENERGY_N_PER_MM,
        "tensile_strength_mpa": MORTAR_STRENGTH_MPA,
        "softening": "concrete",
    }
    found = {}
    for label, extra in (("default", {}), ("finer", {"max_nodes": MORTAR_NODES})):
        result = run.call(
            "multiphysics.solve_phase_field_fracture_3d", {**arguments, **extra}
        )
        findings = result["findings"]
        found[label] = {
            "breaking_load_n": findings["highest_load_n"],
            "crack_width_mm": findings["length_scale_mm"],
            "warnings": result.get("warnings") or [],
        }
    run.numbers["mortar beams"] = {
        "measured_peaks_n": sorted(inputs.mortar_peaks_n),
        "runs": found,
    }
    high = found["default"]["breaking_load_n"] / measured - 1.0
    run.check(
        "a default run that is too high says so",
        high <= BREAKING_SHARE
        or any("too high" in w for w in found["default"]["warnings"]),
        {"share_above_measured": round(high, 3)},
        f"within {BREAKING_SHARE:.0%}, or a warning",
    )
    load = found["finer"]["breaking_load_n"]
    run.check(
        "breaking load of the notched mortar beams",
        abs(load / measured - 1.0) <= BREAKING_SHARE,
        {"calculated_n": load, "measured_mean_n": measured},
        f"within {BREAKING_SHARE:.0%}",
    )


def run(run: Run, inputs: Inputs) -> None:
    for part in (_aluminium, _steel, _lugs, _mortar):
        part(run, inputs)
