"""Design brief for one 3D part: which faces are clamped, which are loaded, what it is made of.

The brief is the stated engineering problem. It sits beside the 3D workspace as
``design_brief_3d.json`` and is bound to the imported geometry by its content hash, so
a brief written for one part can never be applied to another. Applying a brief also
rewrites the workspace's face assignments, so the Analysis page, the part check and
any later design tool read the same supports and loads from one place.

Only clamped and loaded faces are listed. Every other face is free. Loads are given
the way an engineer states them, as a force in newton spread evenly over the face or
a pressure in MPa pushing into it, and the traction the solver needs is derived from
the face area and recorded next to the input. A force on a hole that a pin or bolt
goes through is marked ``pin``, and the solver puts it on the side the pin presses. A load that comes again and again says how
often, and the highest stress the part may have goes down with that.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from piginot.certify.load_cycles import LoadCycles
from piginot.certify.material_presets import (
    CRACK_GROWTH_THRESHOLDS,
    MATERIAL_PRESETS,
)
from piginot.certify.part_check import (
    PartRequirement,
    face_areas_mm2,
    face_outward_normals,
    load_note,
    pressure_for,
)
from piginot.certify.same_place import NotAtSamePlace, faces_at_same_place
from piginot.contracts import canonical_json_bytes
from piginot.fem.backend_3d import TractionBC3D
from piginot.fem.pin_load_3d import pin_loads
from piginot.geometry.mesh3d import CanonicalMesh3D
from piginot.ui.workbench_3d.state_3d import (
    FaceAssignment3D,
    Workbench3DWorkspace,
    validate_face_assignments_3d,
)

BRIEF_3D_SCHEMA: Final = "formamech.design-brief-3d-v1"
BRIEF_FILENAME: Final = "design_brief_3d.json"
ROLES: Final = ("clamped", "supported", "loaded")
DIRECTIONS: Final = ("x", "y", "z")


class BriefError(ValueError):
    """A brief that cannot be applied, with a reason the user can act on."""


def _sha256_doc(doc: object) -> str:
    return hashlib.sha256(canonical_json_bytes(doc)).hexdigest()


@dataclass(frozen=True, slots=True)
class MaterialBrief:
    """Linear-elastic material and the stress the part may reach."""

    name: str
    youngs_modulus_mpa: float
    poisson_ratio: float
    density_g_per_cm3: float
    allowable_von_mises_mpa: float

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise BriefError("material name must be non-empty")
        for label, value in (
            ("youngs_modulus_mpa", self.youngs_modulus_mpa),
            ("density_g_per_cm3", self.density_g_per_cm3),
            ("allowable_von_mises_mpa", self.allowable_von_mises_mpa),
        ):
            if not math.isfinite(float(value)) or float(value) <= 0.0:
                raise BriefError(f"{label} must be finite and positive")
        if not math.isfinite(self.poisson_ratio) or not (
            0.0 <= self.poisson_ratio <= 0.49
        ):
            raise BriefError("poisson_ratio must be in [0, 0.49]")

    def document(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "youngs_modulus_mpa": float(self.youngs_modulus_mpa),
            "poisson_ratio": float(self.poisson_ratio),
            "density_g_per_cm3": float(self.density_g_per_cm3),
            "allowable_von_mises_mpa": float(self.allowable_von_mises_mpa),
        }

    @classmethod
    def from_document(cls, doc: Mapping[str, Any]) -> MaterialBrief:
        """Build from explicit numbers, or from ``preset`` with optional overrides."""
        base: dict[str, Any] = {}
        preset = doc.get("preset")
        if preset is not None:
            key = str(preset)
            if key not in MATERIAL_PRESETS:
                raise BriefError(
                    f"unknown material preset {key!r}; choose one of "
                    f"{sorted(MATERIAL_PRESETS)} or give the numbers"
                )
            base = dict(MATERIAL_PRESETS[key])
        merged = {**base, **{k: v for k, v in doc.items() if k != "preset"}}
        try:
            return cls(
                name=str(merged.get("name", "custom material")),
                youngs_modulus_mpa=float(merged["youngs_modulus_mpa"]),
                poisson_ratio=float(merged["poisson_ratio"]),
                density_g_per_cm3=float(merged.get("density_g_per_cm3", 7.85)),
                allowable_von_mises_mpa=float(merged["allowable_von_mises_mpa"]),
            )
        except KeyError as exc:
            raise BriefError(
                f"material needs {exc.args[0]!r} (or a preset such as 'steel-s355')"
            ) from exc
        except (TypeError, ValueError) as exc:
            if isinstance(exc, BriefError):
                raise
            raise BriefError(f"material has a non-numeric value: {exc}") from exc


@dataclass(frozen=True, slots=True)
class FaceRole:
    """One face that is clamped, supported or loaded. Faces not listed are free.

    A supported face holds only the directions in ``fixed``: a pin or a roller.
    Holding ``("y", "z")`` lets the face slide along x.

    A loaded face with ``pin`` is a hole that a pin or bolt pushes through with the
    force: the pin presses on the side it is pushed against and lets go of the other.
    """

    face_tag: str
    role: str
    force_n: tuple[float, float, float] | None = None
    pressure_mpa: float | None = None
    fixed: tuple[str, ...] | None = None
    pin: bool = False

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise BriefError(f"role must be one of {list(ROLES)}, got {self.role!r}")
        if self.role in ("clamped", "supported") and (
            self.force_n is not None or self.pressure_mpa is not None
        ):
            raise BriefError(
                f"{self.role} face {self.face_tag!r} cannot also carry a load"
            )
        if self.role == "supported":
            held = self.fixed or ()
            if (
                not held
                or not set(held) <= set(DIRECTIONS)
                or len(set(held)) != len(held)
            ):
                raise BriefError(
                    f"supported face {self.face_tag!r} needs the directions it holds, "
                    "one or two of x, y and z (all three is a clamp)"
                )
            if len(held) == 3:
                raise BriefError(
                    f"supported face {self.face_tag!r} holds x, y and z; mark it clamped"
                )
            object.__setattr__(self, "fixed", tuple(c for c in DIRECTIONS if c in held))
        elif self.fixed is not None:
            raise BriefError(
                f"only a supported face lists held directions, not {self.face_tag!r}"
            )
        if self.pin and (self.role != "loaded" or self.force_n is None):
            raise BriefError(
                f"a pin load is a loaded face with force_n, not {self.face_tag!r}"
            )
        if self.role == "loaded":
            if (self.force_n is None) == (self.pressure_mpa is None):
                raise BriefError(
                    f"loaded face {self.face_tag!r} needs exactly one of force_n or pressure_mpa"
                )
            if self.force_n is not None and any(
                not math.isfinite(float(v)) for v in self.force_n
            ):
                raise BriefError(f"force on {self.face_tag!r} must be finite")
            if self.pressure_mpa is not None and not math.isfinite(
                float(self.pressure_mpa)
            ):
                raise BriefError(f"pressure on {self.face_tag!r} must be finite")

    def document(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "face_tag": self.face_tag,
            "role": self.role,
            "force_n": None
            if self.force_n is None
            else [float(v) for v in self.force_n],
            "pressure_mpa": None
            if self.pressure_mpa is None
            else float(self.pressure_mpa),
        }
        # Only the faces that need a key carry it, so other briefs keep their hash.
        if self.pin:
            doc["pin"] = True
        if self.role == "supported":
            doc["fixed"] = [c for c in DIRECTIONS if c in (self.fixed or ())]
        return doc

    @classmethod
    def from_document(cls, doc: Mapping[str, Any]) -> FaceRole:
        try:
            tag = str(doc["face_tag"])
            role = str(doc["role"])
        except KeyError as exc:
            raise BriefError(f"each face needs {exc.args[0]!r}") from exc
        raw_force = doc.get("force_n")
        force: tuple[float, float, float] | None = None
        if raw_force is not None:
            if (
                not isinstance(raw_force, Sequence)
                or isinstance(raw_force, (str, bytes))
                or len(raw_force) != 3
            ):
                raise BriefError(
                    f"force_n on {tag!r} must be three numbers [fx, fy, fz] in N"
                )
            try:
                force = (float(raw_force[0]), float(raw_force[1]), float(raw_force[2]))
            except (TypeError, ValueError) as exc:
                raise BriefError(f"force_n on {tag!r} must be numeric") from exc
        raw_p = doc.get("pressure_mpa")
        try:
            pressure = None if raw_p is None else float(raw_p)
        except (TypeError, ValueError) as exc:
            raise BriefError(f"pressure_mpa on {tag!r} must be numeric") from exc
        raw_fixed = doc.get("fixed")
        fixed: tuple[str, ...] | None = None
        if raw_fixed is not None:
            items = (
                list(raw_fixed)
                if isinstance(raw_fixed, str)
                else list(raw_fixed)
                if isinstance(raw_fixed, Sequence)
                else None
            )
            if items is None:
                raise BriefError(
                    f"fixed on {tag!r} must list directions such as ['y', 'z']"
                )
            names = [str(c).strip().lower() for c in items if str(c).strip()]
            fixed = tuple(c for c in DIRECTIONS if c in names)
            if len(fixed) != len(names):
                raise BriefError(
                    f"fixed on {tag!r} may only name x, y and z, once each"
                )
        pin = doc.get("pin")
        if pin is not None and not isinstance(pin, bool):
            raise BriefError(f"pin on {tag!r} must be true or false")
        return cls(
            face_tag=tag,
            role=role,
            force_n=force,
            pressure_mpa=pressure,
            fixed=fixed,
            pin=bool(pin),
        )


@dataclass(frozen=True, slots=True)
class DesignBrief3D:
    """The stated problem: supports, loads, material, and the margin asked for."""

    geometry_id: str
    faces: tuple[FaceRole, ...]
    material: MaterialBrief
    safety_factor_target: float = 1.5
    #: How often the load comes. None: a few times, so it counts once.
    load_cycles: LoadCycles | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.safety_factor_target) or not (
            1.0 <= self.safety_factor_target <= 20.0
        ):
            raise BriefError("safety_factor_target must be between 1 and 20")
        tags = [f.face_tag for f in self.faces]
        dupes = sorted({t for t in tags if tags.count(t) > 1})
        if dupes:
            raise BriefError(f"face listed twice: {', '.join(dupes)}")
        if not any(f.role in ("clamped", "supported") for f in self.faces):
            raise BriefError("mark at least one face as clamped or supported")
        if not any(f.role == "loaded" for f in self.faces):
            raise BriefError("mark at least one face as loaded")
        if (
            self.load_cycles is not None
            and any(f.pin for f in self.faces)
            and self.load_cycles.curve.family not in CRACK_GROWTH_THRESHOLDS
        ):
            raise BriefError(
                "the load cycles of a hole that a pin rubs are counted by crack growth; "
                "state alloy_family in load_cycles: steel, aluminium or titanium"
            )

    def document(
        self, *, tractions_mpa: Mapping[str, Sequence[float]] | None = None
    ) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "schema": BRIEF_3D_SCHEMA,
            "geometry_id": self.geometry_id,
            "faces": [f.document() for f in self.faces],
            "material": self.material.document(),
            "safety_factor_target": float(self.safety_factor_target),
        }
        # Only a load that comes again adds the key, so other briefs keep their hash.
        if self.load_cycles is not None:
            doc["load_cycles"] = self.load_cycles.document()
        if tractions_mpa is not None:
            doc["derived_tractions_mpa"] = {
                k: [float(x) for x in v] for k, v in sorted(tractions_mpa.items())
            }
        return doc

    @property
    def brief_sha256(self) -> str:
        return _sha256_doc(self.document())

    def requirement(self, args: Mapping[str, Any]) -> PartRequirement:
        """What a check compares the part with. A call may state other limits."""
        asked = {
            name: float(args[name])
            for name in ("overload_factor", "direction_shift_deg", "corner_radius_mm")
            if args.get(name) is not None
        }
        return PartRequirement(
            allowable_von_mises_mpa=float(
                args.get(
                    "allowable_von_mises_mpa", self.material.allowable_von_mises_mpa
                )
            ),
            safety_factor_target=float(
                args.get("safety_factor_target", self.safety_factor_target)
            ),
            cycles=self.load_cycles,
            **asked,
        )

    @classmethod
    def from_document(
        cls, doc: Mapping[str, Any], *, geometry_id: str | None = None
    ) -> DesignBrief3D:
        raw_faces = doc.get("faces")
        if not isinstance(raw_faces, Sequence) or isinstance(raw_faces, (str, bytes)):
            raise BriefError("faces must be a list")
        mat = doc.get("material")
        if not isinstance(mat, Mapping):
            raise BriefError("material must be an object")
        gid = (
            geometry_id if geometry_id is not None else str(doc.get("geometry_id", ""))
        )
        try:
            target = float(doc.get("safety_factor_target", 1.5))
        except (TypeError, ValueError) as exc:
            raise BriefError("safety_factor_target must be a number") from exc
        material = MaterialBrief.from_document(mat)
        return cls(
            geometry_id=gid,
            faces=tuple(FaceRole.from_document(f) for f in raw_faces),
            material=material,
            safety_factor_target=target,
            load_cycles=cycles_from(doc.get("load_cycles"), material),
        )


def cycles_from(stated: object, material: MaterialBrief) -> LoadCycles | None:
    """How often the load comes, as a person states it or as a brief has saved it."""
    if stated is None:
        return None
    if not isinstance(stated, Mapping):
        raise BriefError("load_cycles must be an object with planned_cycles")
    try:
        return LoadCycles.of(stated, material.name)
    except (KeyError, TypeError, ValueError) as exc:
        raise BriefError(f"load_cycles: {exc}") from exc


def _bc_name(prefix: str, tag: str) -> str:
    return f"{prefix}_{tag}"[:64]


def _face_outward_normals(
    ws: Workbench3DWorkspace,
) -> dict[str, npt.NDArray[np.float64]]:
    mesh = ws.load_mesh()
    if mesh is None:
        raise BriefError("no 3D geometry in this workspace; import a part first")
    return face_outward_normals(mesh)


def derive_tractions_mpa(
    ws: Workbench3DWorkspace, faces: Sequence[FaceRole]
) -> dict[str, tuple[float, float, float]]:
    """Traction (N/mm^2) of every loaded face from its force or pressure."""
    preview = ws.load_preview()
    if preview is None:
        raise BriefError("no 3D geometry in this workspace; import a part first")
    areas = {str(g["face_tag"]): float(g["area_mm2"]) for g in preview["face_groups"]}
    normals: dict[str, npt.NDArray[np.float64]] | None = None
    out: dict[str, tuple[float, float, float]] = {}
    for f in faces:
        if f.role != "loaded":
            continue
        area = areas.get(f.face_tag, 0.0)
        if area <= 1.0e-12:
            raise BriefError(f"face {f.face_tag!r} has no area to carry a load")
        if f.force_n is not None:
            out[f.face_tag] = (
                f.force_n[0] / area,
                f.force_n[1] / area,
                f.force_n[2] / area,
            )
        else:
            if normals is None:
                normals = _face_outward_normals(ws)
            n = normals.get(f.face_tag)
            if n is None:
                raise BriefError(
                    f"face {f.face_tag!r} has no normal for a pressure load"
                )
            p = float(f.pressure_mpa or 0.0)
            out[f.face_tag] = (-p * float(n[0]), -p * float(n[1]), -p * float(n[2]))
    return out


def _check_pins(
    ws: Workbench3DWorkspace, assignments: Sequence[FaceAssignment3D]
) -> None:
    """Refuse a pin load that no pin in those faces can give, before it is saved."""
    pins = [
        TractionBC3D(a.name, (a.face_tag,), a.traction_mpa, pin=True)
        for a in assignments
        if a.pin and any(a.traction_mpa)
    ]
    if not pins:
        return
    mesh = ws.load_mesh()
    if mesh is None:
        raise BriefError("no 3D geometry in this workspace; import a part first")
    try:
        pin_loads(mesh, pins)
    except ValueError as exc:
        raise BriefError(str(exc)) from exc


def apply_design_brief(
    ws: Workbench3DWorkspace, brief: DesignBrief3D
) -> dict[str, Any]:
    """Validate the brief against the imported part, write it and set the face assignments."""
    preview = ws.load_preview()
    state = ws.load_state()
    if preview is None or state is None:
        raise BriefError("no 3D geometry in this workspace; import a part first")
    geometry_id = str(preview["geometry_id"])
    if brief.geometry_id != geometry_id:
        raise BriefError(
            "the brief was written for a different geometry than the one imported"
        )
    face_tags = [str(g["face_tag"]) for g in preview["face_groups"]]
    unknown = sorted({f.face_tag for f in brief.faces} - set(face_tags))
    if unknown:
        raise BriefError(
            f"unknown face(s): {', '.join(unknown)}; list the faces of the part first"
        )
    tractions = derive_tractions_mpa(ws, brief.faces)
    role_of = {f.face_tag: f for f in brief.faces}
    assignments: list[FaceAssignment3D] = []
    for tag in face_tags:
        role = role_of.get(tag)
        if role is None:
            assignments.append(
                FaceAssignment3D(face_tag=tag, name=_bc_name("free", tag))
            )
        elif role.role == "clamped":
            assignments.append(
                FaceAssignment3D(
                    face_tag=tag,
                    name=_bc_name("clamp", tag),
                    kind="fixed",
                    components=("x", "y", "z"),
                    values_mm=(0.0, 0.0, 0.0),
                )
            )
        elif role.role == "supported":
            held = tuple(c for c in DIRECTIONS if c in (role.fixed or ()))
            assignments.append(
                FaceAssignment3D(
                    face_tag=tag,
                    name=_bc_name("support", tag),
                    kind="dirichlet",
                    components=held,
                    values_mm=tuple(0.0 for _ in held),
                )
            )
        else:
            assignments.append(
                FaceAssignment3D(
                    face_tag=tag,
                    name=_bc_name("load", tag),
                    kind="traction",
                    traction_mpa=tractions[tag],
                    pin=role.pin,
                )
            )
    ok, errors = validate_face_assignments_3d(face_tags, assignments)
    if not ok:
        raise BriefError("; ".join(errors))
    _check_pins(ws, assignments)
    revision = ws._save_state(
        geometry_id=geometry_id,
        assignments=assignments,
        last_event_id=None,
        last_result=None,
    )
    doc = brief.document(tractions_mpa=tractions)
    doc["state_revision"] = revision
    doc["brief_sha256"] = brief.brief_sha256
    path = ws.root / BRIEF_FILENAME
    path.write_bytes(canonical_json_bytes(doc) + b"\n")
    return doc


def brief_at_same_place(
    brief: DesignBrief3D,
    before: CanonicalMesh3D,
    after: CanonicalMesh3D,
    *,
    keep_push: bool = True,
) -> tuple[DesignBrief3D, dict[str, list[str]]]:
    """The brief of a part for the same part after its shape was changed.

    Every clamped, supported and loaded face is found again by where it lies, and a force
    keeps its total. A pressure on a face that got smaller is raised so that the face
    carries the total it carried before: a design step must not lighten the load it is
    judged by. ``keep_push=False`` leaves every pressure as stated, for a file that the
    user changed. Also returns which new faces each old one became. Raises
    :class:`BriefError` with the face that is not there any more.
    """
    try:
        found = faces_at_same_place(before, [f.face_tag for f in brief.faces], after)
    except NotAtSamePlace as exc:
        raise BriefError(f"the brief does not fit the changed part: {exc}") from exc
    old_areas = face_areas_mm2(before)
    areas = face_areas_mm2(after)
    faces: list[FaceRole] = []
    for role in brief.faces:
        tags = found[role.face_tag]
        total = sum(areas[t] for t in tags)
        pressure = role.pressure_mpa
        if pressure is not None and keep_push:
            pressure = pressure_for(pressure, old_areas[role.face_tag], total)
        for tag in tags:
            force = role.force_n
            if force is not None and len(tags) > 1:
                share = areas[tag] / total
                force = (force[0] * share, force[1] * share, force[2] * share)
            faces.append(
                replace(role, face_tag=tag, force_n=force, pressure_mpa=pressure)
            )
    changed = replace(brief, geometry_id=after.mesh_id, faces=tuple(faces))
    return changed, {tag: list(tags) for tag, tags in found.items()}


def changed_load_notes(
    brief: DesignBrief3D,
    before: CanonicalMesh3D,
    changed: DesignBrief3D,
    after: CanonicalMesh3D,
    found: Mapping[str, Sequence[str]],
) -> list[str]:
    """What to tell about every face with a pressure whose area a new shape changed."""
    old_areas = face_areas_mm2(before)
    areas = face_areas_mm2(after)
    now_mpa = {f.face_tag: f.pressure_mpa for f in changed.faces}
    notes = []
    for role in brief.faces:
        if role.pressure_mpa is None:
            continue
        tags = found[role.face_tag]
        note = load_note(
            f"the loaded face {role.face_tag}",
            old_areas[role.face_tag],
            sum(areas[t] for t in tags),
            role.pressure_mpa,
            now_mpa[tags[0]] or 0.0,
        )
        if note:
            notes.append(note)
    return notes


def import_with_brief(
    ws: Workbench3DWorkspace,
    step: Path,
    *,
    keep_push: bool = False,
    **import_options: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Imports a STEP file and keeps the brief of the part that was there before.

    Returns the preview, and what became of the brief: ``status`` is ``none`` when there
    was none, ``carried`` with the brief that is applied now, or ``lost`` with the reason.
    A carried brief has ``warnings`` when a face with a pressure changed its area.
    When a permanent failure regression suite exists on ``ws`` before import, it is
    remapped in place and reported under ``regression_suite`` (``carried`` or ``lost``).
    ``keep_push`` is for a design step, see :func:`brief_at_same_place`.
    """
    from piginot.certify.failure_regression import (
        FAILURE_REGRESSION_FILENAME,
        FailureRegressionError,
        load_failure_regression_suite,
        save_failure_regression_suite,
    )

    before = ws.load_mesh()
    had = load_design_brief(ws)
    if had is not None and not brief_in_sync(ws, had[1]):
        had = None
    suite_path = ws.root / FAILURE_REGRESSION_FILENAME
    had_suite = suite_path.is_file()
    preview = ws.import_step_path(step, **import_options)
    after = ws.load_mesh()

    carried_faces_map: dict[str, list[str]] | None = None
    if had is None or before is None or after is None:
        result: dict[str, Any] = {"status": "none"}
    else:
        try:
            brief, faces = brief_at_same_place(
                had[0], before, after, keep_push=keep_push
            )
            notes = changed_load_notes(had[0], before, brief, after, faces)
            doc = apply_design_brief(ws, brief)
        except BriefError as exc:
            result = {"status": "lost", "reason": str(exc)}
        else:
            carried_faces_map = faces
            result = {
                "status": "carried",
                "faces": faces,
                "brief": doc,
                **({"warnings": notes} if notes else {}),
            }

    if had_suite:
        if before is None or after is None:
            result["regression_suite"] = {
                "status": "lost",
                "reason": "previous or imported mesh is missing",
            }
        else:
            try:
                old_suite = load_failure_regression_suite(suite_path)
                if old_suite is None:
                    raise FailureRegressionError(
                        "regression suite disappeared during import"
                    )
                if old_suite.geometry_id != before.mesh_id:
                    raise FailureRegressionError(
                        "regression suite belongs to a different geometry"
                    )
                carried = old_suite.remap_faces(
                    before, after, known_map=carried_faces_map
                )
                save_failure_regression_suite(suite_path, carried)
                result["regression_suite"] = {
                    "status": "carried",
                    "case_count": len(carried.cases),
                }
            except (FailureRegressionError, ValueError, OSError) as exc:
                result["regression_suite"] = {"status": "lost", "reason": str(exc)}

    return preview, result


def load_design_brief(
    ws: Workbench3DWorkspace,
) -> tuple[DesignBrief3D, dict[str, Any]] | None:
    """The brief of the imported part, or ``None`` when there is none for this geometry."""
    path = ws.root / BRIEF_FILENAME
    preview = ws.load_preview()
    if not path.is_file() or preview is None:
        return None
    doc = json.loads(path.read_text(encoding="utf-8"))
    if str(doc.get("geometry_id", "")) != str(preview["geometry_id"]):
        return None
    brief = DesignBrief3D.from_document(doc)
    return brief, dict(doc)


def brief_in_sync(ws: Workbench3DWorkspace, brief_doc: Mapping[str, Any]) -> bool:
    """Whether the face assignments of the workspace are still the ones this brief set.

    Another surface (the classic interface, an edit of the state file) can change the
    supports and loads after the brief was saved. Then the brief no longer describes
    what an analysis would solve, and the check refuses rather than mix the two.
    """
    state = ws.load_state()
    return state is not None and str(state.get("draft_revision")) == str(
        brief_doc.get("state_revision")
    )


def brief_status(ws: Workbench3DWorkspace) -> dict[str, Any]:
    """``present``, ``drifted`` (assignments changed since), ``stale`` (other geometry) or ``missing``."""
    path = ws.root / BRIEF_FILENAME
    preview = ws.load_preview()
    if not path.is_file():
        return {"status": "missing"}
    doc = json.loads(path.read_text(encoding="utf-8"))
    if preview is None or str(doc.get("geometry_id", "")) != str(
        preview["geometry_id"]
    ):
        return {"status": "stale", "geometry_id": str(doc.get("geometry_id", ""))}
    if not brief_in_sync(ws, doc):
        return {"status": "drifted", "brief_sha256": str(doc.get("brief_sha256", ""))}
    return {"status": "present", "brief_sha256": str(doc.get("brief_sha256", ""))}


def describe_faces(ws: Workbench3DWorkspace) -> list[dict[str, Any]]:
    """Every face of the imported part with what a person needs to recognise it."""
    preview = ws.load_preview()
    if preview is None:
        raise BriefError("no 3D geometry in this workspace; import a part first")
    sides: dict[str, list[str]] = {}
    for side, tags in dict(preview.get("bbox_classification", {})).items():
        for t in tags:
            sides.setdefault(str(t), []).append(str(side))
    current = load_design_brief(ws)
    roles = {} if current is None else {f.face_tag: f.role for f in current[0].faces}
    pinned = (
        set() if current is None else {f.face_tag for f in current[0].faces if f.pin}
    )
    normals = _face_outward_normals(ws)
    rows: list[dict[str, Any]] = []
    for g in preview["face_groups"]:
        tag = str(g["face_tag"])
        n = g.get("normal_mm")
        if n is None and tag in normals:
            n = [float(v) for v in normals[tag]]
        rows.append(
            {
                "face_tag": tag,
                "kind": str(g.get("kind", "unknown")),
                **({"label": str(g["label"])} if g.get("label") else {}),
                "area_mm2": float(g["area_mm2"]),
                "centroid_mm": [
                    float(v) for v in g.get("centroid_mm", [0.0, 0.0, 0.0])
                ],
                "normal_mm": n,
                "bbox_sides": sorted(sides.get(tag, [])),
                "role": roles.get(tag, "free"),
                **({"pin": True} if tag in pinned else {}),
            }
        )
    return rows


__all__ = (
    "BRIEF_3D_SCHEMA",
    "BRIEF_FILENAME",
    "MATERIAL_PRESETS",
    "BriefError",
    "DesignBrief3D",
    "FaceRole",
    "MaterialBrief",
    "apply_design_brief",
    "brief_at_same_place",
    "changed_load_notes",
    "brief_in_sync",
    "brief_status",
    "derive_tractions_mpa",
    "describe_faces",
    "import_with_brief",
    "load_design_brief",
)
