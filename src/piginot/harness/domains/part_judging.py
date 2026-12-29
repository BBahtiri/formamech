"""Judge many designs of a family at once, and tell the crack solve where to look.

The judge is :mod:`piginot.serving.design_judge_3d`. This reads the designs from the
project, ranks them by the load at which they break, and gives a phase-field solve of the
project's part the places where the judge expects the crack.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from piginot.certify.material_presets import FRACTURE_PRESETS
from piginot.contracts import canonical_json_bytes
from piginot.harness.artifacts import ArtifactKind
from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.domains.banded_answers import percent, trust_receipt
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext

if TYPE_CHECKING:
    from piginot.cad.skin_3d import Skin3D
    from piginot.geometry.mesh3d import CanonicalMesh3D
    from piginot.harness.domains.part_load_histories import OpenPart
    from piginot.serving.design_judge_3d import (
        BrittleLaw,
        DesignJudge3D,
        FamilyHole,
        Judgement,
    )
    from piginot.ui.workbench_3d.brief_3d import DesignBrief3D
    from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

JUDGE_DESIGNS: Final = "surrogate.judge_designs_3d"
OPEN_DESIGN: Final = "design.adopt_judged_design_3d"
JUDGEMENTS_SCHEMA: Final = "formamech.design-judgements-3d-v1"
_RESULT: Final = "design_judgements.json"
_MOST_DESIGNS: Final = 2000
#: The best designs can be looked at, each in a file beside the ranking.
_VIEWS: Final = "judged_designs"
_MOST_VIEWS: Final = 200
#: The name of the project's own part in the list.
_OWN_PART: Final = "the part of this project"

#: Argument of a crack solve that can start where a judge expects the crack.
JUDGED_START: Final[Mapping[str, Any]] = {
    "type": "string",
    "title": "Start where the judge of designs expects the crack",
    "enum": ["auto", "off"],
    "default": "auto",
    "description": (
        f"Auto: when the project has a judge ({JUDGE_DESIGNS}) that knows parts like "
        "this one, look for the crack where it expects it. The solver still finds the "
        "load, and searches the whole part when the judge was wrong."
    ),
}


def project_judge(
    ctx: HarnessContext, ws: Workbench3DWorkspace
) -> DesignJudge3D | None:
    """The judge that the project keeps."""
    from piginot.serving.design_judge_3d import DesignJudge3D

    try:
        judge = DesignJudge3D.load(ws.design_judge_dir)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise ValueError(
            f"the judge of designs in this project cannot be used: {exc}. Give the folder "
            f"of a whole one as judge_dir ({JUDGE_DESIGNS})"
        ) from exc
    if judge is not None:
        ctx.record_resolved_argument("design_judge_sha256", judge.sha256)
    return judge


def _home(ctx: HarnessContext, args: Mapping[str, Any]) -> Workbench3DWorkspace:
    from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

    usual = ctx.state_kv.get("last_judged_workspace") or ctx.state_kv.get(
        "last_3d_workspace", "study_3d"
    )
    return Workbench3DWorkspace(ctx.resolve_path(str(args.get("workspace_dir", usual))))


# -- where the crack of the project's part is expected --------------------------------------


@dataclass(frozen=True, slots=True, eq=False)
class ExpectedBreak:
    """What the judge says about the part of a crack solve."""

    judgement: Judgement
    judge_sha256: str
    #: Times the load of the part, not that of the family.
    load_factor: float
    low: float
    high: float

    @property
    def places_mm(self) -> tuple[tuple[float, float, float], ...]:
        return tuple(p.at_mm for p in self.judgement.places)

    def against(
        self, found: float | None, at: Sequence[float] | None
    ) -> dict[str, Any]:
        """Beside what the solver found: times the load, and where it breaks."""
        off = None if at is None else [math.dist(p, at) for p in self.places_mm]
        return {
            "judge_sha256": self.judge_sha256,
            "load_factor": self.load_factor,
            "low": self.low,
            "high": self.high,
            "places_mm": [list(p) for p in self.places_mm],
            "within_band": None if found is None else self.low <= found <= self.high,
            "started_mm_from_first_place": None if off is None else off[0],
            "started_mm_from_nearest_place": None if off is None else min(off),
        }


def _held_and_loaded(
    part: OpenPart, skin: Skin3D, holes: Sequence[FamilyHole]
) -> str | None:
    """Why the part is not held and loaded as the family is, or ``None``."""
    walls = {h.name: set(h.wall(skin).tolist()) for h in holes}
    tags = part.own_mesh.semantic_face_tags

    def hole_of(face: str) -> str | None:
        triangles = set(np.asarray(tags[face]).tolist())
        return next(
            (n for n, w in walls.items() if len(triangles & w) > 0.9 * len(triangles)),
            None,
        )

    held = {hole_of(f) for b in part.supports for f in b.face_tags}
    loaded = {hole_of(f) for b in part.loads for f in b.face_tags}
    if any(b.pin for b in part.loads):
        return "a pin loads it, and the judge learned from loads spread evenly"
    if held != {h.name for h in holes if not h.loaded}:
        return "it is not held at the same holes"
    if loaded != {h.name for h in holes if h.loaded}:
        return "it is not loaded at the same holes"
    return None


def total_force(part: OpenPart) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Of all its loads together (N)."""
    from piginot.cad.skin_3d import Skin3D

    areas = Skin3D.of_mesh(part.own_mesh).areas
    total = np.zeros(3)
    for load in part.loads:
        for name in load.face_tags:
            face = np.asarray(part.own_mesh.semantic_face_tags[name])
            total += float(np.sum(areas[face])) * np.asarray(load.traction_mpa)
    return total


def expected_break(
    ctx: HarnessContext, part: OpenPart, law: BrittleLaw
) -> tuple[ExpectedBreak | None, str | None]:
    """Where the project's judge expects the part to break, or why it cannot say.

    Both are ``None`` when the project has no judge.
    """
    from piginot.cad.skin_3d import Skin3D

    judge = project_judge(ctx, part.ws)
    if judge is None:
        return None, None
    skin = Skin3D.of_mesh(part.own_mesh)
    judgement = judge.judge(skin, law=law)
    if not judgement.trusted:
        return None, "; ".join(judgement.doubts)
    other = _held_and_loaded(part, skin, judge.family.holes)
    if other is not None:
        return None, other
    own = total_force(part)
    learned = np.asarray(judge.family.loads[0].force_n)
    size, usual = float(np.linalg.norm(own)), float(np.linalg.norm(learned))
    if not own @ learned > math.cos(math.radians(2.0)) * size * usual:
        return None, "its load points another way than the one that was learned"
    times = usual / size
    assert judgement.load_factor is not None
    assert judgement.low is not None
    assert judgement.high is not None
    return (
        ExpectedBreak(
            judgement,
            judge.sha256,
            times * judgement.load_factor,
            times * judgement.low,
            times * judgement.high,
        ),
        None,
    )


# -- many designs --------------------------------------------------------------------------


def design_files(ctx: HarnessContext, args: Mapping[str, Any]) -> list[Path]:
    """The design files of a call, each once, in the order they are named."""
    found: dict[Path, None] = {}
    for name in args.get("designs") or ():
        path = ctx.resolve_path(str(name))
        if path.is_dir():
            inside = sorted(p for p in path.iterdir() if p.suffix.lower() == ".stl")
            if not inside:
                raise FileNotFoundError(f"no STL files in {name}")
            found.update(dict.fromkeys(inside))
        elif not path.is_file():
            raise FileNotFoundError(f"no design file {name}")
        elif path.suffix.lower() != ".stl":
            raise ValueError(
                f"{path.name} is not an STL file. Open a STEP file as the part of a "
                "project and judge that, or save it as STL"
            )
        else:
            found[path] = None
    if len(found) > _MOST_DESIGNS:
        raise ValueError(
            f"{len(found)} designs are more than {_MOST_DESIGNS} at a time"
        )
    return list(found)


def _judge_of(
    ctx: HarnessContext, ws: Workbench3DWorkspace, args: Mapping[str, Any]
) -> DesignJudge3D:
    from piginot.serving.design_judge_3d import JUDGE_FILE, DesignJudge3D

    if args.get("judge_dir") is not None:
        folder = ctx.resolve_path(str(args["judge_dir"]))
        if (folder / JUDGE_FILE).is_file():
            ctx.record_input(folder / JUDGE_FILE, ArtifactKind.DESIGN_JUDGE)
        judge = DesignJudge3D.load(folder)
        if judge is None:
            raise FileNotFoundError(f"no judge of designs in {args['judge_dir']}")
        ctx.record_resolved_argument("design_judge_sha256", judge.sha256)
        if folder != ws.design_judge_dir.resolve():
            ctx.record_artifact(judge.save(ws.design_judge_dir))
        return judge
    kept = project_judge(ctx, ws)
    if kept is None:
        raise FileNotFoundError(
            "this project has no judge of designs yet: teach one "
            "(surrogate.teach_design_judge_3d), or give the folder of one as judge_dir"
        )
    return kept


#: What is said about a design that the judge cannot judge.
_NOT_JUDGED: Final[Mapping[str, Any]] = {
    "answered_by": "nobody",
    "volume_cm3": None,
    "breaks_at_n": None,
    "carries_the_load": "open",
    "starts_near_mm": [],
}


def _entry(
    judgement: Judgement, skin: Skin3D, learned_n: float, needed_n: float
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        **_NOT_JUDGED,
        "doubts": list(judgement.doubts),
        "volume_cm3": 1.0e-3 * skin.volume_mm3,
    }
    if judgement.trusted:
        entry["answered_by"] = "model"
        assert judgement.load_factor is not None
        assert judgement.low is not None
        assert judgement.high is not None
        low, high = learned_n * judgement.low, learned_n * judgement.high
        entry["breaks_at_n"] = {
            "value": learned_n * judgement.load_factor,
            "lower": low,
            "upper": high,
        }
        entry["carries_the_load"] = (
            "yes" if low >= needed_n else "no" if high < needed_n else "open"
        )
        entry["starts_near_mm"] = [list(p.at_mm) for p in judgement.places]
        entry["stress_shares"] = [p.share for p in judgement.places]
    return entry


def _strength(entry: Mapping[str, Any], by_volume: bool) -> float:
    if entry["breaks_at_n"] is None:
        return -math.inf
    load = float(entry["breaks_at_n"]["value"])
    return load / float(entry["volume_cm3"]) if by_volume else load


def _force(newton: float) -> str:
    kilo = abs(newton) >= 1000.0
    return f"{newton / 1000.0 if kilo else newton:.3g} {'kN' if kilo else 'N'}"


def _judged_in_words(
    entries: Sequence[Mapping[str, Any]], needed_n: float, seconds: float
) -> str:
    judged = [e for e in entries if e["breaks_at_n"] is not None]
    if len(entries) == 1:
        one = entries[0]
        if not judged:
            return f"The judge cannot say when this part breaks: {'; '.join(one['doubts'])}."
        load, at = one["breaks_at_n"], one["starts_near_mm"][0]
        return (
            f"The part should break at {_force(load['value'])}, between "
            f"{_force(load['lower'])} and {_force(load['upper'])}, starting near "
            f"({', '.join(f'{v:.3g}' for v in at)}) mm."
        )
    if not judged:
        return (
            f"None of the {len(entries)} designs is like those the judge has learned."
        )
    said = {k: sum(e["carries_the_load"] == k for e in judged) for k in ("yes", "no")}
    close = len(judged) - said["yes"] - said["no"]
    took = f"{seconds:.0f}" if seconds >= 10.0 else f"{seconds:.2g}"
    words = (
        f"{len(judged)} of {len(entries)} designs judged in {took} s. "
        f"{_force(needed_n)} are carried by {said['yes']}, break {said['no']}, and are "
        f"too close to tell for {close}."
    )
    left = len(entries) - len(judged)
    if left:
        others = "The other one was" if left == 1 else f"The other {left} were"
        words += f" {others} not judged, and the list says why."
    return f"{words} {judged[0]['name']} comes out best."


_LIMITS: Final = (
    "This is a learned estimate and no solve. Confirm the designs you choose with "
    "multiphysics.solve_phase_field_fracture_3d, which starts at the places named here.",
    "It is for brittle material that breaks at once under the load that was learned, held "
    "and loaded at the holes of the family.",
    "The band holds for designs like those it was measured on. When the best of many "
    "designs are picked, expect them to come out a little lower than judged.",
)


def _save_view(judge: DesignJudge3D, judgement: Judgement, path: Path) -> None:
    """The design as the operator saw it, and what opens a crack at the load that breaks it."""
    from piginot.geometry.filled_cells_3d import skin_of_cells
    from piginot.serving.design_judge_3d import clear

    cells, grid = judgement.cells, judge.family.grid
    assert cells is not None
    assert judgement.stress_mpa is not None
    assert judgement.load_factor is not None
    stress = np.zeros(cells.share.size)
    # Pressed together, and next to a bolt or a pin, no crack starts.
    opens = np.where(clear(judge.family, cells), judgement.stress_mpa, 0.0)
    stress[cells.cells] = judgement.load_factor * np.maximum(opens, 0.0)
    nodes, triangles, at_nodes = skin_of_cells(
        cells.share, grid, stress.reshape(cells.share.shape)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        nodes_mm=nodes.astype(np.float32),
        triangles=triangles.astype(np.int32),
        nodal_opening_stress_mpa=at_nodes.astype(np.float32),
    )


def _judge_designs(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
    from piginot.cad._errors import CadImportError
    from piginot.cad.skin_3d import Skin3D, read_stl
    from piginot.contracts import Unit

    ws = _home(ctx, args)
    judge = _judge_of(ctx, ws, args)
    files = design_files(ctx, args)
    first = judge.family.loads[0]
    learned_n = float(np.linalg.norm(first.force_n))
    needed_n = float(args.get("needed_load_n", learned_n))
    unit = Unit(str(args.get("unit", "mm")))
    views = ws.results_dir / _VIEWS
    began = time.perf_counter()
    entries: list[dict[str, Any]] = []

    def add(name: str, file: str | None, digest: str, skin: Skin3D) -> None:
        judgement = judge.judge(skin)
        entry = {"name": name, "file": file, "sha256": digest, "view": None}
        if judgement.trusted:
            view = views / f"{hashlib.sha256(digest.encode()).hexdigest()[:16]}.npz"
            _save_view(judge, judgement, view)
            entry["view"] = ctx.relative_path(view)
        entries.append({**entry, **_entry(judgement, skin, learned_n, needed_n)})

    if not files:
        mesh = ws.load_mesh()
        if mesh is None:
            raise FileNotFoundError(
                f"no 3D mesh in workspace {ctx.relative_path(ws.root)}: name design files"
            )
        add(_OWN_PART, None, mesh.mesh_id, Skin3D.of_mesh(mesh))
    left_out = 0
    for path in files:
        if entries and time.perf_counter() > ctx.stop_at:
            left_out += 1
            continue
        ctx.record_input(path, ArtifactKind.CAD_FILE)
        file = ctx.relative_path(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        try:
            skin = read_stl(path, unit)
        except CadImportError as exc:  # one broken file does not cost the others
            entries.append(
                {
                    "name": path.stem,
                    "file": file,
                    "sha256": digest,
                    "view": None,
                    **_NOT_JUDGED,
                    "doubts": [exc.message],
                }
            )
            continue
        add(path.stem, file, digest, skin)
    seconds = time.perf_counter() - began
    by_volume = args.get("rank_by") == "load_per_volume"
    entries.sort(key=lambda e: _strength(e, by_volume), reverse=True)
    for entry in entries[_MOST_VIEWS:]:
        entry["view"] = None
    seen = {ctx.resolve_path(e["view"]) for e in entries if e["view"] is not None}
    for path in views.glob("*.npz"):
        # Of the last ranking, or of designs too far down in this one.
        if path.resolve() not in seen:
            path.unlink()
    band = judge.band
    known = [e for e in entries if e["breaks_at_n"] is not None]
    receipt = trust_receipt(
        "model" if known else "nobody",
        mode="fast",
        model="design_judge",
        model_sha256=judge.sha256,
        mesh_id=hashlib.sha256(
            canonical_json_bytes([e["sha256"] for e in entries])
        ).hexdigest(),
        request_hash=None,
        # Of the family, in its material and with a shape like the lessons.
        admissibility={"passed": bool(known), "designs": len(known)},
        bands={
            "coverage": band.coverage,
            # A design breaks at one load: there is no part of it that is left out.
            "share_of_part": 1.0,
            "confidence": band.confidence,
            "test_designs": band.designs,
            "log_width": band.log_width,
        },
        checks=(),
        solved=None,
        doubts=[] if known else entries[0]["doubts"],
    )
    warnings = []
    if left_out:
        warnings.append(
            f"The time limit was reached: {left_out} designs were not judged. Name them "
            "in another call."
        )
    result = {
        "schema": JUDGEMENTS_SCHEMA,
        "workspace_dir": ctx.relative_path(ws.root),
        "meaning": _judged_in_words(entries, needed_n, seconds),
        "judge": {
            "family": judge.family.name,
            "sha256": judge.sha256,
            "about": dict(judge.about),
            "band": {
                "lower": math.exp(-band.log_width) - 1.0,
                "upper": math.exp(band.log_width) - 1.0,
                "coverage": band.coverage,
                "confidence": band.confidence,
                "designs": band.designs,
                "median_error": band.median_error,
                "first_place_right": band.first_place_right,
                "one_place_right": band.one_place_right,
            },
            "tensile_strength_mpa": judge.family.law.tensile_strength_mpa,
        },
        "load": {"name": first.name, "force_n": list(first.force_n)},
        "needed_load_n": needed_n,
        "unit": unit.value,
        "rank_by": "load_per_volume" if by_volume else "load",
        "designs": entries,
        "counts": {
            "judged": len(known),
            "unknown": len(entries) - len(known),
            **{
                k: sum(e["carries_the_load"] == v for e in known)
                for k, v in (("carry", "yes"), ("break", "no"), ("open", "open"))
            },
        },
        "seconds": seconds,
        "trust_receipt": receipt,
        "warnings": warnings,
        "limits": [
            f"Of designs like those it was measured on, {percent(band.coverage)} break "
            f"within the band, with {percent(band.confidence)} confidence.",
            *_LIMITS,
        ],
    }
    ws.results_dir.mkdir(parents=True, exist_ok=True)
    kept = ws.results_dir / _RESULT
    kept.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    ctx.record_artifact(kept)
    # A design that is opened next is another part, and does not hide the ranking.
    ctx.state_kv["last_judged_workspace"] = ctx.relative_path(ws.root)
    ctx.set_receipt(receipt["receipt_sha256"])
    return result


# -- one of them as a part ------------------------------------------------------------------


def judged_design_folder(args: Mapping[str, Any]) -> str:
    """The folder that a judged design becomes a part in, as a project path."""
    raw = args.get("target_workspace_dir")
    if isinstance(raw, str) and raw.strip():
        return raw
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", str(args["design"])).strip("_") or "design"
    return f"study_3d_{safe[:48]}"


def _brief_of(
    judge: DesignJudge3D, mesh: CanonicalMesh3D, geometry_id: str, load_n: float
) -> DesignBrief3D:
    """Held and loaded as the family is, in its material."""
    from piginot.cad.skin_3d import Skin3D
    from piginot.certify.material_presets import MATERIAL_PRESETS
    from piginot.training.design_family_3d import faces_at_holes
    from piginot.ui.workbench_3d.brief_3d import DesignBrief3D, FaceRole, MaterialBrief

    skin = Skin3D.of_mesh(mesh)
    of_wall = faces_at_holes(judge.family, mesh)
    first = np.asarray(judge.family.loads[0].force_n)
    force = first * load_n / np.linalg.norm(first)
    loaded = [f for h in judge.family.holes if h.loaded for f in of_wall[h.name]]
    areas = {
        f: float(skin.areas[np.asarray(mesh.semantic_face_tags[f])].sum())
        for f in loaded
    }
    whole = sum(areas.values())
    roles = [
        FaceRole(f, "clamped")
        for h in judge.family.holes
        if not h.loaded
        for f in of_wall[h.name]
    ]
    for face, area in areas.items():
        x, y, z = (float(v) for v in force * area / whole)
        roles.append(FaceRole(face, "loaded", force_n=(x, y, z)))
    law = judge.family.law
    preset = next(
        (
            k
            for k, v in FRACTURE_PRESETS.items()
            if v["tensile_strength_mpa"] == law.tensile_strength_mpa
            and v["toughness_n_per_mm"] == law.toughness_n_per_mm
            and MATERIAL_PRESETS[k]["youngs_modulus_mpa"] == law.youngs_modulus_mpa
            and MATERIAL_PRESETS[k]["poisson_ratio"] == law.poisson_ratio
        ),
        None,
    )
    material = (
        MaterialBrief.from_document({"preset": preset})
        if preset is not None
        else MaterialBrief(
            f"Material of the judge for {judge.family.name}",
            law.youngs_modulus_mpa,
            law.poisson_ratio,
            # It weighs nothing in, and a brief has to state it.
            7.2,
            law.tensile_strength_mpa,
        )
    )
    return DesignBrief3D(
        geometry_id=geometry_id,
        faces=tuple(roles),
        material=material,
        safety_factor_target=1.0,
    )


def _open_design(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
    from piginot.contracts import Unit
    from piginot.ui.workbench_3d.brief_3d import apply_design_brief
    from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

    home = _home(ctx, args)
    kept = home.results_dir / _RESULT
    if not kept.is_file():
        raise FileNotFoundError(f"no judged designs here yet: run {JUDGE_DESIGNS}")
    doc = json.loads(kept.read_text(encoding="utf-8"))
    name = str(args["design"])
    entry = next((d for d in doc["designs"] if name in (d["name"], d["file"])), None)
    if entry is None or entry["file"] is None:
        raise ValueError(f"no design file {name!r} among the judged designs")
    if entry["breaks_at_n"] is None:
        raise ValueError(
            f"{name} was not judged ({'; '.join(entry['doubts'])}), so its supports and "
            "its load are not known: import it with cad.import_3d"
        )
    file = ctx.resolve_path(str(entry["file"]))
    ctx.record_input(file, ArtifactKind.CAD_FILE)
    if hashlib.sha256(file.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError(
            f"{entry['file']} was changed after it was judged: judge it again"
        )
    judge = project_judge(ctx, home)
    if judge is None or judge.sha256 != doc["judge"]["sha256"]:
        raise ValueError("the designs were ranked by another judge: rank them again")
    ws = Workbench3DWorkspace(ctx.resolve_path(judged_design_folder(args)))
    ws.import_step_path(
        file,
        mesh_size_mm=float(args.get("mesh_size_mm", 8.0)),
        unit=Unit(str(doc["unit"])),
    )
    preview, mesh = ws.load_preview(), ws.load_mesh()
    if preview is None or mesh is None:
        raise FileNotFoundError("the design could not be imported")
    brief = _brief_of(
        judge, mesh, str(preview["geometry_id"]), float(doc["needed_load_n"])
    )
    brief_doc = apply_design_brief(ws, brief)
    judge.save(ws.design_judge_dir)
    folder = ctx.relative_path(ws.root)
    ctx.state_kv["last_3d_workspace"] = folder
    for path in (
        ws.root / "design_brief_3d.json",
        ws.preview_path,
        ws.mesh_path,
        ws.design_judge_dir / "judge.json",
    ):
        ctx.record_artifact(path)
    ctx.set_receipt(str(brief_doc["brief_sha256"]))
    law = judge.family.law
    return {
        "workspace_dir": folder,
        "design": entry["name"],
        "breaks_at_n": entry["breaks_at_n"],
        "nodes": len(mesh.nodes),
        "brief": brief_doc,
        "break_with": {
            "capability": "multiphysics.solve_phase_field_fracture_3d",
            "arguments": {
                "workspace_dir": folder,
                "tensile_strength_mpa": law.tensile_strength_mpa,
                "fracture_toughness_gc_n_per_mm": law.toughness_n_per_mm,
                "intact_faces": [
                    f.face_tag for f in brief.faces if f.role in ("clamped", "loaded")
                ],
                "intact_within_mm": judge.family.intact_within_mm,
                # As the designs were broken that the error band is from.
                **judge.about.get("solver", {}),
            },
        },
        "note": (
            f"{entry['name']} is a part of its own now, held and loaded as the family is. "
            "Its judged load is an estimate until the solver breaks it."
        ),
    }


def register_part_judging(reg: CapabilityRegistry) -> None:
    reg.register(
        CapabilitySpec(
            name=JUDGE_DESIGNS,
            domain=CapabilityDomain.SURROGATE,
            summary=(
                "Rank many designs of a brittle part by the load at which they break, "
                "from their shapes, without a solve."
            ),
            description=(
                "For designs that share the holes they are held and loaded at, such as the "
                "results of a topology optimisation. A neural operator that has learned the "
                "stress in such parts names the places where each one may break, and the "
                "load, with an error band from designs that the phase-field solver broke. "
                "A design of another kind gets no answer, and the reason. The judge of the "
                "last call stays in the project, and "
                "multiphysics.solve_phase_field_fracture_3d then starts where it expects "
                "the crack. Without designs, it judges the part of the project."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": {"type": "string"},
                    "designs": {
                        "type": "array",
                        "title": "Design files (STL), or folders of them",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "description": "Default: the part of this project.",
                    },
                    "judge_dir": {
                        "type": "string",
                        "title": "Folder of the judge",
                        "description": (
                            "It is copied into the project. Default: the one that the "
                            "project has."
                        ),
                    },
                    "needed_load_n": {
                        "type": "number",
                        "title": "Load that a design has to carry (N)",
                        "exclusiveMinimum": 0.0,
                        "description": "Default: the load that the judge has learned.",
                    },
                    "rank_by": {
                        "type": "string",
                        "title": "Rank by",
                        "enum": ["load", "load_per_volume"],
                        "default": "load",
                    },
                    "unit": {
                        "type": "string",
                        "title": "Unit of the STL files",
                        "enum": ["mm", "cm", "m"],
                        "default": "mm",
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SURROGATE,
            epistemic_scope=(
                "Within the stated band of a phase-field solve for the stated share of "
                "designs like those it was measured on. Not an experimental validation."
            ),
            tags=(
                "surrogate",
                "3d",
                "fracture",
                "brittle",
                "designs",
                "ranking",
                "neural-operator",
                "conformal",
            ),
        ),
        _judge_designs,
    )
    reg.register(
        CapabilitySpec(
            name=OPEN_DESIGN,
            domain=CapabilityDomain.OPTIMIZE,
            summary="Make a judged design a part of its own, held and loaded as its family is.",
            description=(
                "Meshes one design of the last ranking (surrogate.judge_designs_3d) in a "
                "folder of its own, and writes its brief: the holes it is held at, the load "
                "it has to carry and the material. break_with holds the call of the "
                "phase-field solver that confirms the judgement. It refuses a file that was "
                "changed since it was judged."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": {
                        "type": "string",
                        "description": "Where the designs were judged.",
                    },
                    "design": {
                        "type": "string",
                        "description": "Its name in the ranking, or its file.",
                    },
                    "target_workspace_dir": {
                        "type": "string",
                        "description": "Default: a folder named after the design.",
                    },
                    "mesh_size_mm": {
                        "type": "number",
                        "title": "Mesh size (mm)",
                        "exclusiveMinimum": 0.0,
                        "default": 8.0,
                        "description": "The crack solve makes the mesh finer by itself.",
                    },
                },
                "required": ["design"],
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            epistemic_scope=(
                "Sets up the problem for the design. Its judged load stays an estimate until "
                "the phase-field solver has broken it."
            ),
            tags=("design", "3d", "fracture", "brief"),
        ),
        _open_design,
    )


__all__ = (
    "JUDGED_START",
    "JUDGEMENTS_SCHEMA",
    "JUDGE_DESIGNS",
    "OPEN_DESIGN",
    "ExpectedBreak",
    "design_files",
    "expected_break",
    "judged_design_folder",
    "project_judge",
    "register_part_judging",
    "total_force",
)
