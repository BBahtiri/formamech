"""Engineering CI/CD for a part: check a changed version of it against what the old one did.

``certify.check_revision_3d`` takes the new CAD file of a part that has a design brief. It
says what changed, carries supports, loads, material and requirements to the new shape, checks
it where no saved result holds any more, and decides per requirement: pass, review, fail,
solve again or test needed. The new shape gets a part folder of its own, so every other
capability works on it, and the old design stays as it was. The rules are
:mod:`piginot.certify.revision_check`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from piginot.certify.failure_regression import (
    FAILURE_REGRESSION_FILENAME,
    REGRESSION_REPLAY_FILENAME,
    FailureRegressionError,
    FailureRegressionSuite,
    load_failure_regression_suite,
    replay_regression_suite,
    save_failure_regression_suite,
    verify_regression_replay_report,
)
from piginot.certify.requirement_contract import (
    CONTRACT_FILENAME,
    RequirementContract,
    load_case_digest,
)
from piginot.contracts.canonical import canonical_json_bytes, strict_json_loads
from piginot.contracts.errors import ContractValidationError
from piginot.harness.artifacts import ArtifactKind
from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.domains.part_brief import (
    _FACE_ITEM,
    CORNER_RADIUS,
    _workspace,
    check_part,
)
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext

if TYPE_CHECKING:
    from piginot.geometry.mesh3d import CanonicalMesh3D
    from piginot.ui.workbench_3d.brief_3d import DesignBrief3D
    from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

CHECK_REVISION: Final = "certify.check_revision_3d"
REVISION_FILE: Final = "certification_3d/revision_check.json"
REVISION_PAGE: Final = "certification_3d/revision_report.md"
_PART_CHECK: Final = "certification_3d/part_check.json"
_CALIBRATION: Final = "identification/sensor_twin_calibration.json"
#: Settings of the old check that the new one repeats, so that both compare. Limits are
#: not among them: what the part has to reach is what its brief says.
_SETTINGS: Final = ("overload_factor", "direction_shift_deg", "corner_radius_mm")
#: About what a part check solves: the part, the two held-out loads and finer meshes.
_CHECK_SOLVES: Final = 6
#: Says who put the supports and loads of a new folder where they are.
_FACES_RECORD: Final = "certification_3d/revision_faces.json"
_FACES_SCHEMA: Final = "formamech.revision-faces-3d-v1"
#: Why the contract beside a new version was written by this check.
_CARRIED: Final = "carried to a new CAD revision of the part"
#: What measuring the models for quick answers takes by default.
_MEASURE_SOLVES: Final = 45


def revision_folder(
    args: Mapping[str, Any],
    root: Path,
    workspace: str,
    *,
    seen: Callable[[Path], object] | None = None,
) -> str:
    """Where the new version goes: ``<part>_rev2``, ``_rev3``, ...

    A folder that already holds this very file is used again, so a second run finds what
    the first one solved. ``seen`` hears of every file that is compared.
    """
    if args.get("revision_dir"):
        return str(args["revision_dir"])
    name = "" if workspace in ("", ".") else workspace
    numbered = re.fullmatch(r"(.*)_rev(\d+)", name)
    base, k = (numbered[1], int(numbered[2])) if numbered else (name, 1)
    step = root / str(args.get("step_path", ""))
    while True:
        k += 1
        folder = f"{base}_rev{k}" if base else f"rev{k}"
        if not (root / folder).exists():
            return folder
        kept = root / folder / "geometry_3d" / step.name
        if kept.is_file() and step.is_file():
            if seen is not None:
                seen(kept)
            if kept.read_bytes() == step.read_bytes():
                return folder


def _read(ctx: HarnessContext, path: Path) -> dict[str, Any] | None:
    """A saved document, noted as an input, or ``None`` where there is none."""
    if not path.is_file():
        return None
    ctx.record_input(path)
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return None
    return document if isinstance(document, dict) else None


def _results(ctx: HarnessContext, ws: Workbench3DWorkspace) -> dict[str, Any]:
    from piginot.certify.part_histories import SOLVED_IN

    found = {}
    for name in sorted({s.result for s in SOLVED_IN.values()}):
        document = _read(ctx, ws.results_dir / f"{name}.json")
        if document is not None:
            found[name] = document
    return found


def _settings(
    report: Mapping[str, Any] | None, brief_doc: Mapping[str, Any]
) -> dict[str, float]:
    """How the old part was checked, for the new check. From an unedited check only."""
    from piginot.certify.revision_check import own_report

    if report is None or not own_report(report, brief_doc):
        return {}
    asked = report.get("requirement") or {}
    return {k: float(asked[k]) for k in _SETTINGS if k in asked}


def _asked(
    brief_doc: Mapping[str, Any], settings: Mapping[str, float]
) -> dict[str, Any]:
    """What a check of this brief with these settings compares the part with."""
    from piginot.ui.workbench_3d.brief_3d import DesignBrief3D

    return DesignBrief3D.from_document(brief_doc).requirement(settings).document()


def _checked(
    ctx: HarnessContext,
    ws: Workbench3DWorkspace,
    brief_doc: Mapping[str, Any],
    settings: Mapping[str, float],
) -> dict[str, Any]:
    """The part check of a design: the saved one where it still answers, else a new one."""
    from piginot.certify.revision_check import current_report

    path = ws.root / _PART_CHECK
    report = _read(ctx, path)
    if report is not None and current_report(
        report, brief_doc, _asked(brief_doc, settings)
    ):
        return report
    # What a new check finds replaces the saved one, whatever is wrong with that.
    check_part(ctx, {"workspace_dir": ctx.relative_path(ws.root), **settings})
    return dict(json.loads(path.read_text(encoding="utf-8")))


def _calibration(
    ctx: HarnessContext, ws: Workbench3DWorkspace, mesh_id: str
) -> tuple[dict[str, Any] | None, bool]:
    """A calibration of the sensor twin on measured readings of this shape, and whether
    it was edited since."""
    from piginot.identify.contracts import identification_receipt

    twin = _read(ctx, ws.root / _CALIBRATION)
    if twin is None:
        return None, False
    cases = twin.get("known_load_cases") or []
    measured = bool(cases) and not any(c.get("simulated", True) for c in cases)
    if not measured or twin.get("geometry_id") != mesh_id:
        return None, False
    try:
        edited = twin.get("receipt_sha256") != identification_receipt(twin)
    except ValueError:
        edited = True
    return twin, edited


def _holding_choice(
    ctx: HarnessContext, ws: Workbench3DWorkspace
) -> dict[str, Any] | None:
    """The choice of quick answers kept in a folder, while it holds for the part there."""
    from piginot.harness.domains.part_answers import CHOICE_FILE, kept_answers
    from piginot.harness.domains.part_learning import own_part
    from piginot.serving.part_answers_3d import BANDS_FILE

    choice = _read(ctx, ws.part_answers_dir / CHOICE_FILE)
    if choice is None or choice.get("question") != "other_loads":
        return None
    if choice.get("chosen") not in ("interpolation", "reduced_order_model"):
        return choice  # it says that every load is solved, which needs no model
    for name in (BANDS_FILE, "model.npz", "report.json"):
        if (ws.part_answers_dir / name).is_file():
            ctx.record_input(ws.part_answers_dir / name)
    _, own, _ = own_part(ctx, {"workspace_dir": ctx.relative_path(ws.root)})
    answers, _, why_not = kept_answers(ctx, ws, own)
    if answers is None or why_not:
        return None
    return choice if answers.bands.sha256 == choice.get("bands_sha256") else None


def _stale(
    ctx: HarnessContext, ws: Workbench3DWorkspace, brief_doc: Mapping[str, Any]
) -> set[str]:
    """Saved results of the part that were made under another brief than it has now."""
    stale = set()
    for file in (
        _PART_CHECK,
        "results_3d/fatigue_life.json",
        "results_3d/breaking_load.json",
        "certification_3d/contract_closure.json",
    ):
        doc = _read(ctx, ws.root / file)
        if doc is None:
            continue
        made_for = (
            doc.get("design_brief_sha256")
            or (doc.get("provenance") or {}).get("brief_sha256")
            or doc.get("brief_sha256")
        )
        if made_for != brief_doc.get("brief_sha256"):
            stale.add(file)
    return stale


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> Path:
    """Atomically write canonical UTF-8 JSON (rejecting NaN/Infinity)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = canonical_json_bytes(payload) + b"\n"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return path


def _record_taught_solver_inputs(ctx: HarnessContext, ws: Workbench3DWorkspace) -> None:
    report = ws.part_model_dir / "report.json"
    if report.is_file():
        ctx.record_input(report, ArtifactKind.TAUGHT_SOLVER)
    model_npz = ws.part_model_dir / "model.npz"
    if model_npz.is_file():
        ctx.record_input(model_npz)


def _read_cached_replay(
    ctx: HarnessContext,
    path: Path,
    *,
    geometry_id: str,
    suite_sha256: str,
    brief_sha256: str,
    requirement_doc: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Return a verified cached replay matching geometry, suite, brief, and requirement."""
    if not path.is_file():
        return None
    ctx.record_input(path, ArtifactKind.REGRESSION_REPLAY)
    try:
        parsed = strict_json_loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, ContractValidationError):
        return None
    if not isinstance(parsed, dict):
        return None
    ok, _ = verify_regression_replay_report(parsed)
    if not ok:
        return None
    req_summary = parsed.get("requirement_summary")
    if (
        parsed.get("geometry_id") != geometry_id
        or parsed.get("suite_sha256") != suite_sha256
        or parsed.get("current_brief_sha256") != brief_sha256
        or not isinstance(req_summary, Mapping)
        or dict(req_summary) != dict(requirement_doc)
    ):
        return None
    return parsed


def _run_regression_replay(
    ctx: HarnessContext,
    *,
    old_suite: FailureRegressionSuite,
    old_mesh: CanonicalMesh3D,
    new: Workbench3DWorkspace,
    new_mesh: CanonicalMesh3D,
    new_brief_doc: Mapping[str, Any],
    settings: Mapping[str, float],
    moved_faces: Mapping[str, list[str]],
    unchanged: bool,
) -> tuple[dict[str, Any] | None, str]:
    """Carry (when changed) and replay saved failure cases, reusing a valid cached replay."""
    from piginot.harness.domains.part_learning import taught_solver
    from piginot.ui.workbench_3d.brief_3d import DesignBrief3D

    if unchanged:
        target_suite = old_suite
    else:
        try:
            target_suite = old_suite.remap_faces(
                old_mesh, new_mesh, known_map=moved_faces or None
            )
        except FailureRegressionError as exc:
            return None, str(exc)
        carried_path = new.root / FAILURE_REGRESSION_FILENAME
        folder = ctx.relative_path(new.root)
        need_write = True
        if carried_path.is_file():
            ctx.record_input(carried_path, ArtifactKind.FAILURE_REGRESSION_SUITE)
            try:
                existing_new = load_failure_regression_suite(carried_path)
                if existing_new is not None:
                    if existing_new.geometry_id != new_mesh.mesh_id:
                        raise FailureRegressionError(
                            f"geometry_id mismatch ({existing_new.geometry_id!r} "
                            f"!= {new_mesh.mesh_id!r})"
                        )
                    merged = existing_new.with_merged_cases(
                        target_suite.cases,
                        brief_sha256=(
                            existing_new.last_brief_sha256
                            or target_suite.last_brief_sha256
                        ),
                    )
                    need_write = merged.suite_sha256 != existing_new.suite_sha256
                    target_suite = merged
            except (FailureRegressionError, ValueError, OSError) as exc:
                return (
                    None,
                    f"existing regression suite in {folder} cannot be merged ({exc})",
                )
        if need_write:
            with ctx.writing_results():
                save_failure_regression_suite(carried_path, target_suite)
                ctx.record_artifact(carried_path)

    brief_obj = DesignBrief3D.from_document(new_brief_doc)
    requirement = brief_obj.requirement(settings)
    brief_sha = str(new_brief_doc["brief_sha256"])
    replay_path = new.root / REGRESSION_REPLAY_FILENAME
    cached = _read_cached_replay(
        ctx,
        replay_path,
        geometry_id=new_mesh.mesh_id,
        suite_sha256=target_suite.suite_sha256,
        brief_sha256=brief_sha,
        requirement_doc=requirement.document(),
    )
    if cached is not None:
        return cached, ""

    dirichlet_bcs, _ = new.boundary_conditions()
    _record_taught_solver_inputs(ctx, new)
    try:
        report = replay_regression_suite(
            target_suite,
            mesh=new_mesh,
            dirichlet_bcs=dirichlet_bcs,
            youngs_modulus_mpa=brief_obj.material.youngs_modulus_mpa,
            poisson_ratio=brief_obj.material.poisson_ratio,
            density_g_per_cm3=brief_obj.material.density_g_per_cm3,
            requirement=requirement,
            current_brief_sha256=brief_sha,
            peak_check="never",
            charge=ctx.consume_fem_solves,
            backend=taught_solver(ctx, new, {}),
            max_nodes=ctx.max_dofs // 3,
            deadline=ctx.stop_at,
        )
    except FailureRegressionError as exc:
        return None, str(exc)
    doc = report.document()
    with ctx.writing_results():
        _write_json_atomic(replay_path, doc)
        ctx.record_artifact(replay_path)
    return doc, ""


def _earlier(
    ws: Workbench3DWorkspace,
    *,
    unchanged: bool,
    checked_again: bool,
    stale: set[str],
) -> list[dict[str, Any]]:
    """What the old design has saved, and whether it still holds for the new one."""
    kept = [
        (_PART_CHECK, "Part check"),
        ("results_3d/fatigue_life.json", "Fatigue life"),
        ("results_3d/breaking_load.json", "Breaking load"),
        ("certification_3d/contract_closure.json", "Closed requirement contract"),
        ("part_answers_3d/answer_bands.json", "Quick answers for other loads"),
        ("part_model_3d/report.json", "What the solver was taught about the part"),
        (_CALIBRATION, "Sensor calibration"),
        (FAILURE_REGRESSION_FILENAME, "Saved failure load cases"),
    ]
    out = []
    for file, name in kept:
        if not (ws.root / file).is_file():
            continue
        holds = unchanged and file not in stale
        if holds:
            why = "the shape is the same"
        elif file == _PART_CHECK:
            if unchanged:
                why = "it was made for another brief, so the part was checked again"
            elif checked_again:
                why = "the new shape has a check of its own"
            else:
                why = "it is of the old shape"
        elif unchanged:
            why = (
                "it was edited or made for another shape"
                if file == FAILURE_REGRESSION_FILENAME
                else "the part's brief changed since"
            )
        else:
            why = "it is of the old shape"
        out.append({"name": name, "holds": holds, "why": why})
    return out


def _contract_of(
    ctx: HarnessContext, ws: Workbench3DWorkspace
) -> RequirementContract | None:
    """The contract of a part folder. One that was edited stops the check."""
    from piginot.harness.domains.requirements import load_contract

    path = ws.root / CONTRACT_FILENAME
    if not path.is_file():
        return None
    ctx.record_input(path, ArtifactKind.REQUIREMENT_CONTRACT)
    return load_contract(ws.root)


def _carry_contract(
    ctx: HarnessContext,
    contract: RequirementContract | None,
    new: Workbench3DWorkspace,
    *,
    old_brief: Mapping[str, Any],
    new_brief: Mapping[str, Any],
) -> tuple[RequirementContract | None, str]:
    """Write the requirements of the part beside the new version.

    Returns the contract that judges it, which is always the part's own, and what to
    look at where the new folder has one that was not written by this check.
    """
    path = new.root / CONTRACT_FILENAME
    there = _contract_of(ctx, new)
    ours = there is None or there.change_reason == _CARRIED
    if contract is None:
        if there is None:
            return None, ""
        return None, "the new folder has a contract and the old part has none"
    # The same loads can sit on other faces than before, which changes the digest.
    digest = contract.load_case_sha256
    if digest == load_case_digest(old_brief):
        digest = load_case_digest(new_brief)
    carried = RequirementContract(
        requirements=contract.requirements,
        load_case_sha256=digest,
        title=contract.title,
        statement=contract.statement,
        revision=contract.revision + 1,
        supersedes=contract.contract_sha256,
        change_reason=_CARRIED,
    )
    if not ours:
        assert there is not None
        if there.requirements != contract.requirements:
            return carried, (
                f"the new folder has a contract of its own ({there.change_reason}); "
                "the part's contract was judged"
            )
        return carried, ""
    path.write_bytes(canonical_json_bytes(carried.signed_document()) + b"\n")
    ctx.record_artifact(path)
    return carried, ""


def _faces_digest(brief_doc: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json_bytes(brief_doc.get("faces"))).hexdigest()


def _new_brief(
    ctx: HarnessContext,
    new: Workbench3DWorkspace,
    *,
    old_brief: DesignBrief3D,
    old_doc: Mapping[str, Any],
    old_mesh: CanonicalMesh3D,
    new_mesh: CanonicalMesh3D,
    stated: list[Mapping[str, Any]] | None,
) -> tuple[dict[str, Any] | None, dict[str, list[str]], str, list[str], bool]:
    """Where the new version is held and loaded.

    Returns ``(brief, moved faces, why blocked, notes, stated by a person)``. The faces
    are those of the call, else those a person stated for the new folder since the part's
    supports and loads last changed, else where those of the part are on the new shape.
    What the part has to do (its loads, material, safety factor and load cycles) is
    always what its own brief says.
    """
    from piginot.certify.revision_check import other_loads
    from piginot.ui.workbench_3d.brief_3d import (
        BriefError,
        DesignBrief3D,
        FaceRole,
        apply_design_brief,
        brief_at_same_place,
        brief_in_sync,
        load_design_brief,
    )

    path = new.root / "design_brief_3d.json"
    if path.is_file():
        ctx.record_input(path, ArtifactKind.DESIGN_BRIEF)
    loaded = load_design_brief(new)
    there = loaded if loaded is not None and brief_in_sync(new, loaded[1]) else None
    # A brief that this check carried over is no statement of anyone's.
    record = _read(ctx, new.root / _FACES_RECORD) or {}
    known = there is not None and record.get("brief_sha256") == there[1]["brief_sha256"]
    part = _faces_digest(old_doc)
    moved: dict[str, list[str]] = {}
    notes: list[str] = []
    by_person = True
    try:
        if stated:
            faces = tuple(FaceRole.from_document(f) for f in stated)
        elif (
            there is not None
            and not (known and record.get("source") == "carried")
            and not (known and record.get("part_faces_sha256") != part)
        ):
            faces = there[0].faces
            notes.append(
                "The supports and loads are those stated for the new folder, not carried "
                "over."
            )
        else:
            if known and record.get("source") == "stated":
                notes.append(
                    "What was stated for the new folder dates from before the part's "
                    "supports or loads changed, so it is not used."
                )
            # The file is the user's own change, so a pressure stays as stated and
            # the table says what that does to the force.
            carried, moved = brief_at_same_place(
                old_brief, old_mesh, new_mesh, keep_push=False
            )
            faces, by_person = carried.faces, False
        brief = DesignBrief3D(
            geometry_id=new_mesh.mesh_id,
            faces=faces,
            material=old_brief.material,
            safety_factor_target=old_brief.safety_factor_target,
            load_cycles=old_brief.load_cycles,
        )
        differs = other_loads(old_doc, brief.document())
        if differs:
            why = f"the new version has other loads than the part: {differs}"
            return None, {}, why, notes, by_person
        doc = apply_design_brief(new, brief)
    except BriefError as exc:
        return None, {}, str(exc), notes, by_person
    ctx.record_artifact(path)
    kept = {
        "schema": _FACES_SCHEMA,
        "brief_sha256": doc["brief_sha256"],
        "source": "stated" if by_person else "carried",
        "part_faces_sha256": part,
    }
    record_path = new.root / _FACES_RECORD
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_bytes(canonical_json_bytes(kept) + b"\n")
    ctx.record_artifact(record_path)
    return doc, moved, "", notes, by_person


def _next_steps(rows: list[dict[str, Any]], folder: str, blocked: bool) -> list[str]:
    from piginot.certify import revision_check as rc

    if blocked:
        return [
            f"State where {folder} is held and loaded (cad.set_design_brief_3d), then "
            "run this check again."
        ]
    steps: list[str] = []
    for row in rows:
        decision = row["decision"]
        label = row["label"][0].lower() + row["label"][1:]  # "von Mises" keeps its M
        first = next(iter(row["next_capabilities"]), None)
        if decision == rc.FAIL:
            step = (
                f"Change the shape of {folder} (design.reshape_part_3d can propose one), "
                "then check the new file."
            )
        elif decision == rc.SOLVE_AGAIN and first:
            step = f"Run {first} on {folder} for {label}, then run this check again."
        elif decision == rc.TEST_NEEDED:
            step = (
                "Test a part of the new shape and calibrate the sensor twin on the "
                "readings (identify.calibrate_sensor_twin_3d)."
            )
        elif decision == rc.REVIEW:
            step = f"Look at {label}: {row['why']}."
        else:
            continue
        if step not in steps:
            steps.append(step)
    return steps


def _check_revision(ctx: HarnessContext, args: Mapping[str, Any]) -> dict[str, Any]:
    from piginot.cad.importing_3d import CAD_3D_SUFFIXES, import_cad_3d
    from piginot.certify import revision_check as rc
    from piginot.contracts import Unit
    from piginot.geometry.mesh3d import CellType3D
    from piginot.harness.domains.method_choice import run_method_choice
    from piginot.harness.domains.part_answers import CHOICE_FILE
    from piginot.mcp.brep_sensitivity import _mesh_volume_mm3
    from piginot.ui.workbench_3d.brief_3d import (
        BriefError,
        brief_in_sync,
        load_design_brief,
    )
    from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

    old = _workspace(ctx, args)
    old_folder = ctx.relative_path(old.root)
    old_mesh, old_preview = old.load_mesh(), old.load_preview()
    if old_mesh is None or old_preview is None:
        raise FileNotFoundError(
            "no 3D part in this workspace; point workspace_dir at the part whose new "
            "version you are checking"
        )
    loaded = load_design_brief(old)
    if loaded is None:
        raise FileNotFoundError(
            "this part has no design brief, so there is nothing to check a new version "
            "against; call cad.set_design_brief_3d first"
        )
    old_brief, old_brief_doc = loaded
    if not brief_in_sync(old, old_brief_doc):
        raise BriefError(
            "the supports and loads of this part were changed after the brief was saved; "
            "call cad.set_design_brief_3d again"
        )
    step = ctx.resolve_path(str(args["step_path"]))
    if not step.is_file():
        raise FileNotFoundError(f"3D CAD file not found: {args['step_path']}")
    if step.suffix.lower() not in CAD_3D_SUFFIXES:
        raise ValueError("the new version must be a .step, .stp or .stl file")
    ctx.record_input(step, ArtifactKind.CAD_FILE)
    mesh_size = float(
        args.get("mesh_size_mm") or old_preview.get("mesh_size_mm") or 6.0
    )
    element = CellType3D(
        str(args.get("element_type") or old_preview.get("cell_type") or "tet10")
    )
    unit = Unit(str(args.get("stl_unit", "mm")))
    imported = import_cad_3d(
        step, unit=unit, mesh_size_mm=mesh_size, element_type=element
    )
    unchanged = imported.mesh.mesh_id == old_mesh.mesh_id
    solves_before = ctx.harness.fem_solves_used
    notes: list[str] = []

    # What the old design did. It is solved now if it never was.
    stale = _stale(ctx, old, old_brief_doc)
    settings = _settings(_read(ctx, old.root / _PART_CHECK), old_brief_doc)
    radius = args.get("corner_radius_mm")
    # With the same shape there is one check, so what the call asks goes into it.
    repeated = dict(settings)
    if radius is not None and unchanged:
        settings = {**settings, "corner_radius_mm": float(radius)}
    old_report = _checked(ctx, old, old_brief_doc, settings)
    contract = _contract_of(ctx, old)
    old_results = _results(ctx, old)
    old_choice = _read(ctx, old.part_answers_dir / CHOICE_FILE)
    calibration, edited = _calibration(ctx, old, old_mesh.mesh_id)
    old_suite_path = old.root / FAILURE_REGRESSION_FILENAME
    old_suite: FailureRegressionSuite | None = None
    suite_edited = False
    suite_unmapped_reason = ""
    if old_suite_path.is_file():
        ctx.record_input(old_suite_path, ArtifactKind.FAILURE_REGRESSION_SUITE)
        try:
            loaded_suite = load_failure_regression_suite(old_suite_path)
            if (
                loaded_suite is not None
                and loaded_suite.geometry_id != old_mesh.mesh_id
            ):
                old_suite = loaded_suite
                suite_unmapped_reason = (
                    "saved failure regression cases belong to an earlier geometry"
                )
                stale.add(FAILURE_REGRESSION_FILENAME)
            else:
                old_suite = loaded_suite
        except (FailureRegressionError, ValueError, OSError):
            old_suite = None
            suite_edited = True
            stale.add(FAILURE_REGRESSION_FILENAME)

    folder = old_folder
    new = old
    new_brief_doc: Mapping[str, Any] = old_brief_doc
    new_report = old_report
    new_choice: Mapping[str, Any] | None = None
    moved_faces: dict[str, list[str]] = {}
    contract_note = ""
    blocked = ""
    by_person = False
    new_mesh = old_mesh
    if not unchanged:
        folder = revision_folder(
            args, ctx.harness.workspace_root, old_folder, seen=ctx.record_input
        )
        new = Workbench3DWorkspace(ctx.resolve_path(folder))
        if new.root == old.root:
            raise ValueError("revision_dir must not be the folder of the old design")
        folder = ctx.relative_path(new.root)
        ctx.check_dofs(len(imported.mesh.nodes) * 3)
        preview = None
        if new.preview_path.is_file() and new.mesh_path.is_file():
            ctx.record_input(new.preview_path, ArtifactKind.PART_MESH)
            ctx.record_input(new.mesh_path)
            preview = new.load_preview()
            there = new.load_mesh()
            if there is None or there.mesh_id != imported.mesh.mesh_id:
                preview = None
        if preview is None:
            preview = new.import_step_path(
                step, mesh_size_mm=mesh_size, element_type=element, unit=unit
            )
            ctx.record_artifact(new.preview_path)
            ctx.record_artifact(new.mesh_path)
        elif new.state_path.is_file():
            ctx.record_input(new.state_path, ArtifactKind.LOADS_AND_SUPPORTS)
        loaded_mesh = new.load_mesh()
        assert loaded_mesh is not None
        new_mesh = loaded_mesh

        doc, moved_faces, blocked, said, by_person = _new_brief(
            ctx,
            new,
            old_brief=old_brief,
            old_doc=old_brief_doc,
            old_mesh=old_mesh,
            new_mesh=new_mesh,
            stated=args.get("faces"),
        )
        notes += said
        ctx.state_kv["last_3d_workspace"] = folder
        if doc is not None:
            new_brief_doc = doc

    if not unchanged and not blocked:
        contract_of_new, contract_note = _carry_contract(
            ctx, contract, new, old_brief=old_brief_doc, new_brief=new_brief_doc
        )
        if radius is not None:
            settings = {**settings, "corner_radius_mm": float(radius)}
        new_report = _checked(ctx, new, new_brief_doc, settings)
        new_choice = _holding_choice(ctx, new)
        used = None if old_choice is None else old_choice.get("chosen")
        if args.get("rebuild_quick_answers"):
            if used in ("interpolation", "reduced_order_model"):
                assert old_choice is not None
                new_choice = run_method_choice(
                    ctx,
                    {
                        "workspace_dir": folder,
                        **{
                            k: old_choice[k]
                            for k in (
                                "expected_loads",
                                "tolerance",
                                "coverage",
                                "confidence",
                            )
                            if k in old_choice
                        },
                    },
                )
            else:
                notes.append(
                    "No quick answers were in use for the old shape, so none are built."
                )
    else:
        contract_of_new = contract
        if unchanged:
            new_choice = _holding_choice(ctx, old)
    notes += _settings_notes(old_brief_doc, repeated, radius)

    if blocked:
        density = float(new_brief_doc["material"]["density_g_per_cm3"])
        rows = rc.blocked_rows(
            contract,
            old_brief=old_brief_doc,
            old_report=old_report,
            old_results=old_results,
            new_mass_g=_mesh_volume_mm3(new_mesh) * density * 1.0e-3,
        )
    else:
        rows = rc.requirement_rows(
            contract_of_new,
            old_brief=old_brief_doc,
            old_report=old_report,
            old_results=old_results,
            new_brief=new_brief_doc,
            new_report=new_report,
            new_results=old_results if unchanged else _results(ctx, new),
        )
        judged = contract_of_new
        if judged is not None and judged.load_case_sha256 != load_case_digest(
            new_brief_doc
        ):
            contract_note = (
                "it was written for other supports, loads or material; confirm it "
                "for this part (cad.set_requirement_contract_3d)"
            )
    if contract_note:
        rows.append(
            {
                "id": "contract",
                "qoi": None,
                "label": "Requirement contract",
                "limit": None,
                "before": "none"
                if contract is None
                else f"revision {contract.revision}",
                "after": "to be confirmed",
                "change_percent": None,
                "decision": rc.REVIEW,
                "why": contract_note,
                "next_capabilities": ["cad.set_requirement_contract_3d"],
            }
        )
    new_replay: Mapping[str, Any] | None = None
    if (
        not blocked
        and not suite_edited
        and old_suite is not None
        and not suite_unmapped_reason
    ):
        new_replay, suite_unmapped_reason = _run_regression_replay(
            ctx,
            old_suite=old_suite,
            old_mesh=old_mesh,
            new=new,
            new_mesh=new_mesh,
            new_brief_doc=new_brief_doc,
            settings=settings,
            moved_faces=moved_faces,
            unchanged=unchanged,
        )
    new_calibration = None
    if not unchanged and calibration is not None:
        twin, bad = _calibration(ctx, new, new_mesh.mesh_id)
        new_calibration = None if bad else twin
    places = pressure = None
    if not (blocked or unchanged):
        meshes = old_mesh, new_mesh
        pressure = rc.pressure_load_row(old_brief_doc, new_brief_doc, *meshes)
        if by_person:
            places = rc.places_row(old_brief_doc, new_brief_doc, *meshes)
    for row in (
        places,
        pressure,
        rc.quick_answers_row(old_choice, new_choice, unchanged=unchanged),
        rc.physical_test_row(
            calibration,
            unchanged=unchanged,
            new_calibration=new_calibration,
            edited=edited,
        ),
        rc.regression_load_cases_row(
            old_suite,
            new_replay,
            unchanged=unchanged,
            blocked=bool(blocked),
            suite_edited=suite_edited,
            unmapped_reason=suite_unmapped_reason,
        ),
    ):
        if row is not None:
            rows.append(row)

    volume = _mesh_volume_mm3(old_mesh), _mesh_volume_mm3(new_mesh)
    shape = rc.compare_shapes(
        old_mesh, new_mesh, volume_mm3=volume, element_mm=mesh_size
    )
    shape["summary"] = rc.shape_text(shape)
    document: dict[str, Any] = {
        "schema": rc.REVISION_CHECK_SCHEMA,
        "decision": rc.decide(rows, blocked=bool(blocked)),
        "workspace_dir": old_folder,
        "revision_dir": folder,
        "before": {
            "workspace_dir": old_folder,
            "step_file": str(old_preview.get("step_file")),
            "geometry_id": old_mesh.mesh_id,
            "brief_sha256": old_brief_doc.get("brief_sha256"),
            "part_check_receipt_sha256": old_report.get("receipt_sha256"),
            "verdict": old_report.get("verdict"),
        },
        "after": {
            "workspace_dir": folder,
            "step_file": step.name,
            "geometry_id": new_mesh.mesh_id,
            "brief_sha256": None if blocked else new_brief_doc.get("brief_sha256"),
            "part_check_receipt_sha256": None
            if blocked
            else new_report.get("receipt_sha256"),
            "verdict": None if blocked else new_report.get("verdict"),
        },
        "shape": shape,
        "load_case": {"carried": not (blocked or by_person), "faces": moved_faces},
        "contract_sha256": None if contract is None else contract.contract_sha256,
        "blocked_reason": blocked or None,
        "rows": rows,
        "earlier_results": _earlier(
            old, unchanged=unchanged, checked_again=not blocked, stale=stale
        ),
        "next_steps": _next_steps(rows, folder, bool(blocked)),
        "notes": notes,
        "solves": ctx.harness.fem_solves_used - solves_before,
        "scope": rc.SCOPE,
    }
    document["receipt_sha256"] = rc.revision_receipt(document)
    with ctx.writing_results():
        (new.root / "certification_3d").mkdir(parents=True, exist_ok=True)
        path, page = new.root / REVISION_FILE, new.root / REVISION_PAGE
        path.write_bytes(canonical_json_bytes(document) + b"\n")
        page.write_text(rc.report_markdown(document), encoding="utf-8")
        ctx.record_artifact(path)
        ctx.record_artifact(page)
        ctx.set_receipt(str(document["receipt_sha256"]))
    return {
        **document,
        "report_path": ctx.relative_path(path),
        "markdown_path": ctx.relative_path(page),
    }


def _settings_notes(
    brief_doc: Mapping[str, Any], repeated: Mapping[str, float], radius: object
) -> list[str]:
    """What the checks were made with that is not the default."""
    notes = []
    defaults = _asked(brief_doc, {})
    other = {
        k: v for k, v in _asked(brief_doc, repeated).items() if defaults.get(k) != v
    }
    if other:
        notes.append(
            "The part was checked before with "
            + ", ".join(f"{k} {v:g}" for k, v in sorted(other.items()))
            + ", and both versions are compared with that."
        )
    if radius is not None:
        notes.append(f"The new version was checked with corner_radius_mm {radius:g}.")
    return notes


def _ahead(ctx: HarnessContext, args: Mapping[str, Any]) -> dict[str, Any]:
    """What a call will solve at most, without meshing the new file."""
    from piginot.certify.revision_check import current_report
    from piginot.ui.workbench_3d.brief_3d import load_design_brief

    old = _workspace(ctx, args)
    loaded = load_design_brief(old)
    baseline = True
    if loaded is not None:
        report = _read(ctx, old.root / _PART_CHECK)
        asked = _asked(loaded[1], _settings(report, loaded[1]))
        baseline = report is None or not current_report(report, loaded[1], asked)
    step = ctx.resolve_path(str(args["step_path"]))
    folder = revision_folder(
        args,
        ctx.harness.workspace_root,
        ctx.relative_path(old.root),
        seen=ctx.record_input,
    )
    kept = old.geometry_dir / str((old.load_preview() or {}).get("step_file", ""))
    same = step.is_file() and kept.is_file() and kept.read_bytes() == step.read_bytes()
    solves = _CHECK_SOLVES * (int(baseline) + int(not same))
    if not same:
        suite_path = old.root / FAILURE_REGRESSION_FILENAME
        if suite_path.is_file():
            ctx.record_input(suite_path, ArtifactKind.FAILURE_REGRESSION_SUITE)
            try:
                suite = load_failure_regression_suite(suite_path)
            except (FailureRegressionError, ValueError, OSError):
                suite = None
            if suite is not None:
                solves += len(suite.cases)
    if args.get("rebuild_quick_answers") and not same:
        solves += _MEASURE_SOLVES
    return {
        "baseline_check": baseline,
        "revision_dir": folder,
        "estimated_solves": solves,
    }


def register_capabilities(reg: CapabilityRegistry) -> None:
    """Register the revision check into ``reg``."""
    reg.register(
        CapabilitySpec(
            name=CHECK_REVISION,
            domain=CapabilityDomain.GOVERNANCE,
            summary=(
                "Check a changed CAD version of your part: what changed, which results "
                "still hold, and pass, review, fail, solve again or test needed per "
                "requirement."
            ),
            description=(
                "Engineering CI/CD for a part. Give the new STEP file and the folder of "
                "the version that has the design brief. The new version goes into its own "
                "folder (<part>_rev2), with the supports, loads and material on the faces "
                "that lie where they were, and the requirement contract of the part. It is "
                "checked like certify.check_part_3d, and the old version too where it was "
                "not. Each window of the contract, the safety factor and the load cycles "
                "of the brief are compared old against new: Fail when outside, Review when "
                "unproven or when the change used up more than half of the margin, Solve "
                "again when a result of the old shape (fatigue life, breaking load, quick "
                "answers) is missing for the new one, Test needed when a calibration on "
                "measured readings does not carry over. A file that meshes to the same "
                "shape solves nothing new. Writes certification_3d/revision_check.json "
                "and revision_report.md in the new folder. When a face that is held or "
                "loaded is gone the result is BLOCKED: give faces for the new part, or "
                "state its brief there, and run it again."
            ),
            input_schema={
                "type": "object",
                # Which part it is compared with is never guessed.
                "required": ["workspace_dir", "step_path"],
                "properties": {
                    "workspace_dir": {
                        "type": "string",
                        "description": "The part folder of the old version.",
                    },
                    "step_path": {
                        "type": "string",
                        "title": "CAD file of the new version",
                        "description": "A .step, .stp or .stl file in the project.",
                    },
                    "revision_dir": {
                        "type": "string",
                        "description": "Folder for the new version; default <part>_rev2.",
                    },
                    "mesh_size_mm": {
                        "type": "number",
                        "minimum": 0.5,
                        "maximum": 100.0,
                        "description": "Default: that of the old version.",
                    },
                    "element_type": {"type": "string", "enum": ["tet4", "tet10"]},
                    "stl_unit": {
                        "type": "string",
                        "enum": ["mm", "cm", "m"],
                        "default": "mm",
                    },
                    "faces": {
                        "type": "array",
                        "items": _FACE_ITEM,
                        "minItems": 2,
                        "description": (
                            "Where the new part is held and loaded, when the faces of "
                            "the old brief are not where they were. The total loads "
                            "have to be those of the old brief."
                        ),
                    },
                    "corner_radius_mm": CORNER_RADIUS,
                    "rebuild_quick_answers": {
                        "type": "boolean",
                        "default": False,
                        "title": "Also measure quick answers for the new shape",
                        "description": (
                            "Runs surrogate.choose_method_3d on the new version with the "
                            "question asked of the old one."
                        ),
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=2 * _CHECK_SOLVES,
            fem_solve_estimate=lambda ctx, args: _ahead(ctx, args)["estimated_solves"],
            dry_run_details=_ahead,
            tags=(
                "certify",
                "3d",
                "cad",
                "revision",
                "change",
                "ci",
                "requirements",
                "contract",
            ),
            epistemic_scope=(
                "Numerical agreement with FEM on the meshes of the two shapes, under the "
                "stated brief. Not an experimental validation and not a release approval."
            ),
        ),
        _check_revision,
    )


__all__ = ("CHECK_REVISION", "register_capabilities", "revision_folder")
