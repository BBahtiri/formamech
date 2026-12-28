"""The credibility table of a part: which evidence of the project answers what.

A part check writes the table into its passport. Later work adds evidence without a new
check: more solves against the error bands, a calibration with a test of the part, a review
that signs the report off. ``governance.credibility_table_3d`` reads what the project holds
now and writes the passport again, as a document for a machine and as a page for a reader.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from piginot.contracts.canonical import canonical_json_bytes
from piginot.harness.artifacts import ArtifactKind
from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.domains.banded_answers import CHECKS_CHANGED
from piginot.harness.domains.part_answers import kept_answers
from piginot.harness.domains.part_learning import own_part
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext

if TYPE_CHECKING:
    from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

CREDIBILITY_TABLE: Final = "governance.credibility_table_3d"
PASSPORT_FILE: Final = "credibility_passport.json"
PASSPORT_PAGE: Final = "credibility_passport.html"
_SIGNOFFS: Final = "hitl-audit-ledger.jsonl"
_BANDS: Final = "answer_bands.json"


def table_of_check(
    ctx: HarnessContext,
    ws: Workbench3DWorkspace,
    check: Mapping[str, Any],
    check_file: Path,
    review: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The evidence of the project about the part as ``check`` found it.

    ``check_file`` is where the check is kept; it does not have to be written yet.
    """
    from piginot import __version__
    from piginot.bounds.rechecks import BAND_CHECKS_FILE
    from piginot.certify.credibility_table import Known, build_credibility_table

    files = {"check": (ctx.relative_path(check_file), str(check["receipt_sha256"]))}
    found: dict[str, Any] = {}
    answers, checks, why_not = None, None, ""
    if (ws.part_answers_dir / _BANDS).is_file():
        _, own, _ = own_part(ctx, {"workspace_dir": ctx.relative_path(ws.root)})
        answers, checks, why_not = kept_answers(ctx, ws, own)
    if answers is not None:
        folder = ctx.relative_path(ws.part_answers_dir)
        found["bands"] = answers.bands.document()
        files["bands"] = (f"{folder}/{_BANDS}", answers.bands.sha256)
        if checks is not None:
            found["band_checks"] = checks.summary()
            files["checks"] = (f"{folder}/{BAND_CHECKS_FILE}", checks.sha256)
        found["band_checks_changed"] = why_not == CHECKS_CHANGED
    twin_file = ws.root / "identification" / "sensor_twin_calibration.json"
    twin = _calibration(twin_file, check)
    if twin is not None:
        ctx.record_input(twin_file, ArtifactKind.SENSOR_TWIN)
        found["twin"] = twin
        files["twin"] = (ctx.relative_path(twin_file), str(twin["receipt_sha256"]))
    life = _life_record(ctx, ws)
    if life is not None:
        found["life"], files["life"] = life
    if review is not None:
        found["review"] = review
        files["review"] = (_SIGNOFFS, str(review["entry_sha256"]))
    return build_credibility_table(
        Known(
            check=check,
            version=__version__,
            ledger_intact=ctx.harness.verify_ledger()[0],
            files=files,
            **found,
        )
    )


def write_passport(
    ctx: HarnessContext, folder: Path, passport: Mapping[str, Any]
) -> dict[str, str]:
    """Keep a passport as a document and as a page; where both are in the project."""
    from piginot.certify.passport import render_passport_html

    document, page = folder / PASSPORT_FILE, folder / PASSPORT_PAGE
    # Its own file, so governance.verify_credibility_passport audits it as is.
    document.write_bytes(canonical_json_bytes(dict(passport)) + b"\n")
    page.write_text(render_passport_html(passport), encoding="utf-8")
    for path in (document, page):
        ctx.record_artifact(path)
    return {
        "passport_path": ctx.relative_path(document),
        "passport_page_path": ctx.relative_path(page),
    }


def _calibration(path: Path, check: Mapping[str, Any]) -> dict[str, Any] | None:
    """The sensor twin's calibration, when it is of the part and the stiffness checked."""
    from piginot.identify.contracts import identification_receipt

    if not path.is_file():
        return None
    try:
        twin = dict(json.loads(path.read_text(encoding="utf-8")))
        intact = twin["receipt_sha256"] == identification_receipt(twin)
        same = (
            twin["geometry_id"] == check["provenance"].get("geometry_id")
            and twin["youngs_modulus_mpa"] == check["material"]["youngs_modulus_mpa"]
        )
    except (ValueError, KeyError, TypeError):
        # A file that cannot be read must not cost the part check that is about to be kept.
        whole = hashlib.sha256(path.read_bytes()).hexdigest()
        return {"intact": False, "receipt_sha256": whole, "known_load_cases": []}
    return {**twin, "intact": intact} if same else None


def _life_record(
    ctx: HarnessContext, ws: Workbench3DWorkspace
) -> tuple[dict[str, Any], tuple[str, str]] | None:
    """What this very part went through on a robot, if its logs are counted, and the file."""
    from piginot.robotics.part_life_record import RECORD_FILE, intact

    path = ws.root / RECORD_FILE
    if not path.is_file() or not ws.mesh_path.is_file():
        return None
    ctx.record_input(path, ArtifactKind.PART_LIFE_RECORD)
    raw = path.read_bytes()
    try:
        record = dict(json.loads(raw))
        sound = intact(record)
        mesh, counted = record["part"]["mesh_sha256"], bool(record["entries"])
    except (ValueError, KeyError, TypeError):
        # As for the sensor twin: what cannot be read must not cost the part check.
        sha = hashlib.sha256(raw).hexdigest()
        return {"intact": False}, (ctx.relative_path(path), sha)
    if mesh != hashlib.sha256(ws.mesh_path.read_bytes()).hexdigest() or not counted:
        return None
    named = (ctx.relative_path(path), str(record["record_sha256"]))
    return {**record, "intact": sound}, named


def _review(ctx: HarnessContext, check_file: Path) -> dict[str, Any] | None:
    """The last sign-off that names this very file, by its hash."""
    from piginot.serving.audit_ledger import SignedAuditLedger

    path = ctx.resolve_path(_SIGNOFFS)
    if not path.is_file() or not check_file.is_file():
        return None
    ctx.record_input(path, ArtifactKind.SIGNOFF_LEDGER)
    ledger = SignedAuditLedger(path)
    if not ledger.verify_chain()[0]:
        whole = hashlib.sha256(path.read_bytes()).hexdigest()
        return {"intact": False, "entry_sha256": whole}
    sha = hashlib.sha256(check_file.read_bytes()).hexdigest()
    of_it = [
        e
        for e in ledger.read_entries()
        if e["mode"] == "hitl-signoff" and e["inputs"]["artifact_sha256"] == sha
    ]
    if not of_it:
        return None
    return {
        "approved": of_it[-1]["verdict"] == "APPROVED",
        "role": of_it[-1]["inputs"]["reviewer_role"],
        "intact": True,
        "entry_sha256": of_it[-1]["entry_sha256"],
    }


class RefusedCheckError(ValueError):
    """The part check is of the part as it is, and gave no verdict to show evidence for."""


def passport_now(
    ctx: HarnessContext, folder: str, report_path: object = None
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    """The part check of a workspace, its file, and its passport with the table as of now.

    Writes nothing. Raises when there is no check, or none of the part as it is.
    """
    from piginot.certify.passport import (
        verify_credibility_passport_document,
        with_credibility_table,
    )
    from piginot.certify.requirement_contract import verify_part_check_receipt
    from piginot.ui.workbench_3d.brief_3d import load_design_brief
    from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

    ws = Workbench3DWorkspace(ctx.resolve_path(folder))
    path = (
        ctx.resolve_path(str(report_path))
        if report_path
        else ws.root / "certification_3d" / "part_check.json"
    )
    if not path.is_file():
        raise FileNotFoundError(
            f"no part check in {folder}; run certify.check_part_3d first"
        )
    ctx.record_input(path, ArtifactKind.PART_CHECK)
    check = json.loads(path.read_text(encoding="utf-8"))
    if not verify_part_check_receipt(check):
        raise ValueError(
            f"{path.name} does not match its receipt (it was edited); run "
            "certify.check_part_3d again"
        )
    mesh, brief = ws.load_mesh(), load_design_brief(ws)
    if (
        mesh is None
        or brief is None
        or mesh.mesh_id != check["part"]["mesh_id"]
        or brief[1]["brief_sha256"] != check["provenance"].get("brief_sha256")
    ):
        raise ValueError(
            "the part or its design brief was changed after this check; run "
            "certify.check_part_3d again"
        )
    passport = check.get("credibility_passport")
    if passport is None:
        raise RefusedCheckError(
            "this check was refused before the part was solved, so there is nothing to "
            "show evidence for; its reasons say what to change"
        )
    sound, errors = verify_credibility_passport_document(passport)
    if not sound:
        raise ValueError(
            f"the passport in {path.name} does not verify ({errors[0]}); run "
            "certify.check_part_3d again"
        )
    table = table_of_check(ctx, ws, check, path, _review(ctx, path))
    return path, dict(check), with_credibility_table(passport, table)


def _credibility_table(
    ctx: HarnessContext, args: Mapping[str, Any]
) -> Mapping[str, Any]:
    folder = str(
        args.get("workspace_dir", ctx.state_kv.get("last_3d_workspace", "study_3d"))
    )
    path, _, passport = passport_now(ctx, folder, args.get("report_path"))
    written = write_passport(ctx, path.parent, passport)
    ctx.set_receipt(str(passport["passport_sha256"]))
    return {
        "workspace_dir": ctx.relative_path(ctx.resolve_path(folder)),
        "report_path": ctx.relative_path(path),
        **written,
        "passport_sha256": passport["passport_sha256"],
        # The risk is what the standard measures the evidence against.
        "context_of_use": passport["context_of_use"],
        "credibility_table": passport["credibility_table"],
    }


def register_capabilities(reg: CapabilityRegistry) -> None:
    reg.register(
        CapabilitySpec(
            name=CREDIBILITY_TABLE,
            domain=CapabilityDomain.GOVERNANCE,
            summary=(
                "Show which evidence of the project answers each credibility factor of "
                "ASME V&V 40 for the checked part, and what is missing."
            ),
            description=(
                "Reads the last part check, the error bands of quick answers with their "
                "later checks, the calibration of the sensor twin, the logs of the robot that "
                "the part is on, the sign-offs and the ledger, and sorts them by the 13 "
                "credibility factors of ASME V&V 40-2018. For each factor and each statement "
                "(the part check, and if there are any, quick answers for other loads and the "
                "life used on the robot) it says SHOWN, PARTLY, AGAINST or NONE, with "
                "the evidence and the next step. Only readings of a real part count for the "
                "factors about tests; simulated ones do not. Writes the credibility "
                "passport again with the table, as JSON and as a page to hand over. Solves "
                "nothing. It is no statement of conformity: how much evidence is enough "
                "for the risk is for the user to set."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": {"type": "string"},
                    "report_path": {
                        "type": "string",
                        "description": "Defaults to certification_3d/part_check.json in the workspace.",
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("credibility", "vv40", "passport", "certify", "3d", "governance"),
        ),
        _credibility_table,
    )


__all__ = (
    "CREDIBILITY_TABLE",
    "RefusedCheckError",
    "passport_now",
    "register_capabilities",
    "table_of_check",
    "write_passport",
)
