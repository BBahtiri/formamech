"""The evidence package of a robot: ``export.robot_evidence_package``.

Collects what the project knows about a robot for the person who has to judge whether it is safe:
the requirements, the state and the answer of every step of the robot card with the run behind it,
the part's own evidence, and the files those runs read. Nothing is computed again. What a step says
is read from the session ledger and its kept results (:mod:`piginot.harness.robot_status`), and the
page is made in :mod:`piginot.certify.robot_evidence`.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from piginot.certify import robot_evidence as evidence
from piginot.certify.robot_evidence import State
from piginot.contracts.canonical import canonical_json_bytes
from piginot.harness.artifacts import KIND_INFO, ArtifactKind, beside_robot
from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.convergence import is_solved_run
from piginot.harness.domains.robotics_robots import _ROBOT_ARG, _load_model
from piginot.harness.file_hashes import hash_project_paths
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.robot_status import (
    DRIVES,
    EVIDENCE,
    FLOW,
    MOUNT,
    StepRun,
    runs_of,
    step_runs,
)
from piginot.harness.session import (
    HarnessContext,
    read_stored_result,
    stored_result_path,
)

if TYPE_CHECKING:
    from piginot.harness.robot_status import ProjectView

_PART_CHECK: Final = "certify.check_part_3d"
_PART_LABEL: Final = "Strength of your part"
#: What a requirement can name, with its label: every step with an answer, and the part check.
CHECKS: Final[Mapping[str, str]] = {
    **{
        s.capability: s.label
        for s in FLOW
        if s.headline is not None and not s.capability.startswith("export.")
    },
    _PART_CHECK: _PART_LABEL,
}
_MOST_EARLIER_ANSWERS: Final = 20
#: What a check says when it was made and cannot tell.
_NO_VERDICT: Final = frozenset({"REFUSED", "UNPROVEN", "unresolved", "slip_unclear"})
_LARGEST_FILE: Final = 25 * 1024 * 1024
_LARGEST_PACKAGE: Final = 150 * 1024 * 1024


@dataclass
class _Files:
    """What goes into the package, and what is left out with the reason."""

    ctx: HarnessContext
    content: dict[str, bytes] = field(default_factory=dict)
    rows: list[dict[str, Any]] = field(default_factory=list)
    left_out: list[dict[str, Any]] = field(default_factory=list)
    entries: dict[str, Mapping[str, Any]] = field(default_factory=dict)

    def add_run(self, entry: Mapping[str, Any]) -> None:
        """The ledger entry of a run, its result and the files it read."""
        sha = str(entry["entry_sha256"])
        if sha in self.entries:
            return
        self.add_result(entry)
        # What it wrote over is not what it read any more; the run keeps the hash.
        own = {row["path"] for row in entry.get("generated_files") or ()}
        for row in entry.get("used_files") or ():
            if row["path"] not in own:
                self.add_file(str(row["path"]), str(row.get("sha256") or ""))

    def add_result(self, entry: Mapping[str, Any]) -> None:
        """The ledger entry of a run and its result alone."""
        self.entries[str(entry["entry_sha256"])] = entry
        folder, sha = self.ctx.harness.session_dir, entry.get("result_sha256")
        path = stored_result_path(folder, sha)
        if path is not None and read_stored_result(folder, sha)[0] == "verified":
            self.content[f"{evidence.RESULTS}/{sha}.json"] = path.read_bytes()

    def add_file(self, project_path: str, sha256: str) -> None:
        """A file that a run read, if it is still the file it was."""
        if any(
            r["path"] == project_path and r["sha256"] == sha256
            for r in (*self.rows, *self.left_out)
        ):
            return
        now = hash_project_paths(self.ctx.workspace_root, [(project_path, None)])
        size = int(now[0].get("bytes") or 0) if now else 0
        if not now:
            why = "it is no longer in the project"
        elif not sha256 or "tree" in now[0]:
            why = "a folder, or a file too large to hash"
        elif now[0].get("sha256") != sha256:
            why = "the project has another version of it by now"
        elif (
            size > _LARGEST_FILE
            or size + sum(map(len, self.content.values())) > _LARGEST_PACKAGE
        ):
            why = f"too large ({size / 1e6:.0f} MB)"
        else:
            # A change of it makes the package out of date.
            self.ctx.record_input(project_path)
            kept_as = f"inputs/{project_path}"
            self.content[kept_as] = self.ctx.resolve_path(project_path).read_bytes()
            self.rows.append(
                evidence.file_row(project_path, sha256, size, kept_as=kept_as)
            )
            return
        self.left_out.append(evidence.file_row(project_path, sha256, size, why=why))

    def ledger(self, view: ProjectView) -> bytes:
        """The entries behind the package, in the order they were made."""
        used = [e for e in view.ledger if e.get("entry_sha256") in self.entries]
        return b"".join(canonical_json_bytes(e) + b"\n" for e in used)


# ---- the steps of the robot card ----------------------------------------------------------------


def _state_of(run: StepRun) -> State:
    if run.entry is None:
        return State.NOT_MADE
    if run.state == "out_of_date":
        return State.OUT_OF_DATE
    if run.result is None:
        return State.UNPROVEN
    return _answer_state(run.step, run.result, run.good)


def _answer_state(step: Any, result: Mapping[str, Any], good: bool | None) -> State:
    """The robot card says "check" for a no and for a check that could not say; here they differ."""
    if good is None:
        return State.ANSWERED
    if good:
        return State.HOLDS
    if result.get("verdict") in _NO_VERDICT:
        return State.UNPROVEN
    if (result.get("life") or {}).get("state") == "unsure":
        return State.UNPROVEN
    if (result.get("part_health") or {}).get("verdict") == "REFUSED":
        # The run itself may be fine, with only the part not judged.
        rest, _ = step.headline({**result, "part_health": None})
        return State.AGAINST if rest is False else State.UNPROVEN
    return State.AGAINST


def _earlier(view: ProjectView, run: StepRun, robot: str) -> list[evidence.EarlierRun]:
    """What the same check said before on the robot as the newest run read it, each answer once."""
    if run.entry is None or run.step.headline is None:
        return []
    read = _hash_read(run.entry, robot)
    said: dict[tuple[State, str], evidence.EarlierRun] = {}
    for entry in runs_of(view, run.step.capability, robot):
        if entry is run.entry or _hash_read(entry, robot) != read:
            continue
        result = view.stored_result(entry.get("result_sha256"))
        if result is None:
            continue
        try:
            good, text = run.step.headline(result)
            state = _answer_state(run.step, result, good)
        except (KeyError, TypeError):
            continue  # Kept by a version that recorded other fields.
        newest = said.get((state, text))
        said[state, text] = (
            evidence.EarlierRun(entry, state, text)
            if newest is None
            else replace(newest, times=newest.times + 1)
        )
    # A long list keeps those that did not hold: they are what a reader has to know of.
    order = sorted(said.values(), key=lambda e: e.state is not State.AGAINST)
    kept = order[:_MOST_EARLIER_ANSWERS]
    return [e for e in said.values() if e in kept]


def _hash_read(entry: Mapping[str, Any], path: str) -> str | None:
    return next(
        (f.get("sha256") for f in entry.get("used_files") or () if f["path"] == path),
        None,
    )


def _own_scope(spec: CapabilitySpec) -> str:
    """What a capability says it covers. The standard sentence is about FEM and says nothing."""
    standard = CapabilitySpec.__dataclass_fields__["epistemic_scope"].default
    return "" if spec.epistemic_scope == standard else spec.epistemic_scope


def _check(
    ctx: HarnessContext, view: ProjectView, run: StepRun, robot: str
) -> evidence.Check:
    spec, _ = ctx.registry.get(run.step.capability)
    return evidence.Check(
        run.step.capability,
        run.step.label,
        run.step.asks,
        _state_of(run),
        answer=run.detail,
        optional=run.step.optional,
        entry=run.entry,
        result=run.result,
        scope=_own_scope(spec),
        earlier=_earlier(view, run, robot),
    )


def _facts(
    view: ProjectView, runs: Sequence[StepRun], robot: str, files: _Files
) -> list[dict[str, Any]]:
    """The robot, the part on it and its drives: what every check was made with."""
    facts = []
    for run in runs:
        text = run.detail or "not done"
        if run.step in (MOUNT, DRIVES):
            made = next(runs_of(view, run.step.capability, robot), None)
            if made is not None and run.state != "to_do":
                files.add_run(made)
                result = view.stored_result(made.get("result_sha256")) or {}
                if result.get("known_answer"):
                    text += ", which FormaMech simulated"
        facts.append(
            {
                "label": run.step.label,
                "text": text,
                "open": run.state in ("check", "out_of_date"),
                "capability": run.step.capability,
            }
        )
    return facts


# ---- the part on the robot ----------------------------------------------------------------------


def _run_that_wrote(
    ctx: HarnessContext, view: ProjectView, report: Path
) -> Mapping[str, Any] | None:
    """The run whose part check this file is, byte for byte."""
    now = hash_project_paths(ctx.workspace_root, [(ctx.relative_path(report), None)])
    for entry in view.ledger[::-1] if now else ():
        if entry.get("capability") == _PART_CHECK and is_solved_run(entry):
            for row in entry.get("generated_files") or ():
                if (row["path"], row.get("sha256")) == (
                    now[0]["path"],
                    now[0]["sha256"],
                ):
                    return entry
    return None


def _part(
    ctx: HarnessContext, view: ProjectView, model: Any, files: _Files
) -> tuple[evidence.PartEvidence, evidence.Check] | None:
    from piginot.certify.passport import render_passport_html
    from piginot.harness.domains.credibility import RefusedCheckError, passport_now
    from piginot.harness.domains.requirements import evaluate_workspace
    from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

    if not model.mounted_parts:
        return None
    folder = str(model.mounted_parts[0].workspace_dir)
    path = ctx.resolve_path(folder) / "certification_3d" / "part_check.json"
    entry = _run_that_wrote(ctx, view, path)
    result = view.stored_result(entry.get("result_sha256")) if entry else None
    table = None
    try:
        _, check, passport = passport_now(ctx, folder)
    except FileNotFoundError:
        state, answer = State.NOT_MADE, None
    except ValueError as exc:
        refused = isinstance(exc, RefusedCheckError)
        state = State.UNPROVEN if refused else State.OUT_OF_DATE
        answer = str(exc)
    else:
        table = passport["credibility_table"]
        state, answer = _part_answer(check)
        page = render_passport_html(passport).encode("utf-8")
        files.content["part/credibility_passport.html"] = page
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        files.add_file(ctx.relative_path(path), sha)
        if entry is None:
            state = State.UNPROVEN
            answer += "; no run of this project's ledger made this check"
    if entry is not None:
        files.add_run(entry)
    evaluated = evaluate_workspace(ctx, Workbench3DWorkspace(ctx.resolve_path(folder)))
    spec, _ = ctx.registry.get(_PART_CHECK)
    return (
        evidence.PartEvidence(
            folder, table, None if evaluated is None else evaluated[1]
        ),
        evidence.Check(
            _PART_CHECK,
            _PART_LABEL,
            "Does the part hold the loads of its design brief?",
            state,
            answer=answer,
            optional=False,
            entry=entry,
            result=result,
            scope=_own_scope(spec),
        ),
    )


def _part_answer(check: Mapping[str, Any]) -> tuple[State, str]:
    asked = check["requirement"]["safety_factor_target"]
    factors = [s["safety_factor"] for s in check["scenarios"]]
    least = min((f for f in factors if f is not None), default=None)
    text = (
        "not solved"
        if least is None
        else f"safety factor {least:.3g}, {asked:g} asked for"
    )
    if check["verdict"] == "PASS":
        return State.HOLDS, text
    text += "".join(f"; {r}" for r in check["reasons"])
    return (State.UNPROVEN if check["verdict"] in _NO_VERDICT else State.AGAINST), text


# ---- the capability -----------------------------------------------------------------------------


def _asked(
    ctx: HarnessContext, args: Mapping[str, Any], before: Path
) -> tuple[str, tuple[evidence.Requirement, ...]]:
    """The use and the requirements: what the call gives, else those of the last package."""
    last: Mapping[str, Any] = {}
    if before.is_file() and not {"requirements", "intended_use"} <= set(args):
        ctx.record_input(before, ArtifactKind.ROBOT_EVIDENCE)
        last = json.loads(before.read_text(encoding="utf-8"))
        body = {k: v for k, v in last.items() if k != "receipt_sha256"}
        if hashlib.sha256(canonical_json_bytes(body)).hexdigest() != last.get(
            "receipt_sha256"
        ):
            raise ValueError(
                f"{ctx.relative_path(before)} was edited, so its requirements are not taken over; "
                "give requirements and intended_use in the call"
            )
    rows = args.get("requirements")
    if rows is None:
        rows = [
            {"text": r["text"], "shown_by": r["capabilities"]}
            for r in last.get("requirements", ())
        ]
    use = str(args.get("intended_use", last.get("intended_use", ""))).strip()
    asked = tuple(
        evidence.Requirement(
            str(r["text"]).strip(), tuple(dict.fromkeys(r.get("shown_by") or ()))
        )
        for r in rows
    )
    if any(not r.text for r in asked):
        raise ValueError("a requirement needs a text")
    return use, asked


def _package(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
    import formamech

    model, path = _load_model(ctx, args)
    robot = ctx.relative_path(path)
    ctx.record_input(path, ArtifactKind.ROBOT)
    view = ctx.harness.robot_view()
    ending = KIND_INFO[ArtifactKind.ROBOT_EVIDENCE].beside_robot
    assert ending is not None
    target = ctx.resolve_path(beside_robot(robot, ending))
    use, requirements = _asked(ctx, args, target)

    files = _Files(ctx)
    files.add_file(robot, hashlib.sha256(path.read_bytes()).hexdigest())
    runs = [r for r in step_runs(view, robot) if r.step is not EVIDENCE]
    asked = [r for r in runs if r.step.capability in CHECKS]
    handed_on = [r for r in runs if r.step.capability.startswith("export.")]
    facts = _facts(
        view, [r for r in runs if r not in asked and r not in handed_on], robot, files
    )
    checks = [_check(ctx, view, r, robot) for r in asked]
    part = _part(ctx, view, model, files)
    if part is not None:
        checks.append(part[1])
    handed = [_check(ctx, view, r, robot) for r in handed_on]
    for c in (*checks, *handed):
        if c.entry is not None:
            files.add_run(c.entry)
        for e in c.earlier:
            files.add_result(e.entry)

    doc = evidence.build_evidence(
        evidence.Collected(
            robot={
                "file": robot,
                "name": model.name,
                "model_sha256": model.model_sha256,
            },
            facts=facts,
            checks=checks,
            handed_on=handed,
            part=None if part is None else part[0],
            requirements=requirements,
            intended_use=use,
            ledger_intact=ctx.harness.verify_ledger()[0],
            version=formamech.__version__,
            files=sorted(files.rows, key=lambda r: str(r["path"])),
            left_out=sorted(files.left_out, key=lambda r: str(r["path"])),
        )
    )
    page = evidence.evidence_page(doc).encode("utf-8")
    package = evidence.pack(
        {
            **files.content,
            evidence.DOCUMENT: canonical_json_bytes(doc),
            evidence.PAGE: page,
            evidence.LEDGER: files.ledger(view),
        }
    )
    written = {
        "evidence_file": (target, canonical_json_bytes(doc)),
        "page_file": (target.with_suffix(".html"), page),
        "package_file": (target.with_suffix(".zip"), package),
    }
    out = dict(doc)
    for name, (file, data) in written.items():
        file.write_bytes(data)
        out[name] = ctx.record_artifact(file)
    ctx.set_receipt(str(doc["receipt_sha256"]))
    return out


def register_evidence_capability(reg: CapabilityRegistry) -> None:
    reg.register(
        CapabilitySpec(
            name=EVIDENCE.capability,
            domain=CapabilityDomain.ROBOTICS,
            summary="One page and one ZIP with the evidence for a robot, for the person who judges its safety.",
            description=(
                "Collects what the project knows about a robot: your requirements with the checks "
                "that answer each, the state and answer of every check with the run behind it (its "
                "arguments, assumptions, what it leaves out, its ledger entry), runs that did not "
                "hold, the strength and credibility table of the mounted part, and what was made "
                "to run on the robot. What speaks against the robot and what is open comes first. "
                "Writes robots/<name>.evidence.html (a page to read and print), .evidence.json and "
                ".evidence.zip with the results, the files that the checks read and their SHA-256. "
                "Which check answers a requirement is your statement; the package names no clause "
                "of a standard. Computes nothing again. Requirements and intended use are kept for "
                "the next package."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "robot": _ROBOT_ARG,
                    "intended_use": {
                        "type": "string",
                        "maxLength": 2000,
                        "title": "What the robot is for",
                        "description": (
                            "Its task, where it works and who comes near it. Default: that of the "
                            "last package."
                        ),
                    },
                    "requirements": {
                        "type": "array",
                        "maxItems": 60,
                        "title": "Requirements",
                        "description": (
                            "What the robot has to do or must not do, such as those of your risk "
                            "assessment. Default: those of the last package."
                        ),
                        "items": {
                            "type": "object",
                            "title": "Requirement",
                            "properties": {
                                "text": {
                                    "type": "string",
                                    "minLength": 1,
                                    "maxLength": 1000,
                                    "title": "What it has to do or must not do",
                                },
                                "shown_by": {
                                    "type": "array",
                                    "title": "Checks that answer it",
                                    "items": {
                                        "type": "string",
                                        "enum": list(CHECKS),
                                        "x-labels": dict(CHECKS),
                                    },
                                    "uniqueItems": True,
                                },
                            },
                            "required": ["text"],
                            "additionalProperties": False,
                        },
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=(
                *("robotics", "evidence", "safety", "report", "requirements"),
                *("export", "audit", "ledger", "credibility", "risk-assessment"),
            ),
            epistemic_scope=evidence.SCOPE,
        ),
        _package,
    )


__all__ = ("CHECKS", "register_evidence_capability")
