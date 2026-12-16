"""FMI 3.0 Co-Simulation FMU for a parametric 3D surrogate bundle.

The 2D exporter (:mod:`piginot.export.fmu_export`) references a bundle by path.
A parametric 3D bundle is small (a manifest and one weights file), so this
archive embeds it: one ``.fmu`` file carries the model, its envelope and, when a
matching qualification report exists, the claim that report granted.

Archive layout::

    modelDescription.xml            FMI 3.0 ports (design parameters in, QoIs out)
    resources/fmu_manifest.json     digests of everything embedded (RFC 8785)
    resources/runner.py             thin shim onto :class:`Parametric3DFmuInstance`
    resources/bundle/bundle.json    the hash-verified parametric 3D bundle
    resources/bundle/weights.safetensors
    resources/bundle/neural_material.safetensors   (only for neural materials)
    resources/qualification.json    (only when a matching, passing report is given)
    resources/discretization_check.json   (only when a matching mesh-size check exists)
    resources/red_team.json         (only when a matching red-team search exists)

Every step runs the ``fast`` serving mode, the only one cheap enough for
co-simulation, and reports whether the design point lies inside the envelope the
surrogate was trained on. Outside it the step is refused: the numeric ports read
zero and ``in_envelope`` and ``admissible`` read false. A step never invents a
number for a design it cannot vouch for. Inside a red-team fence (a region where
exact FEM showed the surrogate wrong) the step still answers, but its claim reads
``NOT_VERIFIED`` and its reason names the counterexample.

Scope: numerical agreement with the discrete FEM model on the qualification
holdout, never experimental validation. The FMU needs Python and FormaMech at
run time (the runner is Python, as in the 2D exporter); it is not a native
binary FMU.
"""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
import uuid
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from piginot.contracts import canonical_json_bytes
from piginot.export.fmu_export import (
    FMI_VERSION,
    FmuExportResult,
    _safe_identifier,
)

FMU_3D_MANIFEST_SCHEMA: Final = "formamech.fmi3-parametric-3d-fmu-manifest-v1"
_BUNDLE_FILES: Final = ("bundle.json", "weights.safetensors")
_OPTIONAL_BUNDLE_FILES: Final = ("neural_material.safetensors",)

# (port name, description) of the numeric outputs, in modelDescription order.
_QOI_PORTS: Final = (
    ("max_displacement_mm", "Maximum displacement magnitude in mm."),
    ("peak_von_mises_mpa", "Peak von Mises stress in MPa."),
    ("compliance_n_mm", "Compliance (strain energy proxy) in N*mm."),
    ("volume_mm3", "Volume of the queried solid in mm^3."),
    ("min_det_f", "Minimum deformation gradient determinant (must stay above 0)."),
)

_RUNNER_SOURCE: Final = '''"""FMI 3.0 Co-Simulation runner for a FormaMech parametric 3D surrogate FMU.

The bundle is embedded in ``resources/bundle``; the class below verifies its
SHA-256 digests against ``fmu_manifest.json`` before serving a single step.
"""

from piginot.export.fmu_export_3d import Parametric3DFmuInstance

__all__ = ("Parametric3DFmuInstance",)
'''


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True, slots=True)
class Fmu3DStepResult:
    """One co-simulation step of the 3D surrogate."""

    current_time: float
    step_size: float
    in_envelope: bool
    admissible: bool
    max_displacement_mm: float
    peak_von_mises_mpa: float
    compliance_n_mm: float
    volume_mm3: float
    min_det_f: float
    bundle_hash: str
    claim_level: str
    serving_path: str
    reason: str
    receipt_sha256: str

    def document(self) -> dict[str, Any]:
        return {
            "current_time": self.current_time,
            "step_size": self.step_size,
            "in_envelope": self.in_envelope,
            "admissible": self.admissible,
            "max_displacement_mm": self.max_displacement_mm,
            "peak_von_mises_mpa": self.peak_von_mises_mpa,
            "compliance_n_mm": self.compliance_n_mm,
            "volume_mm3": self.volume_mm3,
            "min_det_f": self.min_det_f,
            "bundle_hash": self.bundle_hash,
            "claim_level": self.claim_level,
            "serving_path": self.serving_path,
            "reason": self.reason,
            "receipt_sha256": self.receipt_sha256,
        }


def _load_qualification(
    explicit: Path | None, *, bundle_dir: Path, bundle_hash: str
) -> tuple[dict[str, Any] | None, str]:
    """The qualification report that applies to this bundle, and the claim it grants.

    An explicitly named report must belong to the bundle (a mismatch is an error,
    not a silent downgrade). Without one, the ``qualification.json`` sidecar
    written by ``surrogate.qualify_parametric_3d`` is used when it matches.
    """
    from piginot.training.parametric_3d_bundle_info import (
        read_qualification,
        verified_claim_level,
    )
    from piginot.training.parametric_3d_engine import (
        PARAMETRIC_3D_QUALIFICATION_SCHEMA,
    )

    if explicit is None:
        doc, _ = read_qualification(bundle_dir, bundle_hash=bundle_hash)
        return doc, verified_claim_level(doc)
    doc = json.loads(explicit.read_text(encoding="utf-8"))
    if doc.get("schema") != PARAMETRIC_3D_QUALIFICATION_SCHEMA:
        raise ValueError(f"not a parametric 3D qualification report: {explicit}")
    if doc.get("bundle_hash") != bundle_hash:
        raise ValueError(
            "qualification report belongs to a different bundle "
            f"(report {str(doc.get('bundle_hash'))[:12]}, bundle {bundle_hash[:12]})"
        )
    return doc, verified_claim_level(doc)


def _build_model_description(
    *,
    model_name: str,
    model_identifier: str,
    token: str,
    parameters: tuple[tuple[str, float, float, float, str], ...],
    bundle_hash: str,
    claim_level: str,
) -> tuple[bytes, tuple[str, ...], tuple[str, ...]]:
    root = ET.Element(
        "fmiModelDescription",
        {
            "fmiVersion": FMI_VERSION,
            "modelName": model_name,
            "instantiationToken": token,
            "description": (
                "FormaMech parametric 3D surrogate Co-Simulation FMU with an "
                "executable envelope guard and an admissibility port."
            ),
            "generationTool": "FormaMech",
            "variableNamingConvention": "structured",
        },
    )
    ET.SubElement(
        root,
        "CoSimulation",
        {
            "modelIdentifier": model_identifier,
            "canHandleVariableCommunicationStepSize": "true",
            "providesIntermediateUpdate": "false",
        },
    )
    mv = ET.SubElement(root, "ModelVariables")
    inputs: list[str] = []
    outputs: list[str] = []
    vr = 1
    ET.SubElement(
        mv,
        "Float64",
        {
            "name": "time",
            "valueReference": str(vr),
            "causality": "independent",
            "variability": "continuous",
            "description": "Simulation time (s)",
        },
    )
    vr += 1
    for name, lower, upper, initial, unit in parameters:
        ET.SubElement(
            mv,
            "Float64",
            {
                "name": name,
                "valueReference": str(vr),
                "causality": "input",
                "variability": "continuous",
                "start": f"{initial:.12g}",
                "min": f"{lower:.12g}",
                "max": f"{upper:.12g}",
                "description": f"Design parameter ({unit}), bounded by the training envelope",
            },
        )
        inputs.append(name)
        vr += 1
    first_output = vr
    for flag, text in (
        (
            "in_envelope",
            "True iff the design lies inside the trained envelope and passes the OOD gate.",
        ),
        ("admissible", "True iff in the envelope and every element keeps det F > 0."),
    ):
        ET.SubElement(
            mv,
            "Boolean",
            {
                "name": flag,
                "valueReference": str(vr),
                "causality": "output",
                "variability": "discrete",
                "description": text,
            },
        )
        outputs.append(flag)
        vr += 1
    for port, text in _QOI_PORTS:
        ET.SubElement(
            mv,
            "Float64",
            {
                "name": port,
                "valueReference": str(vr),
                "causality": "output",
                "variability": "continuous",
                "description": text,
            },
        )
        outputs.append(port)
        vr += 1
    for port, value, text in (
        (
            "bundle_hash",
            bundle_hash,
            "Content hash of the embedded parametric 3D bundle.",
        ),
        (
            "claim_level",
            claim_level,
            "Claim granted by the matching qualification report.",
        ),
    ):
        ET.SubElement(
            mv,
            "String",
            {
                "name": port,
                "valueReference": str(vr),
                "causality": "output",
                "variability": "constant",
                "description": text,
            },
        ).append(ET.Element("Start", {"value": value}))
        outputs.append(port)
        vr += 1
    structure = ET.SubElement(root, "ModelStructure")
    for out_vr in range(first_output, vr):
        ET.SubElement(structure, "Output", {"valueReference": str(out_vr)})
    ET.indent(root, space="  ")
    xml = ET.tostring(root, encoding="utf-8", xml_declaration=True) + b"\n"
    return xml, tuple(inputs), tuple(outputs)


def export_parametric_3d_to_fmu(
    bundle_dir: Path | str,
    output_path: Path | str,
    *,
    model_name: str | None = None,
    qualification_path: Path | str | None = None,
) -> FmuExportResult:
    """Package a parametric 3D bundle (and its qualification, if any) as an FMU.

    The bundle is loaded first, so a bundle whose manifest or weights were
    altered is refused before anything is written.
    """
    from piginot.training.parametric_3d_engine import load_parametric_3d_bundle

    root = Path(bundle_dir).resolve()
    bundle = load_parametric_3d_bundle(root)  # verifies the SHA-256 digests
    raw = json.loads((root / "bundle.json").read_text(encoding="utf-8"))
    manifest_sha = str(raw["manifest_sha256"])
    bundle_hash = bundle.bundle_hash
    qualification, claim = _load_qualification(
        None if qualification_path is None else Path(qualification_path),
        bundle_dir=root,
        bundle_hash=bundle_hash,
    )

    resolved_name = model_name or f"FormaMech_{bundle.spec.name}"
    model_id = _safe_identifier(resolved_name)
    token = f"{{{uuid.uuid5(uuid.NAMESPACE_URL, manifest_sha)}}}"
    parameters = tuple(
        (p.name, float(p.lower), float(p.upper), float(p.initial), str(p.unit))
        for p in bundle.spec.parameters
    )
    xml, inputs, outputs = _build_model_description(
        model_name=resolved_name,
        model_identifier=model_id,
        token=token,
        parameters=parameters,
        bundle_hash=bundle_hash,
        claim_level=claim,
    )

    embedded: dict[str, bytes] = {}
    for name in _BUNDLE_FILES:
        embedded[name] = (root / name).read_bytes()
    for name in _OPTIONAL_BUNDLE_FILES:
        if (root / name).is_file():
            embedded[name] = (root / name).read_bytes()

    manifest_doc: dict[str, Any] = {
        "schema": FMU_3D_MANIFEST_SCHEMA,
        "fmi_version": FMI_VERSION,
        "model_name": resolved_name,
        "model_identifier": model_id,
        "instantiation_token": token,
        "bundle_name": bundle.spec.name,
        "bundle_hash": bundle_hash,
        "bundle_manifest_sha256": manifest_sha,
        "claim_level": claim,
        "qualified": qualification is not None and claim != "NOT_VERIFIED",
        "embedded_sha256": {
            name: _sha256(data) for name, data in sorted(embedded.items())
        },
        "parameter_bounds": {
            name: {"min": lo, "max": hi, "initial": init, "unit": unit}
            for name, lo, hi, init, unit in parameters
        },
        "serving_mode": "fast",
        "epistemic_scope": {
            "experimental_validation": False,
            "numerical_agreement_with_discrete_fem": claim != "NOT_VERIFIED",
            "envelope_guard": True,
        },
    }
    if qualification is not None:
        manifest_doc["qualification_sha256"] = _sha256(
            canonical_json_bytes(qualification)
        )
        manifest_doc["qualification_summary"] = {
            key: qualification.get(key)
            for key in (
                "passed",
                "granted_claim_level",
                "holdout_count",
                "mean_displacement_rel_l2",
                "mean_error_limit",
                "ood_refusal_rate",
            )
        }

    from piginot.training.parametric_3d_bundle_info import (
        discretization_summary,
        read_discretization_check,
    )

    discretization, _ = read_discretization_check(root, bundle_hash=bundle_hash)
    if discretization is not None:
        manifest_doc["discretization_check_sha256"] = _sha256(
            canonical_json_bytes(discretization)
        )
        manifest_doc["discretization_summary"] = discretization_summary(discretization)

    from piginot.training.parametric_3d_bundle_info import (
        read_red_team,
        red_team_summary,
    )

    red_team, _ = read_red_team(root, bundle_hash=bundle_hash)
    if red_team is not None:
        manifest_doc["red_team_sha256"] = _sha256(canonical_json_bytes(red_team))
        manifest_doc["red_team_summary"] = red_team_summary(red_team)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("modelDescription.xml", xml)
        zf.writestr(
            "resources/fmu_manifest.json", canonical_json_bytes(manifest_doc) + b"\n"
        )
        zf.writestr("resources/runner.py", _RUNNER_SOURCE.encode("utf-8"))
        for name, data in sorted(embedded.items()):
            zf.writestr(f"resources/bundle/{name}", data)
        if qualification is not None:
            zf.writestr(
                "resources/qualification.json",
                canonical_json_bytes(qualification) + b"\n",
            )
        if discretization is not None:
            zf.writestr(
                "resources/discretization_check.json",
                canonical_json_bytes(discretization) + b"\n",
            )
        if red_team is not None:
            zf.writestr(
                "resources/red_team.json", canonical_json_bytes(red_team) + b"\n"
            )
    return FmuExportResult(
        fmu_path=out,
        model_identifier=model_id,
        instantiation_token=token,
        bundle_manifest_sha256=manifest_sha,
        fmu_sha256=_sha256(out.read_bytes()),
        input_variables=inputs,
        output_variables=outputs,
        includes_onnx=False,
    )


class Parametric3DFmuInstance:
    """FMI 3.0 Co-Simulation lifecycle over the bundle embedded in an FMU."""

    def __init__(self, fmu_path: Path | str) -> None:
        self.fmu_path = Path(fmu_path)
        with zipfile.ZipFile(self.fmu_path) as zf:
            xml_root = ET.fromstring(zf.read("modelDescription.xml"))
            if xml_root.attrib.get("fmiVersion") != FMI_VERSION:
                raise ValueError(
                    f"expected FMI {FMI_VERSION}, got {xml_root.attrib.get('fmiVersion')!r}"
                )
            self.manifest: dict[str, Any] = json.loads(
                zf.read("resources/fmu_manifest.json")
            )
            if self.manifest.get("schema") != FMU_3D_MANIFEST_SCHEMA:
                raise ValueError("not a FormaMech parametric 3D FMU")
            if (
                xml_root.attrib.get("instantiationToken")
                != self.manifest["instantiation_token"]
            ):
                raise ValueError(
                    "modelDescription.xml instantiationToken does not match fmu_manifest.json"
                )
            self._payload: dict[str, bytes] = {}
            for name, digest in self.manifest["embedded_sha256"].items():
                data = zf.read(f"resources/bundle/{name}")
                if _sha256(data) != digest:
                    raise ValueError(
                        f"embedded {name} does not match its recorded SHA-256"
                    )
                self._payload[name] = data
            # Fences of a red-team search, verified against the manifest like the
            # bundle itself; a design inside one is served as NOT_VERIFIED.
            self._red_team: dict[str, Any] | None = None
            rt_digest = self.manifest.get("red_team_sha256")
            if rt_digest is not None:
                rt_bytes = zf.read("resources/red_team.json")
                rt_doc = json.loads(rt_bytes)
                if _sha256(canonical_json_bytes(rt_doc)) != rt_digest:
                    raise ValueError(
                        "embedded red_team.json does not match its recorded SHA-256"
                    )
                self._red_team = rt_doc
        bounds = self.manifest["parameter_bounds"]
        self._inputs: dict[str, float] = {
            k: float(v["initial"]) for k, v in bounds.items()
        }
        self._bundle: Any | None = None
        self._tmp: tempfile.TemporaryDirectory[str] | None = None
        self._state = "INSTANTIATED"
        self._last_time: float | None = None
        self._outputs: dict[str, Any] = {}

    @property
    def state(self) -> str:
        return self._state

    def enter_initialization_mode(self) -> None:
        if self._state != "INSTANTIATED":
            raise ValueError(
                f"enter_initialization_mode requires INSTANTIATED, got {self._state}"
            )
        self._state = "INITIALIZATION_MODE"

    def exit_initialization_mode(self) -> None:
        if self._state != "INITIALIZATION_MODE":
            raise ValueError(
                f"exit_initialization_mode requires INITIALIZATION_MODE, got {self._state}"
            )
        from piginot.training.parametric_3d_engine import load_parametric_3d_bundle

        self._tmp = tempfile.TemporaryDirectory(prefix="formamech-fmu3d-")
        for name, data in self._payload.items():
            (Path(self._tmp.name) / name).write_bytes(data)
        bundle = load_parametric_3d_bundle(self._tmp.name)
        if bundle.bundle_hash != self.manifest["bundle_hash"]:
            raise ValueError("embedded bundle hash does not match the FMU manifest")
        self._bundle = bundle
        self._state = "STEP_MODE"

    def set_float64(self, name: str, value: float) -> None:
        if self._state == "TERMINATED":
            raise ValueError("cannot set_float64 after the instance is TERMINATED")
        if name not in self._inputs:
            raise KeyError(
                f"unknown FMU input variable {name!r}; expected one of {sorted(self._inputs)}"
            )
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"input {name!r} must be finite, got {value!r}")
        self._inputs[name] = number

    def do_step(self, current_time: float, step_size: float) -> dict[str, Any]:
        if self._state != "STEP_MODE":
            raise ValueError(f"do_step requires STEP_MODE, got {self._state}")
        now, dt = float(current_time), float(step_size)
        if not math.isfinite(now) or not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("current_time must be finite and step_size must be > 0")
        if self._last_time is not None and now < self._last_time - 1.0e-12:
            raise ValueError(
                f"non-monotonic co-simulation time {now} < previous {self._last_time}"
            )
        from piginot.training.parametric_3d_engine import predict_parametric_3d

        bundle = self._bundle
        if bundle is None:
            raise RuntimeError(
                "bundle not loaded; exit_initialization_mode was bypassed"
            )
        bounds = self.manifest["parameter_bounds"]
        outside = sorted(
            k
            for k, v in self._inputs.items()
            if not (float(bounds[k]["min"]) <= v <= float(bounds[k]["max"]))
        )
        self._last_time = now + dt
        bundle_hash = str(self.manifest["bundle_hash"])
        claim = str(self.manifest["claim_level"])
        if outside:
            # Fail closed before spending a prediction on a design the bundle
            # was never trained for.
            step = Fmu3DStepResult(
                current_time=now,
                step_size=dt,
                in_envelope=False,
                admissible=False,
                max_displacement_mm=0.0,
                peak_von_mises_mpa=0.0,
                compliance_n_mm=0.0,
                volume_mm3=0.0,
                min_det_f=0.0,
                bundle_hash=bundle_hash,
                claim_level=claim,
                serving_path="refused",
                reason="outside the training envelope: " + ", ".join(outside),
                receipt_sha256="",
            )
            self._outputs = step.document()
            return dict(self._outputs)

        report = predict_parametric_3d(bundle, dict(self._inputs), mode="fast")
        accepted = bool(report.accepted)
        min_det = (
            report.min_det_f if (accepted and report.min_det_f is not None) else 0.0
        )

        def number(value: float | None) -> float:
            return float(value) if (accepted and value is not None) else 0.0

        from piginot.training.parametric_3d_red_team import fence_containing

        fence = fence_containing(self._red_team, dict(self._inputs))
        reason = "accepted" if accepted else str(report.reason)
        if fence is not None and accepted:
            claim = "NOT_VERIFIED"
            reason = (
                "accepted, inside red-team fence of counterexample "
                f"{fence['counterexample_id']} (exact FEM showed the surrogate wrong "
                "near this design)"
            )

        step = Fmu3DStepResult(
            current_time=now,
            step_size=dt,
            in_envelope=accepted,
            admissible=bool(accepted and min_det > 0.0),
            max_displacement_mm=number(report.max_displacement_mm),
            peak_von_mises_mpa=number(report.peak_von_mises_mpa),
            compliance_n_mm=number(report.compliance_n_mm),
            volume_mm3=number(report.volume_mm3),
            min_det_f=float(min_det),
            bundle_hash=bundle_hash,
            claim_level=claim,
            serving_path=str(report.serving_path),
            reason=reason,
            receipt_sha256=str(report.trust_receipt_sha256 or ""),
        )
        self._outputs = step.document()
        return dict(self._outputs)

    def get_outputs(self) -> dict[str, Any]:
        if self._state == "INSTANTIATED":
            raise ValueError("get_outputs is not valid before initialization")
        return dict(self._outputs)

    def terminate(self) -> None:
        if self._state == "TERMINATED":
            raise ValueError("FMU instance is already TERMINATED")
        self._bundle = None
        if self._tmp is not None:
            self._tmp.cleanup()
            self._tmp = None
        self._state = "TERMINATED"


def evaluate_parametric_3d_fmu_step(
    fmu_path: Path | str,
    inputs: Mapping[str, float],
    *,
    current_time: float = 0.0,
    step_size: float = 0.01,
) -> Fmu3DStepResult:
    """Run one step of an exported 3D FMU, as a co-simulation master would."""
    instance = Parametric3DFmuInstance(fmu_path)
    try:
        instance.enter_initialization_mode()
        instance.exit_initialization_mode()
        for name, value in inputs.items():
            instance.set_float64(name, value)
        out = instance.do_step(current_time, step_size)
    finally:
        if instance.state != "TERMINATED":
            instance.terminate()
    return Fmu3DStepResult(**out)


__all__ = (
    "FMU_3D_MANIFEST_SCHEMA",
    "Fmu3DStepResult",
    "Parametric3DFmuInstance",
    "evaluate_parametric_3d_fmu_step",
    "export_parametric_3d_to_fmu",
)
