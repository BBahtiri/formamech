"""Material self-awareness of a soft finger as a harness capability.

``control.soft_finger_self_check`` runs :func:`piginot.robotics.material_awareness.run_material_awareness`:
a soft finger grasps repeatedly behind the adaptive conformal safety filter, its material drifts
(an overload with Mullins damage, a cut or ageing), and the robot notices from its own energy
balance, re-measures itself and re-qualifies the filter. The run and the finger's latest
self-model are written to the project, so the CLI, MCP and the Workbench Robotics page read the
same files.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext

SELF_CHECK_DIR: Final = "robotics/self_awareness"
SELF_MODEL_FILE: Final = f"{SELF_CHECK_DIR}/self_model.json"

_POSITIVE = {"type": "number", "exclusiveMinimum": 0.0}
_NONNEG = {"type": "number", "minimum": 0.0}


def register_awareness_capabilities(reg: CapabilityRegistry) -> None:
    def _self_check(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.contracts.canonical import canonical_json_bytes
        from piginot.robotics.material_awareness import (
            AwarenessRunConfig,
            DriftEvent,
            DriftWatchConfig,
            SoftFingerPlant,
            run_material_awareness,
        )

        finger = dict(args.get("finger") or {})
        plant = SoftFingerPlant(**{k: float(v) for k, v in finger.items()})
        kind = str(args.get("drift", "overload"))
        default_severity = {"overload": 28.0, "cut": 0.3, "ageing": 0.4, "none": 0.0}
        default_duration = {"overload": 0.3, "cut": 0.3, "ageing": 4.0, "none": 0.3}
        drift = DriftEvent(
            kind=kind,  # type: ignore[arg-type]
            start_s=float(args.get("drift_start_s", 9.0)),
            duration_s=float(
                args.get("drift_duration_s", default_duration.get(kind, 0.3))
            ),
            severity=float(args.get("severity", default_severity.get(kind, 0.0))),
        )
        cfg = AwarenessRunConfig(
            duration_s=float(args.get("duration_s", 24.0)),
            deflection_limit_mm=float(args.get("deflection_limit_mm", 20.0)),
            grasp_deflection_mm=float(args.get("grasp_deflection_mm", 15.0)),
            grasp_period_s=float(args.get("grasp_period_s", 1.8)),
            max_force_n=float(args.get("max_force_n", 40.0)),
            alpha=float(args.get("alpha", 0.05)),
            excitation_s=float(args.get("excitation_s", 4.0)),
            max_softening=float(args.get("max_softening", 0.5)),
            min_heldout_r2=float(args.get("min_heldout_r2", 0.9)),
            seed=int(args.get("seed", 0)),
            watch=DriftWatchConfig(
                cusum_k=float(args.get("cusum_k", 1.0)),
                cusum_h=float(args.get("cusum_h", 10.0)),
            ),
        )
        doc = run_material_awareness(
            plant=plant,
            drift=drift,
            config=cfg,
            compare_unaware=bool(args.get("compare_unaware", True)),
        )
        receipt = str(doc["receipt_sha256"])
        run_path = ctx.resolve_path(f"{SELF_CHECK_DIR}/run_{receipt[:12]}.json")
        run_path.parent.mkdir(parents=True, exist_ok=True)
        run_path.write_bytes(canonical_json_bytes(doc))
        doc["run_file"] = ctx.record_artifact(run_path)
        if "aware" in doc:
            arm = doc["aware"]
            state_doc = {
                "schema": "formamech.soft-finger-state-v1",
                "state": arm["final_state"],
                "self_model": arm["final_self_model"],
                "requalifications": len(arm["requalifications"]),
                "claim_level": "NOT_VERIFIED",
                "run_file": doc["run_file"],
                "run_receipt_sha256": receipt,
            }
            model_path = ctx.resolve_path(SELF_MODEL_FILE)
            model_path.write_bytes(canonical_json_bytes(state_doc))
            doc["self_model_file"] = ctx.record_artifact(model_path)
            ctx.state_kv["last_soft_finger_self_model"] = doc["self_model_file"]
        ctx.set_receipt(receipt)
        return doc

    finger_schema = {
        "type": "object",
        "description": (
            "The simulated finger (N, mm, s, kg). The self-model knows none of these: it fits its "
            "own stiffness and damping at commissioning."
        ),
        "properties": {
            "mass_kg": _POSITIVE,
            "k1_n_per_mm": _POSITIVE,
            "k3_n_per_mm3": _NONNEG,
            "damping_n_s_per_mm": _NONNEG,
            "maxwell_k_n_per_mm": _NONNEG,
            "maxwell_tau_s": _POSITIVE,
            "mullins_r": {"type": "number", "exclusiveMinimum": 1.0},
            "mullins_m_n_mm": _POSITIVE,
            "mullins_beta": _NONNEG,
        },
        "additionalProperties": False,
    }

    reg.register(
        CapabilitySpec(
            name="control.soft_finger_self_check",
            domain=CapabilityDomain.SURROGATE,
            summary=(
                "A soft finger notices its material drifting from its own energy balance, "
                "re-measures itself and re-qualifies its safety filter."
            ),
            description=(
                "A soft finger grasps repeatedly behind the adaptive conformal safety filter. Its "
                "self-model is a passive port-Hamiltonian model fitted at commissioning. A CUSUM "
                "on the energy-balance residual dH/dt - (u y - D) watches for drift: an overload "
                "that leaves Mullins damage (severity = push in N), a cut or ageing (severity = "
                "stiffness fraction lost). On an alarm the finger is released, excited within the "
                "deflection it has already reached, re-fitted under passivity bounds and its "
                "conformal margin re-calibrated; work resumes only if that re-qualifies, and the "
                "new state is NOT_VERIFIED. compare_unaware also runs the same task with the "
                "commissioned model and the filter alone. The finger is simulated and stands in "
                "for hardware; the margin is statistical, not a formal guarantee."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "drift": {
                        "type": "string",
                        "enum": ["overload", "cut", "ageing", "none"],
                        "default": "overload",
                    },
                    "drift_start_s": {"type": "number", "minimum": 0.0},
                    "drift_duration_s": _POSITIVE,
                    "severity": _NONNEG,
                    "duration_s": {"type": "number", "minimum": 4.0, "maximum": 120.0},
                    "deflection_limit_mm": _POSITIVE,
                    "grasp_deflection_mm": _POSITIVE,
                    "grasp_period_s": {
                        "type": "number",
                        "minimum": 0.6,
                        "maximum": 20.0,
                    },
                    "max_force_n": _POSITIVE,
                    "alpha": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "maximum": 0.4,
                    },
                    "excitation_s": {"type": "number", "minimum": 1.0, "maximum": 20.0},
                    "max_softening": {"type": "number", "minimum": 0.0, "maximum": 0.9},
                    "min_heldout_r2": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                    },
                    "cusum_k": _POSITIVE,
                    "cusum_h": _POSITIVE,
                    "compare_unaware": {"type": "boolean", "default": True},
                    "seed": {"type": "integer"},
                    "finger": finger_schema,
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=(
                "robotics",
                "soft-robot",
                "self-awareness",
                "drift",
                "mullins",
                "port-hamiltonian",
                "cusum",
                "cbf",
                "conformal",
            ),
        ),
        _self_check,
    )


__all__ = ("SELF_CHECK_DIR", "SELF_MODEL_FILE", "register_awareness_capabilities")
