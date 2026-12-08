"""Break-even gate on harness training jobs (Run #2 Feature 1)."""

from __future__ import annotations

from pathlib import Path

from piginot.harness import (
    CapabilityDomain,
    CapabilityRegistry,
    CapabilitySpec,
    CostClass,
    FormaMechAgentHarness,
)

_SCHEMA = {"type": "object", "properties": {}, "additionalProperties": False}


def _harness(tmp_path: Path) -> FormaMechAgentHarness:
    reg = CapabilityRegistry()
    for name, cost in (
        ("test.train", CostClass.TRAINING_JOB),
        ("test.solve", CostClass.SOLVER_ORACLE),
    ):
        reg.register(
            CapabilitySpec(
                name=name,
                domain=CapabilityDomain.FEM,
                summary=name,
                description=name,
                input_schema=_SCHEMA,
                cost_class=cost,
            ),
            lambda _ctx, _args: {"ran": True},
        )
    return FormaMechAgentHarness(tmp_path, registry=reg)


def _gate(queries: float, retrain_s: float = 3600.0) -> dict[str, object]:
    return {
        "costs": {
            "fem_seconds": 5.0,
            "inference_seconds": 0.01,
            "lora_adapt_seconds": 2.0,
            "retrain_seconds": retrain_s,
            "recalibration_cases": 5,
        },
        "expected_queries": queries,
        "revision": "parameter_shift",
    }


def test_training_job_refused_when_fem_is_cheaper(tmp_path: Path) -> None:
    env = _harness(tmp_path).invoke("test.train", {"reuse_gate": _gate(10)})
    assert env.ok is False
    assert env.error_code == "BREAK_EVEN_NOT_MET"
    assert "fem" in env.recovery_hint.lower()


def test_training_job_runs_when_retrain_wins(tmp_path: Path) -> None:
    env = _harness(tmp_path).invoke("test.train", {"reuse_gate": _gate(1.0e6)})
    assert env.ok is True


def test_no_gate_means_no_behaviour_change(tmp_path: Path) -> None:
    assert _harness(tmp_path).invoke("test.train", {}).ok is True


def test_non_training_capability_ignores_gate(tmp_path: Path) -> None:
    assert _harness(tmp_path).invoke("test.solve", {"reuse_gate": _gate(1)}).ok is True


def test_malformed_gate_is_rejected(tmp_path: Path) -> None:
    env = _harness(tmp_path).invoke("test.train", {"reuse_gate": {"costs": 3}})
    assert env.ok is False
