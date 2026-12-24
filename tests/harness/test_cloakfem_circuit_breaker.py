"""CloakFEM mesh-pathology, resource-ceiling & epistemic firewall tests (P2-C)."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.sparse import diags  # type: ignore[import-untyped]

from piginot.geometry import make_brick_tet4_mesh
from piginot.harness import (
    AgentResourceCircuitBreaker,
    CallResourceExhaustedError,
    CapabilityDomain,
    CapabilityRegistry,
    CapabilitySpec,
    CostClass,
    EpistemicElevationError,
    FormaMechAgentHarness,
    HarnessBudget,
    PathologicalMeshError,
    audit_mesh_2d_pathology,
    audit_mesh_3d_pathology,
    audit_sparse_matrix_conditioning,
    get_process_rss_mb,
)
from piginot.mcp_server import FormaMechMcpServer


def test_harness_budget_circuit_breaker_roundtrip_and_validation() -> None:
    b = HarnessBudget(
        max_call_wall_time_s=45.0,
        max_call_rss_mb=2048,
        max_mesh_aspect_ratio=120.0,
        min_dihedral_angle_deg=2.5,
        max_estimated_condition_number=1.0e10,
    )
    b2 = HarnessBudget.from_document(b.document())
    assert b2 == b
    assert get_process_rss_mb() >= 0.0

    with pytest.raises(ValueError, match="max_call_wall_time_s"):
        HarnessBudget(max_call_wall_time_s=0.0)
    with pytest.raises(ValueError, match="max_call_rss_mb"):
        HarnessBudget(max_call_rss_mb=16)
    with pytest.raises(ValueError, match="max_mesh_aspect_ratio"):
        HarnessBudget(max_mesh_aspect_ratio=0.5)
    with pytest.raises(ValueError, match="min_dihedral_angle_deg"):
        HarnessBudget(min_dihedral_angle_deg=70.0)
    with pytest.raises(ValueError, match="max_estimated_condition_number"):
        HarnessBudget(max_estimated_condition_number=0.1)


@pytest.mark.skipif(sys.platform == "win32", reason="there it was never the peak")
@pytest.mark.parametrize("without_proc", [False, True])
def test_memory_that_was_given_back_does_not_refuse_the_next_call(
    without_proc: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    if without_proc:  # as on macOS, which has no /proc
        read_text = Path.read_text

        def no_proc(self: Path, *args: Any, **kwargs: Any) -> str:
            if self.as_posix().startswith("/proc/"):
                raise FileNotFoundError(self)
            return read_text(self, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", no_proc)

    def needs_400_mb() -> float:
        block = np.ones(50_000_000)
        return get_process_rss_mb() + 0.0 * float(block[-1])

    before = get_process_rss_mb()
    breaker = AgentResourceCircuitBreaker(
        HarnessBudget(max_call_rss_mb=int(before) + 200)
    )
    assert breaker.execute_guarded("fem.solve_3d_solid", needs_400_mb) > before + 300
    breaker.check_arguments("fem.solve_3d_solid", {})
    assert breaker.execute_guarded("cad.generate_sample_3d", lambda: 1) == 1

    # Memory that a call keeps still counts.
    kept: list[Any] = []
    with pytest.raises(CallResourceExhaustedError, match="exceeded RSS ceiling"):
        breaker.execute_guarded(
            "fem.solve_3d_solid", lambda: kept.append(np.ones(50_000_000))
        )
    with pytest.raises(CallResourceExhaustedError, match="refused: process RSS"):
        breaker.check_arguments("fem.solve_3d_solid", {})


def test_cloakfem_sliver_and_inverted_3d_meshes_refused_under_2s() -> None:
    # Well-formed reference mesh passes cleanly
    good_mesh = make_brick_tet4_mesh(10.0, 4.0, 4.0, nx=2, ny=1, nz=1)
    good_audit = audit_mesh_3d_pathology(good_mesh.nodes, good_mesh.cells)
    assert good_audit.passed is True
    assert good_audit.min_signed_measure > 0.0
    assert good_audit.min_angle_deg > 10.0

    # Synthetic CloakFEM sliver tetrahedron: height 1e-4 on unit base -> dihedral ~0.008 deg
    sliver_nodes = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.25, 0.25, 1.0e-4],
        ],
        dtype=np.float64,
    )
    sliver_cells = np.array([[0, 1, 2, 3]], dtype=np.int64)
    t0 = time.perf_counter()
    with pytest.raises(PathologicalMeshError, match="sliver"):
        audit_mesh_3d_pathology(sliver_nodes, sliver_cells)
    assert time.perf_counter() - t0 < 2.0

    # Inverted tetrahedron (negative volume) refused immediately
    inv_cells = np.array([[0, 2, 1, 3]], dtype=np.int64)
    with pytest.raises(PathologicalMeshError, match="inverted"):
        audit_mesh_3d_pathology(sliver_nodes, inv_cells)

    # 2D sliver triangle refused
    tri_nodes = np.array([[0.0, 0.0], [10.0, 0.0], [5.0, 1.0e-4]], dtype=np.float64)
    tri_cells = np.array([[0, 1, 2]], dtype=np.int64)
    with pytest.raises(PathologicalMeshError, match="sliver"):
        audit_mesh_2d_pathology(tri_nodes, tri_cells)


def test_pre_solve_conditioning_gate_and_wall_time_circuit_breaker(
    tmp_path: Path,
) -> None:
    # Extreme diagonal contrast matrix (kappa_diag = 1e16) refused before solve
    bad_mat = diags([np.array([1.0, 1.0e16, 1.0], dtype=np.float64)], [0], format="csr")
    with pytest.raises(CallResourceExhaustedError, match="ill-conditioned"):
        audit_sparse_matrix_conditioning(bad_mat)

    good_mat = diags(
        [np.array([10.0, 20.0, 15.0], dtype=np.float64)], [0], format="csr"
    )
    ok_audit = audit_sparse_matrix_conditioning(good_mat)
    assert ok_audit.passed is True

    # Register synthetic mesh-check & slow-hang capabilities to test harness envelopes
    reg = CapabilityRegistry()
    reg.register(
        CapabilitySpec(
            name="test.sliver_solve",
            domain=CapabilityDomain.FEM,
            summary="Check pathological mesh refusal",
            description="Audits a synthetic sliver mesh before assembly.",
            input_schema={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
        ),
        lambda ctx, _args: _sliver_handler(ctx),
    )
    reg.register(
        CapabilitySpec(
            name="test.slow_hang",
            domain=CapabilityDomain.FEM,
            summary="Simulated hung solver",
            description="Sleeps past max_call_wall_time_s.",
            input_schema={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
        ),
        lambda _ctx, _args: _hang_handler(),
    )

    harness = FormaMechAgentHarness(
        tmp_path,
        registry=reg,
        budget=HarnessBudget(max_call_wall_time_s=0.25),
    )

    env_sliver = harness.invoke("test.sliver_solve", {})
    assert env_sliver.ok is False
    assert env_sliver.error_code == "PATHOLOGICAL_MESH_REFUSED"
    assert "Remesh" in env_sliver.recovery_hint

    env_timeout = harness.invoke("test.slow_hang", {})
    assert env_timeout.ok is False
    assert env_timeout.error_code == "CALL_RESOURCE_LIMIT"

    ok_ledger, errs = harness.verify_ledger()
    assert ok_ledger is True, errs


def test_epistemic_elevation_firewall_blocks_harness_and_mcp(tmp_path: Path) -> None:
    harness = FormaMechAgentHarness(tmp_path)
    # Attempt top-level ClaimLevel spoofing
    env1 = harness.invoke(
        "discover.capabilities",
        {"domain": "fem", "claim_level": "EXPERIMENTAL_VALIDATED"},
    )
    assert env1.ok is False
    assert env1.error_code == "EPISTEMIC_ELEVATION_FORBIDDEN"

    # Attempt nested bypass flag spoofing
    env2 = harness.invoke(
        "discover.capabilities",
        {"search": "solid", "extra": {"bypass_verification": True}},
    )
    assert env2.ok is False
    assert env2.error_code == "EPISTEMIC_ELEVATION_FORBIDDEN"

    ok_ledger, errs = harness.verify_ledger()
    assert ok_ledger is True, errs

    # Direct MCP server call_tool must ALSO enforce the epistemic firewall
    server = FormaMechMcpServer(tmp_path)
    with pytest.raises(EpistemicElevationError, match="forbidden epistemic override"):
        server.call_tool(
            "discover_capabilities",
            {"domain": "fem", "experimental_validation_tier": "CERTIFIED"},
        )

    # Circuit-breaker direct check
    cb = AgentResourceCircuitBreaker(HarnessBudget())
    cb.check_arguments("discover.capabilities", {"domain": "fem"})
    with pytest.raises(EpistemicElevationError):
        cb.check_arguments("fem.solve_3d_solid", {"force_verified": True})

    # Read-only verifier tools may inspect serialized Trust Receipts carrying
    # claim_level/validation_tier inside the `receipt` document payload, while
    # top-level claim_level and any override/bypass keys remain strictly blocked.
    cb.check_arguments(
        "verify_receipt",
        {
            "receipt": {
                "claim_level": "HOLDOUT_VERIFIED",
                "validation_tier": "UNVALIDATED",
            }
        },
    )
    cb.check_arguments(
        "governance.verify_receipt",
        {"receipt": {"claim_level": "NOT_VERIFIED"}},
    )
    with pytest.raises(EpistemicElevationError):
        cb.check_arguments(
            "verify_receipt",
            {"claim_level": "HOLDOUT_VERIFIED", "receipt": {}},
        )
    with pytest.raises(EpistemicElevationError):
        cb.check_arguments(
            "verify_receipt",
            {"receipt": {"bypass_verification": True}},
        )


class _DummyMesh:
    nodes = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.25, 0.25, 1.0e-5]],
        dtype=np.float64,
    )
    cells = np.array([[0, 1, 2, 3]], dtype=np.int64)


def _sliver_handler(ctx: Any) -> dict[str, Any]:
    ctx.check_mesh_3d(_DummyMesh())
    return {"solved": True}


def _hang_handler() -> dict[str, Any]:
    time.sleep(1.0)
    return {"done": True}
