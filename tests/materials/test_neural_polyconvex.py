"""Verification tests for finite-strain PolyconvexNeuralMaterial (Gates G-PANN-1..2)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from piginot import physics
from piginot.fem.backend_3d import (
    DirichletBC3D,
    FemRequest3D,
    ScikitFemBackend3D,
    TorchFemBackend3D,
    TractionBC3D,
)
from piginot.geometry import make_brick_tet4_mesh, make_brick_tet10_mesh
from piginot.materials import (
    PolyconvexNeuralConfig,
    PolyconvexNeuralMaterial,
    is_neural_model,
    is_registered_model,
    load_neural_material,
    register_neural_material,
    save_neural_material,
)
from piginot.materials.admission import admit, deformations_3d
from piginot.materials.fem_admission import check_fem


def test_pann_structural_polyconvexity_coercivity_and_zero_anchor_g_pann_1() -> None:
    cfg = PolyconvexNeuralConfig(
        hidden_dims=(12, 12),
        initial_shear_mpa=3.0,
        initial_bulk_mpa=10.0,
        initial_icnn_scale=0.15,
        seed=7,
    )
    mat = PolyconvexNeuralMaterial(cfg)

    # 1) Exact W(I) = 0 and P(I) = 0 to machine precision
    eye = torch.eye(3, dtype=torch.float64)[None]
    w_ref = float(mat.energy_density(eye).item())
    p_ref = mat.first_piola(eye)[0]
    assert abs(w_ref) <= 1.0e-14
    assert float(p_ref.abs().max().item()) <= 1.0e-14

    # 2) Non-negativity W(F) >= 0 across 10,000 random GL_+(3) deformations
    gen = torch.Generator().manual_seed(42)
    f_samples = deformations_3d(gen, 10_000, (0.25, 3.5))
    with torch.no_grad():
        w_vals = mat.energy_density(f_samples)
    assert bool(torch.isfinite(w_vals).all().item())
    assert float(w_vals.min().item()) >= -1.0e-12

    # 3) Volumetric coercivity as J -> 0+ and J -> +inf
    f_small = torch.diag(torch.tensor([0.1, 0.1, 0.1], dtype=torch.float64))[None]
    f_large = torch.diag(torch.tensor([4.0, 4.0, 4.0], dtype=torch.float64))[None]
    f_mid = torch.diag(torch.tensor([1.1, 1.0, 1.0], dtype=torch.float64))[None]
    assert float(mat.energy_density(f_small).item()) > 10.0 * float(
        mat.energy_density(f_mid).item()
    )
    assert float(mat.energy_density(f_large).item()) > 100.0 * float(
        mat.energy_density(f_mid).item()
    )

    # 4) Exact convexity of ICNN N_theta(x) via 1,000 midpoint Jensen tests
    x_a = 3.0 * torch.rand((1_000, 3), generator=gen, dtype=torch.float64)
    x_b = 3.0 * torch.rand((1_000, 3), generator=gen, dtype=torch.float64)
    with torch.no_grad():
        lhs = mat.icnn_raw(0.5 * (x_a + x_b))
        rhs = 0.5 * (mat.icnn_raw(x_a) + mat.icnn_raw(x_b))
    assert float((lhs - rhs).max().item()) <= 1.0e-12

    # 5) Analytical origin gradient matches autograd to machine precision
    w0, wz, wx, w_out, wx_out, _, _ = mat._positive_weights()
    y0_an, g0_an = mat._icnn_origin_value_and_grad(w0, wz, wx, w_out, wx_out)
    x0 = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    y0_ad = mat._icnn_eval(x0, w0, wz, wx, w_out, wx_out)
    (g0_ad,) = torch.autograd.grad(y0_ad, x0)
    assert abs(float((y0_an - y0_ad).item())) <= 1.0e-15
    assert float((g0_an - g0_ad).abs().max().item()) <= 1.0e-15


def test_pann_passes_all_8_material_admission_checks_g_pann_2() -> None:
    cfg = PolyconvexNeuralConfig(
        hidden_dims=(10, 10),
        initial_shear_mpa=3.5,
        initial_bulk_mpa=11.0,
        initial_icnn_scale=0.08,
        seed=3,
    )
    mat = PolyconvexNeuralMaterial(cfg)
    model_name = register_neural_material(mat)
    assert is_neural_model(model_name) is True
    assert is_registered_model(model_name) is True
    spec = mat.to_material_spec(name="pann-test-mat")

    # Checks 1-7: reference, objectivity, symmetry, consistency, moduli, closure, ellipticity
    rep = admit(spec, stretch_range=(0.65, 1.55), samples=250, grid=8, seed=0)
    assert rep.passed is True, rep.document()
    for name in (
        "reference",
        "objectivity",
        "symmetry",
        "consistency",
        "moduli",
        "closure",
        "ellipticity",
    ):
        assert rep.check(name).passed is True, rep.check(name).document()

    # Check 8: Optimal P2 FEM convergence on autograd manufactured solution
    fem_res = check_fem(spec)
    assert fem_res.passed is True, fem_res.document()


def test_pann_3d_dual_backend_parity_and_tamper_checked_persistence(
    tmp_path: Path,
) -> None:
    cfg = PolyconvexNeuralConfig(
        hidden_dims=(8, 8),
        initial_shear_mpa=4.0,
        initial_bulk_mpa=12.0,
        initial_icnn_scale=0.05,
        seed=11,
    )
    mat = PolyconvexNeuralMaterial(cfg)
    register_neural_material(mat)
    spec = mat.to_material_spec(name="pann-3d-parity")

    # 3D dual-backend parity (TorchFemBackend3D vs ScikitFemBackend3D):
    # exact machine-precision parity on TET4 and quadrature-consistent parity on TET10
    mesh_tet4 = make_brick_tet4_mesh(16.0, 4.0, 4.0, nx=2, ny=1, nz=1)
    req_tet4 = FemRequest3D(
        request_id="pann-3d-tet4-parity",
        mesh=mesh_tet4,
        material=spec,
        dirichlet_bcs=(
            DirichletBC3D("clamp", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0)),
        ),
        traction_bcs=(TractionBC3D("pull", ("x_max",), (0.35, -0.15, 0.0)),),
        load_steps=2,
        solver_tolerance=1.0e-10,
    )
    r4_torch = TorchFemBackend3D().solve(req_tet4)
    r4_skfem = ScikitFemBackend3D().solve(req_tet4)
    assert r4_torch.converged and r4_skfem.converged
    rel_u4 = float(
        np.linalg.norm(r4_torch.nodal_displacement - r4_skfem.nodal_displacement)
    ) / max(float(np.linalg.norm(r4_skfem.nodal_displacement)), 1.0e-12)
    assert rel_u4 < 1.0e-12

    mesh_tet10 = make_brick_tet10_mesh(16.0, 4.0, 4.0, nx=2, ny=1, nz=1)
    req_tet10 = FemRequest3D(
        request_id="pann-3d-tet10-parity",
        mesh=mesh_tet10,
        material=spec,
        dirichlet_bcs=(
            DirichletBC3D("clamp", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0)),
        ),
        traction_bcs=(TractionBC3D("pull", ("x_max",), (0.35, -0.15, 0.0)),),
        load_steps=2,
        solver_tolerance=1.0e-10,
    )
    r10_torch = TorchFemBackend3D().solve(req_tet10)
    r10_skfem = ScikitFemBackend3D().solve(req_tet10)
    assert r10_torch.converged and r10_skfem.converged
    rel_u10 = float(
        np.linalg.norm(r10_torch.nodal_displacement - r10_skfem.nodal_displacement)
    ) / max(float(np.linalg.norm(r10_skfem.nodal_displacement)), 1.0e-12)
    assert rel_u10 < 1.0e-2

    # Tamper-checked safetensors save/reload
    artifact = tmp_path / "pann.safetensors"
    meta = save_neural_material(mat, artifact)
    reloaded = load_neural_material(artifact)
    assert reloaded.content_hash == mat.content_hash == meta["content_hash"]
    assert reloaded.model_name == mat.model_name

    # Bit-identical energy, stress, tangent after reload
    f_probe = torch.tensor(
        [[[1.2, 0.1, 0.0], [0.05, 0.95, 0.02], [0.0, 0.03, 1.05]]],
        dtype=torch.float64,
    )
    assert torch.equal(mat.energy_density(f_probe), reloaded.energy_density(f_probe))
    assert torch.equal(mat.first_piola(f_probe), reloaded.first_piola(f_probe))
    assert torch.equal(
        mat.consistent_tangent(f_probe), reloaded.consistent_tangent(f_probe)
    )
    assert torch.equal(physics.first_piola(f_probe, spec), mat.first_piola(f_probe))

    # Mutating a single byte in weights triggers tamper refusal
    raw = bytearray(artifact.read_bytes())
    raw[-1] ^= 0xFF
    tampered = tmp_path / "tampered.safetensors"
    tampered.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="tamper check failed"):
        load_neural_material(tampered)
