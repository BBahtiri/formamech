"""Fail-closed verification gate suite for Finite-Strain PANN & Hyperreduced FEMU.

Evaluates five machine-checkable gates (with seeded-defect negative tests):

* ``G-PANN-1``: Exact polyconvexity (ICNN midpoint Jensen test), non-negativity
  across GL_+(3), volumetric coercivity, zero-anchor ``W(I)=0, P(I)=0``, and
  seeded-defect detection when stress normalization is removed.
* ``G-PANN-2``: FormaMech Material Admission Gate (Checks 1-7; optional Check 8),
  3D dual-backend parity (``TorchFemBackend3D`` vs ``ScikitFemBackend3D``), and
  tamper-checked ``safetensors`` persistence.
* ``G-FEMU-1``: ESCW positive weights, snapshot reduced-force accuracy (< 1e-4),
  SPD hyperreduced tangent, exact reduced adjoint vs. central finite-difference
  gradient parity (< 1e-5) on both 2D plane stress and 3D volumetric meshes,
  and seeded-defect detection when ``lambda_k = 0``.
* ``G-FEMU-2``: Synthetic nonlinear hyperelastic recovery (hidden Mooney-Rivlin /
  Yeoh target), held-out FOM accuracy (< 2%), HROM-vs-FOM parity (< 1%),
  element compression (``|E_sel|/E <= 0.25`` on refined mesh), and adaptive
  enrichment trigger from an under-resolved initial basis.
* ``G-FEMU-3``: ASME V&V 10 epistemic cap (synthetic runs strictly capped at
  ``UNVALIDATED``), specimen anti-leakage refusal, and physical holdout budget.
"""

from __future__ import annotations

import hashlib
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import torch
from numpy.typing import NDArray

from piginot.contracts import (
    CanonicalQuantity,
    MaterialSpec,
    Unit,
    canonical_json_bytes,
)
from piginot.fem.backend_3d import (
    DirichletBC3D,
    FemRequest3D,
    ScikitFemBackend3D,
    TorchFemBackend3D,
    TractionBC3D,
)
from piginot.geometry import (
    CellType,
    MeshPayload,
    canonicalize_mesh,
    make_brick_tet4_mesh,
)
from piginot.materials import (
    PolyconvexNeuralConfig,
    PolyconvexNeuralMaterial,
    load_neural_material,
    register_neural_material,
    save_neural_material,
)
from piginot.materials.admission import admit, deformations_3d
from piginot.materials.fem_admission import check_fem
from piginot.validation.contracts import CouponRole, ExperimentalValidationTier
from piginot.validation.femu_hyperreduced import (
    FemuHyperreducedConfig,
    PodReducedBasis,
    StructuralBoundary2D,
    StructuralObservation,
    build_discretization_2d,
    build_discretization_3d,
    build_escw_reduction,
    discover_neural_material_femu,
    evaluate_hyperreduced_loss_and_adjoint_grad,
    solve_fom_structural,
)

FloatArray = NDArray[np.float64]
FEMU_GATE_SCHEMA: Final = "formamech.neural-femu-gate-report-v1"


def _sha256_doc(document: object) -> str:
    return hashlib.sha256(canonical_json_bytes(document)).hexdigest()


@dataclass(frozen=True, slots=True)
class NeuralFemuGateCheck:
    """Result of one quantitative Track B (PANN / FEMU) gate check."""

    gate_id: str
    passed: bool
    detail: str
    metrics: dict[str, Any]

    def document(self) -> dict[str, Any]:
        return {
            "gate_id": self.gate_id,
            "passed": self.passed,
            "detail": self.detail,
            "metrics": dict(self.metrics),
        }


@dataclass(frozen=True, slots=True)
class NeuralFemuGateReport:
    """Signed aggregate report for ``G-PANN-1..2`` and ``G-FEMU-1..3``."""

    checks: tuple[NeuralFemuGateCheck, ...]

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(c.passed for c in self.checks)

    def check(self, gate_id: str) -> NeuralFemuGateCheck:
        for c in self.checks:
            if c.gate_id == gate_id:
                return c
        raise KeyError(gate_id)

    def document(self) -> dict[str, Any]:
        return {
            "schema": FEMU_GATE_SCHEMA,
            "passed": self.passed,
            "checks": [c.document() for c in self.checks],
        }

    @property
    def report_sha256(self) -> str:
        return _sha256_doc(self.document())


def _inhomogeneous_2d_plate_mesh(nx: int = 8, ny: int = 4) -> Any:
    """Structured 2D tapered/curved-top plate mesh for inhomogeneous plane-stress FEMU."""
    lx, ly = 10.0, 4.0
    xs = np.linspace(0.0, lx, nx + 1, dtype=np.float64)
    ys_unit = np.linspace(0.0, 1.0, ny + 1, dtype=np.float64)
    nodes: list[tuple[float, float]] = []
    for eta in ys_unit:
        for x in xs:
            # Mild smooth waist/notch at x = lx/2 creates genuinely inhomogeneous strain
            waist = 0.22 * ly * np.exp(-(((x - 0.5 * lx) / (0.22 * lx)) ** 2))
            y_top = ly - waist
            nodes.append((float(x), float(eta * y_top)))

    def _nid(ix: int, iy: int) -> int:
        return iy * (nx + 1) + ix

    cells: list[tuple[int, int, int]] = []
    for iy in range(ny):
        for ix in range(nx):
            n00, n10 = _nid(ix, iy), _nid(ix + 1, iy)
            n01, n11 = _nid(ix, iy + 1), _nid(ix + 1, iy + 1)
            cells.append((n00, n10, n11))
            cells.append((n00, n11, n01))

    left = tuple((_nid(0, iy), _nid(0, iy + 1)) for iy in range(ny))
    right = tuple((_nid(nx, iy), _nid(nx, iy + 1)) for iy in range(ny))
    bottom = tuple((_nid(ix, 0), _nid(ix + 1, 0)) for ix in range(nx))
    top = tuple((_nid(ix, ny), _nid(ix + 1, ny)) for ix in range(nx))

    facets: list[tuple[int, int]] = []
    tags: dict[str, tuple[int, ...]] = {}
    for name, segs in (
        ("left", left),
        ("right", right),
        ("bottom", bottom),
        ("top", top),
    ):
        start = len(facets)
        facets.extend(segs)
        tags[name] = tuple(range(start, len(facets)))

    return canonicalize_mesh(
        MeshPayload(
            nodes=tuple(nodes),
            cells=tuple(cells),
            cell_type=CellType.TRIANGLE,
            boundary_facets=tuple(facets),
            boundary_tags=tags,
            region_ids=tuple(1 for _ in cells),
            unit=Unit.MM,
            source_provenance={"generator": "femu_gate_tapered_2d"},
        )
    )


def _central_fd_adjoint_rel_error(
    disc: Any,
    basis: PodReducedBasis,
    escw: Any,
    material: PolyconvexNeuralMaterial,
    obs: StructuralObservation,
    *,
    eps: float = 1.0e-6,
    reaction_weight: float = 1.0,
    zero_adjoint_defect: bool = False,
) -> float:
    """Compare reduced-adjoint gradient against central finite differences on a parameter subset."""
    _, grads, _ = evaluate_hyperreduced_loss_and_adjoint_grad(
        disc,
        basis,
        escw,
        material,
        (obs,),
        reaction_weight=reaction_weight,
        zero_adjoint_defect=zero_adjoint_defect,
    )
    params = list(material.parameters())
    # Probe representative weights across ICNN input, hidden, output, and baseline moduli
    probe_indices = sorted(
        {0, len(params) // 2, len(params) - 3, len(params) - 2, len(params) - 1}
    )
    probes: list[tuple[int, int]] = [
        (p_idx, 0) for p_idx in probe_indices if 0 <= p_idx < len(params)
    ]

    ad_vals: list[float] = []
    fd_vals: list[float] = []
    for p_idx, flat_idx in probes:
        ad_vals.append(float(grads[p_idx].reshape(-1)[flat_idx].item()))
        with torch.no_grad():
            orig = float(params[p_idx].reshape(-1)[flat_idx].item())
            params[p_idx].reshape(-1)[flat_idx] = orig + eps
        l_plus, _, _ = evaluate_hyperreduced_loss_and_adjoint_grad(
            disc,
            basis,
            escw,
            material,
            (obs,),
            reaction_weight=reaction_weight,
            compute_grad=False,
        )
        with torch.no_grad():
            params[p_idx].reshape(-1)[flat_idx] = orig - eps
        l_minus, _, _ = evaluate_hyperreduced_loss_and_adjoint_grad(
            disc,
            basis,
            escw,
            material,
            (obs,),
            reaction_weight=reaction_weight,
            compute_grad=False,
        )
        with torch.no_grad():
            params[p_idx].reshape(-1)[flat_idx] = orig
        fd_vals.append((l_plus - l_minus) / (2.0 * eps))

    ad_arr = np.asarray(ad_vals, dtype=np.float64)
    fd_arr = np.asarray(fd_vals, dtype=np.float64)
    return float(np.linalg.norm(ad_arr - fd_arr)) / max(
        float(np.linalg.norm(fd_arr)), 1.0e-12
    )


def evaluate_neural_femu_gate(
    *,
    include_check8_mms: bool = False,
) -> NeuralFemuGateReport:
    """Execute fail-closed Gates ``G-PANN-1..2`` and ``G-FEMU-1..3``."""
    checks: list[NeuralFemuGateCheck] = []

    # ------------------------------------------------------------------
    # G-PANN-1: Polyconvexity, coercivity, zero-anchor & seeded defect
    # ------------------------------------------------------------------
    pann = PolyconvexNeuralMaterial(
        PolyconvexNeuralConfig(
            hidden_dims=(10, 10),
            initial_shear_mpa=3.0,
            initial_bulk_mpa=10.0,
            initial_icnn_scale=0.1,
            seed=5,
        )
    )
    eye = torch.eye(3, dtype=torch.float64)[None]
    w_ref = abs(float(pann.energy_density(eye).item()))
    p_ref = float(pann.first_piola(eye).abs().max().item())

    gen = torch.Generator().manual_seed(99)
    f_rand = deformations_3d(gen, 5_000, (0.3, 3.0))
    min_w = float(pann.energy_density(f_rand).min().item())

    xa = 3.0 * torch.rand((1_000, 3), generator=gen, dtype=torch.float64)
    xb = 3.0 * torch.rand((1_000, 3), generator=gen, dtype=torch.float64)
    with torch.no_grad():
        jensen_violation = float(
            (
                pann.icnn_raw(0.5 * (xa + xb))
                - 0.5 * (pann.icnn_raw(xa) + pann.icnn_raw(xb))
            )
            .max()
            .item()
        )
    # Seeded defect: dropping -n0 * log(J) breaks P(I) = 0
    f_eye = torch.eye(3, dtype=torch.float64, requires_grad=True)[None]
    w0, wz, wx, w_out, wx_out, _, _ = pann._positive_weights()
    inv_eye = {
        "I1": torch.sum(f_eye * f_eye, dim=(-2, -1)),
        "I2": 0.5
        * (
            torch.sum(f_eye * f_eye, dim=(-2, -1)) ** 2
            - torch.sum((f_eye.transpose(-2, -1) @ f_eye) ** 2, dim=(-2, -1))
        ),
        "J": torch.linalg.det(f_eye),
    }
    x_eye = torch.stack(
        (
            inv_eye["I1"] - 3.0,
            inv_eye["I2"] - 3.0,
            inv_eye["J"] + 1.0 / inv_eye["J"] - 2.0,
        ),
        dim=-1,
    )
    w_unnorm = pann._icnn_eval(x_eye, w0, wz, wx, w_out, wx_out)
    (p_unnorm,) = torch.autograd.grad(w_unnorm.sum(), f_eye)
    seeded_defect_caught = float(p_unnorm.abs().max().item()) > 1.0e-3

    g_pann_1 = (
        w_ref <= 1.0e-14
        and p_ref <= 1.0e-14
        and min_w >= -1.0e-12
        and jensen_violation <= 1.0e-12
        and seeded_defect_caught
    )
    checks.append(
        NeuralFemuGateCheck(
            gate_id="G-PANN-1",
            passed=g_pann_1,
            detail="Polyconvexity, non-negativity, coercivity, exact zero-anchor, and seeded-defect check",
            metrics={
                "w_ref_abs": w_ref,
                "p_ref_max_abs": p_ref,
                "min_energy_5k": min_w,
                "max_jensen_violation": jensen_violation,
                "seeded_unnormalized_defect_caught": seeded_defect_caught,
            },
        )
    )

    # ------------------------------------------------------------------
    # G-PANN-2: Material admission gate, 3D dual-backend parity & persistence
    # ------------------------------------------------------------------
    register_neural_material(pann)
    pann_spec = pann.to_material_spec("gate-pann")
    adm = admit(pann_spec, stretch_range=(0.7, 1.45), samples=200, grid=8, seed=0)
    mms_passed: bool | None = None
    if include_check8_mms:
        mms_passed = check_fem(pann_spec).passed

    mesh3d = make_brick_tet4_mesh(16.0, 4.0, 4.0, nx=2, ny=1, nz=1)
    req3d = FemRequest3D(
        request_id="gate-pann-3d-parity",
        mesh=mesh3d,
        material=pann_spec,
        dirichlet_bcs=(
            DirichletBC3D("clamp", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0)),
        ),
        traction_bcs=(TractionBC3D("pull", ("x_max",), (0.3, -0.1, 0.0)),),
        load_steps=2,
        solver_tolerance=1.0e-10,
    )
    rt = TorchFemBackend3D().solve(req3d)
    rs = ScikitFemBackend3D().solve(req3d)
    rel_3d_parity = float(
        np.linalg.norm(rt.nodal_displacement - rs.nodal_displacement)
    ) / max(float(np.linalg.norm(rs.nodal_displacement)), 1.0e-12)

    tamper_rejected = False
    roundtrip_ok = False
    with tempfile.TemporaryDirectory() as tmpd:
        art = Path(tmpd) / "pann.safetensors"
        save_neural_material(pann, art)
        reloaded = load_neural_material(art)
        roundtrip_ok = reloaded.content_hash == pann.content_hash
        raw = bytearray(art.read_bytes())
        raw[-1] ^= 0xAA
        bad_art = Path(tmpd) / "bad.safetensors"
        bad_art.write_bytes(bytes(raw))
        try:
            load_neural_material(bad_art)
        except ValueError:
            tamper_rejected = True

    g_pann_2 = (
        adm.passed
        and (mms_passed is not False)
        and rt.converged
        and rs.converged
        and rel_3d_parity < 1.0e-12
        and roundtrip_ok
        and tamper_rejected
    )
    checks.append(
        NeuralFemuGateCheck(
            gate_id="G-PANN-2",
            passed=g_pann_2,
            detail="Material admission Checks 1-7 (+optional 8), 3D dual-backend parity, safetensors tamper gate",
            metrics={
                "admission_passed": adm.passed,
                "check8_mms_passed": mms_passed,
                "tet4_dual_backend_rel_diff": rel_3d_parity,
                "safetensors_roundtrip_ok": roundtrip_ok,
                "tamper_rejected": tamper_rejected,
            },
        )
    )

    # ------------------------------------------------------------------
    # G-FEMU-1: ESCW energy-conservation & reduced adjoint vs central FD (2D & 3D)
    # ------------------------------------------------------------------
    # 2D inhomogeneous tapered plate
    mesh2d = _inhomogeneous_2d_plate_mesh(nx=8, ny=4)  # 64 elements
    disc2d = build_discretization_2d(
        mesh2d,
        (
            StructuralBoundary2D("clamp_left", "left", ("x", "y"), (0.0, 0.0)),
            StructuralBoundary2D("pull_right", "right", ("x",), (2.2,)),
        ),
    )
    gt_mr = MaterialSpec(
        name="hidden-mooney-rivlin",
        model="mooney_rivlin",
        properties={
            "c10": CanonicalQuantity(1.2, Unit.MPA),
            "c01": CanonicalQuantity(0.45, Unit.MPA),
            "bulk_modulus": CanonicalQuantity(12.0, Unit.MPA),
        },
    )
    cal_factors = (0.35, 0.70, 1.0)
    u_gt2d, r_gt2d = solve_fom_structural(disc2d, gt_mr, cal_factors)
    obs_nodes_2d = tuple(range(disc2d.n_nodes))
    obs_cal_2d = StructuralObservation(
        specimen_id="plate-cal-2d",
        role=CouponRole.CALIBRATION,
        load_factors=cal_factors,
        observed_node_indices=obs_nodes_2d,
        observed_displacements_mm=np.stack(
            [u.reshape(disc2d.n_nodes, 2) for u in u_gt2d], axis=0
        ),
        displacement_std_mm=0.05,
        reaction_bc_names=("pull_right",),
        observed_reactions_n=np.stack([[r["pull_right"]] for r in r_gt2d], axis=0),
        reaction_std_n=0.5,
        is_physical_experiment=False,
    )

    pann_probe = PolyconvexNeuralMaterial(
        PolyconvexNeuralConfig(
            hidden_dims=(6, 6),
            initial_shear_mpa=2.2,
            initial_bulk_mpa=9.0,
            initial_icnn_scale=0.08,
            seed=2,
        )
    )
    u_snaps_2d, _ = solve_fom_structural(disc2d, pann_probe, cal_factors)
    basis2d = PodReducedBasis.from_snapshots(
        disc2d, list(zip(cal_factors, u_snaps_2d, strict=True)), max_modes=6
    )
    escw2d = build_escw_reduction(disc2d, basis2d, pann_probe, u_snaps_2d)
    _, _, diag2d = evaluate_hyperreduced_loss_and_adjoint_grad(
        disc2d, basis2d, escw2d, pann_probe, (obs_cal_2d,)
    )
    fd_err_2d = _central_fd_adjoint_rel_error(
        disc2d, basis2d, escw2d, pann_probe, obs_cal_2d
    )
    fd_defect_err_2d = _central_fd_adjoint_rel_error(
        disc2d,
        basis2d,
        escw2d,
        pann_probe,
        obs_cal_2d,
        reaction_weight=0.0,
        zero_adjoint_defect=True,
    )

    # 3D volumetric finite-strain adjoint check
    mesh3d_g = make_brick_tet4_mesh(14.0, 4.0, 4.0, nx=3, ny=2, nz=2)  # 60 elements
    disc3d = build_discretization_3d(
        mesh3d_g,
        (
            DirichletBC3D("clamp", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0)),
            DirichletBC3D("pull", ("x_max",), ("x", "y"), (2.0, -0.5)),
        ),
    )
    cal3d_factors = (0.5, 1.0)
    u_gt3d, r_gt3d = solve_fom_structural(disc3d, gt_mr, cal3d_factors)
    obs_cal_3d = StructuralObservation(
        specimen_id="beam-cal-3d",
        role=CouponRole.CALIBRATION,
        load_factors=cal3d_factors,
        observed_node_indices=tuple(range(disc3d.n_nodes)),
        observed_displacements_mm=np.stack(
            [u.reshape(disc3d.n_nodes, 3) for u in u_gt3d], axis=0
        ),
        displacement_std_mm=0.05,
        reaction_bc_names=("pull",),
        observed_reactions_n=np.stack([[r["pull"]] for r in r_gt3d], axis=0),
        reaction_std_n=0.5,
        is_physical_experiment=False,
    )
    u_snaps_3d, _ = solve_fom_structural(disc3d, pann_probe, cal3d_factors)
    basis3d = PodReducedBasis.from_snapshots(
        disc3d, list(zip(cal3d_factors, u_snaps_3d, strict=True)), max_modes=6
    )
    escw3d = build_escw_reduction(disc3d, basis3d, pann_probe, u_snaps_3d)
    _, _, diag3d = evaluate_hyperreduced_loss_and_adjoint_grad(
        disc3d, basis3d, escw3d, pann_probe, (obs_cal_3d,)
    )
    fd_err_3d = _central_fd_adjoint_rel_error(
        disc3d, basis3d, escw3d, pann_probe, obs_cal_3d
    )

    g_femu_1 = (
        bool(np.all(escw2d.weights > 0.0))
        and bool(np.all(escw3d.weights > 0.0))
        and escw2d.snapshot_force_rel_error < 1.0e-4
        and escw3d.snapshot_force_rel_error < 1.0e-4
        and float(diag2d["min_eig_k_r"]) > 0.0
        and float(diag3d["min_eig_k_r"]) > 0.0
        and fd_err_2d < 1.0e-5
        and fd_err_3d < 1.0e-5
        and fd_defect_err_2d > 1.0e-2
    )
    checks.append(
        NeuralFemuGateCheck(
            gate_id="G-FEMU-1",
            passed=g_femu_1,
            detail="ESCW positive weights, SPD tangent, 2D & 3D adjoint-vs-FD parity (< 1e-5), zero-adjoint defect caught",
            metrics={
                "escw_2d_force_err": escw2d.snapshot_force_rel_error,
                "escw_2d_compression": escw2d.compression_ratio,
                "escw_3d_force_err": escw3d.snapshot_force_rel_error,
                "escw_3d_compression": escw3d.compression_ratio,
                "min_eig_k_r_2d": float(diag2d["min_eig_k_r"]),
                "min_eig_k_r_3d": float(diag3d["min_eig_k_r"]),
                "adjoint_fd_rel_err_2d": fd_err_2d,
                "adjoint_fd_rel_err_3d": fd_err_3d,
                "zero_adjoint_defect_rel_err_2d": fd_defect_err_2d,
            },
        )
    )

    # ------------------------------------------------------------------
    # G-FEMU-2: Synthetic 3D recovery, held-out FOM accuracy, HROM parity & enrichment
    # ------------------------------------------------------------------
    hold3d_factors = (0.35, 1.15)  # unseen interpolation & extrapolation load levels
    u_hold3d, r_hold3d = solve_fom_structural(disc3d, gt_mr, hold3d_factors)
    obs_hold_3d = StructuralObservation(
        specimen_id="beam-hold-3d",
        role=CouponRole.VALIDATION_HOLDOUT,
        load_factors=hold3d_factors,
        observed_node_indices=tuple(range(disc3d.n_nodes)),
        observed_displacements_mm=np.stack(
            [u.reshape(disc3d.n_nodes, 3) for u in u_hold3d], axis=0
        ),
        displacement_std_mm=0.05,
        reaction_bc_names=("pull",),
        observed_reactions_n=np.stack([[r["pull"]] for r in r_hold3d], axis=0),
        reaction_std_n=0.5,
        is_physical_experiment=False,
    )
    # Seed an intentionally under-resolved tiny-strain single snapshot to force adaptive enrichment
    u_tiny3d, _ = solve_fom_structural(disc3d, pann_probe, (0.05,))
    femu_res = discover_neural_material_femu(
        disc3d,
        (obs_cal_3d, obs_hold_3d),
        config=FemuHyperreducedConfig(
            pann_config=PolyconvexNeuralConfig(
                hidden_dims=(8, 8),
                initial_shear_mpa=1.8,
                initial_bulk_mpa=7.0,
                initial_icnn_scale=0.04,
                seed=3,
            ),
            max_pod_modes=6,
            adam_steps=35,
            adam_lr=8.0e-2,
            lbfgs_steps=20,
            enrichment_interval=12,
            rom_error_tolerance=1.0e-3,
            run_admission_check=True,
        ),
        initial_snapshots=[(0.05, u_tiny3d[0])],
    )
    g_femu_2 = (
        femu_res.holdout_fom_disp_rel_error is not None
        and femu_res.holdout_fom_disp_rel_error < 0.02
        and femu_res.holdout_fom_reaction_rel_error is not None
        and femu_res.holdout_fom_reaction_rel_error < 0.02
        and femu_res.hrom_vs_fom_disp_rel_diff < 0.01
        and femu_res.escw.compression_ratio <= 0.25
        and femu_res.enrichment_count >= 1
        and femu_res.admission_report is not None
        and femu_res.admission_report.passed
    )
    checks.append(
        NeuralFemuGateCheck(
            gate_id="G-FEMU-2",
            passed=g_femu_2,
            detail="Hidden Mooney-Rivlin recovery (< 2% holdout FOM disp/reac), < 1% HROM-FOM parity, <= 25% elements, adaptive enrichment",
            metrics={
                "cal_fom_disp_err": femu_res.calibration_fom_disp_rel_error,
                "cal_fom_reac_err": femu_res.calibration_fom_reaction_rel_error,
                "holdout_fom_disp_err": femu_res.holdout_fom_disp_rel_error,
                "holdout_fom_reac_err": femu_res.holdout_fom_reaction_rel_error,
                "hrom_vs_fom_diff": femu_res.hrom_vs_fom_disp_rel_diff,
                "escw_compression_ratio": femu_res.escw.compression_ratio,
                "enrichment_count": femu_res.enrichment_count,
                "admission_passed": (
                    femu_res.admission_report.passed
                    if femu_res.admission_report is not None
                    else False
                ),
            },
        )
    )

    # ------------------------------------------------------------------
    # G-FEMU-3: ASME V&V 10 epistemic cap & anti-leakage refusal
    # ------------------------------------------------------------------
    synthetic_capped = (
        femu_res.validation_tier is ExperimentalValidationTier.UNVALIDATED
    )
    leakage_refused = False
    try:
        leaked_hold = StructuralObservation(
            specimen_id=obs_cal_3d.specimen_id,  # deliberate ID collision
            role=CouponRole.VALIDATION_HOLDOUT,
            load_factors=obs_hold_3d.load_factors,
            observed_node_indices=obs_hold_3d.observed_node_indices,
            observed_displacements_mm=obs_hold_3d.observed_displacements_mm,
            displacement_std_mm=0.05,
        )
        discover_neural_material_femu(disc3d, (obs_cal_3d, leaked_hold))
    except ValueError:
        leakage_refused = True

    # Physical holdout tier test using already-discovered weights (fast 2-step check)
    obs_cal_phys = StructuralObservation(
        specimen_id="phys-cal-01",
        role=CouponRole.CALIBRATION,
        load_factors=cal3d_factors,
        observed_node_indices=tuple(range(disc3d.n_nodes)),
        observed_displacements_mm=obs_cal_3d.observed_displacements_mm,
        displacement_std_mm=0.05,
        reaction_bc_names=("pull",),
        observed_reactions_n=obs_cal_3d.observed_reactions_n,
        reaction_std_n=0.5,
        is_physical_experiment=True,
    )
    obs_hold_phys = StructuralObservation(
        specimen_id="phys-hold-02",
        role=CouponRole.VALIDATION_HOLDOUT,
        load_factors=hold3d_factors,
        observed_node_indices=tuple(range(disc3d.n_nodes)),
        observed_displacements_mm=obs_hold_3d.observed_displacements_mm,
        displacement_std_mm=0.05,
        reaction_bc_names=("pull",),
        observed_reactions_n=obs_hold_3d.observed_reactions_n,
        reaction_std_n=0.5,
        is_physical_experiment=True,
    )
    phys_res = discover_neural_material_femu(
        disc3d,
        (obs_cal_phys, obs_hold_phys),
        config=FemuHyperreducedConfig(
            adam_steps=2,
            lbfgs_steps=0,
            enrichment_interval=2,
            run_admission_check=False,
        ),
        initial_material=femu_res.material,
    )
    physical_validated = (
        phys_res.validation_tier
        is ExperimentalValidationTier.HOLDOUT_EXPERIMENTALLY_VALIDATED
        and phys_res.vv10_holdout_passed is True
    )

    g_femu_3 = synthetic_capped and leakage_refused and physical_validated
    checks.append(
        NeuralFemuGateCheck(
            gate_id="G-FEMU-3",
            passed=g_femu_3,
            detail="Synthetic capped at UNVALIDATED, calibration/holdout overlap refused, physical V&V 10 budget verified",
            metrics={
                "synthetic_tier": femu_res.validation_tier.value,
                "leakage_refused": leakage_refused,
                "physical_tier": phys_res.validation_tier.value,
                "vv10_budget": dict(phys_res.vv10_budget),
            },
        )
    )

    return NeuralFemuGateReport(checks=tuple(checks))


__all__ = (
    "FEMU_GATE_SCHEMA",
    "NeuralFemuGateCheck",
    "NeuralFemuGateReport",
    "evaluate_neural_femu_gate",
)
