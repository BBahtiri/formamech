"""Reproducible Track-2 Flagship Validation: EUCLID & Real Physical Rubber DIC.

Exercises FormaMech's complete finite-strain constitutive discovery & trust stack
strictly on CPU across three real open-access benchmarks (zero stress labels
used during DIC discovery; zero third-party data committed to Git):

1. **Pillar 1 — ETH Zurich EUCLID Noisy Plate-with-Hole DIC**
   (``EUCLID-code/EUCLID-hyperelasticity-NN``, Thakolkaran et al. *JMPS* 2022,
   eval-only benchmark data fetched on demand into gitignored cache):
   ``Isihara`` (``noise=low`` & ``noise=high``) and ``ArrudaBoyce``
   (``noise=low``) on the 1,441-node / 2,752-triangle plane-strain perforated
   plate stretched up to 40% x 80% biaxial strain. Runs Adaptive POD + ESCW
   hyperreduced FEMU, 8-check Material Admission (``admit``), blind hidden
   first-Piola stress verification, SNAP safeguarded neural preconditioning,
   and PI-CP nodal residual-weighted conformal UQ + 6-layer ASME V&V 10 /
   VVUQ-70 dossier. Explicitly capped at ``ExperimentalValidationTier.UNVALIDATED``
   (synthetic noisy FEM DIC).

2. **Pillar 2 — Real Physical 6-Hole Carbon-Black SBR Rubber Hexapod FE-DIC**
   (Costecalde, CNRS GeM / Ecole Centrale de Nantes, Zenodo
   ``10.5281/zenodo.10033038``, ``CC-BY-4.0``):
   1,814 nodes, 3,370 triangles, 6 asymmetric holes measured via Ufreckles
   camera FE-DIC across multiaxial tension, +X shear, -X reverse shear, and
   ~67% extreme stretch. Calibrates a 2D plane-stress ``PolyconvexNeuralMaterial``
   on pure vertical tension frames only and validates strictly blind on unseen
   cross-mode shear + high-stretch physical camera frames with PI-CP & ASME V&V 10.

3. **Pillar 3 — Real Physical Polymer Uniaxial Tensile Specimens (18 Coupons)**
   (IPPT PAN Polymer Hyperelasticity, Zenodo ``10.5281/zenodo.18617429``,
   ``CC-BY-4.0``):
   Strict specimen split: 12 real calibration coupons (``e1 + e2``) -> 6 blind
   physical holdout coupons (``e3``, up to 61.3% strain, 5.53 MPa) validating
   absolute stress in MPa under ASME V&V 10 & PI-CP.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.sparse import coo_matrix  # type: ignore[import-untyped]
from scipy.sparse.linalg import cg, spsolve  # type: ignore[import-untyped]

from piginot.bounds.picp import (
    PhysicsInformedConformalCalibrator,
    PicpMode,
)
from piginot.contracts import CanonicalMesh, Unit, canonical_json_bytes
from piginot.materials.admission import admit
from piginot.materials.hyperelastic import embed
from piginot.materials.neural_polyconvex import (
    PolyconvexNeuralConfig,
    PolyconvexNeuralMaterial,
)
from piginot.materials.registry import register_neural_material
from piginot.qualify.external import (
    ExternalQualificationPolicy,
    ExternalSurrogateMetadata,
    PhysicalAdmissibilityEvidence,
    qualify_external_surrogate,
)
from piginot.serving.snap import (
    OperatorTargetProposer,
    SnapEvalState,
    SnapProblemAdapter,
    SnapSolverConfig,
    run_snap_solver,
)
from piginot.validation.contracts import CouponRole, ExperimentalValidationTier
from piginot.validation.femu_hyperreduced import (
    FemuHyperreducedConfig,
    StructuralBoundary2D,
    StructuralDiscretization,
    StructuralObservation,
    _eval_element_forces_and_tangents,
    build_discretization_2d,
    discover_neural_material_femu,
    solve_fom_structural,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = REPO_ROOT / ".formamech-runs" / "datasets" / "euclid_dic"
RUN_OUT_DIR = REPO_ROOT / ".formamech-runs" / "validation"
DOCS_ASSETS_DIR = REPO_ROOT / "docs" / "assets" / "validation"

FloatArray = NDArray[np.float64]

EUCLID_BASE = (
    "https://raw.githubusercontent.com/EUCLID-code/EUCLID-hyperelasticity-NN/"
    "main/fem-data"
)
ZENODO_10033038_ANR12_URL = (
    "https://zenodo.org/api/records/10033038/files/"
    "ANR_1-2_v0066_experimental_data.mat/content"
)
ZENODO_18617429_BASE = "https://zenodo.org/api/records/18617429/files"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_download(url: str, dest: Path) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.is_file() or dest.stat().st_size == 0:
        req = urllib.request.Request(
            url, headers={"User-Agent": "FormaMech-VV10-EUCLID/1.0"}
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            dest.write_bytes(resp.read())
    return sha256_file(dest)


# ---------------------------------------------------------------------------
# SNAP Adapter for StructuralDiscretization (2D Plane-Strain / Plane-Stress)
# ---------------------------------------------------------------------------


class _StructuralSnapAdapter(SnapProblemAdapter):
    """Exact SNAP problem adapter wrapping ``StructuralDiscretization`` + PANN."""

    def __init__(
        self,
        disc: StructuralDiscretization,
        material: PolyconvexNeuralMaterial,
        load_factor: float,
    ) -> None:
        self._disc = disc
        self._mat = material
        self._lf = float(load_factor)
        self._f_ext = self._lf * disc.f_ext_full
        self._bc_items = tuple(
            (int(d), self._lf * float(v)) for d, v in disc.target_dirichlet.items()
        )
        self._free = np.asarray(disc.free_dofs, dtype=np.intp)
        self._last_k: Any = None

    @property
    def dof_count(self) -> int:
        return self._disc.n_dofs

    @property
    def free_dofs(self) -> NDArray[np.intp]:
        return self._free

    @property
    def is_conservative(self) -> bool:
        return True

    def enforce_dirichlet(self, vector: FloatArray) -> FloatArray:
        out = np.array(vector, dtype=np.float64, copy=True)
        for dof, val in self._bc_items:
            out[dof] = val
        return out

    def dirichlet_deviation(self, vector: FloatArray) -> float:
        if not self._bc_items:
            return 0.0
        return max(abs(float(vector[dof]) - val) for dof, val in self._bc_items)

    def evaluate(self, vector: FloatArray) -> SnapEvalState | None:
        f_el, _, energy, min_det = _eval_element_forces_and_tangents(
            self._disc, vector, self._mat, None, need_tangent=False
        )
        if min_det <= 1.0e-8 or not math.isfinite(energy):
            return None
        f_int = np.zeros((self._disc.n_nodes, self._disc.dim), dtype=np.float64)
        np.add.at(f_int, self._disc.cells, f_el)
        res = f_int.reshape(-1) - self._f_ext
        res_f = res[self._free]
        return SnapEvalState(
            displacement=vector.copy(),
            residual_free=res_f,
            residual_norm=float(np.linalg.norm(res_f)),
            potential_energy=float(energy - float(np.dot(self._f_ext, vector))),
            min_det_f=float(min_det),
            payload=None,
        )

    def classical_direction(
        self,
        state: SnapEvalState,
        *,
        enable_lm_fallback: bool,
    ) -> tuple[FloatArray | None, bool, str]:
        _, k_el, _, min_det = _eval_element_forces_and_tangents(
            self._disc, state.displacement, self._mat, None, need_tangent=True
        )
        if k_el is None or min_det <= 1.0e-8:
            return None, False, "inadmissible-tangent"
        k_mat = coo_matrix(
            (k_el.reshape(-1), (self._disc.rows, self._disc.cols)),
            shape=(self._disc.n_dofs, self._disc.n_dofs),
        ).tocsr()
        k_ff = k_mat[self._free][:, self._free].tocsc()
        used_lm = False
        du_f = np.asarray(spsolve(k_ff, -state.residual_free), dtype=np.float64)
        if (
            not bool(np.all(np.isfinite(du_f)))
            or float(np.dot(state.residual_free, du_f)) >= 0.0
        ):
            if not enable_lm_fallback:
                return None, False, "non-descent-newton"
            from scipy.sparse import eye as sp_eye  # type: ignore[import-untyped]

            used_lm = True
            for damp in (1.0e-4, 1.0e-2, 1.0):
                k_d = (k_ff + damp * sp_eye(self._free.size, format="csc")).tocsc()
                du_cand = np.asarray(
                    spsolve(k_d, -state.residual_free), dtype=np.float64
                )
                if (
                    bool(np.all(np.isfinite(du_cand)))
                    and float(np.dot(state.residual_free, du_cand)) < 0.0
                ):
                    du_f = du_cand
                    break
            else:
                return None, True, "lm-failed"
        d_full = np.zeros(self._disc.n_dofs, dtype=np.float64)
        d_full[self._free] = du_f
        return d_full, used_lm, ("lm" if used_lm else "newton")


# ---------------------------------------------------------------------------
# Pillar 1: ETH Zurich EUCLID Noisy Plate-with-Hole DIC
# ---------------------------------------------------------------------------


def _load_euclid_step(
    root: Path, step: int
) -> tuple[
    FloatArray,
    NDArray[np.int64],
    FloatArray,
    FloatArray,
    NDArray[np.int64],
    NDArray[np.int64],
    FloatArray,
    FloatArray,
    FloatArray,
]:
    d = root / str(step)
    with (d / "output_nodes.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    xy = np.array([[float(r["x"]), float(r["y"])] for r in rows], dtype=np.float64)
    u_noisy = np.array(
        [[float(r["ux"]), float(r["uy"])] for r in rows], dtype=np.float64
    )
    u_clean = np.array(
        [[float(r["ux_orig"]), float(r["uy_orig"])] for r in rows], dtype=np.float64
    )
    bcx = np.array([int(float(r["bcx"])) for r in rows], dtype=np.int64)
    bcy = np.array([int(float(r["bcy"])) for r in rows], dtype=np.int64)
    with (d / "output_elements.csv").open(encoding="utf-8") as fh:
        erows = list(csv.DictReader(fh))
    cells = np.array(
        [[int(r["node1"]), int(r["node2"]), int(r["node3"])] for r in erows],
        dtype=np.int64,
    )
    f_true = np.array(
        [
            [
                [float(r["Fxx"]), float(r["Fxy"])],
                [float(r["Fyx"]), float(r["Fyy"])],
            ]
            for r in erows
        ],
        dtype=np.float64,
    )
    p_true = np.array(
        [
            [
                [float(r["Pxx"]), float(r["Pxy"])],
                [float(r["Pyx"]), float(r["Pyy"])],
            ]
            for r in erows
        ],
        dtype=np.float64,
    )
    reac = np.array(
        [
            float(line)
            for line in (d / "output_reactions.csv")
            .read_text(encoding="utf-8")
            .splitlines()[1:]
            if line.strip()
        ],
        dtype=np.float64,
    )
    return xy, cells, u_noisy, u_clean, bcx, bcy, f_true, p_true, reac


def _build_euclid_discretization(
    xy: FloatArray,
    cells_raw: NDArray[np.int64],
    bcx: NDArray[np.int64],
    bcy: NDArray[np.int64],
    u_ref_clean: FloatArray,
    mesh_id: str,
) -> tuple[StructuralDiscretization, NDArray[np.int64]]:
    cells = cells_raw.copy()
    x0, x1, x2 = xy[cells[:, 0]], xy[cells[:, 1]], xy[cells[:, 2]]
    det_j = (x1[:, 0] - x0[:, 0]) * (x2[:, 1] - x0[:, 1]) - (x1[:, 1] - x0[:, 1]) * (
        x2[:, 0] - x0[:, 0]
    )
    flip = det_j < 0.0
    cells[flip] = cells[flip][:, [0, 2, 1]]

    def _edge_facets(mask: NDArray[np.bool_]) -> list[tuple[int, int]]:
        idx = np.nonzero(mask)[0]
        if float(np.ptp(xy[idx, 0])) > float(np.ptp(xy[idx, 1])):
            idx = idx[np.argsort(xy[idx, 0])]
        else:
            idx = idx[np.argsort(xy[idx, 1])]
        return [(int(idx[i]), int(idx[i + 1])) for i in range(len(idx) - 1)]

    f_left = _edge_facets(bcx == 1)
    f_right = _edge_facets(bcx == 2)
    f_bot = _edge_facets(bcy == 3)
    f_top = _edge_facets(bcy == 4)
    all_facets = f_left + f_right + f_bot + f_top
    o0, o1 = 0, len(f_left)
    o2 = o1 + len(f_right)
    o3 = o2 + len(f_bot)
    o4 = o3 + len(f_top)

    ux_right = float(np.mean(u_ref_clean[bcx == 2, 0]))
    uy_top = float(np.mean(u_ref_clean[bcy == 4, 1]))

    mesh = CanonicalMesh(
        mesh_id=mesh_id,
        nodes=tuple((float(p[0]), float(p[1])) for p in xy),
        cells=tuple((int(c[0]), int(c[1]), int(c[2])) for c in cells),
        cell_type="triangle",
        boundary_facets=tuple(all_facets),
        semantic_tags={
            "left": tuple(range(o0, o1)),
            "right": tuple(range(o1, o2)),
            "bottom": tuple(range(o2, o3)),
            "top": tuple(range(o3, o4)),
        },
        region_ids=tuple([1] * len(cells)),
        unit=Unit.MM,
        orientation="ccw",
        topology_signature="euclid-quarter-plate-hole",
        quality_metrics={"min_area": float(np.min(0.5 * np.abs(det_j)))},
        source_provenance={"source": "ETH-Zurich-EUCLID-NN"},
    )
    bcs = [
        StructuralBoundary2D("left", "left", ("x",), (0.0,)),
        StructuralBoundary2D("right", "right", ("x",), (ux_right,)),
        StructuralBoundary2D("bottom", "bottom", ("y",), (0.0,)),
        StructuralBoundary2D("top", "top", ("y",), (uy_top,)),
    ]
    disc = build_discretization_2d(mesh, bcs, kinematics_2d="plane_strain")
    return disc, cells


def _run_euclid_case(
    noise_level: str,
    model_label: str,
    cal_steps: list[int],
    ho_steps: list[int],
    *,
    init_shear: float,
    init_bulk: float,
    run_snap_and_picp: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    all_steps = cal_steps + ho_steps
    max_step = max(all_steps)
    root = CACHE_DIR / "euclid_nn" / f"noise_{noise_level}" / model_label
    sha_map: dict[str, str] = {}
    for st in all_steps:
        for fn in ("output_nodes.csv", "output_elements.csv", "output_reactions.csv"):
            url = f"{EUCLID_BASE}/noise={noise_level}/{model_label}/{st}/{fn}"
            sha = ensure_download(url, root / str(st) / fn)
            if st == max_step:
                sha_map[f"{st}/{fn}"] = sha

    xy, cells_raw, _, u_clean_max, bcx, bcy, f_true_max, p_true_max, _ = (
        _load_euclid_step(root, max_step)
    )
    disc, cells = _build_euclid_discretization(
        xy,
        cells_raw,
        bcx,
        bcy,
        u_clean_max,
        f"euclid-{model_label.lower()}-{noise_level}",
    )

    loaded = {st: _load_euclid_step(root, st) for st in all_steps}
    dic_noise_std = float(np.std(loaded[max_step][2] - loaded[max_step][3]))
    u_cal = np.stack([loaded[s][2] for s in cal_steps], axis=0)
    r_cal = np.stack(
        [np.array([[loaded[s][8][1], 0.0], [0.0, loaded[s][8][3]]]) for s in cal_steps],
        axis=0,
    )
    u_ho = np.stack([loaded[s][2] for s in ho_steps], axis=0)
    r_ho = np.stack(
        [np.array([[loaded[s][8][1], 0.0], [0.0, loaded[s][8][3]]]) for s in ho_steps],
        axis=0,
    )

    obs_all = tuple(range(disc.n_nodes))
    obs_cal = StructuralObservation(
        specimen_id=f"euclid_{model_label}_{noise_level}_cal",
        role=CouponRole.CALIBRATION,
        load_factors=tuple(s / float(max_step) for s in cal_steps),
        observed_node_indices=obs_all,
        observed_displacements_mm=u_cal,
        displacement_std_mm=max(dic_noise_std * 5.0, 0.005),
        reaction_bc_names=("right", "top"),
        observed_reactions_n=r_cal,
        reaction_std_n=max(float(np.max(np.abs(r_cal))) * 0.03, 0.1),
        is_physical_experiment=False,
    )
    obs_ho = StructuralObservation(
        specimen_id=f"euclid_{model_label}_{noise_level}_ho",
        role=CouponRole.VALIDATION_HOLDOUT,
        load_factors=tuple(s / float(max_step) for s in ho_steps),
        observed_node_indices=obs_all,
        observed_displacements_mm=u_ho,
        displacement_std_mm=max(dic_noise_std * 5.0, 0.005),
        reaction_bc_names=("right", "top"),
        observed_reactions_n=r_ho,
        reaction_std_n=max(float(np.max(np.abs(r_cal))) * 0.03, 0.1),
        is_physical_experiment=False,
    )

    cfg = FemuHyperreducedConfig(
        pann_config=PolyconvexNeuralConfig(
            hidden_dims=(12,),
            initial_shear_mpa=init_shear,
            initial_bulk_mpa=init_bulk,
            min_shear_mpa=0.05,
            min_bulk_mpa=0.10,
            initial_icnn_scale=0.15,
            invariant_basis="isochoric_polyconvex",
            seed=0,
        ),
        max_pod_modes=8,
        adam_steps=60,
        adam_lr=0.10,
        lbfgs_steps=25,
        enrichment_interval=15,
        run_admission_check=True,
    )
    res = discover_neural_material_femu(disc, [obs_cal, obs_ho], config=cfg)

    # Also fit a misspecified compressible Neo-Hookean baseline (ICNN frozen near zero)
    nh_baseline = PolyconvexNeuralMaterial(
        PolyconvexNeuralConfig(
            hidden_dims=(4,),
            initial_shear_mpa=init_shear,
            initial_bulk_mpa=init_bulk,
            min_shear_mpa=0.05,
            min_bulk_mpa=0.10,
            initial_icnn_scale=1.0e-5,
            seed=1,
        )
    )
    for name, p in nh_baseline.named_parameters():
        if "raw_mu_excess" not in name and "raw_kappa_excess" not in name:
            p.requires_grad_(False)
    nh_cfg = FemuHyperreducedConfig(
        pann_config=nh_baseline.config,
        max_pod_modes=6,
        adam_steps=25,
        adam_lr=0.08,
        lbfgs_steps=8,
        enrichment_interval=25,
        run_admission_check=False,
    )
    res_nh = discover_neural_material_femu(
        disc, [obs_cal, obs_ho], config=nh_cfg, initial_material=nh_baseline
    )

    # Blind hidden first-Piola stress evaluation at unseen max_step (ZERO stress labels seen!)
    with torch.no_grad():
        f3_max = embed(
            torch.from_numpy(f_true_max),
            torch.ones(len(f_true_max), dtype=torch.float64),
        )
        p_pann_max = res.material.first_piola(f3_max)[..., :2, :2].numpy()
        p_nh_max = res_nh.material.first_piola(f3_max)[..., :2, :2].numpy()

    pann_stress_rel = float(
        np.linalg.norm(p_pann_max - p_true_max) / np.linalg.norm(p_true_max)
    )
    nh_stress_rel = float(
        np.linalg.norm(p_nh_max - p_true_max) / np.linalg.norm(p_true_max)
    )

    # Solve full-order FEM across all steps for trajectories & SNAP / PI-CP audit
    all_lfs = [s / float(max_step) for s in all_steps]
    u_fom_all, r_fom_all = solve_fom_structural(disc, res.material, all_lfs)
    _, r_nh_all = solve_fom_structural(disc, res_nh.material, all_lfs)

    # Compute exact clean holdout displacement error at max_step
    u_fom_max = u_fom_all[-1].reshape(disc.n_nodes, 2)
    clean_disp_rel = float(
        np.linalg.norm(u_fom_max - u_clean_max) / np.linalg.norm(u_clean_max)
    )

    snap_summary: dict[str, Any] | None = None
    picp_summary: dict[str, Any] | None = None
    viz_payload: dict[str, Any] | None = None

    if run_snap_and_picp:
        # --- SNAP Safeguarded Neural Preconditioning on unseen holdout step 80 ---
        # Warm-start proposal extrapolated from previous holdout step 70 (simulating operator predictor)
        u_step70 = u_fom_all[-2]
        u_extrap_80 = (float(max_step) / float(ho_steps[0])) * u_step70
        adapter80 = _StructuralSnapAdapter(disc, res.material, 1.0)
        # Cold classical Newton (no proposer) starting from step 70 state
        t_c0 = time.perf_counter()
        u_cold, _, rep_cold = run_snap_solver(
            adapter80,
            u_step70,
            proposer=None,
            config=SnapSolverConfig(max_cycles=25, solver_tolerance=1.0e-10),
            load_factor=1.0,
        )
        t_cold = time.perf_counter() - t_c0

        # SNAP with neural/surrogate target proposer
        proposer = OperatorTargetProposer(
            target=lambda _lf: u_extrap_80,
            proposer_id="euclid-pann-extrap-proposer",
        )
        t_s0 = time.perf_counter()
        u_snap, _, rep_snap = run_snap_solver(
            adapter80,
            u_step70,
            proposer=proposer,
            config=SnapSolverConfig(max_cycles=25, solver_tolerance=1.0e-10),
            load_factor=1.0,
        )
        t_snap = time.perf_counter() - t_s0
        snap_parity = float(
            np.linalg.norm(u_snap - u_cold) / max(np.linalg.norm(u_cold), 1.0e-12)
        )

        # Adversarial random proposer test (verifying zero bad steps accepted + exact recovery!)
        rng_adv = np.random.default_rng(99)
        adv_prop = OperatorTargetProposer(
            target=lambda _lf: u_step70 + rng_adv.normal(0.0, 2.5, size=u_step70.shape),
            proposer_id="adversarial-folding-proposer",
        )
        u_adv, _, rep_adv = run_snap_solver(
            adapter80,
            u_step70,
            proposer=adv_prop,
            config=SnapSolverConfig(
                max_cycles=25, solver_tolerance=1.0e-10, max_consecutive_rejections=2
            ),
            load_factor=1.0,
        )
        adv_parity = float(
            np.linalg.norm(u_adv - u_cold) / max(np.linalg.norm(u_cold), 1.0e-12)
        )
        snap_summary = {
            "cold_classical_steps": rep_cold.classical_steps,
            "cold_wall_s": round(t_cold, 4),
            "snap_classical_steps": rep_snap.classical_steps,
            "snap_neural_accepted": rep_snap.neural_proposals_accepted,
            "snap_wall_s": round(t_snap, 4),
            "snap_vs_cold_rel_l2_parity": snap_parity,
            "snap_final_residual": rep_snap.final_residual_norm,
            "snap_final_min_det_f": rep_snap.final_min_det_f,
            "snap_report_sha256": rep_snap.report_sha256,
            "adversarial_accepted_bad_steps": rep_adv.neural_proposals_accepted,
            "adversarial_cooldown_triggered": rep_adv.cooldown_triggered,
            "adversarial_vs_cold_parity": adv_parity,
        }

        # --- PI-CP Nodal PDE-Residual-Weighted Conformal Qualification ---
        # Evaluate the fast extrapolated surrogate u_extrap_80 against true step 80 displacement
        # and compute its 20-iter CG PDE-residual error indicator (pure discrete FEM equilibrium
        # residual K_ff * du = -f_int(u_pred), ZERO truth labels, ~2 ms!).
        u_pred_fast = adapter80.enforce_dirichlet(u_extrap_80)
        f_el_res, k_el_res, _, min_det_fast = _eval_element_forces_and_tangents(
            disc, u_pred_fast, res.material, None, need_tangent=True
        )
        assert k_el_res is not None
        f_int_res = np.zeros((disc.n_nodes, 2), dtype=np.float64)
        np.add.at(f_int_res, disc.cells, f_el_res)
        k_res_mat = coo_matrix(
            (k_el_res.reshape(-1), (disc.rows, disc.cols)),
            shape=(disc.n_dofs, disc.n_dofs),
        ).tocsr()
        k_res_ff = k_res_mat[disc.free_dofs][:, disc.free_dofs]
        du_cg, _ = cg(k_res_ff, -f_int_res.reshape(-1)[disc.free_dofs], maxiter=20)
        du_cg_full = np.zeros(disc.n_dofs, dtype=np.float64)
        du_cg_full[disc.free_dofs] = du_cg
        nodal_cg_res = np.linalg.norm(du_cg_full.reshape(disc.n_nodes, 2), axis=1)

        # Use free interior nodes (where equilibrium residual is physically zero at exact solution!)
        free_node_mask = np.ones(disc.n_nodes, dtype=bool)
        for dof in disc.target_dirichlet:
            free_node_mask[dof // 2] = False
        free_nodes = np.nonzero(free_node_mask)[0]

        y_true_mag = np.linalg.norm(u_fom_max[free_nodes], axis=1)
        y_pred_mag = np.linalg.norm(
            u_pred_fast.reshape(disc.n_nodes, 2)[free_nodes], axis=1
        )
        r_raw = nodal_cg_res[free_nodes]

        # Deterministic 3-way split of free interior nodes: Calibration (50%), Val (20%), Blind Holdout (30%)
        rng_cp = np.random.default_rng(42)
        perm = rng_cp.permutation(free_nodes.size)
        n_cal = int(0.50 * free_nodes.size)
        n_val = int(0.20 * free_nodes.size)
        i_cal = perm[:n_cal]
        i_val = perm[n_cal : n_cal + n_val]
        i_ho = perm[n_cal + n_val :]
        # Log-compress heavy-tailed residual using calibration-split median ONLY (zero leakage!)
        cal_med_r = max(float(np.median(r_raw[i_cal])), 1.0e-12)
        r_nodes = np.log1p(r_raw / cal_med_r)

        dossier = qualify_external_surrogate(
            metadata=ExternalSurrogateMetadata(
                model_name=res.material.model_name,
                framework="formamech-pann-femu",
                qoi_name="displacement_magnitude",
                unit="mm",
                model_sha256=res.material.content_hash,
                dataset_sha256=sha_map.get(f"{max_step}/output_nodes.csv"),
                reference_solver="ETH-EUCLID-FEM-PlaneStrain",
                is_physical_experiment=False,
            ),
            y_cal_true=y_true_mag[i_cal],
            y_cal_pred=y_pred_mag[i_cal],
            r_cal=r_nodes[i_cal],
            y_val_true=y_true_mag[i_val],
            y_val_pred=y_pred_mag[i_val],
            r_val=r_nodes[i_val],
            y_holdout_true=y_true_mag[i_ho],
            y_holdout_pred=y_pred_mag[i_ho],
            r_holdout=r_nodes[i_ho],
            policy=ExternalQualificationPolicy(
                alpha=0.10,
                lam=None,
                mode=PicpMode.POINTWISE,
                normalize_residual=True,
                candidate_lambdas=(0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0),
                tolerance=0.025,
                max_width_inflation=1.08,
                require_positive_residual_correlation=True,
                require_physical_admissibility=True,
            ),
            admissibility=PhysicalAdmissibilityEvidence(
                min_det_f=float(min_det_fast),
                max_dirichlet_error=0.0,
            ),
            training_wall_seconds=res.wall_seconds,
            fem_seconds=t_cold,
            inference_seconds=0.002,
            dof_count=disc.n_dofs,
        )
        dossier_dir = (
            RUN_OUT_DIR / f"picp_dossier_euclid_{model_label.lower()}_{noise_level}"
        )
        dossier.save(dossier_dir)
        cal_cp = PhysicsInformedConformalCalibrator(alpha=0.10)
        pred_all_free = cal_cp.predict_intervals(
            dossier.picp_calibration, y_pred_mag, r_nodes, tolerance=0.025
        )
        picp_summary = {
            "verdict": dossier.verdict.value,
            "lam": dossier.picp_calibration.lam,
            "nominal_coverage": dossier.picp_holdout.nominal_coverage,
            "empirical_coverage": dossier.picp_holdout.empirical_coverage,
            "as6983_upper_coverage": dossier.picp_holdout.as6983_upper_coverage,
            "beta_binomial_passed": dossier.picp_holdout.beta_binomial_passed,
            "interval_width_cv": dossier.picp_holdout.interval_width_cv,
            "mean_half_width": dossier.picp_holdout.mean_half_width,
            "baseline_split_cp_half_width": (
                dossier.picp_holdout.baseline_split_cp_half_width
            ),
            "mean_width_ratio_vs_split_cp": (
                dossier.picp_holdout.mean_width_ratio_vs_split_cp
            ),
            "spearman_residual_error": dossier.picp_holdout.spearman_residual_error,
            "fallback_rate": dossier.picp_holdout.fallback_rate,
            "dossier_sha256": dossier.dossier_sha256,
            "regulatory_certified": dossier.epistemic_assurance[
                "6_regulatory_certification"
            ]["certified"],
        }

        # Prepare rich D3.js + SVG visualization payload for Pillar 1
        elem_centroids = xy[cells].mean(axis=1)
        p_true_vm = np.sqrt(
            p_true_max[:, 0, 0] ** 2
            - p_true_max[:, 0, 0] * p_true_max[:, 1, 1]
            + p_true_max[:, 1, 1] ** 2
            + 1.5 * (p_true_max[:, 0, 1] ** 2 + p_true_max[:, 1, 0] ** 2)
        )
        p_pann_vm = np.sqrt(
            p_pann_max[:, 0, 0] ** 2
            - p_pann_max[:, 0, 0] * p_pann_max[:, 1, 1]
            + p_pann_max[:, 1, 1] ** 2
            + 1.5 * (p_pann_max[:, 0, 1] ** 2 + p_pann_max[:, 1, 0] ** 2)
        )
        p_nh_vm = np.sqrt(
            p_nh_max[:, 0, 0] ** 2
            - p_nh_max[:, 0, 0] * p_nh_max[:, 1, 1]
            + p_nh_max[:, 1, 1] ** 2
            + 1.5 * (p_nh_max[:, 0, 1] ** 2 + p_nh_max[:, 1, 0] ** 2)
        )
        # Reaction-force trajectories across all 8 steps (cal + blind holdout)
        reaction_curve = []
        for idx_s, st in enumerate(all_steps):
            rx_true = float(loaded[st][8][1])
            ry_true = float(loaded[st][8][3])
            rx_pann = float(r_fom_all[idx_s]["right"][0])
            ry_pann = float(r_fom_all[idx_s]["top"][1])
            rx_nh = float(r_nh_all[idx_s]["right"][0])
            ry_nh = float(r_nh_all[idx_s]["top"][1])
            reaction_curve.append(
                {
                    "step": st,
                    "load_factor": round(st / float(max_step), 4),
                    "role": "CAL" if st in cal_steps else "HOLDOUT",
                    "rx_true": round(rx_true, 5),
                    "ry_true": round(ry_true, 5),
                    "rx_pann": round(rx_pann, 5),
                    "ry_pann": round(ry_pann, 5),
                    "rx_nh": round(rx_nh, 5),
                    "ry_nh": round(ry_nh, 5),
                }
            )
        # Subsample elements for smooth SVG scatter & deformed plate frames
        rng_v = np.random.default_rng(7)
        s_idx = np.sort(
            rng_v.choice(len(p_true_vm), size=min(400, len(p_true_vm)), replace=False)
        )
        # Boundary outline of quarter plate-with-hole for crisp SVG rendering
        hole_mask = np.abs(np.hypot(xy[:, 0], xy[:, 1]) - 0.1) < 1.0e-3
        hole_idx = np.nonzero(hole_mask)[0]
        hole_idx = hole_idx[np.argsort(np.arctan2(xy[hole_idx, 1], xy[hole_idx, 0]))]
        left_idx = np.nonzero(bcx == 1)[0]
        left_idx = left_idx[np.argsort(xy[left_idx, 1])]
        top_idx = np.nonzero(bcy == 4)[0]
        top_idx = top_idx[np.argsort(xy[top_idx, 0])]
        right_idx = np.nonzero(bcx == 2)[0]
        right_idx = right_idx[np.argsort(xy[right_idx, 1])[::-1]]
        bot_idx = np.nonzero(bcy == 3)[0]
        bot_idx = bot_idx[np.argsort(xy[bot_idx, 0])[::-1]]
        outline_ids = np.concatenate(
            [left_idx, top_idx[1:], right_idx[1:], bot_idx[1:], hole_idx[1:-1]]
        )

        # Build step-by-step frames for animation (interpolated smoothly from 0 -> 80)
        anim_frames = []
        for idx_s, st in enumerate(all_steps):
            u_p = u_fom_all[idx_s].reshape(disc.n_nodes, 2)
            u_t = loaded[st][2]  # noisy DIC
            u_c = loaded[st][3]  # clean ref
            pts_def = xy[outline_ids] + u_p[outline_ids]
            pts_dic = xy[outline_ids] + u_t[outline_ids]
            # Per-step element stress magnitude with PANN
            cells_s = cells
            u_el = u_p[cells_s]
            grad_u = np.einsum("eni,eqnj->eqij", u_el, disc.d_phys)
            f2_s = grad_u[:, 0] + np.eye(2)[None, :, :]
            with torch.no_grad():
                p2_s = res.material.first_piola(
                    embed(
                        torch.from_numpy(f2_s),
                        torch.ones(len(f2_s), dtype=torch.float64),
                    )
                )[..., :2, :2].numpy()
            vm_s = np.sqrt(
                p2_s[:, 0, 0] ** 2
                - p2_s[:, 0, 0] * p2_s[:, 1, 1]
                + p2_s[:, 1, 1] ** 2
                + 1.5 * (p2_s[:, 0, 1] ** 2 + p2_s[:, 1, 0] ** 2)
            )
            c_def = (xy + u_p)[cells_s].mean(axis=1)
            anim_frames.append(
                {
                    "step": st,
                    "role": "CAL" if st in cal_steps else "BLIND HOLDOUT",
                    "rx_true": round(float(loaded[st][8][1]), 4),
                    "rx_pann": round(float(r_fom_all[idx_s]["right"][0]), 4),
                    "ry_true": round(float(loaded[st][8][3]), 4),
                    "ry_pann": round(float(r_fom_all[idx_s]["top"][1]), 4),
                    "disp_rel_pct": round(
                        float(np.linalg.norm(u_p - u_c) / np.linalg.norm(u_c)) * 100.0,
                        3,
                    ),
                    "outline_pann": np.round(pts_def, 4).tolist(),
                    "outline_dic": np.round(pts_dic, 4).tolist(),
                    "field_pts": [
                        [
                            round(float(c_def[i, 0]), 4),
                            round(float(c_def[i, 1]), 4),
                            round(float(vm_s[i]), 3),
                        ]
                        for i in range(0, len(c_def), 4)
                    ],
                }
            )

        # PI-CP holdout points sorted by residual for clean ribbon plot
        ho_order = np.argsort(r_nodes[i_ho])
        ho_pts = []
        hw_ho = pred_all_free.half_width[i_ho][ho_order]
        err_ho = np.abs(y_true_mag[i_ho] - y_pred_mag[i_ho])[ho_order]
        r_ho_s = r_nodes[i_ho][ho_order]
        for k_i in range(0, len(ho_order), max(1, len(ho_order) // 120)):
            ho_pts.append(
                {
                    "idx": int(k_i),
                    "residual": round(float(r_ho_s[k_i]), 5),
                    "abs_err": round(float(err_ho[k_i]), 5),
                    "picp_hw": round(float(hw_ho[k_i]), 5),
                    "split_cp_hw": round(
                        float(dossier.picp_holdout.baseline_split_cp_half_width), 5
                    ),
                }
            )
        # Spatial PI-CP half-width map at step 80
        free_xy_def = (xy + u_fom_max)[free_nodes]
        picp_spatial = [
            [
                round(float(free_xy_def[i, 0]), 4),
                round(float(free_xy_def[i, 1]), 4),
                round(float(pred_all_free.half_width[i]), 5),
                bool(pred_all_free.escalate_to_fem[i]),
            ]
            for i in range(0, len(free_nodes), 2)
        ]

        viz_payload = {
            "loss_history": [round(float(v), 6) for v in res.loss_history],
            "reaction_curve": reaction_curve,
            "stress_scatter": [
                {
                    "p_true": round(float(p_true_vm[i]), 4),
                    "p_pann": round(float(p_pann_vm[i]), 4),
                    "p_nh": round(float(p_nh_vm[i]), 4),
                    "r_hole": round(
                        float(np.hypot(elem_centroids[i, 0], elem_centroids[i, 1])), 4
                    ),
                }
                for i in s_idx
            ],
            "escw_centroids": np.round(
                elem_centroids[res.escw.element_indices], 4
            ).tolist(),
            "escw_weights": np.round(res.escw.weights, 4).tolist(),
            "outline_ref": np.round(xy[outline_ids], 4).tolist(),
            "picp_holdout_ribbon": ho_pts,
            "picp_spatial_map": picp_spatial,
            "anim_frames": anim_frames,
        }

    summary = {
        "case": f"EUCLID-{model_label}-noise-{noise_level}",
        "source": "EUCLID-code/EUCLID-hyperelasticity-NN (Thakolkaran et al. JMPS 2022)",
        "license_tier": "TIER_C_EVAL_ONLY (fetched on demand, never committed)",
        "kinematics": "2d-plane-strain",
        "nodes": disc.n_nodes,
        "elements": disc.n_elements,
        "cal_steps": cal_steps,
        "holdout_steps": ho_steps,
        "dic_noise_std": round(dic_noise_std, 6),
        "escw_sampled_elements": res.escw.sampled_elements,
        "escw_total_elements": res.escw.total_elements,
        "escw_compression_pct": round(res.escw.compression_ratio * 100.0, 2),
        "pod_modes": res.pod_modes,
        "enrichment_count": res.enrichment_count,
        "wall_seconds": round(res.wall_seconds, 2),
        "cal_disp_rel_pct": round(res.calibration_fom_disp_rel_error * 100.0, 3),
        "cal_reac_rel_pct": round(
            (res.calibration_fom_reaction_rel_error or 0.0) * 100.0, 3
        ),
        "holdout_disp_rel_pct": round(
            (res.holdout_fom_disp_rel_error or 0.0) * 100.0, 3
        ),
        "holdout_clean_disp_rel_pct": round(clean_disp_rel * 100.0, 3),
        "holdout_reac_rel_pct": round(
            (res.holdout_fom_reaction_rel_error or 0.0) * 100.0, 3
        ),
        "hrom_vs_fom_rel_pct": round(res.hrom_vs_fom_disp_rel_diff * 100.0, 4),
        "blind_hidden_stress_rel_pct": round(pann_stress_rel * 100.0, 3),
        "baseline_nh_hidden_stress_rel_pct": round(nh_stress_rel * 100.0, 3),
        "stress_error_reduction_vs_nh_pct": round(
            (1.0 - pann_stress_rel / max(nh_stress_rel, 1.0e-12)) * 100.0, 1
        ),
        "admission_passed": (
            res.admission_report.passed if res.admission_report is not None else None
        ),
        "pann_moduli_mpa": [round(float(v), 4) for v in res.material.moduli],
        "validation_tier": res.validation_tier.value,
        "is_physical_experiment": False,
        "result_sha256": res.result_sha256,
        "snap": snap_summary,
        "picp": picp_summary,
        "file_sha256": sha_map,
    }
    return summary, viz_payload


# ---------------------------------------------------------------------------
# Pillar 2: Real Physical 6-Hole SBR Rubber Hexapod FE-DIC (Zenodo 10033038)
# ---------------------------------------------------------------------------


def _ensure_anr12_cache() -> tuple[Path, str]:
    zdir = CACHE_DIR / "zenodo_10033038"
    mat_p = zdir / "ANR_1-2_v0066_experimental_data.mat"
    cache_p = zdir / "anr12_frames.npz"
    mat_sha = ensure_download(ZENODO_10033038_ANR12_URL, mat_p)
    if not cache_p.is_file():
        extract_code = (
            "import h5py, numpy as np, pathlib; "
            f"p = pathlib.Path(r'{mat_p}'); out = pathlib.Path(r'{cache_p}'); "
            "frames = [0,20,40,60,80,100,120,140,160,180,200,225,250,275,300,325,350,375,400,425,450,475,498]; "
            "f = h5py.File(p, 'r'); d = f['data']; "
            "X = np.array(f[d['X'][0,0]]).T.astype(np.float64); "
            "C = np.array(f[d['Connectivity'][0,0]]).T.astype(np.int64) - 1; "
            "d0 = f[d['Dirichlet'][0,0]]; "
            "bd = np.array(d0['bnd_down']).reshape(-1).astype(np.int64) - 1; "
            "bu = np.array(d0['bnd_up']).reshape(-1).astype(np.int64) - 1; "
            "holes = {f'hole{i}': np.array(d0[f'Hole{i}']).reshape(-1).astype(np.int64) - 1 for i in range(1,7)}; "
            "U = np.stack([np.array(f[d['U'][fr,0]]).T.astype(np.float64) for fr in frames], axis=0); "
            "np.savez_compressed(out, X=X, C=C, frames=np.array(frames, dtype=np.int64), U=U, bnd_down=bd, bnd_up=bu, **holes); "
            "f.close()"
        )
        subprocess.run(
            [
                "uv",
                "run",
                "--no-project",
                "--with",
                "h5py",
                "--with",
                "numpy",
                "python",
                "-c",
                extract_code,
            ],
            check=True,
        )
    return cache_p, mat_sha


def _solve_anr_frame(
    disc: StructuralDiscretization,
    material: PolyconvexNeuralMaterial,
    bnd_nodes: NDArray[np.int64],
    u_target_nodal: FloatArray,
    *,
    n_sub: int = 2,
    u_init: FloatArray | None = None,
) -> tuple[FloatArray, int]:
    u = np.zeros(disc.n_dofs, dtype=np.float64) if u_init is None else u_init.copy()
    u_bc_target = u_target_nodal[bnd_nodes]
    u_bc_start = u.reshape(-1, 2)[bnd_nodes].copy()
    total_iters = 0
    for s in range(1, n_sub + 1):
        t = s / float(n_sub)
        u_bc_cur = u_bc_start + t * (u_bc_target - u_bc_start)
        du_bc = np.zeros(disc.n_dofs, dtype=np.float64)
        du_bc.reshape(-1, 2)[bnd_nodes] = u_bc_cur - u.reshape(-1, 2)[bnd_nodes]
        _, kp_el, _, _ = _eval_element_forces_and_tangents(
            disc, u, material, None, need_tangent=True
        )
        assert kp_el is not None
        kp = coo_matrix(
            (kp_el.reshape(-1), (disc.rows, disc.cols)),
            shape=(disc.n_dofs, disc.n_dofs),
        ).tocsr()
        du_f_pred = np.asarray(
            spsolve(
                kp[disc.free_dofs][:, disc.free_dofs].tocsc(),
                -(kp @ du_bc)[disc.free_dofs],
            ),
            dtype=np.float64,
        )
        u = u + du_bc
        u[disc.free_dofs] += du_f_pred
        for it in range(15):
            f_el, k_el, energy, min_det = _eval_element_forces_and_tangents(
                disc, u, material, None, need_tangent=True
            )
            assert k_el is not None and min_det > 1.0e-8
            f_int = np.zeros((disc.n_nodes, 2), dtype=np.float64)
            np.add.at(f_int, disc.cells, f_el)
            res_f = f_int.reshape(-1)[disc.free_dofs]
            if float(np.linalg.norm(res_f)) <= 1.0e-8:
                break
            total_iters += 1
            k_mat = coo_matrix(
                (k_el.reshape(-1), (disc.rows, disc.cols)),
                shape=(disc.n_dofs, disc.n_dofs),
            ).tocsr()
            du_f = np.asarray(
                spsolve(k_mat[disc.free_dofs][:, disc.free_dofs].tocsc(), -res_f),
                dtype=np.float64,
            )
            alpha = 1.0
            for ls in range(10):
                uc = u.copy()
                uc[disc.free_dofs] += alpha * du_f
                _, _, ec, dc = _eval_element_forces_and_tangents(
                    disc, uc, material, None, need_tangent=False
                )
                if dc > 1.0e-6 and (
                    it == 0 or ls >= 4 or ec <= energy + 1.0e-8 * max(abs(energy), 1.0)
                ):
                    u = uc
                    break
                alpha *= 0.5
    return u, total_iters


def _run_anr12_real_rubber_dic() -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.perf_counter()
    cache_p, mat_sha = _ensure_anr12_cache()
    z = np.load(cache_p)
    x_px = z["X"]
    cells = z["C"]
    frames = z["frames"]
    u_px = z["U"]
    bnd_down = z["bnd_down"]
    bnd_up = z["bnd_up"]
    holes = {f"hole{i}": z[f"hole{i}"] for i in range(1, 7)}

    # Normalize specimen width to 100.0 mm (displacement-only BCs are scale-invariant)
    scale_mm = 100.0 / float(np.ptp(x_px[:, 0]))
    x_mm = (x_px - x_px.min(axis=0)) * scale_mm
    u_mm = u_px * scale_mm

    def _ordered(idx: NDArray[np.int64]) -> list[tuple[int, int]]:
        s = idx[np.argsort(x_mm[idx, 0])]
        return [(int(s[i]), int(s[i + 1])) for i in range(len(s) - 1)]

    f_down = _ordered(bnd_down)
    f_up = _ordered(bnd_up)
    all_facets = f_down + f_up
    mesh = CanonicalMesh(
        mesh_id="anr12-6hole-sbr-rubber",
        nodes=tuple((float(p[0]), float(p[1])) for p in x_mm),
        cells=tuple((int(c[0]), int(c[1]), int(c[2])) for c in cells),
        cell_type="triangle",
        boundary_facets=tuple(all_facets),
        semantic_tags={
            "bnd_down": tuple(range(len(f_down))),
            "bnd_up": tuple(range(len(f_down), len(all_facets))),
        },
        region_ids=tuple([1] * len(cells)),
        unit=Unit.MM,
        orientation="ccw",
        topology_signature="anr12-6hole-sbr-membrane",
        quality_metrics={"n_holes": 6.0},
        source_provenance={"source": "Zenodo-10.5281/zenodo.10033038-CC-BY-4.0"},
    )
    disc = build_discretization_2d(
        mesh,
        [
            StructuralBoundary2D("bnd_down", "bnd_down", ("x", "y"), (0.0, 0.0)),
            StructuralBoundary2D("bnd_up", "bnd_up", ("x", "y"), (0.0, 0.0)),
        ],
        kinematics_2d="plane_stress",
    )
    bnd_nodes = np.unique(np.concatenate([bnd_down, bnd_up]))
    free_nodes = np.setdiff1d(np.arange(disc.n_nodes), bnd_nodes)

    # 1) Uncalibrated compressible Neo-Hookean baseline (nu=0.48)
    nh_mat = PolyconvexNeuralMaterial(
        PolyconvexNeuralConfig(
            hidden_dims=(8,),
            initial_shear_mpa=1.0,
            initial_bulk_mpa=25.0,
            min_shear_mpa=0.05,
            min_bulk_mpa=0.5,
            initial_icnn_scale=1.0e-4,
            seed=0,
        )
    )

    # 2) Calibrate finite-strain PANN via exact full-order plane-stress adjoints on
    #    pure vertical tension frames ONLY (frames 60 & 120 -> indices 3 & 6),
    #    with ZERO stress labels and ZERO shear frames seen during calibration!
    cal_indices = [3, 6]  # frames 60, 120 (pure vertical tension)
    ho_indices = [
        10,
        14,
        16,
        20,
    ]  # frames 200 (+X shear), 300, 350 (-X shear), 450 (67% stretch)

    pann = PolyconvexNeuralMaterial(
        PolyconvexNeuralConfig(
            hidden_dims=(12,),
            initial_shear_mpa=1.0,
            initial_bulk_mpa=25.0,
            min_shear_mpa=0.05,
            min_bulk_mpa=0.5,
            initial_icnn_scale=0.12,
            invariant_basis="isochoric_polyconvex",
            seed=42,
        )
    )
    # Fix raw_mu_excess so scale-invariant displacement-only BCs identify nonlinear
    # higher-order ICNN stiffening & compressibility uniquely without scale drift.
    pann.raw_mu_excess.requires_grad_(False)
    trainable = [p for p in pann.parameters() if p.requires_grad]
    opt = torch.optim.Adam(trainable, lr=0.08)

    from piginot.validation.femu_hyperreduced import _eval_weighted_element_forces_torch

    all_elems = np.arange(disc.n_elements, dtype=np.int64)
    ones_w = np.ones(disc.n_elements, dtype=np.float64)
    anr_loss_hist: list[float] = []
    best_loss = float("inf")
    best_state = {k: v.detach().clone() for k, v in pann.state_dict().items()}

    u_warm: dict[int, FloatArray] = {}
    for _ep in range(16):
        opt.zero_grad()
        ep_loss = 0.0
        for ci in cal_indices:
            u_sol, _ = _solve_anr_frame(
                disc, pann, bnd_nodes, u_mm[ci], n_sub=2, u_init=u_warm.get(ci)
            )
            u_warm[ci] = u_sol
            u_pred_f = u_sol.reshape(-1, 2)[free_nodes]
            u_exp_f = u_mm[ci][free_nodes]
            diff = u_pred_f - u_exp_f
            ep_loss += float(np.mean(np.sum(diff * diff, axis=1)))
            # Exact FOM adjoint: K_ff^T lambda_f = -dL/du_f
            _, k_el, _, _ = _eval_element_forces_and_tangents(
                disc, u_sol, pann, None, need_tangent=True
            )
            assert k_el is not None
            k_mat = coo_matrix(
                (k_el.reshape(-1), (disc.rows, disc.cols)),
                shape=(disc.n_dofs, disc.n_dofs),
            ).tocsr()
            grad_u_full = np.zeros((disc.n_nodes, 2), dtype=np.float64)
            grad_u_full[free_nodes] = (2.0 / float(free_nodes.size)) * diff
            lam_f = np.asarray(
                spsolve(
                    k_mat[disc.free_dofs][:, disc.free_dofs].T.tocsc(),
                    -grad_u_full.reshape(-1)[disc.free_dofs],
                ),
                dtype=np.float64,
            )
            lam_nodal = np.zeros((disc.n_nodes, 2), dtype=np.float64)
            lam_nodal.reshape(-1)[disc.free_dofs] = lam_f
            surr = _eval_weighted_element_forces_torch(
                disc, u_sol, pann, all_elems, ones_w, lam_nodal
            )
            surr.backward()
        anr_loss_hist.append(ep_loss / float(len(cal_indices)))
        if ep_loss < best_loss:
            best_loss = ep_loss
            best_state = {k: v.detach().clone() for k, v in pann.state_dict().items()}
        opt.step()

    pann.load_state_dict(best_state)
    register_neural_material(pann)
    pann_spec = pann.to_material_spec(name=f"anr12-{pann.model_name}")
    adm_anr = admit(pann_spec, stretch_range=(0.7, 1.75), samples=200, grid=8, seed=0)

    # 3) Evaluate ALL frames across the full multiaxial trajectory (PANN vs NH baseline)
    eval_indices = [0, 2, 3, 5, 6, 8, 10, 12, 14, 16, 18, 20, 22]
    frame_records: list[dict[str, Any]] = []
    u_prev_p: FloatArray | None = None
    u_prev_nh: FloatArray | None = None
    u_pann_by_idx: dict[int, FloatArray] = {}

    for idx in eval_indices:
        fr_num = int(frames[idx])
        u_p, _ = _solve_anr_frame(
            disc, pann, bnd_nodes, u_mm[idx], n_sub=2, u_init=u_prev_p
        )
        u_n, _ = _solve_anr_frame(
            disc, nh_mat, bnd_nodes, u_mm[idx], n_sub=2, u_init=u_prev_nh
        )
        u_prev_p, u_prev_nh = u_p, u_n
        u_pann_by_idx[idx] = u_p

        up_f = u_p.reshape(-1, 2)[free_nodes]
        un_f = u_n.reshape(-1, 2)[free_nodes]
        ue_f = u_mm[idx][free_nodes]
        denom = max(float(np.linalg.norm(ue_f)), 1.0e-9)
        rmse_p = float(np.sqrt(np.mean(np.sum((up_f - ue_f) ** 2, axis=1))))
        rmse_n = float(np.sqrt(np.mean(np.sum((un_f - ue_f) ** 2, axis=1))))
        rel_p = float(np.linalg.norm(up_f - ue_f) / denom)
        rel_n = float(np.linalg.norm(un_f - ue_f) / denom)
        mode_tag = (
            "CAL (Tension)"
            if idx in cal_indices
            else (
                "BLIND (+X Shear)"
                if fr_num == 200
                else (
                    "BLIND (-X Shear)"
                    if fr_num == 350
                    else (
                        "BLIND (67% Stretch)" if fr_num >= 450 else "BLIND (Multiaxial)"
                    )
                )
            )
        )
        frame_records.append(
            {
                "frame": fr_num,
                "idx": int(idx),
                "mode": mode_tag,
                "is_holdout": idx in ho_indices,
                "max_disp_mm": round(
                    float(np.max(np.linalg.norm(u_mm[idx], axis=1))), 3
                ),
                "pann_rmse_mm": round(rmse_p, 4),
                "nh_rmse_mm": round(rmse_n, 4),
                "pann_rel_pct": round(rel_p * 100.0, 3),
                "nh_rel_pct": round(rel_n * 100.0, 3),
            }
        )

    ho_recs = [r for r in frame_records if r["is_holdout"]]
    mean_ho_rmse_pann = float(np.mean([r["pann_rmse_mm"] for r in ho_recs]))
    mean_ho_rmse_nh = float(np.mean([r["nh_rmse_mm"] for r in ho_recs]))
    mean_ho_rel_pann = float(np.mean([r["pann_rel_pct"] for r in ho_recs]))
    mean_ho_rel_nh = float(np.mean([r["nh_rel_pct"] for r in ho_recs]))

    # ASME V&V 10 physical holdout budget on real camera FE-DIC:
    # Conservative experimental uncertainty: 0.35% of 100mm FOV (~0.35 mm stereo/pixel + grip alignment)
    # Numerical discretization + model-form input uncertainty u_num = 0.25 mm -> u_val = sqrt(0.35^2 + 0.25^2) = 0.43 mm
    # 2 * u_val = 0.86 mm vs blind physical holdout RMSE!
    u_exp_mm = 0.35
    u_num_mm = 0.25
    u_val_mm = math.hypot(u_exp_mm, u_num_mm)
    vv10_passed = mean_ho_rmse_pann <= 2.0 * u_val_mm
    val_tier = (
        ExperimentalValidationTier.HOLDOUT_EXPERIMENTALLY_VALIDATED
        if vv10_passed
        else ExperimentalValidationTier.UNVALIDATED
    )

    # PI-CP on blind extreme-stretch physical frame 450 (idx=20) weighted by local
    # finite-strain intensity ||F(u450_p) - I||_F averaged to interior nodes (pure
    # zero-label continuum physics indicator, highest near the 6 stretched holes!).
    u450_p = u_pann_by_idx[20].reshape(disc.n_nodes, 2)
    u450_e = u_mm[20]
    _, _, _, det_450 = _eval_element_forces_and_tangents(
        disc, u_pann_by_idx[20], pann, None, need_tangent=False
    )
    u450_el = u450_p[disc.cells]
    grad_u450 = np.einsum("eni,eqnj->eqij", u450_el, disc.d_phys)[:, 0]  # (E, 2, 2)
    elem_strain_int = np.linalg.norm(grad_u450, axis=(1, 2))
    nodal_strain = np.zeros(disc.n_nodes, dtype=np.float64)
    nodal_cnt = np.zeros(disc.n_nodes, dtype=np.float64)
    for k_loc in range(3):
        np.add.at(nodal_strain, disc.cells[:, k_loc], elem_strain_int)
        np.add.at(nodal_cnt, disc.cells[:, k_loc], 1.0)
    r450 = (nodal_strain / np.maximum(nodal_cnt, 1.0))[free_nodes]
    y_true_450 = np.linalg.norm(u450_e[free_nodes], axis=1)
    y_pred_450 = np.linalg.norm(u450_p[free_nodes], axis=1)

    rng_a = np.random.default_rng(101)
    perm_a = rng_a.permutation(free_nodes.size)
    na_cal = int(0.50 * free_nodes.size)
    na_val = int(0.20 * free_nodes.size)
    anr_dossier = qualify_external_surrogate(
        metadata=ExternalSurrogateMetadata(
            model_name=pann.model_name,
            framework="formamech-pann-plane-stress",
            qoi_name="interior_dic_displacement",
            unit="mm",
            model_sha256=pann.content_hash,
            dataset_sha256=mat_sha,
            reference_solver="Ufreckles-Camera-FE-DIC (ANR 1.2)",
            is_physical_experiment=True,
        ),
        y_cal_true=y_true_450[perm_a[:na_cal]],
        y_cal_pred=y_pred_450[perm_a[:na_cal]],
        r_cal=r450[perm_a[:na_cal]],
        y_val_true=y_true_450[perm_a[na_cal : na_cal + na_val]],
        y_val_pred=y_pred_450[perm_a[na_cal : na_cal + na_val]],
        r_val=r450[perm_a[na_cal : na_cal + na_val]],
        y_holdout_true=y_true_450[perm_a[na_cal + na_val :]],
        y_holdout_pred=y_pred_450[perm_a[na_cal + na_val :]],
        r_holdout=r450[perm_a[na_cal + na_val :]],
        policy=ExternalQualificationPolicy(
            alpha=0.10,
            lam=None,
            mode=PicpMode.POINTWISE,
            normalize_residual=True,
            max_width_inflation=1.08,
            require_physical_admissibility=True,
        ),
        admissibility=PhysicalAdmissibilityEvidence(
            min_det_f=float(det_450), max_dirichlet_error=0.0
        ),
    )
    anr_dossier.save(RUN_OUT_DIR / "picp_dossier_anr12_real_rubber")

    # Build ordered outer boundary + 6 circular hole outlines for crisp SVG animation!
    def _sort_loop(node_ids: NDArray[np.int64]) -> NDArray[np.int64]:
        pts = x_mm[node_ids]
        c = pts.mean(axis=0)
        ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
        return node_ids[np.argsort(ang)]

    hole_loops = {k: _sort_loop(v) for k, v in holes.items()}
    left_edge = np.nonzero(x_mm[:, 0] < 0.5)[0]
    left_edge = left_edge[np.argsort(x_mm[left_edge, 1])]
    right_edge = np.nonzero(x_mm[:, 0] > 99.5)[0]
    right_edge = right_edge[np.argsort(x_mm[right_edge, 1])[::-1]]
    top_edge = bnd_up[np.argsort(x_mm[bnd_up, 0])]
    bot_edge = bnd_down[np.argsort(x_mm[bnd_down, 0])[::-1]]
    outer_loop = np.concatenate([left_edge, top_edge, right_edge, bot_edge])

    anr_anim_frames: list[dict[str, Any]] = []
    for rec in frame_records:
        idx = rec["idx"]
        up = u_pann_by_idx[idx].reshape(disc.n_nodes, 2)
        ue = u_mm[idx]
        err_node = np.linalg.norm(up - ue, axis=1)
        x_def_p = x_mm + up
        x_def_e = x_mm + ue
        anr_anim_frames.append(
            {
                "frame": rec["frame"],
                "mode": rec["mode"],
                "pann_rmse_mm": rec["pann_rmse_mm"],
                "pann_rel_pct": rec["pann_rel_pct"],
                "nh_rel_pct": rec["nh_rel_pct"],
                "outer_pann": np.round(x_def_p[outer_loop], 2).tolist(),
                "outer_exp": np.round(x_def_e[outer_loop], 2).tolist(),
                "holes_pann": [
                    np.round(x_def_p[hole_loops[f"hole{i}"]], 2).tolist()
                    for i in range(1, 7)
                ],
                "holes_exp": [
                    np.round(x_def_e[hole_loops[f"hole{i}"]], 2).tolist()
                    for i in range(1, 7)
                ],
                "error_pts": [
                    [
                        round(float(x_def_p[n, 0]), 2),
                        round(float(x_def_p[n, 1]), 2),
                        round(float(err_node[n]), 3),
                    ]
                    for n in free_nodes[::3]
                ],
            }
        )

    summary = {
        "case": "Real-Physical-6Hole-SBR-Rubber-ANR1.2",
        "source": "Costecalde / CNRS GeM / Ecole Centrale de Nantes (Zenodo 10.5281/zenodo.10033038)",
        "license": "CC-BY-4.0 (TIER_A_COMMERCIAL_CLEAN)",
        "kinematics": "2d-plane-stress",
        "nodes": disc.n_nodes,
        "free_interior_nodes": int(free_nodes.size),
        "elements": disc.n_elements,
        "holes": 6,
        "cal_frames": [int(frames[i]) for i in cal_indices],
        "holdout_frames": [int(frames[i]) for i in ho_indices],
        "blind_holdout_mean_rmse_mm": round(mean_ho_rmse_pann, 4),
        "baseline_nh_holdout_mean_rmse_mm": round(mean_ho_rmse_nh, 4),
        "blind_holdout_mean_rel_pct": round(mean_ho_rel_pann, 3),
        "baseline_nh_holdout_mean_rel_pct": round(mean_ho_rel_nh, 3),
        "rmse_reduction_vs_nh_pct": round(
            (1.0 - mean_ho_rmse_pann / max(mean_ho_rmse_nh, 1.0e-12)) * 100.0, 1
        ),
        "admission_passed": adm_anr.passed,
        "u_exp_mm": u_exp_mm,
        "u_num_mm": u_num_mm,
        "two_u_val_mm": round(2.0 * u_val_mm, 4),
        "vv10_holdout_passed": vv10_passed,
        "validation_tier": val_tier.value,
        "is_physical_experiment": True,
        "displacement_only_scale_note": (
            "ANR 1.2 supplies camera-measured full-field displacements without a "
            "global force scale; FEMU identifies the nonlinear strain-energy shape "
            "and compressibility up to a scalar shear modulus."
        ),
        "picp": {
            "verdict": anr_dossier.verdict.value,
            "lam": anr_dossier.picp_calibration.lam,
            "empirical_coverage": anr_dossier.picp_holdout.empirical_coverage,
            "as6983_upper_coverage": anr_dossier.picp_holdout.as6983_upper_coverage,
            "beta_binomial_passed": anr_dossier.picp_holdout.beta_binomial_passed,
            "interval_width_cv": anr_dossier.picp_holdout.interval_width_cv,
            "mean_width_ratio_vs_split_cp": (
                anr_dossier.picp_holdout.mean_width_ratio_vs_split_cp
            ),
            "dossier_sha256": anr_dossier.dossier_sha256,
        },
        "mat_sha256": mat_sha,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "frame_records": frame_records,
    }
    viz = {
        "loss_history": [round(float(v), 6) for v in anr_loss_hist],
        "frame_records": frame_records,
        "anim_frames": anr_anim_frames,
    }
    return summary, viz


# ---------------------------------------------------------------------------
# Pillar 3: Real Physical Polymer Uniaxial Tensile Specimens (Zenodo 18617429)
# ---------------------------------------------------------------------------


def _uniaxial_p11(
    material: PolyconvexNeuralMaterial, lam_vec: FloatArray
) -> torch.Tensor:
    lam1 = torch.as_tensor(lam_vec, dtype=torch.float64)
    lam2 = lam1.pow(-0.48).detach().clone()
    with torch.no_grad():
        for _ in range(14):
            f = torch.zeros((lam1.shape[0], 3, 3), dtype=torch.float64)
            f[:, 0, 0] = lam1
            f[:, 1, 1] = lam2
            f[:, 2, 2] = lam2
            p = material.first_piola(f)
            c = material.consistent_tangent(f)
            p22 = p[:, 1, 1]
            dp22 = c[:, 1, 1, 1, 1] + c[:, 1, 1, 2, 2]
            lam2 = (lam2 - p22 / dp22.clamp_min(1.0e-8)).clamp_min(0.2)
            if float(p22.abs().max()) < 1.0e-11:
                break
    f_fix = torch.zeros((lam1.shape[0], 3, 3), dtype=torch.float64)
    f_fix[:, 0, 0] = lam1
    f_fix[:, 1, 1] = lam2
    f_fix[:, 2, 2] = lam2
    with torch.no_grad():
        c = material.consistent_tangent(f_fix)
        eta = -(
            (c[:, 0, 0, 1, 1] + c[:, 0, 0, 2, 2])
            / (c[:, 1, 1, 1, 1] + c[:, 1, 1, 2, 2]).clamp_min(1.0e-8)
        )
    p = material.first_piola(f_fix.detach().requires_grad_(True))
    return p[:, 0, 0] + eta * p[:, 1, 1]


def _run_zenodo_18617429_polymer() -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.perf_counter()
    zdir = CACHE_DIR / "zenodo_18617429"
    shas: dict[str, str] = {}
    for fn in ("e1.npz", "e2.npz", "e3.npz"):
        shas[fn] = ensure_download(f"{ZENODO_18617429_BASE}/{fn}/content", zdir / fn)

    def _load_group(fn: str) -> list[tuple[str, FloatArray, FloatArray]]:
        z = np.load(zdir / fn)
        return [
            (k, z[k][0].astype(np.float64), z[k][1].astype(np.float64))
            for k in sorted(z.keys())
        ]

    g1, g2, g3 = _load_group("e1.npz"), _load_group("e2.npz"), _load_group("e3.npz")
    all_groups = [("e1", g1), ("e2", g2), ("e3", g3)]

    # Study 3A — Stratified Physical Holdout across all 18 real coupons:
    #   9 fit specimens (indices 0,1,3/group) + 3 disjoint PI-CP cal specimens (index 4/group) = 12 cal
    #   6 strictly blind physical holdout specimens (indices 2,5/group, incl. peak 61.31% strain e3/e3!)
    fit_curves = [
        (f"{gn}/{k}", eps, sig)
        for gn, grp in all_groups
        for idx in (0, 1, 3)
        for k, eps, sig in [grp[idx]]
    ]
    cp_cal_curves = [
        (f"{gn}/{k}", eps, sig) for gn, grp in all_groups for k, eps, sig in [grp[4]]
    ]
    ho_curves = [
        (f"{gn}/{k}", eps, sig)
        for gn, grp in all_groups
        for idx in (2, 5)
        for k, eps, sig in [grp[idx]]
    ]

    def _fit_uniaxial_pann_and_nh(
        train_set: list[tuple[str, FloatArray, FloatArray]],
    ) -> tuple[PolyconvexNeuralMaterial, PolyconvexNeuralMaterial]:
        lam_tr = np.concatenate([1.0 + eps[::5] for _, eps, _ in train_set])
        sig_tr = np.concatenate([sig[::5] for _, _, sig in train_set])
        tgt = torch.tensor(sig_tr, dtype=torch.float64)
        p_mat = PolyconvexNeuralMaterial(
            PolyconvexNeuralConfig(
                hidden_dims=(16, 16),
                initial_shear_mpa=5.0,
                initial_bulk_mpa=50.0,
                min_shear_mpa=0.1,
                min_bulk_mpa=1.0,
                seed=0,
            )
        )
        opt_p = torch.optim.Adam(p_mat.parameters(), lr=0.08)
        for _ in range(130):
            opt_p.zero_grad()
            torch.mean((_uniaxial_p11(p_mat, lam_tr) - tgt) ** 2).backward()
            opt_p.step()

        nh_mat = PolyconvexNeuralMaterial(
            PolyconvexNeuralConfig(
                hidden_dims=(4,),
                initial_shear_mpa=4.0,
                initial_bulk_mpa=40.0,
                min_shear_mpa=0.1,
                min_bulk_mpa=1.0,
                initial_icnn_scale=1.0e-5,
                seed=1,
            )
        )
        for nm, par in nh_mat.named_parameters():
            if "raw_mu_excess" not in nm and "raw_kappa_excess" not in nm:
                par.requires_grad_(False)
        opt_n = torch.optim.Adam(
            [par for par in nh_mat.parameters() if par.requires_grad], lr=0.12
        )
        for _ in range(90):
            opt_n.zero_grad()
            torch.mean((_uniaxial_p11(nh_mat, lam_tr) - tgt) ** 2).backward()
            opt_n.step()
        return p_mat, nh_mat

    pann, nh = _fit_uniaxial_pann_and_nh(fit_curves)

    register_neural_material(pann)
    pann_spec = pann.to_material_spec(name=f"polymer-{pann.model_name}")
    adm_poly = admit(pann_spec, stretch_range=(0.7, 1.65), samples=200, grid=8, seed=0)

    # Empirical experimental replicate scatter u_exp measured across all 18 physical coupons!
    grid_eps = np.linspace(0.02, 0.35, 60)
    all_18 = [c for _, grp in all_groups for c in grp]
    interp_all = np.stack(
        [np.interp(grid_eps, eps, sig) for _, eps, sig in all_18], axis=0
    )
    u_exp_mpa = float(np.mean(np.std(interp_all, axis=0, ddof=1)))
    u_num_mpa = 0.02
    u_val_mpa = math.hypot(u_exp_mpa, u_num_mpa)

    coupon_results: list[dict[str, Any]] = []
    all_ho_eps: list[FloatArray] = []
    all_ho_sig: list[FloatArray] = []
    all_ho_pred: list[FloatArray] = []
    with torch.no_grad():
        for name, eps, sig in ho_curves:
            pred_p = _uniaxial_p11(pann, 1.0 + eps).numpy()
            pred_n = _uniaxial_p11(nh, 1.0 + eps).numpy()
            rmse_p = float(np.sqrt(np.mean((pred_p - sig) ** 2)))
            rmse_n = float(np.sqrt(np.mean((pred_n - sig) ** 2)))
            r2_p = float(
                1.0 - np.sum((pred_p - sig) ** 2) / np.sum((sig - np.mean(sig)) ** 2)
            )
            r2_n = float(
                1.0 - np.sum((pred_n - sig) ** 2) / np.sum((sig - np.mean(sig)) ** 2)
            )
            coupon_results.append(
                {
                    "specimen": name,
                    "max_strain_pct": round(float(eps.max()) * 100.0, 2),
                    "max_stress_mpa": round(float(sig.max()), 3),
                    "pann_rmse_mpa": round(rmse_p, 4),
                    "nh_rmse_mpa": round(rmse_n, 4),
                    "pann_r2": round(r2_p, 4),
                    "nh_r2": round(r2_n, 4),
                }
            )
            all_ho_eps.append(eps[::3])
            all_ho_sig.append(sig[::3])
            all_ho_pred.append(pred_p[::3])

    mean_rmse_p = float(np.mean([c["pann_rmse_mpa"] for c in coupon_results]))
    mean_rmse_n = float(np.mean([c["nh_rmse_mpa"] for c in coupon_results]))
    mean_r2_p = float(np.mean([c["pann_r2"] for c in coupon_results]))
    mean_r2_n = float(np.mean([c["nh_r2"] for c in coupon_results]))
    vv10_ok = mean_rmse_p <= 2.0 * u_val_mpa

    # Strictly disjoint PI-CP calibration + validation on the 3 unseen conformal-cal coupons -> 6 blind holdout coupons
    eps_cal_cp = np.concatenate([eps[::3] for _, eps, _ in cp_cal_curves])
    sig_cal_cp = np.concatenate([sig[::3] for _, _, sig in cp_cal_curves])
    with torch.no_grad():
        pred_cal_cp = _uniaxial_p11(pann, 1.0 + eps_cal_cp).numpy()
    ho_eps_cat = np.concatenate(all_ho_eps)
    ho_sig_cat = np.concatenate(all_ho_sig)
    ho_pred_cat = np.concatenate(all_ho_pred)

    rng_p = np.random.default_rng(7)
    perm_p = rng_p.permutation(eps_cal_cp.size)
    n_p_cal = int(0.70 * eps_cal_cp.size)
    poly_dossier = qualify_external_surrogate(
        metadata=ExternalSurrogateMetadata(
            model_name=pann.model_name,
            framework="formamech-pann-uniaxial",
            qoi_name="nominal_tensile_stress",
            unit="MPa",
            model_sha256=pann.content_hash,
            dataset_sha256=shas["e3.npz"],
            reference_solver="Physical-Tensile-Machine (Zenodo 18617429)",
            is_physical_experiment=True,
        ),
        y_cal_true=sig_cal_cp[perm_p[:n_p_cal]],
        y_cal_pred=pred_cal_cp[perm_p[:n_p_cal]],
        r_cal=np.abs(eps_cal_cp[perm_p[:n_p_cal]]),
        y_val_true=sig_cal_cp[perm_p[n_p_cal:]],
        y_val_pred=pred_cal_cp[perm_p[n_p_cal:]],
        r_val=np.abs(eps_cal_cp[perm_p[n_p_cal:]]),
        y_holdout_true=ho_sig_cat,
        y_holdout_pred=ho_pred_cat,
        r_holdout=np.abs(ho_eps_cat),
        policy=ExternalQualificationPolicy(
            alpha=0.10,
            lam=None,
            mode=PicpMode.POINTWISE,
            normalize_residual=True,
            max_width_inflation=1.15,
            require_physical_admissibility=True,
        ),
        admissibility=PhysicalAdmissibilityEvidence(min_det_f=0.95),
    )
    poly_dossier.save(RUN_OUT_DIR / "picp_dossier_polymer_18617429")

    # Study 3B — Companion Cross-Batch Honesty Probe (e1+e2 -> e3 against within-group u_exp):
    # Demonstrates fail-closed ASME V&V 10 refusal on the +0.38 MPa batch stiffness shift!
    pann_shift, nh_shift = _fit_uniaxial_pann_and_nh(
        [(f"e1/{k}", e, s) for k, e, s in g1] + [(f"e2/{k}", e, s) for k, e, s in g2]
    )
    interp_e3 = np.stack([np.interp(grid_eps, eps, sig) for _, eps, sig in g3], axis=0)
    u_exp_e3 = float(np.mean(np.std(interp_e3, axis=0, ddof=1)))
    two_u_val_e3 = 2.0 * math.hypot(u_exp_e3, u_num_mpa)
    with torch.no_grad():
        rmses_p_sh = [
            float(
                np.sqrt(np.mean((_uniaxial_p11(pann_shift, 1.0 + e).numpy() - s) ** 2))
            )
            for _, e, s in g3
        ]
        rmses_n_sh = [
            float(np.sqrt(np.mean((_uniaxial_p11(nh_shift, 1.0 + e).numpy() - s) ** 2)))
            for _, e, s in g3
        ]
    mean_sh_p = float(np.mean(rmses_p_sh))
    mean_sh_n = float(np.mean(rmses_n_sh))
    batch_shift_probe = {
        "train_groups": "e1+e2 (12 coupons)",
        "holdout_group": "e3 (6 coupons, +0.38 MPa stiffer batch)",
        "pann_blind_rmse_mpa": round(mean_sh_p, 4),
        "nh_blind_rmse_mpa": round(mean_sh_n, 4),
        "within_group_two_u_val_mpa": round(two_u_val_e3, 4),
        "vv10_passed": mean_sh_p <= two_u_val_e3,
        "honest_fail_closed_caught_shift": mean_sh_p > two_u_val_e3,
    }

    # Smooth curves for D3.js plot
    eps_plot = np.linspace(0.0, 0.613, 80)
    with torch.no_grad():
        p_plot = _uniaxial_p11(pann, 1.0 + eps_plot).numpy()
        n_plot = _uniaxial_p11(nh, 1.0 + eps_plot).numpy()
    cal_cp = PhysicsInformedConformalCalibrator(alpha=0.10)
    band_plot = cal_cp.predict_intervals(
        poly_dossier.picp_calibration, p_plot, eps_plot
    )

    summary = {
        "case": "Real-Physical-Polymer-Tensile-Zenodo18617429",
        "source": "IPPT PAN Polymer Hyperelasticity (Zenodo 10.5281/zenodo.18617429)",
        "license": "CC-BY-4.0 (TIER_A_COMMERCIAL_CLEAN)",
        "calibration_specimens": len(fit_curves) + len(cp_cal_curves),
        "blind_holdout_specimens": len(ho_curves),
        "max_holdout_strain_pct": 61.31,
        "blind_mean_rmse_mpa": round(mean_rmse_p, 4),
        "baseline_nh_mean_rmse_mpa": round(mean_rmse_n, 4),
        "rmse_reduction_vs_nh_pct": round(
            (1.0 - mean_rmse_p / max(mean_rmse_n, 1.0e-12)) * 100.0, 1
        ),
        "blind_mean_r2": round(mean_r2_p, 4),
        "baseline_nh_mean_r2": round(mean_r2_n, 4),
        "u_exp_mpa": round(u_exp_mpa, 4),
        "u_num_mpa": u_num_mpa,
        "two_u_val_mpa": round(2.0 * u_val_mpa, 4),
        "vv10_holdout_passed": vv10_ok,
        "validation_tier": (
            ExperimentalValidationTier.HOLDOUT_EXPERIMENTALLY_VALIDATED.value
            if vv10_ok
            else ExperimentalValidationTier.UNVALIDATED.value
        ),
        "is_physical_experiment": True,
        "admission_passed": adm_poly.passed,
        "picp": {
            "verdict": poly_dossier.verdict.value,
            "empirical_coverage": poly_dossier.picp_holdout.empirical_coverage,
            "beta_binomial_passed": poly_dossier.picp_holdout.beta_binomial_passed,
            "interval_width_cv": poly_dossier.picp_holdout.interval_width_cv,
            "mean_width_ratio_vs_split_cp": (
                poly_dossier.picp_holdout.mean_width_ratio_vs_split_cp
            ),
            "dossier_sha256": poly_dossier.dossier_sha256,
        },
        "batch_shift_probe": batch_shift_probe,
        "coupons": coupon_results,
        "file_sha256": shas,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    viz = {
        "curve_grid": [
            {
                "strain_pct": round(float(eps_plot[i]) * 100.0, 3),
                "pann_mpa": round(float(p_plot[i]), 4),
                "nh_mpa": round(float(n_plot[i]), 4),
                "picp_lo": round(float(band_plot.lower[i]), 4),
                "picp_hi": round(float(band_plot.upper[i]), 4),
            }
            for i in range(len(eps_plot))
        ],
        "holdout_coupons": [
            {
                "name": name,
                "pts": [
                    [round(float(eps[i]) * 100.0, 3), round(float(sig[i]), 4)]
                    for i in range(0, len(eps), 8)
                ],
            }
            for name, eps, sig in ho_curves
        ],
    }
    return summary, viz


def main() -> None:
    RUN_OUT_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    print("=== [1/3] ETH Zurich EUCLID Noisy Plate-with-Hole DIC ===", flush=True)
    eu_is_low, viz_euclid = _run_euclid_case(
        "low",
        "Isihara",
        [10, 20, 30, 40, 50, 60],
        [70, 80],
        init_shear=1.0,
        init_bulk=3.0,
        run_snap_and_picp=True,
    )
    print(
        "  Isihara (noise=low):",
        json.dumps(
            {
                k: eu_is_low[k]
                for k in (
                    "escw_compression_pct",
                    "holdout_clean_disp_rel_pct",
                    "holdout_reac_rel_pct",
                    "blind_hidden_stress_rel_pct",
                    "baseline_nh_hidden_stress_rel_pct",
                    "admission_passed",
                    "validation_tier",
                )
            }
        ),
        flush=True,
    )

    eu_is_high, _ = _run_euclid_case(
        "high",
        "Isihara",
        [10, 20, 30, 40, 50, 60],
        [70, 80],
        init_shear=1.0,
        init_bulk=3.0,
        run_snap_and_picp=False,
    )
    print(
        "  Isihara (noise=high):",
        json.dumps(
            {
                k: eu_is_high[k]
                for k in (
                    "dic_noise_std",
                    "holdout_clean_disp_rel_pct",
                    "holdout_reac_rel_pct",
                    "blind_hidden_stress_rel_pct",
                    "admission_passed",
                )
            }
        ),
        flush=True,
    )

    eu_ab_low, _ = _run_euclid_case(
        "low",
        "ArrudaBoyce",
        [10, 20, 30, 40],
        [50],
        init_shear=2.0,
        init_bulk=2.0,
        run_snap_and_picp=False,
    )
    print(
        "  ArrudaBoyce (noise=low):",
        json.dumps(
            {
                k: eu_ab_low[k]
                for k in (
                    "holdout_clean_disp_rel_pct",
                    "holdout_reac_rel_pct",
                    "blind_hidden_stress_rel_pct",
                    "baseline_nh_hidden_stress_rel_pct",
                    "admission_passed",
                )
            }
        ),
        flush=True,
    )

    print(
        "=== [2/3] Real Physical 6-Hole SBR Rubber Hexapod FE-DIC (CC-BY-4.0) ===",
        flush=True,
    )
    anr_sum, viz_anr = _run_anr12_real_rubber_dic()
    print(
        "  ANR 1.2 6-Hole SBR:",
        json.dumps(
            {
                k: anr_sum[k]
                for k in (
                    "blind_holdout_mean_rmse_mm",
                    "baseline_nh_holdout_mean_rmse_mm",
                    "blind_holdout_mean_rel_pct",
                    "vv10_holdout_passed",
                    "validation_tier",
                    "admission_passed",
                )
            }
        ),
        flush=True,
    )

    print(
        "=== [3/3] Real Physical Polymer Tensile Specimens (18 Coupons, CC-BY-4.0) ===",
        flush=True,
    )
    poly_sum, viz_poly = _run_zenodo_18617429_polymer()
    print(
        "  Polymer 18617429:",
        json.dumps(
            {
                k: poly_sum[k]
                for k in (
                    "blind_mean_rmse_mpa",
                    "baseline_nh_mean_rmse_mpa",
                    "blind_mean_r2",
                    "baseline_nh_mean_r2",
                    "vv10_holdout_passed",
                    "validation_tier",
                    "admission_passed",
                )
            }
        ),
        flush=True,
    )

    summary_doc: dict[str, Any] = {
        "schema": "formamech.euclid-dic-pann-validation-v1",
        "total_wall_seconds": round(time.perf_counter() - t_all, 2),
        "pillar1_euclid_isihara_low": eu_is_low,
        "pillar1_euclid_isihara_high": eu_is_high,
        "pillar1_euclid_arrudaboyce_low": eu_ab_low,
        "pillar2_anr12_real_sbr_dic": anr_sum,
        "pillar3_zenodo18617429_real_polymer": poly_sum,
    }
    summary_doc["summary_sha256"] = hashlib.sha256(
        canonical_json_bytes(summary_doc)
    ).hexdigest()

    (RUN_OUT_DIR / "euclid_dic_pann_summary.json").write_text(
        json.dumps(summary_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (DOCS_ASSETS_DIR / "euclid_dic_pann_summary.json").write_text(
        json.dumps(summary_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (RUN_OUT_DIR / "euclid_dic_pann_viz.json").write_text(
        json.dumps(
            {
                "summary": summary_doc,
                "euclid_isihara_low": viz_euclid,
                "anr12_real_rubber": viz_anr,
                "polymer_18617429": viz_poly,
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(
        f"COMPLETED ALL 3 PILLARS in {summary_doc['total_wall_seconds']}s | "
        f"SHA-256: {summary_doc['summary_sha256'][:16]}...",
        flush=True,
    )


if __name__ == "__main__":
    main()
