# Tier 1.25 Deterministic PDE Certification (Prager–Synge Hypercircle + Ball Arithmetic)

FormaMech's **Tier 1.25 Deterministic Certifier** (`piginot.certify.hypercircle`,
`piginot.certify.ball_quadrature`) inserts distribution-free, mathematically
guaranteed two-sided PDE error bounds between statistical conformal UQ (Tier 1)
and exact FEM fallback (Tier 2).

## Why Tier 1.25 Is Orthogonal to Conformal Prediction and ASME V&V 10

| Assurance Layer | What It Proves | Required Assumption | What It Never Claims |
| :--- | :--- | :--- | :--- |
| **Tier 0 Physical Admissibility** | `det F > 0`, exact Dirichlet compliance, nonnegative dissipation | None | Equilibrium accuracy |
| **Tier 1 Statistical Conformal (PI-CP)** | Finite-sample marginal coverage $P(Y \in C(X)) \ge 1 - \alpha$ | Exchangeability between calibration and test inputs | Worst-case bound on unseen OOD shapes |
| **Tier 1.25 Prager–Synge + Ball Arithmetic** | Guaranteed two-sided continuum PDE enclosure $J(u) \in [J^-, J^+]$ inclusive of discretization, quadrature, and IEEE-754 rounding error | Verified kinematic & static admissibility inside the declared PDE model (`EXACT_LINEAR_ELLIPTIC` or verified Newton–Kantorovich `h_K < 0.5`) | Fidelity to physical reality (does not replace ASME V&V 10) |
| **ASME V&V 10 Experimental Validation** | Agreement with blind physical measurements (DIC, FOS, X-ray, load cells) | Blind physical coupon holdouts + quantified $u_{\mathrm{exp}}$ | Regulatory authority certification |

## Mathematical Formulation

For linear elliptic elasticity with stiffness tensor $\mathbb{C}$ (or scalar
thermal/ETM conduction with conductivity $k$), given a kinematically admissible
displacement $\hat{\mathbf{u}} \in \mathcal{V}_D$ (enforced via exact ADF
lifting) and a statically admissible equilibrated stress
$\hat{\boldsymbol{\sigma}} \in \mathcal{S}_N$ satisfying
$\nabla \cdot \hat{\boldsymbol{\sigma}} + \mathbf{b} = \mathbf{0}$ in $\Omega$
and $\hat{\boldsymbol{\sigma}}\mathbf{n} = \bar{\mathbf{t}}$ on $\Gamma_N$:

$$
\|\mathbf{u} - \hat{\mathbf{u}}\|_E^2 + \|\boldsymbol{\sigma} - \hat{\boldsymbol{\sigma}}\|_{E^{-1}}^2
= \|\mathbb{C}\boldsymbol{\varepsilon}(\hat{\mathbf{u}}) - \hat{\boldsymbol{\sigma}}\|_{E^{-1}}^2
=: \eta_{\mathrm{PS}}^2.
$$

For any linear goal functional $J(\mathbf{u})$ with dual admissible pair
$(\hat{\mathbf{z}}, \hat{\boldsymbol{\tau}})$ and dual radius $\eta_{\mathrm{PS}}^*$,
evaluating the constitutive mismatch $\mathbf{d}_p = \mathbb{C}\boldsymbol{\varepsilon}(\hat{\mathbf{u}}) - \hat{\boldsymbol{\sigma}}$
and $\mathbf{d}_d = \mathbb{C}\boldsymbol{\varepsilon}(\hat{\mathbf{z}}) - \hat{\boldsymbol{\tau}}$
in outward-rounded IEEE-754 ball arithmetic yields the exact two-sided enclosure:

$$
\left| J(\mathbf{u}) - \left( J(\hat{\mathbf{u}}) + \mathcal{R}(\hat{\mathbf{u}}; \hat{\mathbf{z}})
+ \frac{1}{2}\langle \mathbf{d}_p, \mathbf{d}_d \rangle_{E^{-1}} \right) \right|
\le \frac{1}{2}\left(\eta_{\mathrm{PS}}\,\eta_{\mathrm{PS}}^* + \mathrm{rem}_{\mathrm{ball}}\right).
$$

### Finite-Strain Honesty (`BoundRegime`)

Because frame indifference $W(QF) = W(F)$ prohibits convexity of $W(F)$ in $F$,
FormaMech strictly classifies every Tier 1.25 certificate into one of three regimes:

1. `EXACT_LINEAR_ELLIPTIC` — linear elasticity, steady thermal/ETM conduction, and convex incremental steps.
2. `NONLINEAR_KANTOROVICH_CERTIFIED` — finite-strain nonlinear equilibrium verified via `check_newton_kantorovich_contraction` ($h_K^{\mathrm{upper}} = (\beta \eta_0 L)^{\mathrm{upper}} < \frac{1}{2}$ in ball arithmetic).
3. `TANGENT_LINEARIZED_ESTIMATE` — large-rotation nonlinear tangent estimates without a verified global Lipschitz bound $L$ (cannot elevate a `TrustReceipt` to `VerificationTier.HYPERCIRCLE_CERTIFIED`).

## Quick Usage

```python
import formamech as fm
from piginot.certify import isotropic_compliance_voigt

bound = fm.certify_hypercircle(
    kind="elasticity",
    quad_weights=w_vol,
    primal_stress_voigt=sigma_primal,
    equilibrated_stress_voigt=sigma_equil,
    compliance_matrix_voigt=isotropic_compliance_voigt(210_000.0, 0.3, mode="3d"),
    qoi_primal_value=compliance_hat,
    qoi_name="compliance",
    qoi_unit="N*mm",
    tolerance=0.02,
)
assert bound.admissibility.passed
print(bound.qoi_lower_ball, bound.qoi_upper_ball, bound.relative_half_width)
```

## 3D tetrahedral meshes (`certify_3d_elasticity_cre`)

`piginot.certify.hypercircle_3d_bridge.certify_3d_elasticity_cre` runs the elasticity certificate on a nodal
displacement field of a `TET4` or `TET10` mesh. It is what `certify.check_part_3d`, `verify_cad_physics` over MCP
and the Precision Dial call.

- **The primal side reads the whole element.** Strain and stress are evaluated with the element's own shape
  functions (quadratic on `TET10`, with the isoparametric Jacobian) at a degree-2, 4-point rule. That rule
  integrates the energy of a straight-sided `TET10` field exactly, so the primal energy is the energy of the field
  the solver returned. The energy sum is enclosed in ball arithmetic like the rest of the bound.
- **The upper side is checked, not assumed.** The bound holds only for a statically admissible stress. The bridge
  takes the loads and supports (`traction_bcs`, `dirichlet_bcs`) and measures, for the stress it uses (linear in each
  cell): the divergence in every cell (no body force is assumed), the traction jump across every interior face, and
  the mismatch with the applied traction on every boundary face (loaded faces carry their traction, free faces
  zero, supported components are skipped). The residuals are divided by the largest stress (the divergence is first
  multiplied by the cell size) and passed to the admissibility audit with a relative tolerance of `1e-6`.
- **The lower side holds for any admissible field.** It is the potential energy bound `l(v) - a(v, v)/2` of
  the field `v` it was given, with its held components set exactly to their prescribed values (the largest change
  is reported as `held_components_shift_mm`). It holds whether `v` is a Galerkin solution, a finite-strain solve
  or a surrogate's prediction; a poorer `v` only lowers it.
- **The upper side uses a stress built in exact balance with the loads.** By default the bridge builds one
  (`piginot.certify.equilibrated_stress_3d.equilibrate_stress_3d`) and the interval is
  `[l(v) - a(v, v)/2, 1/2 |sigma*|^2]`, the potential and complementary energy bounds of the linear-elastic strain
  energy. The construction:

    1. A linear-elastic Galerkin solve on the same mesh (one sparse factorisation).
    2. Element-equilibrated tractions on every face (Ladeveze's node-by-node patch systems), so that each cell is
       loaded by a balanced set of polynomial tractions of the element's degree (1 on `TET4`, 2 on `TET10`).
    3. In each cell, a composite equilibrium element: the cell is split at its centroid into four tetrahedra
       (Alfeld split), and a piecewise polynomial stress of that degree with zero divergence, continuous traction
       between the four pieces and exactly those face tractions is taken (double contravariant Piola map, so the
       reference element is computed once).
    4. The complementary energy is then lowered by conjugate gradients over balanced traction patterns around
       each edge, so every iterate stays in balance. Lowering it only tightens the upper side.

  The measured residuals of the result are rounding level (about `1e-14` of the peak stress), so the audit
  passes and the claim can read `HYPERCIRCLE_CERTIFIED`. On a cantilever (24 x 10 x 8 mm, `E = 70 GPa`,
  `nu = 0.3`, clamped at one end and loaded with 5 MPa across the other) the intervals from successive meshes
  are nested:

    | Mesh | Cells | Interval (mJ) | Half width | Build time |
    |---|---:|---|---:|---:|
    | `TET4` | 768 | [9.70, 13.18] | 15.2 % | 1 s |
    | `TET4` | 6 144 | [11.93, 13.13] | 4.8 % | 12 s |
    | `TET4` | 49 152 | [12.74, 13.10] | 1.4 % | 115 s |
    | `TET10` | 96 | [12.77, 13.14] | 1.5 % | 0.5 s |
    | `TET10` | 768 | [12.98, 13.11] | 0.46 % | 5 s |
    | `TET10` | 6 144 | [13.05, 13.09] | 0.17 % | 46 s |

  Times are one CPU core. A coarse `TET10` mesh gives a tighter interval for less work than a fine `TET4` mesh.
- **Where no balanced stress is built, the interval is an estimate and the report says why.** The construction
  covers straight-sided `TET4` and `TET10` cells, supports that hold components at zero, and no body force.
  FormaMech's STEP import meshes `TET10` with straight edges, so parts with curved CAD faces are covered. A `TET10`
  mesh with curved cells (mid-edge nodes moved onto a curved surface, as other meshers do), a support that prescribes a
  non-zero displacement, other cell types or a mesh over `MAX_EQUILIBRATION_CELLS` (60 000) cells fall back to a
  volume-weighted nodal average of the cells' stresses. That stress is not in equilibrium, so the audit fails
  (`SPECIFICATION_CHECK_FAILED`), `passed_tolerance` is false, and the reason is in `dual_stress_note`
  (`tier1_25.dual_stress.note` in a part check report). `equilibrate=False` asks for the fallback. A caller can
  also supply a stress, constant `(E, 6)` or linear per cell `(E, 4, 6)`; it passes only if the measurement
  agrees.
- **What it certifies.** The interval encloses the strain energy of the linear-elastic model of the part. The
  part check solves a compressible Neo-Hookean model equal to it at small strain, so at small strain the two
  energies agree; the certificate says nothing about large-strain effects or about the peak stress.

!!! warning "Before this check"
    Until December 2026 the 3D bridge read only the corner nodes of `TET10` cells and passed zero for the
    equilibrium residuals without measuring them. On `TET10` meshes its interval could miss the solve entirely (a
    cantilever solved at 12.77 mJ was given [30.0, 60.7] mJ), and on every mesh the label `HYPERCIRCLE_CERTIFIED`
    rested on an unchecked assumption. Reports made before then that read `HYPERCIRCLE_CERTIFIED` for a 3D part
    check should be read as `DISCRETE_FEM_VERIFIED` with an energy estimate.
