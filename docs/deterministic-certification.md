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
