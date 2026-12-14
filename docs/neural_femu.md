# Finite-Strain Polyconvex Neural Materials & Hyperreduced FEMU

FormaMech implements clean-room **finite-strain Polyconvex Augmented Neural
Networks (PANN)** coupled with **adaptive POD + Energy-Conserving Sampling and
Weighting (ESCW) hyperreduced Finite Element Model Updating (FEMU)** and exact
reduced adjoint sensitivities (motivated by Holthusen, Knipper & Linka,
[arXiv:2610.31322](https://arxiv.org/abs/2610.31322)).

## Finite-Strain Polyconvex Neural Material (`PolyconvexNeuralMaterial`)

Located in `piginot.materials.neural_polyconvex` (isolated from SciPy/FEM
dependencies to preserve S5/S25 package boundaries), every PANN defines:

$$
W_{\mathrm{PANN}}(F; \theta)
  = \big[\mathcal{N}_\theta(I_1 - 3, I_2 - 3, J + J^{-1} - 2)
         - \mathcal{N}_\theta(0, 0, 0) - n_0 \ln J\big]
  + \frac{\mu_{\mathrm{base}}}{2}(I_1 - 3 - 2 \ln J)
  + \frac{\kappa_{\mathrm{base}}}{4}(J^2 - 1 - 2 \ln J)
$$

where:

- $\mathcal{N}_\theta$ is a $C^\infty$ strictly convex, monotonically non-decreasing
  Input-Convex Neural Network (ICNN) with non-negative weights parameterized via
  `softplus` and shifted-softplus activations.
- $n_0 = 2\alpha_1 + 4\alpha_2 \ge 0$ is computed analytically via exact
  forward-mode chain rule at $x = 0$, enforcing exact zero energy $W(I) = 0$ and
  zero stress $P(I) = 0$ to machine precision without nested autograd graphs.
- By convexity of $\mathcal{N}_\theta$ and AM-GM on principal stretches,
  $W_{\mathrm{PANN}}(F) \ge 0$ everywhere on $\mathrm{GL}_+^3$, objectivity
  $W(QF) = W(F)$, isotropy $W(FQ) = W(F)$, volumetric coercivity as
  $J \to 0^+, +\infty$, unique plane-stress closure ($P_{33} = 0$), and strong
  ellipticity hold for **all** parameter values.
- Models register under content-addressed identifiers `pann-<16 hex>` via
  `register_neural_material` and persist as tamper-checked `safetensors` files
  (`save_neural_material` / `load_neural_material`).

## Adaptive POD + ESCW Hyperreduced FEMU

Located in `piginot.validation.femu_hyperreduced`, the discovery loop identifies
a `PolyconvexNeuralMaterial` directly from inhomogeneous 2D plane-stress or 3D
`TET4`/`TET10` structural displacement (DIC) and reaction-force measurements:

1. **POD Reduced Basis (`PodReducedBasis`):** builds an orthonormal free-DOF
   basis $\Phi \in \mathbb{R}^{n_{\mathrm{free}} \times r}$ with exact unit-load
   Dirichlet lifting.
2. **ESCW Mesh Reduction (`build_escw_reduction`):** selects a sparse element
   subset $\mathcal{E} \subset \{1, \dots, E\}$ with strictly positive weights
   $\xi_e > 0$ via active-set non-negative least squares (`scipy.optimize.nnls`),
   preserving energy consistency and SPD hyperreduced tangents $\tilde{K}_r$.
3. **Exact Reduced Adjoint Sensitivities:** solves one tiny $r \times r$ adjoint
   system $\tilde{K}_r^T \lambda_k = -(\partial \mathcal{L}_k / \partial \hat{q}_k)^T$
   per load step and evaluates $\nabla_\theta \mathcal{L}$ over only the sampled
   elements $\mathcal{E}$ (plus boundary-touching reaction elements). In 2D plane
   stress, an exact implicit-function thickness multiplier $\eta P_{33}$ eliminates
   differentiating through the $P_{33} = 0$ Newton loop.
4. **Adaptive Enrichment:** periodically compares hyperreduced predictions against
   full-order FEM and expands $(\Phi, \mathcal{E}, \xi)$ whenever drift exceeds
   `rom_error_tolerance`.

## ASME V&V 10 Epistemic Discipline

- `CALIBRATION` and `VALIDATION_HOLDOUT` specimen IDs are strictly partitioned;
  any overlap is refused fail-closed.
- Synthetic FEMU discovery runs are **strictly capped** at
  `ExperimentalValidationTier.UNVALIDATED`: numerical agreement with FEM verifies
  identifiability only and never constitutes physical experimental validation.
- Physical validation (`HOLDOUT_EXPERIMENTALLY_VALIDATED`) requires blind physical
  holdout specimens (`is_physical_experiment=True`) satisfying the ASME V&V 10
  uncertainty budget $E \le k\sqrt{u_{\mathrm{num}}^2 + u_{\mathrm{input}}^2 + u_{\mathrm{exp}}^2}$.

## Fail-Closed Verification Gates (`G-PANN-1..2`, `G-FEMU-1..3`)

Run via `piginot.validation.femu_gate.evaluate_neural_femu_gate()`:

| Gate | Scope | Pass Criteria |
| :--- | :--- | :--- |
| **`G-PANN-1`** | Polyconvexity, coercivity & zero-anchor | $W(I)=0$, $\|P(I)\|_\infty \le 10^{-14}$, $W \ge 0$ ($5000+$ samples), Jensen convexity, seeded unnormalized defect caught |
| **`G-PANN-2`** | 8-check admission, 3D parity & persistence | Checks 1–7 (+optional Check 8 P2 MMS), 3D dual-backend `TET4` parity `< 1e-12`, tampered `safetensors` refused |
| **`G-FEMU-1`** | ESCW & reduced adjoint gradient | $\xi_e > 0$, snapshot force error `< 1e-4`, SPD $\tilde{K}_r$, 2D & 3D adjoint vs. central FD `< 1e-5`, zero-adjoint defect caught |
| **`G-FEMU-2`** | Recovery, HROM parity & compression | Hidden Mooney-Rivlin/Yeoh holdout FOM disp/reac `< 2%`, HROM-vs-FOM `< 1%`, $|\mathcal{E}|/E \le 0.25$, adaptive enrichment triggered |
| **`G-FEMU-3`** | ASME V&V 10 cap & anti-leakage | Synthetic runs capped at `UNVALIDATED`, specimen overlap refused, physical holdout budget validated |

## Cross-Workflow Persistence & Interoperability

Discovered PANNs are exported as tamper-checked `MaterialArtifact` packages (`piginot.materials.artifact`), persisted in `Workbench3DWorkspace` and `FormaMechAgentHarness` sessions, and embedded directly into 2D/3D surrogate bundles for zero-glue cross-process reload. See [Unified Architecture & Interoperability](architecture_interoperability.md) for full details and `G-INTEROP-1..5` verification.

## Using the identified material in another solver

A `PolyconvexNeuralMaterial` can be exported as an Abaqus/CalculiX user material with `export.umat`; see
[Neural materials in Abaqus and CalculiX](umat-export.md).
