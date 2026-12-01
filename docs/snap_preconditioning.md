# SNAP: Safeguarded Neurally-Accelerated Preconditioning

FormaMech integrates **Safeguarded Neurally-Accelerated Preconditioning (SNAP)**
(clean-room implementation of Lee, Karniadakis & Kopaničáková,
[arXiv:2610.38790](https://arxiv.org/abs/2610.38790)) into both its **2D Tier-2
serving funnel** and **3D `TET4`/`TET10` nonlinear finite-strain FEM solver**.

## Why SNAP Complements Existing Tier-2 Guards

Prior to SNAP, FormaMech used neural operators in Tier-2 exact verification in
two complementary ways:

1. **One-shot warm start + spectral basin repair** (`piginot.serving.spectral_repair`),
   which repairs folded or indefinite initial guesses before handing off to classical Newton.
2. **Linear-level coarse-space deflation** (`NeuralCoarsePreconditioner` in
   `piginot.fem.linear_solvers`), which accelerates each Krylov tangent solve.

SNAP adds **multilevel nonlinear preconditioning**: inside each nonlinear solve
cycle, an architecture-agnostic `SnapDirectionProposer` proposes a global
displacement correction $d_{\mathrm{NO}}$ that is accepted **only if** it passes
*a posteriori* physical admissibility and descent safeguards:

- **Exact Dirichlet boundary compliance:** constrained DOFs are strictly zeroed on
  every proposal and verified at every trial state (`max_dirichlet_deviation <= 1e-15`).
- **Hard Jacobian admissibility:** every trial state must satisfy
  $\min_q \det F(u_{\mathrm{trial}}) \ge \delta_{\det} > 0$.
- **Conservative merit safeguard (Armijo):** for symmetric hyperelastic potentials,
  proposals must pass gradient-related cosine angle checks
  ($-\langle r, d_{\mathrm{NO}}\rangle \ge c_{\cos}\|r\|\|d_{\mathrm{NO}}\|$) and
  sufficient potential-energy decrease
  $\Pi(u + \alpha d_{\mathrm{NO}}) \le \Pi(u) + c_1 \alpha \langle r, d_{\mathrm{NO}}\rangle$.
- **Non-conservative merit safeguard:** for unsymmetric tangents (such as
  follower-pressure loads where no scalar potential exists), SNAP automatically
  switches to strict residual-norm descent
  $\|r(u + \alpha d_{\mathrm{NO}})\|_2 \le (1 - c_1 \alpha)\|r(u)\|_2$.
- **Adaptive classical cooldown:** once consecutive neural rejections hit
  `max_consecutive_rejections`, SNAP locks cleanly into safeguarded classical
  Newton (with shifted SPD Levenberg-Marquardt fallback when indefinite),
  guaranteeing global convergence and bounded overhead even for random, NaN,
  or out-of-distribution proposers.

## Usage

### 2D Verified Serving (`ServingPath.SNAP_NEWTON`)

```python
from piginot.serving import ServingMode, SnapSolverConfig, serve

result = serve(
    bundle,
    inputs,
    queries,
    mode=ServingMode.EXACT,
    recipe=recipe,
    snap_config=SnapSolverConfig(max_cycles=25, solver_tolerance=1.0e-9),
    emit_receipt=True,
)
assert result.path.value == "snap_newton"
```

### 3D Nonlinear `TET10` FEM (+ Optional Linear Neural Deflation)

```python
from piginot.fem.backend_3d import TorchFemBackend3D
from piginot.serving import OperatorTargetProposer, SnapSolverConfig

proposer = OperatorTargetProposer(target=lambda lf: lf * u_surrogate_flat)
fem_result = TorchFemBackend3D().solve(
    request_3d,
    neural_preconditioner=coarse_deflation,  # optional two-level Krylov deflation
    snap_proposer=proposer,
    snap_config=SnapSolverConfig(max_cycles=25, solver_tolerance=1.0e-10),
)
```

## Fail-Closed Verification Gates (`G-SNAP-1..4`)

Run the executable gate suite via `piginot.serving.snap_gate.evaluate_snap_gate()`:

| Gate | Scope | Pass Criteria |
| :--- | :--- | :--- |
| **`G-SNAP-1`** | Adversarial & safeguard resilience | Random, ascent, NaN, and element-inverting proposers achieve 0 accepted bad steps, trigger cooldown, preserve Dirichlet BCs (`<= 1e-15`), and converge to `< 1e-9` |
| **`G-SNAP-2`** | 2D & 3D exact parity + non-conservative merit | `< 1e-9` rel-$L^2$ displacement and `< 1e-8` rel-energy vs. cold FEM; follower-pressure auto-switches to residual-norm merit |
| **`G-SNAP-3`** | Matched-tolerance amortization & recovery | Reduces or matches classical iterations on valid proposers; rescues folded initial states (`det F < 0`) via homotopy |
| **`G-SNAP-4`** | FSM, fail-closed config & Trust Receipt | `formamech.serving.snap_solver` FSM registered; invalid configs rejected; deterministic SHA-256 report & verified RFC 8785 Trust Receipt |

## Cross-Workflow Integration

SNAP is controlled uniformly via `SolverAccelerationPolicy` / `snap_mode="auto" | "on" | "off"` across 3D serving, qualification, FFD/parametric optimization, active learning, REST API, CLI (`--snap auto`), and the 3D Workbench. See [Unified Architecture & Interoperability](architecture_interoperability.md) for the end-to-end closed loop and `G-INTEROP-1..5` gates.
