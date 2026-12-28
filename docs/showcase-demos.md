# FormaMech Showcase Demo Suite

FormaMech includes five reproducible, pure-MIT demonstrations covering fail-closed verification, governed autonomous AI-agent workflows, zero-approximation nonlinear FEM preconditioning, ASME V&V 10 epistemic honesty, and interactive browser exploration.

All four CLI demos execute end-to-end in **~12–14 seconds on a standard CPU** with **zero GPU and zero external dataset downloads**, writing all generated files cleanly under gitignored `.formamech-runs/showcase-demos/`.

```bash
python -m pip install -e ".[cad-gpl,verify,plot,mcp]"
python -m examples.showcase_demos --demo all --output .formamech-runs/showcase-demos
```

All curated figures (`3120 × 1840`, 2× Retina) and dark-mode animated GIFs below are rendered directly from live demo JSON summaries using **D3.js + custom SVG + Playwright** (`--renderer d3`, automatically selected by default `--renderer auto` when Node.js, `d3`, and `playwright` are installed, with pure-Python `--renderer matplotlib` fallback for headless CI).

> **Epistemic scope (ASME V&V 10):** Demos 1–3 and the real 3D simulations below verify discrete agreement against declared FEM models (`experimental_validation = False`). Demo 4 pairs a controlled synthetic drift-and-recovery stress test (strictly `numerical_claim_level = "NOT_VERIFIED"`) with FormaMech's 18 committed real-world study summaries, preserving strict orthogonality between numerical verification and blind physical validation.

---

## Real 3D Simulations at a Glance (Live 3D Neural Operator & 3D FEM + Three.js WebGL PBR)

To make FormaMech's 3D physics and neural operator stack immediately intuitive to any audience, five real 3D OpenCASCADE CAD simulations run live on CPU and render directly from the converged quadratic `TET10` / `TET4` surface fields into studio-lit WebGL PBR GIFs (`python -m examples.showcase_demos.render_sim3d`):

### 1. Live 3D Neural Operator (`1.7 ms`, `3,348×` Faster) vs. Exact 3D `TET10` FEM
Side-by-side blind holdout benchmark of FormaMech's **`Surface3DEnergyOperator`** (`formamech-surface-3d-slice-energy-v1`, $O(N \cdot S)$ PhysicsSliceAttention + 16-channel GALE surface tokens + exact `GeneralFaceADFLifting3D` clamp enforcement, `28,655` params trained in `19.8 s` on CPU from `16` multi-axis anchors) vs. exact `7,560`-DOF quadratic `TET10` FEM across `8` strictly unseen 3D bending + lateral-twist loads: **`1.71 ms` vs. `5,724 ms` (`3,348×` real CPU speedup)**, `5.45%` mean blind relative L2 error (`2.8%` at peak bend), and **`0.000 mm` exact ADF clamp error**.

![FormaMech 3D Neural Operator vs. Exact 3D TET10 FEM on Blind Unseen Loads](assets/showcase_demos/sim3d_neural_operator_live.gif)

### 2. Real 3D Structural Bending & Stress Concentration (OpenCASCADE L-Bracket, True 1:1 Scale)
A 9,654-DOF quadratic `TET10` finite-strain Neo-Hookean solve (`TorchFemBackend3D`) flexing a 3D L-bracket with bolt bore by `16.1 mm` under `48.3 N` (`9.96 MPa` peak von Mises stress at the inner corner & bore, `min det(F) = 0.95`, `0.00 mm` clamp error).

![Real 3D Structural Bending and Stress Concentration](assets/showcase_demos/sim3d_lbracket_bending.gif)

### 3. AI 3D Topology Optimization → Watertight CAD & Stress Proof
Phase 1 runs live 3D SIMP topology optimization carving away `52%` of excess mass into a 3D load-bearing truss; Phase 2 synthesizes a **watertight OpenCASCADE ISO-10303-21 B-Rep STEP** bracket (`0` open edges, `0.80 µm` bore accuracy) and re-verifies it with exact 3D `TET10` FEM (`5.74 mm` deflection, `6.21 MPa` peak stress).

![AI 3D Topology Carving to Watertight STEP and 3D FEM Proof](assets/showcase_demos/sim3d_topology_carving.gif)

### 4. Real 3D Coupled Heat Wave & Thermal Warpage (`F = F_m · F_th`)
Transient 3D Backward Euler heat conduction (`20 °C → 450 °C`) sweeping around a central cooling bore in a 3,175-node `TET10` solid, coupled step-by-step into multiplicative finite-strain thermal expansion (`110.6 µm` real warpage shown at `20×` visual scale, `27.4 MPa` peak thermal stress).

![Real 3D Coupled Heat Wave and Thermal Warpage](assets/showcase_demos/sim3d_thermo_warp.gif)

### 5. Real 3D Structural Vibration & Natural Resonance Modes (3-Hole Aerospace Mounting Lug)
Consistent-mass generalized sparse eigenanalysis (`solve_3d_modal_analysis`) on a 14,928-DOF `TET10` 3-hole aerospace mounting lug (`13.0 g`), animating its first three natural vibration modes (`11.20 kHz`, `13.03 kHz`, `19.87 kHz`) inside the resting ghost wireframe.

![Real 3D Structural Vibration Modes on Aerospace Mounting Lug](assets/showcase_demos/sim3d_modal_lug.gif)

---

## Demo 1 — Fail-Closed Verification & Guard Funnel (`fail-closed`)

Demonstrates five fail-closed guards executing live across 2D and 3D workflows:

1. **Envelope & 3D Topology OOD Refusal:** Scores a genus-1 3D holed block (`χ = 0`) as `IN_DISTRIBUTION` (`d = 0.59 <= 1.25`) while deterministically refusing a genus-3 3D mounting lug (`χ = -4`, `TOPOLOGY_REFUSED`) and an out-of-envelope 2D notched-plate strain request (`REFUSED`).
2. **`TET4` Incompressibility Locking Guard:** Refuses linear `TET4` at $\nu = 0.49$ and admits quadratic `TET10`.
3. **Folded-Field Spectral Warm-Start Repair:** Rescues a severely inverted initial displacement field (`min det F = -1.00`, where raw Newton fails) back to `min det F = +0.40` and converges to exact FEM equilibrium in `13` Newton steps (`4` steps from the certified operator warm start vs. `16` cold).
4. **Tier 1 Live P4 DWR Adjoint Attribution:** Evaluates live goal-oriented error estimates across Reaction Force (`3.99 N` DWR vs. `3.99 N` 1-step Newton), Avg `P11` Stress (`0.13 MPa` vs. `0.13 MPa`), and Strain Energy (`0.591 mJ` vs. `0.295 mJ`) with exact `0.0` Dirichlet deviation.
5. **RFC 8785 Trust Receipt & 1-Byte Tamper Catch:** Verifies the emitted SHA-256 Trust Receipt (`clean_verified = True`) and catches a single-field modification fail-closed (`tampered_verified = False`).

![Demo 1 — Fail-Closed Verification & Guard Funnel](assets/showcase_demos/fail_closed_4panel.png)

![Demo 1 Live Walkthrough — Fail-Closed Verification Funnel](assets/showcase_demos/fail_closed_funnel.gif)

---

## Demo 2 — Autonomous AI-Agent to Certified Watertight STEP (`agent-step`)

Executes a full governed agent session over `FormaMechAgentHarness` and `FormaMechMcpServer` (`strict_lifecycle=True`, `require_qualified=True`):

1. **Progressive Discovery & `dry_run` Budget Check:** Discovers `optimize` capabilities (`0` FEM solves) and validates schema + DOF/FEM budget before running solvers.
2. **Fail-Closed Security & FSM Refusal:** Blocks a workspace path-escape probe (`../escaped_outside.step` → `SANDBOX_VIOLATION`) and blocks a premature `export_verified_artifact` call in `IDLE` (`InvalidTransitionError: IDLE -> EXPORTED`).
3. **FEM-Certified 3D SIMP Topology Optimization:** Reduces cantilever compliance from `20.6 mJ` to `9.2 mJ` (penalized) and certifies exact 3D FEM compliance at **`4.7 mJ`** (`CERTIFIED`, `SINGLE_POINT_VERIFIED`, `55%` volume fraction).
4. **Watertight ISO-10303-21 B-Rep STEP Synthesis:** Synthesizes `certified_bracket.step` preserving an exact cylindrical mounting bore with **`0` open boundary edges**, **`0` non-manifold edges**, **`1.01 µm`** bore-center error, and re-meshed 3D FEM verification (`0.1919 mm` max disp), alongside interactive `.vtu` and `.glb` exports.
5. **Veteran HITL Signoff, Hash-Chained Ledger & Multi-LLM Exporters:** Records `HITL=APPROVED`, verifies the `10`-entry SHA-256 hash chain in `ledger.jsonl`, and exports native progressive tool schemas for OpenAI, Anthropic, Gemini, and MCP.

![Demo 2 — Autonomous AI-Agent to Certified Watertight STEP](assets/showcase_demos/agent_pipeline_4panel.png)

![Demo 2 Live Replay — Governed Autonomous MCP Agent Session](assets/showcase_demos/agent_mcp_replay.gif)

---

## Demo 3 — Zero-Approximation SNAP Nonlinear FEM (`snap-fem`)

Benchmarks Safeguarded Neurally-Accelerated Preconditioning (`SNAP`) on a 3D quadratic `TET10` finite-strain solid and 2D `ServingPath.SNAP_NEWTON`:

- **Cold Classical 3D Newton:** `18` factorizations (`min det F = 0.939`).
- **SNAP with Accurate Neural Proposal:** `14` classical steps (`+2` neural jumps accepted) converging to **`1.8e-16`** relative parity vs. cold FEM and **`0.0` (exact)** Dirichlet deviation.
- **SNAP with Deliberately Adversarial Proposal:** Rejects `4` invalid proposals via *a posteriori* Armijo energy & `det F > 0` guards, triggers adaptive classical cooldown, and still converges to **`1.4e-16`** relative parity vs. cold FEM.
- **Independent Dual-Backend Parity & Honest `N*`:** Cross-checks `torch-fem-3d` against `scikit-fem-3d` (`2.9e-3` on coarse 12-tet bending), emits a verified 2D `snap_newton` RFC 8785 receipt, and plots the honest amortized break-even curve (`N* = 54.3` queries at `167×` online speedup).

![Demo 3 — Zero-Approximation SNAP Nonlinear FEM & Dual-Backend Parity](assets/showcase_demos/snap_zero_approx_4panel.png)

![Demo 3 Live Convergence Race — SNAP Accurate vs. Adversarial Proposal with Cooldown](assets/showcase_demos/snap_convergence_race.gif)

---

## Demo 4 — ASME V&V 10 Epistemic Honesty (`REJECTED -> VALIDATED`) & 7-Axis Scorecard (`vv10-roi`)

Pairs a live controlled drift-and-recovery stress test with FormaMech's **18 committed real-world study summaries**:

- **Live Fail-Closed Drift Gate:** Evaluates a batch-drifted coupon set and deterministically emits **`REJECTED`** (`E = 42.1 > 2*u_val = 4.8`), refuses a holdout-leakage probe into the active physical test planner, selects high-information calibration coupons, and restores **`VALIDATED`** (`E = 2.2 <= 2*u_val = 5.8`) while keeping `numerical_claim_level = "NOT_VERIFIED"` strictly orthogonal.
- **Unified 7-Axis Credibility Scorecard:** Aggregates all `18` committed studies (`Attia 2020`, `NIST AM-Bench 2022`, `Studies 1–4`, `R1–R10`) into canonical RFC 8785 hashed JSON and Markdown (`credibility_scorecard.md`), surfacing physical lab-test savings (`-80.8%` battery cycler tests, `-72.2%` / `-54.1%` synchrotron X-ray scans, `-39.7%` CNC tactile probes) and real-world `REJECTED -> VALIDATED` arcs.

![Demo 4 — ASME V&V 10 Epistemic Honesty and Physical Lab-Test Reduction Benchmarks](assets/showcase_demos/epistemic_vv10_roi_4panel.png)

![Demo 4 Live Animation — ASME V&V 10 Fail-Closed REJECTED to Active VALIDATED and Lab-Test Savings](assets/showcase_demos/epistemic_vv10_roi_live.gif)

---

## Demo 5 — Interactive Showcase & Credibility Explorer (`formamech ui`, Docker & Notebook)

Explore all four demos, the 18-study 7-axis scorecard, an interactive `N*` break-even & lab-ROI calculator, and live fail-closed guard buttons directly in the browser:

```bash
# Local browser launch
python -m pip install -e ".[cad-gpl,verify,plot,ui,mcp]"
formamech ui --legacy --workspace .formamech-runs/workbench-showcase
# Choose Workflow mode -> "Showcase & Credibility Explorer"

# Or build and run the containerized UI (docker/Dockerfile.ui)
docker build -f docker/Dockerfile.ui -t formamech-ui .
docker run --rm -p 8501:8501 formamech-ui
```

For notebook / Google Colab execution, open [`examples/showcase_demos/formamech_showcase.ipynb`](https://github.com/BBahtiri/formamech/blob/main/examples/showcase_demos/formamech_showcase.ipynb).
