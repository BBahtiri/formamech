# FormaMech

**An open-source, pure-MIT, fail-closed Physics-AI and nonlinear mechanics platform—combining variational neural operators, mathematical error certification, exact FEM fallback, watertight CAD synthesis, real-time robotics control, and an autonomous AI-agent harness.**

[![PyPI](https://img.shields.io/pypi/v/formamech?color=1648c7)](https://pypi.org/project/formamech/) [![Python 3.11–3.13](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-3776AB?logo=python&logoColor=white)](pyproject.toml) [![MIT License](https://img.shields.io/badge/license-MIT-2ea44f)](LICENSE) [![Release 0.4.0](https://img.shields.io/badge/release-v0.4.0-0969da)](CHANGELOG.md)

[Architecture](#architecture) · [Core Pillars](#core-pillars) · [Real-World Validation](#real-world-validation--reproducible-studies) · [Installation](#installation) · [Quick Start](#quick-start) · [Showcase Demos](docs/showcase-demos.md) · [Viscoelastic Showcase](#end-to-end-viscoelastic-cad-showcase) · [AI-Agent & MCP Harness](#autonomous-ai-agent--mcp-harness) · [Train & Qualify](#train-and-qualify-on-your-own-cad) · [Capabilities & Guides](#complete-capability--documentation-map) · [Limitations](docs/limitations.md) · [Cite](#how-to-cite)

## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/BBahtiri/formamech/main/docs/assets/architecture/formamech-architecture-dark.svg">
  <img alt="FormaMech architecture: the Workbench (React + FastAPI with background jobs), the formamech CLI, the MCP server, the Serving REST API and the Python SDK all call one Agent Harness. The harness checks budgets and the mesh circuit breaker, writes a SHA-256 receipt to the session ledger and dispatches through the capability registry (141 capabilities) to the engine packages: CAD and geometry, materials and physics, FEM solvers, design optimisation, operators and training, verified bundles, the serving funnel, certify/qualify/verify, Identify with the Sensor Twin, V&amp;V 10 validation, robotics, and export and governance." src="https://raw.githubusercontent.com/BBahtiri/formamech/main/docs/assets/architecture/formamech-architecture-light.svg" width="100%">
</picture>

- **Every way in goes through one door.** The Workbench, the `formamech` CLI, the MCP server for AI agents, the Serving REST API and the Python SDK (`piginot.harness`) all run work through the same **Agent Harness**, so every surface sees the same 141 capabilities, the same budgets and the same receipts.
- **Fail-closed before anything runs.** The harness checks the session state, the FEM-solve, training-epoch and DOF budgets and the mesh circuit breaker, then appends a SHA-256 receipt to a hash-chained session ledger that refuses to resume if it was tampered with.
- **Engines on demand.** The capability registry imports each engine package only when one of its capabilities is called. The engine rows follow the Workbench journey: Build and Design, Learn, Serve and Certify, then Validate, Robotics and Deliver.
- **Honest claims.** Numerical claims stop at `HOLDOUT_VERIFIED` (agreement with converged FEM). Physical validation is tracked separately through ASME V&V 10.

<details>
<summary><b>How a typical job flows through FormaMech</b> (geometry → material → FEM → surrogate → qualification → serving → FMU)</summary>
<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/BBahtiri/formamech/main/docs/assets/architecture/formamech-job-flow-dark.svg">
  <img alt="A typical FormaMech job: 1 Geometry (cad.generate_sample_3d), 2 Discover material (validate.discover_neural_femu), 3 Admit material (materials.admit_neural_pann, which records whether it passed), 4 Solve 3D FEM (fem.solve_3d_solid), 5 Train surrogate (surrogate.train_parametric_3d), 6 Qualify (surrogate.qualify_parametric_3d, grants HOLDOUT_VERIFIED and writes qualification.json), 7 Predict (surrogate.predict_parametric_3d: fast, certified or exact; a design outside the envelope gets a refused receipt instead of a number), 8 Export FMU (export.fmu carries the claim), 9 Verify ledger (governance.verify_session_ledger)." src="https://raw.githubusercontent.com/BBahtiri/formamech/main/docs/assets/architecture/formamech-job-flow-light.svg" width="100%">
</picture>

Each step is one capability. The same chain runs from the Workbench pages, from `formamech agent invoke`, from an MCP client through `invoke_capability`, or from Python, and every step returns `ok`, its artifacts, a receipt and the allowed next actions.

</details>

Every box in these diagrams links to the source lines behind it in the interactive versions: [architecture](https://github.com/BBahtiri/formamech/blob/main/docs/assets/architecture/formamech-architecture.html) and [job flow](https://github.com/BBahtiri/formamech/blob/main/docs/assets/architecture/formamech-job-flow.html) (self-contained HTML in [`docs/assets/architecture`](https://github.com/BBahtiri/formamech/tree/main/docs/assets/architecture); download and open in any browser).

FormaMech spans **2D planar profiles and 3D volumetric solids** across finite-strain hyperelasticity, viscoelasticity, elastoplasticity, fracture, contact, coupled electro-thermal-mechanical multiphysics, and soft/continuum robotics. Every prediction, adapter, optimized CAD part, and agent action runs inside a deterministic, CPU-accessible, cryptographically auditable verification architecture governed by **ASME V&V 10** epistemic discipline and conservative conformal bounds (informed by the unpublished draft SAE ARP6983 / EUROCAE ED-324; not a compliance claim).

```mermaid
flowchart LR
    A["CAD / SimOps / Lab Data<br/>2D/3D STEP · DXF · .inp/.cdb/.bdf/.k · DIC/FOS"] --> B["Physics & Dual Nonlinear FEM<br/>TET10 · ETM · Visco · J2 · Contact · Cosserat"]
    B --> C["Variational Neural Operators<br/>PI-GINOT · Multi-Topology · PANN · 3D LoRA"]
    C --> D["Fail-Closed Verification Funnel<br/>OOD Gate · DWR Adjoint · Conformal Bounds · SNAP · Exact FEM"]
    D --> E["Certified Outputs<br/>RFC 8785 Receipts · Watertight STEP · Sub-ms QP Control · MCP / FMU / ROS 2"]
```

![FormaMech Robotics Physics AI 5-in-1 Showcase: real-data studies spanning tactile fingertip contact, continuum surgical robots, safe soft-arm MPC/CBF control, human brain tissue palpation, and NIST robotic assembly co-design](docs/assets/studies_robotics/linkedin/linkedin_hero_5in1.gif)

### Live 3D Simulations at a Glance

Every animation below is driven live on CPU by **FormaMech's 3D Neural Operator (`Surface3DEnergyOperator` + exact ADF clamp lifting) and pure-MIT 3D FEM / multiphysics solvers** (exact curved quadratic `TET10` surface meshes, OpenCASCADE B-Rep CAD, and Three.js WebGL PBR rendering — see [Showcase Demos](docs/showcase-demos.md) to reproduce):

![FormaMech 3D Neural Operator (1.7 ms, 3,348x faster) vs. Exact 3D TET10 FEM (5,724 ms) on Blind Unseen 3D Multi-Axis Bend and Twist Loads with 0.000 mm Exact ADF Clamp Error](docs/assets/showcase_demos/sim3d_neural_operator_live.gif)

| **3D Structural Bending & Stress** *(9,654-DOF `TET10`, 1:1 Scale)* | **AI 3D Lightweighting → Watertight CAD** *(-52% Mass, `0` Open Edges)* |
| :---: | :---: |
| ![Real 3D Structural Bending and von Mises Stress on OpenCASCADE L-Bracket](docs/assets/showcase_demos/sim3d_lbracket_bending.gif) | ![Live 3D AI SIMP Topology Carving to Watertight OpenCASCADE B-Rep STEP and 3D FEM Proof](docs/assets/showcase_demos/sim3d_topology_carving.gif) |
| **3D Coupled Heat Wave & Thermal Warpage** *(`20 → 450 °C`, `F = F_m · F_th`)* | **3D Structural Vibration & Resonance Modes** *(14,928-DOF `TET10` Lug)* |
| ![Real 3D Transient Heat Conduction Wave and Finite-Strain Thermal Warpage Around Bore](docs/assets/showcase_demos/sim3d_thermo_warp.gif) | ![Real 3D Aerospace Mounting Lug Natural Vibration Eigenmodes 1, 2, and 3](docs/assets/showcase_demos/sim3d_modal_lug.gif) |

---

## Core Pillars

### 1. Fail-Closed Verification, OOD Refusal & Exact FEM Fallback
- **5-tier fail-closed serving funnel:** **Tier 0** (`~11.6 ms` zero-FEM admissibility: `det F > 0`, exact Dirichlet compliance, `TET4` incompressibility locking refusal at $\nu \ge 0.45$), **Tier 1** (PI-CP, multi-granularity Laplacian-smoothed case-wise OOF conformal bounds, conservative one-sided upper bounds (informed by the unpublished draft `ARP6983/ED-324`; not a compliance claim), and live **P4 DWR adjoint** QoI attribution), **Tier 1.25** (**deterministic Prager–Synge hypercircle + IEEE-754 outward-rounded ball quadrature** with finite-strain Newton–Kantorovich contraction, `docs/deterministic-certification.md`), **Tier 1.5** (label-free 2D/3D Test-Time Physics LoRA with Track 3A Pre-PINO Sobolev preconditioning and NeuroForge residual-floor/aliasing guards), and **Tier 2** (**Spectral Warm-Start Repair**, **wall-clock EMA-gated SNAP** safeguarded preconditioning, and exact dual-backend CPU/GPU `TET10` FEM fallback with `<= 1e-12` parity).
- **Topology & geometry OOD refusal:** `GeometryOODDetector` and `MultiTopologyOODDetector3D` enforce Mahalanobis and topological (`genus` / Euler characteristic) gates, deterministically refusing out-of-distribution geometries before serving.
- **Cryptographic provenance, Sigstore signing & CloakFEM MCP defense:** RFC 8785 canonical SHA-256 Trust Receipts (`VerificationTier.HYPERCIRCLE_CERTIFIED`), optional Sigstore / DSSE bundle signing (`formamech bundle sign`, `formamech-verify`), hash-chained `SignedAuditLedger`, CloakFEM pre-assembly mesh-pathology/conditioning/RSS circuit-breaker + hard epistemic-elevation firewall, `HITL_SIGNOFF_MACHINE`, fail-closed `--require-qualified` gates, and JSON-LD / ReqIF 1.2 exports plus an **EU AI Act Annex IV-style documentation template** (not a conformity assessment).

### 2. ASME V&V 10 Epistemic Honesty & Physical Lab-Test Reduction
- **Strict epistemic separation:** Numerical verification (`ClaimLevel`, capped at `HOLDOUT_VERIFIED` in the byte-frozen verification status module) is tracked strictly orthogonally to physical experimental validation (`ExperimentalValidationTier`). Newly compiled candidates default to `NOT_VERIFIED` until formally qualified.
- **Hybrid simulation + experimental grounding:** Aligns 2D/3D DIC, strain-gauge, load-cell, thermocouple, and synchrotron coordinates onto canonical meshes via KD-tree registration, fits Kennedy–O'Hagan discrepancy models on blind physical holdouts (`u_val = sqrt(u_num^2 + u_input^2 + u_exp^2)`), and emits fail-closed `REJECTED` verdicts whenever batch drift or unmodeled physics breaks the budget.
- **Active physical test planning & honest `N*` economics:** Ranks candidate lab experiments by information gain per unit test cost—cutting physical tests by **44–81%** on fast-charging batteries, **47–72%** on synchrotron X-ray scans, and **39.7%** on CNC tactile probes—while reporting the exact amortized break-even query count `N*` including upfront training and calibration cost.

### 3. Physics-First Variational Learning & Hard Invariants
- **Label-free & multi-fidelity energy operators:** Trains `Surface3DEnergyOperator`, `MultiTopologyOperator3D`, `Multiphysics3DOperator`, and stateful viscoelastic/plasticity operators directly from continuum strain energy and variational potentials, with exact **ADF Dirichlet lifting** (`0.0 mm` clamp error), nonnegative discrete dissipation ($\dot{\mathcal{D}} \ge 0$), and budgeted `<= 10%`-parameter 3D LoRA transfer.
- **Polyconvex Neural Materials (PANN) & Hyperreduced FEMU:** Clean-room finite-strain ICNN constitutive laws guaranteeing $W(I) = 0$, $P(I) = 0$ to machine precision, objectivity, volumetric coercivity, and strong ellipticity for all weights, paired with adaptive POD + ESCW hyperreduced FEMU and exact reduced adjoints.
- **Zero-approximation solver acceleration:** Uses neural operators as safeguarded warm-start initializers (`SNAP`, spectral repair, and linear Krylov coarse-space deflation) inside exact converged nonlinear FEM.

### 4. End-to-End 2D/3D CAD, Multiphysics, SimOps & Watertight STEP
- **Full nonlinear structural & multiphysics stack:** 2D/3D OpenCASCADE STEP & DXF import, `M0/M1/M2` mesh hierarchies, quadratic `TET10` hyperelasticity, 2D/3D Prony + Ogden–Roxburgh Mullins viscoelasticity, 2D/3D J2 elastoplasticity (linear, Voce, combined kinematic hardening, finite-strain Hencky), DKT-CST shells & Timoshenko beams, eigen-buckling & Crisfield Riks arc-length continuation (on your own part: [buckling and snap-through](docs/buckling-and-snap-through.md)), implicit/explicit transient dynamics, ASTM E1049-85 fatigue, the life of your part under load cycles until a crack starts and until it breaks ([on your own part](docs/load-cycles.md)), phase-field fracture (cohesive, AT1, AT2, ductile metal and rubber at large strains) that finds the breaking load of a brittle part, a metal part that yields or a cut rubber one and follows its crack ([on your own part](docs/breaking-load.md)), and coupled multi-material 3D electro-thermal-mechanical (ETM/CHT) FEM verified against published NAFEMS standards (`LE10`, `LE11`, `T1`, `T3`, `T4`).
- **Solver-agnostic SimOps fabric:** Native pure-MIT readers for Abaqus/CalculiX (`.inp` + `.sta`/`.msg`), Ansys ASCII (`.cdb`), LS-DYNA (`.k`), Nastran (`.bdf`), SimJEB/DeepJEB (`.npz`), and VTU/XDMF, quarantining solver defects separately from valid physical failures into leak-free `ShardedMeshDataset3D` corpora.
- **FEM-certified generative design → editable STEP:** 3D SIMP topology optimization and Bernstein FFD shape optimization with DfM constraints (keep-out datums, AM overhang, pull-direction draft, worst-case GD&T corner checks) certified by exact 3D FEM and synthesized into **watertight ISO-10303-21 B-Rep STEP** solids (`0` open edges, exact cylindrical bolt bores preserved).

### 5. Real-Time Certified Robotics & Surgical Physics AI (`V6`–`V7`)
- **Soft, tactile & continuum mechanics:** 3D `TET10` SDF contact (`SPHERE`, `FLAT_PUNCH`, `BOX`, `WEDGE_EDGE`) with Coulomb friction & DiffMJX straight-through gradients, exact finite-rotation `SE(3)` Cosserat & solid Capstan tendon solvers, and 3D Nanson follower-pressure bellows FEM.
- **Fast CPU control on reference plants & online ID:** Strictly passive `PortHamiltonianSurrogate`, `< 1 ms` `CondensedQpMpcController`, online Adaptive Conformal Quantile CBF (`ACP-CQR`), `1,015 Hz` infinite-dimensional `OperatorClikController`, `0.46 ms` 2-probe `PanoConstitutiveIdentifier` for patient-specific tissue moduli, and Port-Hamiltonian power-residual jamming/slip estimators. These timings are for the reference plants; humanoid stand and walk runs and the filtered MPC on an imported robot are offline simulations (a 2 ms humanoid control step takes 10 to 15 ms of CPU, the filtered MPC about 0.3 s per step). The port-Hamiltonian surrogate and the power-residual estimators are research code in the Python API: no Workbench page or agent capability uses them on your robot.
- **Live coupling & 1M-node CPU scaling:** Zero-copy `ctypes` C-ABI two-way simulator coupling (`LiveSimulatorCoupler` with `stop_grad_residual`, research code in the Python API), MuJoCo MJCF & ROS 2 exports, and `Surface3DEnergyOperator` scaling to **`1,000,000` surface nodes in `831.4 ms` (`454.6 MB` Peak RSS)** on CPU with `0.0` TorchScript export parity.

### 6. Autonomous AI-Agent Harness, WebGL Workbench & Open Interop
- **Native MCP server (2026-07-28, with 2025-11-25 back to 2024-11-05 negotiated) & agent harness:** 18 tools, 6 read-only resources, 5 engineering prompts, progressive discovery (`discover` → `describe` → `dry_run` → `invoke`), an HTTP transport behind a host and origin allowlist and a bearer token, workspace sandboxing, hard DOF/FEM budgets, FSM-enforced lifecycle gates, hash-chained `ledger.jsonl`, and OpenAI / Anthropic / Gemini JSON Schema tool exporters.
- **Workbench & production exports:** a React browser app (`formamech ui`) with one page per task (geometry, material, analysis, surrogate, design, validate, certify, robotics, deliver) over the same 60+ capabilities as the CLI and MCP server, a classic Streamlit interface for 2D studies (`formamech ui --legacy`), a zero-dependency HTTP serving microservice (`formamech serve-api`), plus FMI 3.0 FMU, ONNX, TorchScript, ParaView VTU/PVD, and glTF 2.0 exports.

---

## The Workbench

FormaMech ships a browser app for people who would rather not start from JSON and a terminal. It runs on your machine, works on one project folder, and sits on the same 106 harness capabilities as the command line and the MCP server, so what you do on a page is what an agent or a CI job can do, under the same budget limits and the same hash-chained audit ledger. On the Geometry page you click the faces of your own part to say which are held and which are loaded, pick the material and the safety factor to reach, and the Certify page checks the part against that [design brief](docs/design-brief-and-part-check.md): exact solve, Tier 0 and Tier 1.25 checks, a load turned up and turned, and ranked face edits when it does not pass. The brief can also be written in words, or come from the part's own sensors: on Validate, gauge, DIC or fibre readings give the loads the part really carries and the stress everywhere with its spread ([loads from sensors, and a brief from words](docs/identify-from-sensors-and-words.md)). The pages share the project: a part made on the Geometry page is what Analysis solves, a material calibrated on Validate pre-fills an analysis, a trained surrogate shows up on Deliver, and every step lands in the ledger that Certify checks.

| **Analysis**: von Mises stress on a bracket, solved in the background | **Validate**: ground a simulation with physical tests |
| :---: | :---: |
| ![Workbench Analysis page showing the von Mises stress field of an L-bracket in 3D](docs/assets/workbench/workbench-analysis.png) | ![Workbench Validate page showing holdout error before and after grounding with tests, with the scope note and a label that the numbers come from a synthetic example file](docs/assets/workbench/workbench-validate.png) |
| **Robotics**: an MPC held at the wall by the contact safety filter | **Light theme** (dark is the default) |
| ![Workbench Robotics page showing a controller that overshoots the safe limit without the filter and stays inside it with the filter](docs/assets/workbench/workbench-robotics.png) | ![Workbench Analysis page in the light theme](docs/assets/workbench/workbench-analysis-light.png) |

```bash
pip install "formamech[all-mit,workbench]"      # from a source checkout: pip install -e ".[cad,verify,workbench]"
formamech ui --workspace my-project
```

The command prints a local address with a one-time session token and opens it. A new project starts with a two-step guided start: add a sample block (or upload a STEP file), then run a stress analysis.

| Page | What you do there |
| :--- | :--- |
| **Geometry** | Start from a sample part or upload STEP, and see the mesh in 3D |
| **Material** | See which material is active and admitted; identify a hyperelastic material from a full-field measurement |
| **Analysis** | Choose the physics (structural, multiphysics, soft-robot actuators and arms), run it as a job, see the fields on the part |
| **Surrogate** | Train a parametric surrogate, drag its parameters, watch the trust tier, qualify it, and decide whether serving, adapting or re-solving is cheapest |
| **Design** | Cut pockets into your own part where your loads need the least material and see which version still passes, move its flat faces until it is strong enough with little material, or create an exact CAD part |
| **Validate** | Bring physical evidence in: ground a simulation with tests, calibrate a material from coupons, qualify a surrogate built elsewhere, screen a CAE archive |
| **Certify** | Release readiness, a browsable audit ledger with a live hash-chain check, receipt verification and engineer sign-off |
| **Robotics** | MPC behind the contact safety filter, tendon-arm shape control, tactile slip, and import of contact logs from MuJoCo, Newton or ROS 2 |
| **Deliver** | Export ParaView and glTF results, a surrogate as an FMU, and MuJoCo or ROS 2 interface files |

Every capability also has a form generated from its own schema (press `Ctrl K` to find one), so nothing is out of reach of the pages. Long work runs as a background job with a live log. The app works from the keyboard, has a light and a dark theme, and was checked with axe-core for accessibility.

> **Epistemic scope (ASME V&V 10):** the Workbench shows what each result has earned and what it has not. Agreement with a converged FEM solve is numerical agreement and is never presented as validation against physical tests. Only the Validate page can raise the experimental tier, and only from tests held back from calibration. Results computed from the built-in example files are labelled as synthetic.

The 2D plane-stress study flow (planar STEP/DXF import, boundary picker, compile, qualify, Trust Inspector) and the Showcase & Credibility Explorer are not in the Workbench yet; they stay in the classic Streamlit interface (`formamech ui --legacy`). See the [Workbench Guide](docs/workbench.md).

---

## Real-World Validation & Reproducible Studies

All validation runners are pure-MIT scripts that fetch and SHA-256-verify public datasets on demand into gitignored `.formamech-runs/datasets/`—raw third-party datasets and derived checkpoints are never committed to Git.

### A. Experimental ASME V&V 10 & Physical Lab-Test Reduction ([Full Report](docs/real-world-validation.md))

| Benchmark | Physical Dataset & License | Physics Prior | Blind Physical Holdout Result | Physical Tests Saved *(Active vs. 10-Seed Random)* | Epistemic Gate Highlight |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Battery Fast-Charging** *(Attia et al., Nature 2020)* | **230 real A123 18650 LFP cells** (`185` cycler + `45` run-to-failure), `CC-BY-4.0` | Frozen 1D electro-thermal Joule ODE + Arrhenius SEI law | **97.2–99.4%** bias cut (`3,730 → 106 cyc`; 45 RTF cells: **`30.0 cyc`, `R² = 0.949`**; 224-policy: **`22.5 cyc`, `R² = 0.968`**) | **+44% to +81%** saved (`6–7` active vs. `11–36` random tests) | Fail-closed `REJECTED` on real calendar-aged batch drift; restored `VALIDATED` with 5 calibration protocols |
| **3D-Printed IN718 Bridge** *(NIST AM-Bench 2022)* | **75 mm aerospace bridge** (`2,248` Cornell CHESS synchrotron X-ray voxels + `6` CMM EDM ridges), Public Domain | FormaMech `V5-5` 3D STEP + finite-strain thermo-mechanical FEM (`F = F_m F_th`) | **EDM warpage:** **`20.1 µm`** blind RMSE (**93.4%** bias cut, **`R² = 0.9978`**); **X-ray strains:** `e_xx` **`459 µε` (`R² = 0.856`)**, `e_zz` **`766 µε` (`R² = 0.784`)** | **+47% to +72%** synchrotron scans saved (`50–51` active vs. `111–>130` random) | Surfaces explicit `max_u_val` engineering cap insight on `Anchor → Thin Legs` extrapolation |

![Real-World Validation on NIST AM-Bench 2022: 3D STEP thermo-mechanical FEM, wire-EDM bridge warpage, Cornell CHESS synchrotron X-ray strains, and active beamline scan reduction](docs/assets/validation/nist_ambench_2022_vv10_results.png)

### B. Open-Source 3D PI-GINOT Engineering Studies (`Studies 1–5`, [Full Report](docs/open-source-3d-studies.md))

| Study | Open-Source Dataset (`CC0-1.0` / `CC-BY-4.0` / `ODC-By-1.0`) | 3D Physics & Scale | Key Verified Result | Epistemic Scope |
| :--- | :--- | :--- | :--- | :--- |
| **Study 1 — 3D Multiphysics CHT** | `UARK-NED3/ColdPlate-CFD-2000sims` | `55,242`-node 3D dual-chip liquid-cooled cold plate | **`4.81 K`** 3D RMSE (**`R² = 0.9829`**), **`0.014 Pa`** $\Delta p$ MAE, **`0.13%`** 1st-Law residual, **`277 ms`** CPU, **conformal coverage `5/5` gates passed** | Numerical verification vs. blind 3D CFD (`experimental_validation = False`) |
| **Study 2 — Cross-Geometry 3D Mechanics** | `AgentFEM-Bracket-Elasticity` & `Pipe-Components` | Unified `832K`-param `MultiTopologyOperator3D` across **3 CAD families** *(zero family IDs)* | Unseen brackets **`5.24%`**, elbows **`2.09%`**, pipes **`1.84%`**; **`0.0 mm`** clamp err; **`100%` OOD refusal (`7/7`)**; **`5.2 s`** 3D LoRA on `3.2 m` elbows | Numerical verification vs. blind 3D FEM (`experimental_validation = False`) |
| **Study 3 — 3D Structural Digital Twin** | `SUM4Re` FOS Steel Beam (`Zenodo 22686007`) | `4,551`-node (`13,653`-DOF) `TET10` reclaimed `IPE 200` crane beam, trained on **0 lab labels** | **`1.44 ms` (`694 Hz`, `3,287×` speedup)**; blind on **`21,327` real FOS samples**: **`10.71 µε` RMSE (`R² = 0.9750`)**, `0.92 kN` inverse loads, uncovers `97.5 → 264.2 MPa` hidden pin surge | Dual separation: numerical `HOLDOUT_VERIFIED` + strictly blind physical FOS validation |
| **Study 4 — 3D Phase-Field Fracture With a Predicted Start** | `CARPIUC` Mortar Fracture (`Zenodo 3233491`) | 3D AT2 Miehe spectral-split fracture vs. 6 RILEM physical coupons | Unseen Bažant $G_{f0}$: same crack (damage within `1.6e-4`) and same highest load from a predicted start as from the step before, up to where the crack runs through; no reliable gain in solves (`267 → 277` and `421 → 173` on two meshes) | Two converged 3D FEM solves compared + transparent physical coupon comparison |
| **Study 5 — Which Jet Engine Bracket Breaks First?** | `DeepJEB` (`10.1115/1.4067089`) | Neural operator from the shape of a bracket to its stress and breaking load, taught on `1,843` brackets | Median error of the breaking load **`3.8 %`** on `45` unseen brackets (simpler methods from the same lessons: `7.2 %` and more); **`41 of 45`** break within `10 mm` of a place it named; `44 of 45` within its 90 % band; **`0.9 s`** a bracket, without a mesh | Numerical verification vs. FormaMech's own phase-field solves (`experimental_validation = False`) |

![Study 3 Live Replay: 694 Hz 3D PI-GINOT digital twin tracking real fiber-optic strains, inverse loads, and hidden 3D von Mises stress redistribution on a reclaimed crane beam](docs/assets/studies_3d/study3_digital_twin_3d_live.gif)

### C. Real-Data Robotics & Surgical Physics AI Studies (`R1–R10`, `26/26` V7 Gates, [Full Report](docs/robotics-studies.md))

| Study | Real Hardware Dataset(s) | Core FormaMech Capabilities | Key Verified Result | Speed & Certification |
| :--- | :--- | :--- | :--- | :--- |
| **R1 — Tactile Elastomer** | `feats-gelsight-mini` STEP + `glowtact` (`3,997` CNC probes) | 3D `TET10` SDF contact FEM, DiffMJX CFD, V&V 10 hybrid, active test planner | Blind RMSE **`0.687 N`** (**70%** cut vs. raw FEM), **`39.7%` fewer CNC probes** (`14` vs. `23.2`) | **`1.26 ms` (`796 Hz`)** · V&V 10 `VALIDATED` · conservative conformal bound |
| **R2 — Continuum Robot** | `crl-ctcr-pose` (`100k` EM `SE(3)` poses) + Gotelli 9-disk | Leak-free episode split, finite-rotation `SE(3)` Cosserat & solid Capstan tendons, FBG inverse | Blind (`5,000` poses): **`0.710 mm`** 3D tip RMSE; FBG inverse **`0.0003 N`** under `4 µε` noise | **`0.53 ms` (`1,898 Hz`)** · conservative conformal bound `0.986 mm` |
| **R3 → R3-v2 — Soft Pneumatic & ACP-CQR** | Pneumatic Hysteresis (`240k` samples) + Joshi & Paik + `SPONGE` *(Tier B)* | 3D `TET10` Prony+Mullins follower-pressure FEM ($\dot{\mathcal{D}} \ge 0$), passive PHNN, QP-MPC + online `ACP-CQR` CBF | Blind Cycle-4 RMSE cut **`51.7%`** (`0.512 → 0.247 mm`); Joshi upgraded **`REJECTED → VALIDATED`**; **`0` CBF violations** (vs. `63` unfiltered) & `-33.5%` braking gap | **`0.47 ms` (`2,118 Hz` CPU)** · `5/5` PASS · V&V 10 `VALIDATED` |
| **R4 → R8 — Surgical Brain Tissue** | Human Brain 1–7 (`182` specimens, 7 donors, `85.9–434 Pa`) + liver phantom | Ultra-soft kPa 3D `TET10` FEM, `V7-R3` 2-probe online `PanoConstitutiveIdentifier`, tumor localization | Unseen donors: RMSE slashed **`90.45%` (`210.5 → 20.11 Pa`**, hybrid **`13.73 Pa`**), upgraded **`REJECTED → VALIDATED`**, **`100%` conservative upper coverage**; tumor localized to **`0.09 mm`** | **`0.46 ms`** 2-probe ID · `4/4` PASS |
| **R5 → R5-v2 — NIST Assembly Co-Design** | `REASSEMBLE` NIST Task Board #1 (`428,683` 30 Hz Franka frames, 45 episodes) | `V7-R4` 36D Port-Hamiltonian power-residual jamming guard + FEM-certified 3D SIMP + watertight STEP | Blind episode jamming **AUROC `0.619 → 0.908`**, Recall **`80.0%`**, FPR **`9.96%`**; **FEM-certified** 3D finger + **watertight STEP** (`0` open edges) + MJCF / ROS 2 | **`0.019 ms` / seg** · `3/3` PASS · `CERTIFIED` |
| **R6 — Dynamic Tactile Slip** | Meta Sparsh TacBench (`102,628` frames, *Tier C eval-only*) | Coupled 3D `TET10` normal+shear contact FEM + Coulomb friction-cone slip estimator | Blind (`19,727` frames): 3-axis force RMSE **`0.0451 N`**, slip **AUROC `0.9998`**, conservative upper coverage **`95.18%`** | **`0.42 ms` (`2,376 Hz` CPU)** · `4/4` PASS |
| **R7 — Real-to-Sim Two-Way Coupling** | `PhysCoRe` & `PhysTwin` (8 real RGB-D deformable episodes) | 3D `TET10` Prony+Mullins calibration + `LiveSimulatorCoupler` zero-copy C-ABI | Blind 3D Chamfer **`3.635 mm`** (`-34.1%` vs. elastic); C-ABI parity **`0.0` exact**, `stop_grad` verified | **`4.79 ms` / step** · `3/3` PASS |
| **R9 — Closed-Loop Continuum CLIK** | Gotelli 9-disk 2-section 5-DOF Nitinol + `CRL-CTCR` | `OperatorClikController` + nullspace obstacle repulsion + `ACP-CQR` CBF | Closed-loop 3D figure-8 RMSE **`0.231 mm`**, **`0` collisions** (`15.02 mm` min clearance) | **`0.99 ms` (`1,015 Hz` CPU)** · `3/3` PASS |
| **R10 — Adversarial Stress & 1M Scaling** | Injected `det F <= 0`, `96%` crush, `100×` bursts, cross-domain OOD, `10k → 1M` meshes | `V7-R6` `Surface3DEnergyOperator` (AB-UPT + Transolver++ + LRQ) + fail-closed guards | **`5/5` (`100%`)** adversarial FEM refusal; **`20/20` (`100%`)** severe OOD refusal (`0%` false); **`1M` nodes in `831.4 ms` (`454.6 MB` RSS)**, TorchScript diff **`0.0`** | **Chunk drift `2.79e-9`** · `4/4` PASS |

---

## Installation

FormaMech is available on **PyPI** (`pip install formamech`) for **Python 3.11, 3.12, or 3.13**. FormaMech enforces a strict pure-MIT/permissive default installation firewall ([THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)) — the GPLv2+ Python `gmsh` package is isolated behind an explicit opt-in `[cad-gpl]` extra, while pure-MIT/LGPL OpenCASCADE STEP CAD (`[cad-occ]` via `build123d`), MIT-safe external CLI meshing (`SubprocessGmshMesher`), and the full verification/FEM/MCP/export stack install cleanly via `[all-mit]`.

### Option A — Install from PyPI (Recommended for Running FormaMech Locally)

Create and activate a virtual environment first:

```bash
# Linux / macOS
python -m venv .venv
source .venv/bin/activate
```

```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the full pure-MIT stack (or a lightweight subset matching your workflow):

```bash
# Full pure-MIT/permissive stack (FEM, ML, verification, NFCP/CRE, plotting, MCP, ONNX/WebGPU export — zero GPL wheels)
pip install "formamech[all-mit]"

# Optional add-ons:
pip install "formamech[all-mit,cad-occ]"    # Add pure-MIT/LGPL OpenCASCADE STEP CAD kernel (build123d / OCP)
pip install "formamech[all-mit,workbench]"   # Add the browser Workbench (React app over the harness)
pip install "formamech[all-mit,ui]"           # Add the classic Streamlit interface (formamech ui --legacy)
pip install "formamech[verify-lite]"        # Lightweight .fmb & Credibility Passport verifier only (no PyTorch/CAD)
pip install "formamech[runtime]"            # Lightweight inference runtime only (numpy + torch + safetensors)

# Verify your local installation
formamech --version
formamech doctor --check-mesher
```

### Option B — Install from Source (Examples, Phase 0–3 Showcases & WebGPU Studio)

Clone the repository if you want to run the shipped example bundles, Phase 0–3 open-data validation suites, or build the standalone WebGPU Studio locally:

```bash
git clone https://github.com/BBahtiri/formamech.git
cd formamech
python -m venv .venv
# Activate .venv (see above), then:
python -m pip install -e ".[all-mit]"
formamech --version
formamech doctor --check-mesher
```

| Extra (`pip install "formamech[...]"`) | Purpose | License Tier |
| :--- | :--- | :---: |
| `formamech` (base) | Contracts, `.fmb` v2.0 & RFC 8785 receipts, Credibility Passports, `formamech-verify` CLI | Pure MIT |
| `formamech[verify-lite]` | Lightweight Trust Receipt, NFCP/PI-CP, Prager–Synge & `.fmb` verification (`numpy`) — no PyTorch/CAD | Permissive |
| `formamech[runtime]` | Lightweight bundle prediction (`numpy`, `torch`, `safetensors`) — no CAD/FEM stack | Permissive |
| `formamech[all-mit]` | Full permissive stack: DXF/mesh I/O, dual CPU/GPU `TET10` FEM, CANTO/PANN/GSM/EUCLID, `L0/L1/L2` Precision Dial, C99/FMI 3.0/eFMI, HOCBF, FormaHub, MCP, ONNX/WebGPU export, `FormaBench` | Permissive |
| `formamech[cad-occ]` | OpenCASCADE STEP B-Rep CAD & Canonical Region Graph NURBS extraction (`build123d` / OCP) | Apache-2.0 / LGPL |
| `formamech[cad-skin]` | Fills parts of which a file holds only the skin: STL, and STEP faces without a solid ([guide](docs/workflow_3d.md#parts-that-are-only-a-skin), `pytetwild` / fTetWild) | MPL-2.0 |
| `formamech[gpu-fem]` | Optional `torch-sla` CUDA/AMG sparse acceleration for device-resident `torch-sla-3d` backend ([GPU FEM guide](docs/gpu-fem-backend.md)) | Apache-2.0 |
| `formamech[trust-sign]` | Optional Sigstore OIDC keyless DSSE bundle signing (`model-signing>=1.1.1`) | Apache-2.0 |
| `formamech[realtime]` | Compiles the humanoid's control step so that it keeps up with a 2 ms loop (`numba`); see [How it runs in real time](docs/bring-your-own-robot.md#how-it-runs-in-real-time) | Permissive |
| `formamech[workbench]` | Browser Workbench served by `formamech ui` (`fastapi`, `uvicorn`); install it together with `verify` or `all-mit` | Permissive |
| `formamech[ui]` | Classic Streamlit interface for 2D studies, `formamech ui --legacy` (`streamlit`, `plotly`) | Permissive |
| `formamech[cad-gpl]` | **Explicit opt-in** in-process Python `gmsh` OpenCASCADE bindings (GPLv2+ with exception; isolated from `[cad]` and `[all-mit]`) | GPLv2+ (opt-in) |

*For MIT-safe STEP meshing without installing GPL Python bindings, place a system `gmsh` binary on `PATH` (`formamech doctor --check-mesher`) or use `SubprocessGmshMesher`. On Linux, `gmsh` may require `libglu1-mesa`. If you previously installed the older `piginot` distribution, use a fresh virtual environment.*

---

## Quick Start

### 1. Verify and Predict with a Shipped Bundle (30 seconds)

```bash
python -c "from pathlib import Path; Path('.formamech-runs/demo').mkdir(parents=True, exist_ok=True)"
formamech bundle verify bundles/notched-v1-cp-freeze
formamech inspect bundles/notched-v1-cp-freeze
formamech predict bundles/notched-v1-cp-freeze \
  --request bundles/requests/notched-in-domain.json \
  --mode certified --trust-report \
  --output .formamech-runs/demo/prediction.json
```

Use the same bundle directly from Python:

```python
import json
from formamech.bundle import load_bundle, predict
from formamech.cli import parse_request

bundle = load_bundle("bundles/notched-v1-cp-freeze")
with open("bundles/requests/notched-in-domain.json", encoding="utf-8") as handle:
    inputs, queries = parse_request(json.load(handle))

result = predict(bundle, inputs, queries, confidence=False).document()
print(result["verdict"], result["claim_level"])
```

Generate displacement, first-Piola stress, and load-response figures for the shipped DogBone and notched-plate bundles (no training or FEM solves; see [plot gallery](docs/examples.md#prediction-plots) and [DogBone out-of-range refusal demo](docs/campaigns/s29-fast-demo.md)):

```bash
python -m examples.prediction_plots --output .formamech-runs/prediction-plots
```

![Notched-plate model: displacement magnitude in mm and in-plane first-Piola stress norm in MPa](docs/assets/examples/notched-fields.png)

### 2. Launch the Workbench or Serving API

```bash
# The Workbench: geometry, material, analysis, surrogate, design, validate, certify, robotics and deliver pages in the browser
python -m pip install -e ".[cad,verify,workbench]"
formamech ui --workspace .formamech-runs/workbench

# The classic Streamlit interface, which still holds the 2D study flow (CAD import, boundary picker, compile, qualify, Trust Inspector)
python -m pip install -e ".[cad,verify,ui]"
formamech ui --legacy --workspace .formamech-runs/workbench-2d

# Zero-dependency verified HTTP/JSON serving microservice (/health, /metrics, /v1/predict, /v1/verify-receipt, /v1/harness/invoke)
formamech serve-api --workspace .formamech-runs/serving
```

See the [Interactive Workbench Guide](docs/workbench.md) and [v0.3 3D WebGL Viewer](docs/v3-capabilities.md).

### 3. Run the 14-Second CPU Showcase Demo Suite (4 Flagship Demos)

Exercise FormaMech's fail-closed verification funnel, autonomous MCP agent → watertight STEP pipeline, zero-approximation SNAP 3D FEM, and ASME V&V 10 / 7-axis credibility scorecard in one command (~14 s on CPU, zero external downloads; see [Showcase Demo Suite](docs/showcase-demos.md), [code guide](examples/showcase_demos/README.md), and [Colab/Jupyter notebook](examples/showcase_demos/formamech_showcase.ipynb)):

```bash
python -m pip install -e ".[cad,verify,plot,mcp]"
python -m examples.showcase_demos --demo all --output .formamech-runs/showcase-demos
```

### 4. Run FormaMech 2.0 Locally (Python API, Credibility Passports, FormaHub & WebGPU Studio)

Explore the lazy 9-plane Python API (`formamech.domains`), verify `.fmb` v2.0 Credibility Passports, pull verified twins via FormaHub, or launch the zero-upload WebGPU Physics Lab locally:

```python
from formamech import domains

# Inspect available lazy planes without eagerly importing heavy FEM/ML stacks
print([plane.plane_name for plane in domains.ALL_PLANES])
# ['core', 'cad', 'physics', 'discovery', 'operators', 'solvers', 'certify', 'deploy', 'mcp']

# Example: resolve any symbol lazily (e.g. PrecisionDialEngine, EUCLID, C99 exporter, CRG)
PrecisionDialEngine = domains.solvers.PrecisionDialEngine
discover_euclid = domains.discovery.discover_constitutive_euclid_weak
emit_c99 = domains.deploy.emit_c99_edge_runtime
```

```bash
# Verify any .fmb v2.0 archive or Credibility Passport and render an interactive HTML Credibility Card
formamech-verify passport path/to/model.fmb --html passport_card.html

# Search, pull, verify, and render a static HTML explorer for a federated FormaHub catalog
formamech hub search --index formahub-index.json --query lug
formamech hub pull lug-3d-ti64 --index formahub-index.json
formamech hub render-explorer --index formahub-index.json --output formahub_explorer.html

# Run the reproducible Phase 0–3 open-data validation & showcase gates (from source checkout)
python -m benchmarks.phase_suites.phase_0.run_phase0_spine --output-dir .formamech-runs/phase0_showcase
python -m benchmarks.phase_suites.phase_1.run_phase1_gate --output-dir .formamech-runs/phase1_showcase
python -m benchmarks.phase_suites.phase_2.run_phase2_gate --output-dir .formamech-runs/phase2_showcase
python -m benchmarks.phase_suites.phase_3.run_phase3_gate --output-dir .formamech-runs/phase3_showcase
```

Launch the standalone **WebGPU Studio** locally (requires Node.js 20+; 100% client-side `SubtleCrypto` `.fmb` verification + Three.js WebGPU/WebGL2 + ONNX Runtime Web):

```bash
cd frontend/webgpu-studio
npm install
npm run build
npm run preview -- --host 127.0.0.1 --port 4173
# Open http://127.0.0.1:4173/ and drag-and-drop any local .fmb file (0 bytes uploaded)
```

---

## End-to-End Viscoelastic CAD Showcase

Run all six core CAD, physics, multi-geometry, verification, active-learning, design-optimization, 3D `TET10`, and deployment subsystems together on one OpenCASCADE elastomer mount bracket (`nominal-bracket.step`, 40 × 20 mm genus-2 bracket with top relief notch and two asymmetric mounting holes) in **one command (~2.5 min on CPU, no GPU required)**:

```bash
python -m pip install -e ".[cad,verify,plot]"
python -m examples.viscoelastic_cad_showcase --output .formamech-runs/showcase
```

```mermaid
flowchart LR
    S1["1. OpenCASCADE STEP<br/>MeshPolicy & M0/M1/M2"] --> S2["2. P6 Viscoelasticity<br/>FEM, Operator & Guard"]
    S2 --> S3["3. P1 Energy & P2<br/>Multi-CAD OOD / LoRA"]
    S3 --> S4["4. Dual-Backend DWR<br/>Tier 0/1/1.5/2 & N*"]
    S4 --> S5["5. P3 Active Learning<br/>& P5 CAD Design Opt"]
    S5 --> S6["6. Follower, Contact,<br/>3D TET10 & MCP/FMU"]
```

| Stage | Subsystem Exercised | Measured Live-Run Highlight *(1 CPU thread, `float64`, `147.2 s` total)* |
| :---: | :--- | :--- |
| **1** | STEP import, `MeshPolicy` & `M0/M1/M2` | Maps 8 STEP edges to 7 semantic groups; `M0 = 369 → M1 = 1,476 → M2 = 5,904` tris; area error `1.56% → 0.51%`, chord error `0.348 → 0.161 mm` |
| **2** | P6 2-branch Generalized Maxwell viscoelasticity | Tangent FD error **`7.57e-11`**; **`27.3%`** hold stress relaxation; **`12.3×`** online speedup; `GuardedStatefulStepper` zeros peak residuals with $\dot{\mathcal{D}} \ge 0$ |
| **3** | P1 hierarchical energy & P2 multi-CAD OOD / LoRA | `M0 → M1` cuts displacement error **`-28.5%`**; OOD gate separates ID (`0.97`) from extreme CAD (**`24.97`**, refused); `1,256`-param LoRA (`0.35 s`) reaches **`2.38%`** (`9.6×` faster than from-scratch) |
| **4** | Dual-backend parity, Tier 0/1/1.5/2 funnel, Spectral Repair & `N*` | `TorchFem` vs. `ScikitFem` parity **`1.77e-15`**; Tier 0 **`11.6 ms`**; Reaction DWR `0.437` vs. True `0.435`; Spectral Repair rescues `det F: -1.00 → +0.66` to `7` Newton iters; honest break-even **`N* = 34.2`** |
| **5** | P3 DWR active learning & P5 FEM-guarded lightweighting | `physics_dwr_diversity` finds **`1.81×`** higher true FEM error & **`1.93×`** broader shape spread; P5 certifies **`-9.1%`** P2-FEM-verified area reduction (`749.1 → 681.3 mm²`) |
| **6** | Follower pressure, 2.5D contact, 3D `TET10` & 7 deployment gates | Follower unsymmetric tangent FD **`1.47e-10`**; contact penetration **`5.74e-6 mm`**; `TET4` locking refused at `nu = 0.49`; 3D operator grad FD **`5.35e-13`**; **7/7 gates PASS** (Trust Receipt, `safetensors`, Inspector dossier, sandboxed MCP, FMI 3.0 FMU) |

![Stage 4 of the Viscoelastic CAD Showcase: live P4 DWR adjoint QoI error attribution, Tier 1.5 test-time physics LoRA, Tier 2 spectrally safe warm-start repair, and honest amortized break-even curve N*](docs/assets/examples/viscoelastic_showcase/04_verification_funnel_and_receipts.png)

See the [full 6-stage walkthrough, plots, and API guide](examples/viscoelastic_cad_showcase/README.md) for instructions on swapping in your own STEP geometry or material law.

---

## Autonomous AI-Agent & MCP Harness

FormaMech exposes its verified physics, B-Rep sensitivity, discovery, export, and audit stack through a sandboxed, CloakFEM budget-guarded, hash-chained harness designed for direct autonomous AI-agent operation ([AGENTS.md](AGENTS.md), [v0.4 Agent Harness Guide](docs/v4-agent-harness.md)).

### Option A — Model Context Protocol (`MCP`, `stdio` & Stateless Streamable HTTP)

Install FormaMech with MCP support from PyPI:

```bash
pip install "formamech[all-mit]"
```

Choose the **tool profile** matching your AI agent:
- **`--profile oracle` (Recommended for AI CAD & Engineering Agents):** Clean **5-primitive Sensitivity MCP Oracle** composable with `build123d-mcp` / `freecad-mcp`:
  1. `verify_cad_physics` — Import STEP/CRG, evaluate certified `L0` NFCP/CRE (or auto-escalate OOD / `HIGH` risk tier to exact `L1` 3D FEM), and return a signed Credibility Passport + hotspot `CanonicalFaceID`.
  2. `compute_brep_sensitivities` — Compute ranked face- and feature-level structural gradients ($\partial \sigma_{\max}/\partial \theta_k$, $\partial C / \partial \theta_k$) so the CAD agent knows *which* fillet, rib, or wall to modify instead of guessing blindly.
  3. `discover_material_from_test` — Run zero-FEM EUCLID / PANN discovery + active next-lab-test recommendation under strict ASME V&V 10 separation.
  4. `export_qualified_twin` — Export parity-verified `webgpu` / `fmi3` / `c99` / `efmi` runtimes strictly gated by qualification status (`--require-qualified`).
  5. `audit_credibility_passport` — Verify RFC 8785 + DSSE signatures and emit an evidence dossier laid out like ASME V&V 40 / EU AI Act Annex IV documentation (a template, not a certification).
- **`--profile full`:** Legacy 18-tool progressive discovery catalog (`discover_capabilities`, `describe_capability`, `invoke_capability`, `session_status`, `describe_state_machines`, plus direct CAD/FEM/optimization/verification tools), 6 read-only resources (`formamech://capabilities`, `formamech://state-machines`, `formamech://session/status`, `formamech://session/ledger`, `formamech://workspace/tree`, `formamech://artifact/{relpath}`), and 5 engineering prompts.
- **`--profile combined`:** Exposes both the 5-primitive Sensitivity Oracle and the full progressive catalog simultaneously.

#### 1. Connect via `stdio` (Claude Code, Claude Desktop, Cursor, Windsurf, Codex)

Start locally or verify the server starts cleanly:

```bash
formamech mcp serve --profile oracle --workspace ./formamech-workspace --max-dofs 150000
```

**Claude Code (one command):**

```bash
claude mcp add formamech -- formamech mcp serve --profile oracle --workspace ./formamech-workspace --max-dofs 150000
```

**Cursor / Claude Desktop / Generic MCP Client (`mcp.json` / `claude_desktop_config.json`):**

```json
{
  "mcpServers": {
    "formamech": {
      "command": "formamech",
      "args": [
        "mcp",
        "serve",
        "--profile",
        "oracle",
        "--workspace",
        "/absolute/path/to/formamech-workspace",
        "--max-dofs",
        "150000",
        "--max-fem-solves",
        "16"
      ]
    }
  }
}
```

> **Tip:** If you installed FormaMech inside a virtual environment that is not on your global `PATH`, set `"command"` to the full path of the venv executable (e.g. `"/path/to/.venv/bin/formamech"` on Linux/macOS or `"C:\\path\\to\\.venv\\Scripts\\formamech.exe"` on Windows). Pass `--require-qualified` to fail-closed any prediction lacking a verified qualification manifest.

#### 2. Connect via Stateless Streamable HTTP (Multi-Agent / CI / Remote Clients)

```bash
formamech mcp serve \
  --profile oracle \
  --transport http \
  --host 127.0.0.1 \
  --port 8765 \
  --workspace ./formamech-workspace \
  --max-dofs 150000
```

Quick smoke test against the running HTTP endpoint:

```bash
curl -s http://127.0.0.1:8765/health
curl -s http://127.0.0.1:8765/mcp \
  -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}'
```

### Option B — Machine-Readable Agent CLI & LLM Tool Schema Exporters

```bash
formamech agent capabilities --domain optimize
formamech agent describe optimize.topology_simp_3d
formamech agent invoke cad.generate_sample_3d --workspace .formamech-runs/study --args-json '{"template":"box"}'
formamech agent invoke fem.solve_3d_solid --workspace .formamech-runs/study --dry-run --args-json '{"youngs_modulus_mpa":100.0}'
formamech agent verify-ledger --workspace .formamech-runs/study
formamech agent export-tools --provider openai --mode progressive
```

### Option C — Python SDK (`FormaMechAgentHarness`)

```python
from piginot.harness import FormaMechAgentHarness, HarnessBudget

harness = FormaMechAgentHarness(
    ".formamech-runs/study",
    budget=HarnessBudget(max_fem_solves=16),
)
caps = harness.invoke("discover.capabilities", {"domain": "cad"})
env = harness.invoke("cad.generate_sample_3d", {"template": "box", "mesh_size_mm": 7.0})
assert env.ok
```

Every invocation returns a fail-closed `HarnessEnvelope` (`ok`, `error_code`, `recovery_hint`, `allowed_next_actions`, `receipt_sha256`) logged to a tamper-evident SHA-256 hash-chained `ledger.jsonl`. A nonlinear solve that did not converge carries an `error_code`, how far it got and the arguments to try next ([Did the solve converge?](docs/convergence.md)).

---

## Train and Qualify on Your Own CAD

Work inside a separate folder outside the source checkout or under gitignored `.formamech-runs/`, keeping the source checkout clean and committed for numerical execution.

### 2D Fixed-Profile STEP / DXF Workflow

```bash
# 1. Import and inspect boundary identifiers (see docs/campaigns/own-cad-meshing.md for MeshPolicy)
formamech cad import profile.step --unit mm --mesh-size-mm 1 --output geometry
formamech cad inspect geometry

# 2. Bind material, boundary conditions & load ranges, then inspect the execution plan before running
formamech cad prepare --project geometry --settings physics.json --output inputs --execution-profile
formamech compile --spec inputs/problem.json --config inputs/config.json --output preview --plan-only

# 3. Train, compare with FEM, and export a hash-bound candidate bundle (supports --resume)
formamech compile --spec inputs/problem.json --config inputs/config.json --output run

# 4. Run policy-driven 7-family numerical qualification, split-conformal calibration & deployment gates
formamech qualify run run/candidate-bundle --preset dev --sample-dev 9 --backend torch-fem --output qual
formamech qualify verify run/candidate-bundle --manifest qual/qualification-manifest.json --min-claim DEVELOPMENT_VERIFIED
```

- See [own-CAD workflow](docs/campaigns/own-cad-workflow.md), [meshing & convergence](docs/campaigns/own-cad-meshing.md), [compiler guide](docs/campaigns/s28-compiler-guide.md), [custom materials](docs/campaigns/s29-custom-material.md), and [model qualification](docs/qualification.md).
- To **save and reuse** a bundle on another machine, copy the entire `candidate-bundle/` directory, install `formamech[runtime]`, run `formamech bundle verify`, and predict—runtime prediction requires neither the CAD file nor the mesher/FEM stack ([bundle guide](docs/bundle.md)).

### 3D STEP Solids, Parametric Families & Legacy CAE Archives

```bash
# 3D STEP solid generation, TET10 meshing & inspection (docs/workflow_3d.md)
formamech cad sample-3d --template mounting-lug --output .formamech-runs/lug.step
formamech cad import-3d .formamech-runs/lug.step --unit mm --mesh-size-mm 6.2 --element tet10 --output .formamech-runs/geom3d
formamech cad inspect-3d .formamech-runs/geom3d

# Parametric 2D/3D CAD families & FEM-guarded optimization (docs/parametric_cad.md, docs/v3-capabilities.md)
formamech cad parametric init --help
formamech cad parametric-3d --help

# Solver-agnostic CAE archive ingestion & screening (.inp, .cdb, .bdf, .k, VTU/XDMF — docs/v3-capabilities.md, docs/v5-production-gap.md)
formamech ingest --help
```

![3D CAD and nonlinear FEM: 316,851-parameter Surface3DEnergyOperator on a 3,166-node TET10 industrial mounting lug showing unseen multi-axial holdout errors, honest break-even N*, and 3D FEM vs. neural stress fields](docs/assets/workflows/workflow_3d_mounting_lug_operator.png)

---

## Complete Capability & Documentation Map

### Workflows, Solvers & Production Modules

Track IDs (`P1`–`P6`, `Q1`, `J2`, `V5`–`V7`, …) name development tracks, not package versions. Everything listed here ships in the current release; see [CHANGELOG.md](CHANGELOG.md) for what each version added.

| Track IDs | What they name | First shipped in a package |
| :--- | :--- | :--- |
| `S1`–`S29` | Sprints of the 2D/3D core: problem spec, certificates, calibrated bounds, verified serving | `0.3.0` (built from source as the `0.2.0.dev0` line before that) |
| `P1`–`P6`, `Q1`, `J2` | The workflow, qualification and plasticity tracks in the table below | `0.3.0` |
| `V3`–`V7` (`V3-1`, `V4-0`, `V5-1`, `V6-R1`–`V6-R6`, `V7-R6`, …) | 3D scaling, the agent harness, the production gap and the robotics tracks | `0.3.0` |
| `P1-A`–`P2-D` | The licensing, conformal, hypercircle, GPU FEM and FormaBench items of the consolidation release | `0.3.0` |
| `Phase 0`–`Phase 3` (`W0.1`–`W3.5`) | The FormaMech 2.0 spine: `.fmb` v2, whole-domain conformal bands, the Precision Dial, edge and FMI export | `0.4.0` |

The package version is the one in `pyproject.toml` (and on PyPI); [CHANGELOG.md](CHANGELOG.md) lists what is not released yet.

| Domain | Track / Release | Key Capabilities | Guide |
| :--- | :---: | :--- | :--- |
| **Core Workflows** | `P1`–`P6` | Hierarchical `M0/M1/M2` energy training, multi-CAD tokens/OOD/LoRA, DWR active FEM, live `CADTrustReport` DWR adjoints, FEM-guarded design opt, viscoelastic rollouts | [Advanced Workflows](docs/advanced-workflows.md) · [Examples](examples/advanced_workflows/README.md) |
| **Qualification & Gates** | `Q1` | 7-family `reduce_families` verification, `DEV` split-conformal calibration, CI regression diffs (`qualify diff`), `--require-qualified` gates | [Qualification Guide](docs/qualification.md) |
| **Interactive Workbench** | `W1` / `v0.3` | React browser app (`formamech ui`) with a page per task, schema-generated forms for every capability, a 3D viewer, jobs, an audit ledger and sign-off; classic Streamlit interface for 2D studies (`formamech ui --legacy`) | [Workbench Guide](docs/workbench.md) |
| **Elastoplasticity** | `J2` / `v0.3` | Small-strain J2 (linear/Voce, 3D, plane strain, Schur plane stress), Armstrong–Frederick kinematic + thermal softening, finite-strain Hencky `F = F_e F_p`, Ortiz–Steinmann operator & guarded rollouts | [Plasticity Guide](docs/plasticity.md) · [v0.3 Capabilities](docs/v3-capabilities.md) |
| **Parametric CAD & 3D** | `PCAD` / `3D` | `TopologyStabilityGuard`, `GeometryOODDetector`, OpenCASCADE 3D `TET10` FEM, $O(N \cdot S)$ `Surface3DEnergyOperator` (`165.4×` lug speedup, `N* = 59`) | [Parametric CAD](docs/parametric_cad.md) · [3D Workflow](docs/workflow_3d.md) |
| **3D Scaling & Interop** | `v0.3` | `pcg-amg`/`gmres-ilu` sparse solvers, neural coarse-space deflation, GPU compute governance, 3D assemblies/contact, modal & thermo-mechanics, VTU/PVD/glTF export | [v0.3 Capabilities](docs/v3-capabilities.md) |
| **Agent Harness & 3D Prod** | `v0.4` | 18-tool MCP server, `formamech agent`, external solver oracles (`ccx`, Abaqus, MAPDL, DOLFINx; CalculiX selectable as the reference solver for claims), shipped 3D foundation checkpoint, shells/beams, eigen/Riks buckling, dynamics, fatigue & AT2 fracture, 3D SIMP/FFD, fleet & continual qualification | [v0.4 Agent Harness](docs/v4-agent-harness.md) |
| **Production Trust & ETM** | `V5` | `< 1%`-overhead 3D conservative conformal UQ, element-bound hotspots (NAFEMS `LE10`), physics-regime guards, ASME V&V 10 hybrid grounding & active test planner, SimOps fabric, DfM + watertight B-Rep STEP + GD&T, Annex IV-style documentation template & HITL sign-off workflow, 3D ETM multiphysics (NAFEMS `T1/T3/T4/LE11`) | [V5 Production Gap](docs/v5-production-gap.md) |
| **Robotics & Control** | `V6`–`V7` | 3D SDF contact + DiffMJX CFD, `SE(3)` Cosserat & solid Capstan tendons, 3D Prony+Mullins follower-pressure FEM, passive PHNN QP-MPC + online `ACP-CQR` CBF, operator CLIK, 2-probe `PANO` tissue ID, C-ABI live two-way coupling, `1M`-node CPU scaling | [V6 Robotics](docs/v6-robotics.md) · [V7 Robotics](docs/v7-robotics.md) · [Studies R1–R10](docs/robotics-studies.md) |
| **Safeguarded Preconditioning** | `SNAP` / `v0.3` | Multilevel nonlinear neural preconditioning with exact Dirichlet compliance, `det F > 0`, Armijo/residual merit safeguards & wall-clock merit-efficiency EMA cooldown | [SNAP Guide](docs/snap_preconditioning.md) |
| **Deterministic Certification** | `Tier 1.25` / `v0.3` | Prager–Synge hypercircle + IEEE-754 outward-rounded ball quadrature (`PragerSyngeCertifier`, optional `python-flint`), Airy stress potential, Newton–Kantorovich finite-strain contraction & `VerificationTier.HYPERCIRCLE_CERTIFIED` | [Deterministic Certification](docs/deterministic-certification.md) |
| **GPU FEM & `torch-sla-3d`** | `P2-B` / `v0.3` | Device-resident pure-PyTorch `TET10`/`TET4` float64 assembly (`<= 1e-12` parity), matrix-free tangent matvec, multiplicative `F = F_m F_th F_ch` swelling seam & `torch-sla` direct/AMG/CG + `O(1)` adjoints | [GPU FEM Backend](docs/gpu-fem-backend.md) |
| **Neural Materials, GSM & IPC** | `Tracks 2–4` / `v0.3` | Finite-strain `PANN` (`W(I)=0`, `P(I)=0`, elliptic everywhere) + real 6-hole rubber/18-coupon validation, `STATEFUL_NEURAL` GSM ($\mathcal{D} \ge 0$), pure-MIT 3D CCD-filtered IPC contact, `BatchedNewtonWarpCoupler` & `FormaBench` (`formamech bench trust`) | [Neural FEMU Guide](docs/neural_femu.md) · [Real-World Validation](docs/real-world-validation.md) |
| **FormaMech 2.0 Architecture** | `Phases 0–3` | Universal `.fmb` v2.0 + JSON-LD Credibility Passport, whole-field NFCP + 3D CRE, 5-Primitive Sensitivity MCP (`stdio` + Streamable HTTP), standalone WebGPU Studio, SE(3) Canonical Region Graph + CANTO NURBS + Maxwell $H(\mathrm{div})$ stress head, `L0/L1/L2` Precision Dial + HINTS/FPNO + ADR-204 immutable loop, zero-FEM EUCLID + Bayesian PANN, heap-free C99 / native FMI 3.0 / eFMI, 1 kHz HOCBF + globally $C^2$ smooth contact, Federated FormaHub CLI, & optional Reduced-Basis CROWN plugin (`plugins/formamech-crown/`) | [Phase 0–3 Suites](benchmarks/phase_suites/) · [WebGPU Studio](frontend/webgpu-studio/) · [CROWN Plugin](plugins/formamech-crown/README.md) |

### Material Models

| Family | Available Models |
| :--- | :--- |
| **Isotropic hyperelasticity** | Compressible Neo-Hookean, Mooney–Rivlin, Yeoh, Gent |
| **Anisotropic fibre reinforcement** | HGO, single-family HGO, GOH (with tension-only ramp & material-symmetry admission) |
| **Custom strain-energy formulas** | Declared isotropic or fibre strain-energy formulas with unit checks, symmetry checks & 8-check admission gate ([example](examples/custom_material/README.md)) |
| **Polyconvex Neural Materials (`PANN`)** | Finite-strain ICNN strain-energy laws (`piginot.materials.neural_polyconvex`) discovered from DIC/force data via POD+ESCW hyperreduced FEMU |
| **Stateful viscoelasticity (`P6` / `V7-R1`)** | 2D & 3D finite-strain Generalized Maxwell (Prony series) + Ogden–Roxburgh Mullins damage with exact algorithmic tangents and nonnegative dissipation ($\dot{\mathcal{D}} \ge 0$) |
| **Elastoplasticity (`J2` / `V3-4`)** | Small-strain J2 (linear & Voce isotropic hardening in 3D, plane strain, Schur-condensed plane stress), Armstrong–Frederick combined kinematic hardening with thermal softening, and multiplicative finite-strain Hencky J2 (`F = F_e F_p`) |

---

## Scope, Epistemic Discipline & Limitations

FormaMech is engineered around explicit trust boundaries—read [docs/limitations.md](docs/limitations.md) before relying on numerical outputs for engineering decisions:

- **ASME V&V 10 orthogonality:** Numerical verification (`ClaimLevel`, capped at `HOLDOUT_VERIFIED` in `src/piginot/verification/status.py`) measures discrete agreement with a declared FEM model inside its input envelope only. It never establishes physical experimental validation unless `validate.experimental_vv10` passes blind physical holdouts (`ExperimentalValidationTier`).
- **Fail-closed provenance:** Newly compiled CAD candidates, low-rank adapters, active-FEM multi-fidelity runs (explicitly disclosed as `multi-fidelity-label-efficient`, never `label-free`), design optimization reports, and stateful rollouts retain `NOT_VERIFIED` until formally qualified. Shipped specimen bundles carry their own recorded claim levels ([benchmarks](docs/benchmarks.md)), which do not transfer to newly trained geometries.
- **Current modeling boundaries:** Rate-independent crystal plasticity remains outside the current verified interface. The breaking load of a part is for materials that crack before they yield, for metals that yield, harden and tear, by their tensile test, and for rubber with a cut ([docs](docs/breaking-load.md)); how far a metal part moves until it tears is a guide, not a firm number; its life under load cycles is for one load that repeats ([docs](docs/load-cycles.md)). A tool or a second deformable part pressed into your part is a capability checked against Hertz ([docs](docs/analyses-on-your-part.md)), without friction. Contact of several bodies with friction and self-contact exist as a library (`piginot.fem.ipc_contact_3d`, IPC barrier with lagged friction and CCD) that no capability or Workbench page runs, so they are not part of the verified interface. For the fixed-profile 2D compiler, essential boundaries use straight line groups; see [docs/limitations.md](docs/limitations.md) and [docs/architecture.md](docs/architecture.md) for exact per-subsystem limits.

---

## How to Cite

If FormaMech contributes to your research, cite the software and record the exact version and commit used. [CITATION.cff](CITATION.cff) supplies the metadata for GitHub's **Cite this repository** button.

```bibtex
@misc{bahtiri_formamech,
  author  = {Bahtiri, Betim},
  title   = {{FormaMech}},
  year    = {2026},
  version = {0.4.0},
  url     = {https://github.com/BBahtiri/formamech}
}
```

For a source checkout, record `formamech --version` and `git rev-parse HEAD` alongside your configuration and receipts.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) and the [Code of Conduct](CODE_OF_CONDUCT.md). To set up a development environment and run the standard verification checks:

```bash
python -m pip install -e ".[dev,geometry,cad,physics,fem,ml,verify,plot]"
python -m ruff check .
python -m ruff format --check .
python -m mypy --strict src/
python -m mkdocs build --strict -f mkdocs.yml
python -m pytest --cov=src/formamech --cov=src/piginot --cov-fail-under=90
```

## License and Attribution

FormaMech is licensed under the [MIT License](LICENSE). Third-party dependency license boundaries and the GPLv2+ `[cad-gpl]` isolation firewall are documented in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) and [upstream sources](docs/adr/upstream-sources.md).

FormaMech does not claim a faithful reproduction of GNOT or GINO, nor of GINOT. The shipped DogBone and notched bundles use this project's energy-form operator:

```text
architecture_id: pi-ginot-energy-parametric-film-v1
```

The Python package and CLI command are `formamech`. The `piginot` command and imports remain compatibility aliases so existing bundle schemas, architecture identifiers, and recorded provenance records remain readable.
