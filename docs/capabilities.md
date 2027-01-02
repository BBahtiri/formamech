# Everything FormaMech can do

The [README](https://github.com/BBahtiri/formamech#readme) is the short tour. This page is the long one. Read [Limitations](limitations.md) with it: it says what each feature has and has not been checked against.

FormaMech spans **2D planar profiles and 3D volumetric solids** across finite-strain hyperelasticity, viscoelasticity, elastoplasticity, fracture, contact, coupled electro-thermal-mechanical multiphysics, and soft/continuum robotics. Every prediction, adapter, optimized CAD part, and agent action runs inside a deterministic, CPU-accessible, cryptographically auditable verification architecture governed by **ASME V&V 10** epistemic discipline and conservative conformal bounds (informed by the unpublished draft SAE ARP6983 / EUROCAE ED-324; not a compliance claim).

```mermaid
flowchart LR
    A["CAD / SimOps / Lab Data<br/>2D/3D STEP · DXF · .inp/.cdb/.bdf/.k · DIC/FOS"] --> B["Physics & Dual Nonlinear FEM<br/>TET10 · ETM · Visco · J2 · Contact · Cosserat"]
    B --> C["Variational Neural Operators<br/>PI-GINOT · Multi-Topology · PANN · 3D LoRA"]
    C --> D["Fail-Closed Verification Funnel<br/>OOD Gate · DWR Adjoint · Conformal Bounds · SNAP · Exact FEM"]
    D --> E["Certified Outputs<br/>RFC 8785 Receipts · Watertight STEP · Sub-ms QP Control · MCP / FMU / ROS 2"]
```

## What it looks like

Every animation below is driven live on CPU by **FormaMech's 3D Neural Operator (`Surface3DEnergyOperator` + exact ADF clamp lifting) and pure-MIT 3D FEM / multiphysics solvers** (exact curved quadratic `TET10` surface meshes, OpenCASCADE B-Rep CAD, and Three.js WebGL PBR rendering — see [Showcase Demos](showcase-demos.md) to reproduce):

![FormaMech 3D Neural Operator (1.7 ms, 3,348x faster) vs. Exact 3D TET10 FEM (5,724 ms) on Blind Unseen 3D Multi-Axis Bend and Twist Loads with 0.000 mm Exact ADF Clamp Error](assets/showcase_demos/sim3d_neural_operator_live.gif)

| **3D Structural Bending & Stress** *(9,654-DOF `TET10`, 1:1 Scale)* | **AI 3D Lightweighting → Watertight CAD** *(-52% Mass, `0` Open Edges)* |
| :---: | :---: |
| ![Real 3D Structural Bending and von Mises Stress on OpenCASCADE L-Bracket](assets/showcase_demos/sim3d_lbracket_bending.gif) | ![Live 3D AI SIMP Topology Carving to Watertight OpenCASCADE B-Rep STEP and 3D FEM Proof](assets/showcase_demos/sim3d_topology_carving.gif) |
| **3D Coupled Heat Wave & Thermal Warpage** *(`20 → 450 °C`, `F = F_m · F_th`)* | **3D Structural Vibration & Resonance Modes** *(14,928-DOF `TET10` Lug)* |
| ![Real 3D Transient Heat Conduction Wave and Finite-Strain Thermal Warpage Around Bore](assets/showcase_demos/sim3d_thermo_warp.gif) | ![Real 3D Aerospace Mounting Lug Natural Vibration Eigenmodes 1, 2, and 3](assets/showcase_demos/sim3d_modal_lug.gif) |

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
- **Full nonlinear structural & multiphysics stack:** 2D/3D OpenCASCADE STEP & DXF import, `M0/M1/M2` mesh hierarchies, quadratic `TET10` hyperelasticity, 2D/3D Prony + Ogden–Roxburgh Mullins viscoelasticity, 2D/3D J2 elastoplasticity (linear, Voce, combined kinematic hardening, finite-strain Hencky), DKT-CST shells & Timoshenko beams, eigen-buckling & Crisfield Riks arc-length continuation (on your own part: [buckling and snap-through](buckling-and-snap-through.md)), implicit/explicit transient dynamics, ASTM E1049-85 fatigue, the life of your part under load cycles until a crack starts and until it breaks ([on your own part](load-cycles.md)), phase-field fracture (cohesive, AT1, AT2, ductile metal and rubber at large strains) that finds the breaking load of a brittle part, a metal part that yields or a cut rubber one and follows its crack ([on your own part](breaking-load.md)), and coupled multi-material 3D electro-thermal-mechanical (ETM/CHT) FEM verified against published NAFEMS standards (`LE10`, `LE11`, `T1`, `T3`, `T4`).
- **Solver-agnostic SimOps fabric:** Native pure-MIT readers for Abaqus/CalculiX (`.inp` + `.sta`/`.msg`), Ansys ASCII (`.cdb`), LS-DYNA (`.k`), Nastran (`.bdf`), SimJEB/DeepJEB (`.npz`), and VTU/XDMF, quarantining solver defects separately from valid physical failures into leak-free `ShardedMeshDataset3D` corpora.
- **FEM-certified generative design → editable STEP:** 3D SIMP topology optimization and Bernstein FFD shape optimization with DfM constraints (keep-out datums, AM overhang, pull-direction draft, worst-case GD&T corner checks) certified by exact 3D FEM and synthesized into **watertight ISO-10303-21 B-Rep STEP** solids (`0` open edges, exact cylindrical bolt bores preserved).

### 5. Real-Time Certified Robotics & Surgical Physics AI (`V6`–`V7`)
- **Soft, tactile & continuum mechanics:** 3D `TET10` SDF contact (`SPHERE`, `FLAT_PUNCH`, `BOX`, `WEDGE_EDGE`) with Coulomb friction & DiffMJX straight-through gradients, exact finite-rotation `SE(3)` Cosserat & solid Capstan tendon solvers, and 3D Nanson follower-pressure bellows FEM.
- **Fast CPU control on reference plants & online ID:** Strictly passive `PortHamiltonianSurrogate`, `< 1 ms` `CondensedQpMpcController`, online Adaptive Conformal Quantile CBF (`ACP-CQR`), `1,015 Hz` infinite-dimensional `OperatorClikController`, `0.46 ms` 2-probe `PanoConstitutiveIdentifier` for patient-specific tissue moduli, and Port-Hamiltonian power-residual jamming/slip estimators. These timings are for the reference plants; humanoid stand and walk runs and the filtered MPC on an imported robot are offline simulations (a 2 ms humanoid control step takes 10 to 15 ms of CPU, the filtered MPC about 0.3 s per step). The port-Hamiltonian surrogate and the power-residual estimators are research code in the Python API: no Workbench page or agent capability uses them on your robot.
- **Live coupling & 1M-node CPU scaling:** Zero-copy `ctypes` C-ABI two-way simulator coupling (`LiveSimulatorCoupler` with `stop_grad_residual`, research code in the Python API), MuJoCo MJCF & ROS 2 exports, and `Surface3DEnergyOperator` scaling to **`1,000,000` surface nodes in `831.4 ms` (`454.6 MB` Peak RSS)** on CPU with `0.0` TorchScript export parity.

### 6. Autonomous AI-Agent Harness, WebGL Workbench & Open Interop
- **Native MCP server (2026-07-28, with 2025-11-25 back to 2024-11-05 negotiated) & agent harness:** 18 tools, 6 read-only resources, 5 engineering prompts, progressive discovery (`discover` → `describe` → `dry_run` → `invoke`), an HTTP transport behind a host and origin allowlist and a bearer token, workspace sandboxing, hard DOF/FEM budgets, FSM-enforced lifecycle gates, hash-chained `ledger.jsonl`, and OpenAI / Anthropic / Gemini JSON Schema tool exporters.
- **Workbench & production exports:** a React browser app (`formamech ui`) with one page per task (geometry, material, analysis, surrogate, design, validate, certify, robotics, deliver) over the same 157 capabilities as the CLI and MCP server, a classic Streamlit interface for 2D studies (`formamech ui --legacy`), a zero-dependency HTTP serving microservice (`formamech serve-api`), plus FMI 3.0 FMU, ONNX, TorchScript, ParaView VTU/PVD, and glTF 2.0 exports.

## Workflows, solvers and production modules

Track IDs (`P1`–`P6`, `Q1`, `J2`, `V5`–`V7`, …) name development tracks, not package versions. Everything listed here is on `main`. The latest release on PyPI can have less; see [CHANGELOG.md](https://github.com/BBahtiri/formamech/blob/main/CHANGELOG.md) for what each version added.

| Track IDs | What they name | First shipped in a package |
| :--- | :--- | :--- |
| `S1`–`S29` | Sprints of the 2D/3D core: problem spec, certificates, calibrated bounds, verified serving | `0.3.0` (built from source as the `0.2.0.dev0` line before that) |
| `P1`–`P6`, `Q1`, `J2` | The workflow, qualification and plasticity tracks in the table below | `0.3.0` |
| `V3`–`V7` (`V3-1`, `V4-0`, `V5-1`, `V6-R1`–`V6-R6`, `V7-R6`, …) | 3D scaling, the agent harness, the production gap and the robotics tracks | `0.3.0` |
| `P1-A`–`P2-D` | The licensing, conformal, hypercircle, GPU FEM and FormaBench items of the consolidation release | `0.3.0` |
| `Phase 0`–`Phase 3` (`W0.1`–`W3.5`) | The FormaMech 2.0 spine: `.fmb` v2, whole-domain conformal bands, the Precision Dial, edge and FMI export | `0.4.0` |

The version of a checkout is the one in `pyproject.toml`; PyPI has the latest release. [CHANGELOG.md](https://github.com/BBahtiri/formamech/blob/main/CHANGELOG.md) lists what is not released yet.

| Domain | Track / Release | Key Capabilities | Guide |
| :--- | :---: | :--- | :--- |
| **Core Workflows** | `P1`–`P6` | Hierarchical `M0/M1/M2` energy training, multi-CAD tokens/OOD/LoRA, DWR active FEM, live `CADTrustReport` DWR adjoints, FEM-guarded design opt, viscoelastic rollouts | [Advanced Workflows](advanced-workflows.md) · [Examples](https://github.com/BBahtiri/formamech/blob/main/examples/advanced_workflows/README.md) |
| **Qualification & Gates** | `Q1` | 7-family `reduce_families` verification, `DEV` split-conformal calibration, CI regression diffs (`qualify diff`), `--require-qualified` gates | [Qualification Guide](qualification.md) |
| **Interactive Workbench** | `W1` / `v0.3` | React browser app (`formamech ui`) with a page per task, schema-generated forms for every capability, a 3D viewer, jobs, an audit ledger and sign-off; classic Streamlit interface for 2D studies (`formamech ui --legacy`) | [Workbench Guide](workbench.md) |
| **Elastoplasticity** | `J2` / `v0.3` | Small-strain J2 (linear/Voce, 3D, plane strain, Schur plane stress), Armstrong–Frederick kinematic + thermal softening, finite-strain Hencky `F = F_e F_p`, Ortiz–Steinmann operator & guarded rollouts | [Plasticity Guide](plasticity.md) · [v0.3 Capabilities](v3-capabilities.md) |
| **Parametric CAD & 3D** | `PCAD` / `3D` | `TopologyStabilityGuard`, `GeometryOODDetector`, OpenCASCADE 3D `TET10` FEM, $O(N \cdot S)$ `Surface3DEnergyOperator` (`165.4×` lug speedup, `N* = 59`) | [Parametric CAD](parametric_cad.md) · [3D Workflow](workflow_3d.md) |
| **3D Scaling & Interop** | `v0.3` | `pcg-amg`/`gmres-ilu` sparse solvers, neural coarse-space deflation, GPU compute governance, 3D assemblies/contact, modal & thermo-mechanics, VTU/PVD/glTF export | [v0.3 Capabilities](v3-capabilities.md) |
| **Agent Harness & 3D Prod** | `v0.4` | 18-tool MCP server, `formamech agent`, external solver oracles (`ccx`, Abaqus, MAPDL, DOLFINx; CalculiX selectable as the reference solver for claims), shipped 3D foundation checkpoint, shells/beams, eigen/Riks buckling, dynamics, fatigue & AT2 fracture, 3D SIMP/FFD, fleet & continual qualification | [v0.4 Agent Harness](v4-agent-harness.md) |
| **Production Trust & ETM** | `V5` | `< 1%`-overhead 3D conservative conformal UQ, element-bound hotspots (NAFEMS `LE10`), physics-regime guards, ASME V&V 10 hybrid grounding & active test planner, SimOps fabric, DfM + watertight B-Rep STEP + GD&T, Annex IV-style documentation template & HITL sign-off workflow, 3D ETM multiphysics (NAFEMS `T1/T3/T4/LE11`) | [V5 Production Gap](v5-production-gap.md) |
| **Robotics & Control** | `V6`–`V7` | 3D SDF contact + DiffMJX CFD, `SE(3)` Cosserat & solid Capstan tendons, 3D Prony+Mullins follower-pressure FEM, passive PHNN QP-MPC + online `ACP-CQR` CBF, operator CLIK, 2-probe `PANO` tissue ID, C-ABI live two-way coupling, `1M`-node CPU scaling | [V6 Robotics](v6-robotics.md) · [V7 Robotics](v7-robotics.md) · [Studies R1–R10](robotics-studies.md) |
| **Safeguarded Preconditioning** | `SNAP` / `v0.3` | Multilevel nonlinear neural preconditioning with exact Dirichlet compliance, `det F > 0`, Armijo/residual merit safeguards & wall-clock merit-efficiency EMA cooldown | [SNAP Guide](snap_preconditioning.md) |
| **Deterministic Certification** | `Tier 1.25` / `v0.3` | Prager–Synge hypercircle + IEEE-754 outward-rounded ball quadrature (`PragerSyngeCertifier`, optional `python-flint`), Airy stress potential, Newton–Kantorovich finite-strain contraction & `VerificationTier.HYPERCIRCLE_CERTIFIED` | [Deterministic Certification](deterministic-certification.md) |
| **GPU FEM & `torch-sla-3d`** | `P2-B` / `v0.3` | Device-resident pure-PyTorch `TET10`/`TET4` float64 assembly (`<= 1e-12` parity), matrix-free tangent matvec, multiplicative `F = F_m F_th F_ch` swelling seam & `torch-sla` direct/AMG/CG + `O(1)` adjoints | [GPU FEM Backend](gpu-fem-backend.md) |
| **Neural Materials, GSM & IPC** | `Tracks 2–4` / `v0.3` | Finite-strain `PANN` (`W(I)=0`, `P(I)=0`, elliptic everywhere) + real 6-hole rubber/18-coupon validation, `STATEFUL_NEURAL` GSM ($\mathcal{D} \ge 0$), pure-MIT 3D CCD-filtered IPC contact, `BatchedNewtonWarpCoupler` & `FormaBench` (`formamech bench trust`) | [Neural FEMU Guide](neural_femu.md) · [Real-World Validation](real-world-validation.md) |
| **FormaMech 2.0 Architecture** | `Phases 0–3` | Universal `.fmb` v2.0 + JSON-LD Credibility Passport, whole-field NFCP + 3D CRE, 5-Primitive Sensitivity MCP (`stdio` + Streamable HTTP), standalone WebGPU Studio, SE(3) Canonical Region Graph + CANTO NURBS + Maxwell $H(\mathrm{div})$ stress head, `L0/L1/L2` Precision Dial + HINTS/FPNO + ADR-204 immutable loop, zero-FEM EUCLID + Bayesian PANN, heap-free C99 / native FMI 3.0 / eFMI, 1 kHz HOCBF + globally $C^2$ smooth contact, Federated FormaHub CLI, & optional Reduced-Basis CROWN plugin (`plugins/formamech-crown/`) | [Phase 0–3 Suites](https://github.com/BBahtiri/formamech/tree/main/benchmarks/phase_suites) · [WebGPU Studio](https://github.com/BBahtiri/formamech/tree/main/frontend/webgpu-studio) · [CROWN Plugin](https://github.com/BBahtiri/formamech/blob/main/plugins/formamech-crown/README.md) |

## Material models

| Family | Available Models |
| :--- | :--- |
| **Isotropic hyperelasticity** | Compressible Neo-Hookean, Mooney–Rivlin, Yeoh, Gent |
| **Anisotropic fibre reinforcement** | HGO, single-family HGO, GOH (with tension-only ramp & material-symmetry admission) |
| **Custom strain-energy formulas** | Declared isotropic or fibre strain-energy formulas with unit checks, symmetry checks & 8-check admission gate ([example](https://github.com/BBahtiri/formamech/blob/main/examples/custom_material/README.md)) |
| **Polyconvex Neural Materials (`PANN`)** | Finite-strain ICNN strain-energy laws (`piginot.materials.neural_polyconvex`) discovered from DIC/force data via POD+ESCW hyperreduced FEMU |
| **Stateful viscoelasticity (`P6` / `V7-R1`)** | 2D & 3D finite-strain Generalized Maxwell (Prony series) + Ogden–Roxburgh Mullins damage with exact algorithmic tangents and nonnegative dissipation ($\dot{\mathcal{D}} \ge 0$) |
| **Elastoplasticity (`J2` / `V3-4`)** | Small-strain J2 (linear & Voce isotropic hardening in 3D, plane strain, Schur-condensed plane stress), Armstrong–Frederick combined kinematic hardening with thermal softening, and multiplicative finite-strain Hencky J2 (`F = F_e F_p`) |

## Modeling boundaries

Rate-independent crystal plasticity remains outside the current verified interface. The breaking load of a part is for materials that crack before they yield, for metals that yield, harden and tear, by their tensile test, and for rubber with a cut ([docs](breaking-load.md)); how far a metal part moves until it tears is a guide, not a firm number; its life under load cycles is for one load that repeats ([docs](load-cycles.md)). A tool or a second deformable part pressed into your part is a capability checked against Hertz ([docs](analyses-on-your-part.md)), without friction. Contact of several bodies with friction and self-contact exist as a library (`piginot.fem.ipc_contact_3d`, IPC barrier with lagged friction and CCD) that no capability or Workbench page runs, so they are not part of the verified interface. For the fixed-profile 2D compiler, essential boundaries use straight line groups; see [docs/limitations.md](limitations.md) and [docs/architecture.md](architecture.md) for exact per-subsystem limits.

## Train and qualify on your own CAD

From a source checkout with `formamech[verify,cad-gpl]` ([installation](installation.md)).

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

- See [own-CAD workflow](campaigns/own-cad-workflow.md), [meshing & convergence](campaigns/own-cad-meshing.md), [compiler guide](campaigns/s28-compiler-guide.md), [custom materials](campaigns/s29-custom-material.md), and [model qualification](qualification.md).
- To **save and reuse** a bundle on another machine, copy the entire `candidate-bundle/` directory, install `formamech[runtime]`, run `formamech bundle verify`, and predict—runtime prediction requires neither the CAD file nor the mesher/FEM stack ([bundle guide](bundle.md)).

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

![3D CAD and nonlinear FEM: 316,851-parameter Surface3DEnergyOperator on a 3,166-node TET10 industrial mounting lug showing unseen multi-axial holdout errors, honest break-even N*, and 3D FEM vs. neural stress fields](assets/workflows/workflow_3d_mounting_lug_operator.png)

## Python API, Credibility Passports, FormaHub and WebGPU Studio

The HTTP/JSON serving API starts with `formamech serve-api --workspace .formamech-runs/serving` (`/health`, `/metrics`, `/v1/predict`, `/v1/verify-receipt`, `/v1/harness/invoke`). Prediction plots for the shipped bundles are in [Examples](examples.md#prediction-plots).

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

## The viscoelastic CAD showcase

Run all six core CAD, physics, multi-geometry, verification, active-learning, design-optimization, 3D `TET10`, and deployment subsystems together on one OpenCASCADE elastomer mount bracket (`nominal-bracket.step`, 40 × 20 mm genus-2 bracket with top relief notch and two asymmetric mounting holes) in **one command (~2.5 min on CPU, no GPU required)**:

```bash
python -m pip install -e ".[cad-gpl,verify,plot]"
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

![Stage 4 of the Viscoelastic CAD Showcase: live P4 DWR adjoint QoI error attribution, Tier 1.5 test-time physics LoRA, Tier 2 spectrally safe warm-start repair, and honest amortized break-even curve N*](assets/examples/viscoelastic_showcase/04_verification_funnel_and_receipts.png)

See the [full 6-stage walkthrough, plots, and API guide](https://github.com/BBahtiri/formamech/blob/main/examples/viscoelastic_cad_showcase/README.md) for instructions on swapping in your own STEP geometry or material law.
