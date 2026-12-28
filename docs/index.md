# FormaMech

**Engineering AI that knows when to trust itself.**

FormaMech trains fast models of how a part deforms and where it is stressed, measures them against FEM, and hands
the cases it cannot answer back to the solver. It is open source (MIT) and runs on your own machine.

**Start here:** [install](installation.md), predict with the shipped models in the [user guide](user-guide.md) and
read the [limitations](limitations.md), which say what has and has not been checked. Then pick your task below, or
see [all capabilities](capabilities.md), [what it reads, writes and runs](compatibility.md), the
[validation studies](validation.md) and [using it from an AI agent](agents.md).

## Core Architecture

FormaMech spans **2D planar profiles and 3D volumetric solids** across finite-strain hyperelasticity, viscoelasticity, elastoplasticity, fracture, contact, coupled electro-thermal-mechanical multiphysics, and soft/continuum robotics:

- **Fail-closed 4-tier verification & exact FEM fallback:** Tier 0 zero-FEM admissibility (`det F > 0`, exact Dirichlet compliance, `TET4` incompressibility locking guard), Tier 1 conservative split-conformal bounds & live P4 DWR adjoint QoI attribution, Tier 1.5 label-free Test-Time Physics LoRA, and Tier 2 Spectral Warm-Start Repair, [SNAP nonlinear preconditioning](snap_preconditioning.md), and exact dual-backend FEM fallback, backed by RFC 8785 SHA-256 Trust Receipts and `HITL_SIGNOFF_MACHINE` and an EU AI Act Annex IV-style documentation template (not a conformity assessment).
- **ASME V&V 10 epistemic discipline & physical grounding:** Numerical verification (`ClaimLevel`, capped at `HOLDOUT_VERIFIED`) is tracked strictly orthogonally to physical experimental validation (`ExperimentalValidationTier`), paired with Kennedy–O'Hagan discrepancy grounding, active physical test-plan optimization, and explicit amortized break-even query counts (`N*`).
- **Physics-first variational operators & neural materials:** Label-free and multi-fidelity energy operators (`Surface3DEnergyOperator`, `MultiTopologyOperator3D`, `Multiphysics3DOperator`), exact ADF Dirichlet lifting, budgeted `<= 10%` 3D LoRA adaptation, and finite-strain [Polyconvex Augmented Neural Networks (PANN) with POD+ESCW hyperreduced FEMU](neural_femu.md).
- **End-to-end 2D/3D CAD, multiphysics, SimOps & watertight STEP:** OpenCASCADE 2D/3D STEP/DXF import, solver-agnostic `.inp`/`.cdb`/`.bdf`/`.k`/VTU archive ingestion, NAFEMS-verified 3D structural & ETM/CHT solvers, and FEM-certified 3D SIMP + DfM synthesis outputting watertight ISO-10303-21 B-Rep STEP solids.
- **Real-time robotics physics AI & 1M-node CPU scaling:** 3D SDF contact & DiffMJX CFD, `SE(3)` Cosserat & Capstan tendons, 3D Prony+Mullins follower-pressure FEM, passive Port-Hamiltonian QP-MPC + online `ACP-CQR` CBF, operator CLIK, online 2-probe `PANO` tissue ID, zero-copy C-ABI two-way simulator coupling, and `1M`-node CPU surface scaling.
- **Autonomous AI-agent harness & 2D/3D workbench:** Native 18-tool MCP server (2026-07-28, older revisions negotiated), progressive discovery CLI (`formamech agent`), hash-chained `ledger.jsonl`, HTTP serving API (`formamech serve-api`), and the React Workbench (`formamech ui`), with the classic Streamlit interface for 2D studies behind `--legacy`.

---

## Documentation Directory

### Getting Started & Core Workflows

| Workflow | Guide |
| :--- | :--- |
| Predict with shipped bundles, inspect outputs & plot fields | [User Guide](user-guide.md) · [Examples](examples.md) · [Showcase Demos](showcase-demos.md) · [Bundles](bundle.md) · [DogBone Demo](campaigns/s29-fast-demo.md) |
| Import your own 2D STEP/DXF profile, mesh, compile & resume | [Own 2D CAD](campaigns/own-cad-workflow.md) · [Meshing & Convergence](campaigns/own-cad-meshing.md) · [Campaign Compiler](campaigns/s28-compiler-guide.md) |
| Define custom isotropic or fibre-reinforced strain-energy laws | [Problem Specification](problem-spec.md) · [Custom Materials](campaigns/s29-custom-material.md) |
| Run hierarchical training, multi-CAD OOD/LoRA, active FEM, DWR trust reports, design opt & viscoelasticity | [Advanced Workflows (P1–P6)](advanced-workflows.md) |
| Policy-driven 7-family numerical qualification, conformal calibration & deployment gates | [Model Qualification (`formamech qualify`)](qualification.md) |
| Browser Workbench (and the classic 2D interface) | [Workbench (`formamech ui`)](workbench.md) |

### 3D Mechanics, Multiphysics, Preconditioning & AI-Agent Platform

| Capability Area | Guide |
| :--- | :--- |
| How every nonlinear 3D solve reports whether it converged, how far it got and what to try next | [Did the solve converge?](convergence.md) |
| Whether your part yields, how a tool or another part dents it, how rubber softens, and what a sudden load does | [Bend, squeeze, dent or hit your own part](analyses-on-your-part.md) |
| At which load a part breaks, brittle or after it has yielded, or a cut in a rubber part tears on, and which way the crack goes | [At which load does your part break?](breaking-load.md) |
| Which of many designs breaks first and where, from their shapes, before any of them is solved | [Which of your designs breaks first?](judge-designs.md) |
| How many load cycles a part takes until a crack starts and until it breaks, and how long a cracked one lasts | [How many load cycles does your part take?](load-cycles.md) |
| How to make every further solve of a part take a third of the iterations | [Teach the solver your part](teach-the-solver.md) |
| What other loads do to a part, and how warm it gets, at once and with an error band, and which way of answering many loads is cheapest | [Try other loads without a solve](quick-answers.md) |
| At which load your part buckles or snaps through, and what it does after that | [Buckling and snap-through](buckling-and-snap-through.md) |
| Small-strain & finite-strain J2 elastoplasticity with guarded rollouts | [J2 Elastoplasticity](plasticity.md) |
| Parametric CAD families, `TopologyStabilityGuard` & FEM-guarded lightweighting | [Parametric CAD Exploration](parametric_cad.md) |
| End-to-end 3D STEP import, `TET10` dual FEM & 3D PI-GINOT | [3D CAD & Nonlinear FEM](workflow_3d.md) |
| Iterative 3D solvers, neural deflation, 3D assemblies/contact, modal, thermo-mechanics & 3D WebGL viewer | [Industrial 3D Scaling & Copilot (v0.3)](v3-capabilities.md) |
| 18-tool MCP server, `formamech agent`, solver oracles, shells/beams, buckling, dynamics, fracture, 3D SIMP/FFD & continual qualification | [AI-Ready Agent Harness & 3D Production Suite (v0.4)](v4-agent-harness.md) |
| 3D conservative conformal UQ, element hotspots, hybrid V&V 10 grounding, SimOps fabric, DfM watertight STEP, Annex IV-style documentation template & 3D ETM multiphysics | [Production Trust, Hybrid Grounding & ETM Multiphysics (V5)](v5-production-gap.md) |
| Safeguarded Neurally-Accelerated Preconditioning (`SNAP`) for 2D/3D nonlinear FEM | [SNAP Preconditioning](snap_preconditioning.md) |
| Finite-strain Polyconvex Augmented Neural Networks (`PANN`) & adaptive POD+ESCW hyperreduced FEMU | [Neural Materials & Hyperreduced FEMU](neural_femu.md) |

### Robotics Physics AI & Real-World Validation Studies

| Validation & Domain Suite | Guide |
| :--- | :--- |
| ASME V&V 10 experimental grounding & active lab-test reduction (Attia 2020 batteries & NIST AM-Bench 2022 IN718 bridge) | [Real-World Experimental Validation](real-world-validation.md) |
| Open-source 3D PI-GINOT studies: 55k-node CHT cold plate, 3-family cross-topology CAD, 694 Hz `SUM4Re` crane twin `CARPIUC` fracture with a predicted start & which of 45 unseen jet engine brackets breaks first | [Open-Source 3D PI-GINOT Studies (Studies 1–5)](open-source-3d-studies.md) |
| 3D SDF contact, Cosserat tendons, follower pressure, passive PHNN QP-MPC + Conformal CBF, MuJoCo/ROS 2 bridges | [Robotics Physics AI (V6)](v6-robotics.md) |
| 3D Prony+Mullins hysteresis, online `ACP-CQR` CBF, operator CLIK, 2-probe `PANO` tissue ID, C-ABI live coupling & 1M-node scaling | [Adaptive Hysteresis, CLIK, Coupling & 1M Scaling (V7)](v7-robotics.md) |
| Twelve real-data robotics & stress-test validation studies (`R1`–`R10`, `26/26` V7 gates) | [Real-Data Robotics Validation Studies (R1–R10)](robotics-studies.md) |
| Architecture, frozen S4/S5 core, benchmarks, limitations & third-party licence hygiene | [Architecture](architecture.md) · [Benchmarks](benchmarks.md) · [Limitations](limitations.md) · [Upstream Sources](adr/upstream-sources.md) |

---

## Foundational Verification Lineage (S0–S18)

FormaMech’s core verification infrastructure builds on a strictly audited, gate-verified foundation (`S0`–`S18`): immutable unit-safe contracts, a local content-addressed store with explicit retention, a verified compressible Neo-Hookean physics kernel with differentiable plane-stress closure, tagged 2D triangle geometry ingestion for Gmsh v4.1 meshes, deterministic RBF and FFD reference-mesh morphing, executable family-membership predicates, an invalid-instance ledger, sparse nonlinear primary FEM for 2D finite-strain plane stress (P1/P2), independent FEM verification, preregistered DOE and exact-64 holdout commitments, and [fail-closed S10 dataset contracts](https://github.com/BBahtiri/formamech/blob/7f7127820e706a71543941e2d917ca84fc298aa9/docs/adr/0011-s10-dataset-trust-boundaries.md).

The baseline DogBone production dataset (`344` converged FEM cases, `88,064` collocation points) established the [S11 architecture](https://github.com/BBahtiri/formamech/blob/7f7127820e706a71543941e2d917ca84fc298aa9/docs/adr/0012-s11-operator-architecture.md), [S12 nondimensional objective registry](https://github.com/BBahtiri/formamech/blob/7f7127820e706a71543941e2d917ca84fc298aa9/docs/adr/0013-s12-objective-registry.md), and the [S13 energy-form operator](https://github.com/BBahtiri/formamech/blob/7f7127820e706a71543941e2d917ca84fc298aa9/docs/adr/0018-s13c-energy-form-operator.md) (`pi-ginot-energy-parametric-film-v1`), verified under signed protocols ([ADR 0021](https://github.com/BBahtiri/formamech/blob/7f7127820e706a71543941e2d917ca84fc298aa9/docs/adr/0021-s14-development-budget-acceptance.md), [ADR 0022](https://github.com/BBahtiri/formamech/blob/7f7127820e706a71543941e2d917ca84fc298aa9/docs/adr/0022-replace-implementation-v1.0-oss.md)), served as hash-closed [bundles](bundle.md) ([ADR 0023](https://github.com/BBahtiri/formamech/blob/7f7127820e706a71543941e2d917ca84fc298aa9/docs/adr/0023-s15-bundle-and-cli.md)), and mutation-tested across 20 deliberate source defects ([ADR 0024](https://github.com/BBahtiri/formamech/blob/7f7127820e706a71543941e2d917ca84fc298aa9/docs/adr/0024-s16-mutation-suite.md)).

Keep local run outputs, weights, and comparison reports under gitignored `.formamech-runs/` or outside the checkout. Read [limitations](limitations.md) before relying on numerical results.
