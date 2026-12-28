# Limitations & Capability Truth Matrix

FormaMech enforces strict **ASME V&V 10** epistemic separation: numerical
verification against a converged finite element method (FEM) reference proves
discrete agreement with that solver only and is **never** equivalent to
physical experimental validation or regulatory certification. See
[Epistemic Assurance, PI-CP & CLPM Governance](epistemic-assurance.md) for the
complete six-layer assurance contract.

## Capability Truth Matrix

Every FormaMech subsystem is classified below by its **current verified
evidence level** so engineers can inspect exact maturity boundaries before
deployment:

| Subsystem | Verification Tier | Reproducible Evidence & Scope | Known Boundaries / Gaps |
| :--- | :--- | :--- | :--- |
| **ASME V&V 10 Hybrid Grounding & Active Lab Reduction** | **Experimentally Validated** *(declared physical datasets)* | [Real-World Validation](real-world-validation.md): Attia 2020 (`230` real LFP cells), NIST AM-Bench 2022 IN718 bridge (`20.1 µm` EDM RMSE + Cornell CHESS X-ray strains), `44–81%` test savings | Validated only on the declared physical datasets and regimes; does not transfer automatically to untested alloys, geometries, or loading histories |
| **Real-Hardware Robotics & Surgical Physics AI (`R1–R9`)** | **Experimentally Validated** *(declared hardware datasets)* | [Robotics Studies](robotics-studies.md): `9` real-hardware benchmarks (tactile elastomer, CTCR continuum robot, pneumatic hysteresis + `ACP-CQR` CBF, human brain tissue, NIST assembly, Meta Sparsh slip, PhysCoRe/PhysTwin coupling) | Experimental validation covers the evaluated offline/replay hardware datasets; does not substitute for closed-loop physical safety certification on unseen clinical or industrial hardware |
| **3D Structural Digital Twin (`Study 3` SUM4Re FOS)** | **Experimentally Validated** *(blind FOS holdout)* | [Open-Source 3D Studies](open-source-3d-studies.md): `0` lab training labels, `10.71 µε` RMSE (`R² = 0.9750`) across `21,327` real fiber-optic samples at `694 Hz` | Single reclaimed `IPE 200` beam family; out-of-envelope loads and unmodeled damage modes remain refused/unvalidated |
| **2D/3D Nonlinear FEM (`TET4`/`TET10`, Viscoelasticity, J2 Plasticity, ETM, Fracture, Modal, Buckling)** | **Numerically Verified** | NAFEMS (`LE10`, `LE11`, `T1`, `T3`, `T4`), dual-backend `TorchFem` vs. `ScikitFem` parity (`1.77e-15`), MMS convergence, `Study 1/2/4`; device-resident pure-PyTorch GPU/CPU `TET10`/`TET4` float64 assembly (`torch-sla-3d`, `2.6e-15` parity, multiplicative `F = F_m F_th F_ch` swelling seam, matrix-free tangent matvec), `torch-pcg-jacobi`/`torch-bicgstab-jacobi` with neural coarse deflation, optional `torch-sla` dispatch, and `O(1)`-graph differentiable implicit adjoints (`torch_sparse_solve_adjoint`) | GPU sparse direct (`cuDSS`) and `amgx` speedups require user-installed CUDA drivers and optional Apache-2.0 `torch-sla` / proprietary NVIDIA cuDSS (never bundled; see [GPU FEM Backend](gpu-fem-backend.md)); pure-PyTorch `float64` Krylov + exact CPU direct fallback run out of the box |
| **Tier 1.25 Deterministic Prager–Synge Hypercircle Certification** | **Numerically Verified** *(exact for linear elliptic & Kantorovich-certified regimes)* | [Deterministic Certification](deterministic-certification.md): `PragerSyngeCertifier`, outward-rounded IEEE-754 ball quadrature (`BallScalar`/`BallArray`, Higham error bounds, optional 256-bit `python-flint`), Airy stress potential, Newton–Kantorovich finite-strain contraction, `VerificationTier.HYPERCIRCLE_CERTIFIED` | Exact two-sided deterministic enclosures hold strictly under verified kinematic/static admissibility for linear elliptic PDEs and Kantorovich-contracting finite-strain neighborhoods; outside verified contraction (`TANGENT_LINEARIZED_ESTIMATE`) the bound is explicitly tagged as a tangent-linearized estimate, never an exact nonlinear global proof; on 3D tetrahedral meshes the static admissibility of the stress is measured; the stress in exact balance with the loads is built only for straight-sided `TET4`/`TET10` cells, supports held at zero, no body force and up to 60 000 cells, and elsewhere the 3D energy interval is an estimate (`DISCRETE_FEM_VERIFIED`) with the reason in the report; the interval encloses the linear-elastic strain energy, not the finite-strain one |
| **Variational Neural Operators (`PI-GINOT`, `Surface3DEnergyOperator`, `MultiTopologyOperator3D`, `3D LoRA`)** | **Numerically Verified** | `HOLDOUT_VERIFIED` numerical bundles, exact ADF Dirichlet lifting, `R10` `1M`-node CPU inference (`831.4 ms`, `454.6 MB` RSS), `Study 2` `100%` OOD refusal; **Pre-PINO** label-free Sobolev/Helmholtz + L-BFGS preconditioning (`PrePinoConfig`, `ElasticityOperatorPreconditioner`, zero inference overhead), exact chunked full-surface streaming (`encode_chunk_size`), and 2D/3D test-time LoRA guarded by independent higher-order validation quadrature (NeuroForge residual-floor/aliasing rollback) | Pre-PINO discrete energy preconditioning currently covers 3D tetrahedral `Surface3DEnergyOperator` and `Parametric3DEnergyOperator` (`TET4`/`TET10`); multi-million-facet training speed scales with hardware compute and optional CUDA execution; the 3D mesh-size check (`surrogate.check_discretization_3d`) reports agreement with FEM across the tested remeshes of held-out designs only, not a continuum error bound, and never raises the claim level; the red team (`surrogate.red_team_3d`) can only lower the claim inside fences around the counterexamples it finds, and finding none in its budget is not evidence that none exist |
| **SNAP Nonlinear Preconditioning & Spectral Repair** | **Numerically Verified** | [SNAP Preconditioning](snap_preconditioning.md): `G-SNAP-1..4` gates (`< 1e-9` parity vs. cold FEM, adversarial proposer cooldown, wall-clock merit-efficiency EMA cooldown bounding worst-case overhead, follower-pressure non-conservative merit) | Accelerates exact Newton/Krylov solves; wall-clock break-even depends on mesh DOF count and proposer quality |
| **Polyconvex Neural Materials (`PANN`) & Hyperreduced FEMU** | **Experimentally Validated** *(declared rubber DIC & polymer datasets)* | [Real-World Validation — Case #3](real-world-validation.md) & [PANN & Hyperreduced FEMU](neural_femu.md): `G-PANN-1..2`, `G-FEMU-1..3`, `G-INTEROP-1..5`; real 6-hole SBR rubber FE-DIC (`0.509 mm` blind shear/67% stretch RMSE, `CC-BY-4.0`) + 18 real polymer coupons (`0.233 MPa`, `R²=0.970`, `CC-BY-4.0`) + ETH EUCLID zero-stress-label hidden stress (`3.39%` vs. `18.17%` NH, `40/2,752` ESCW elems) | Synthetic DIC runs (`EUCLID`, `--synthetic-smoke`) remain strictly capped at `ExperimentalValidationTier.UNVALIDATED`; `ANR 1.2` supplies camera displacements without a global force scale (identifying strain-energy shape up to scalar shear modulus); cross-batch polymer shift (`e1+e2 → e3`) is honestly flagged `UNVALIDATED` |
| **PI-CP, Multi-Granularity OOF Conformal, draft ARP6983/ED-324 UQ & `FormaBench`** | **Numerically Verified** | [Epistemic Assurance](epistemic-assurance.md): exact finite-sample marginal coverage, Laplacian-smoothed case-wise OOF conformal bounds (`CaseWiseConformalCalibrator`), `EpistemicVarianceDecomposition`, beta-binomial acceptance tests, vendor-neutral 6-axis `FormaBench` (`formamech bench trust`), RFC 8785 tamper-evident dossiers (`formamech qualify external`) | Finite-sample conformal bounds require **exchangeability** and provide marginal statistical coverage—never worst-case deterministic proofs (use Tier 1.25 Prager–Synge for deterministic PDE enclosures) |
| **Sigstore DSSE Provenance, Fail-Closed CLPM, MCP Server & CloakFEM Circuit-Breaker** | **Numerically Verified** | Adjacent `<bundle>.sigstore.json` DSSE sidecars (`formamech bundle sign`, `formamech-verify`), `CONTINUAL_LOOP_MACHINE` atomic promotion/rollback, `HITL_SIGNOFF_MACHINE`, sandboxed MCP server (2026-07-28 and legacy revisions; HTTP behind a host/origin allowlist and bearer token) with `AgentResourceCircuitBreaker` (pre-assembly 2D/3D sliver/inversion mesh refusal, Gershgorin conditioning/RSS/wall-time guards, hard `EPISTEMIC_ELEVATION_FORBIDDEN` firewall), hash-chained `ledger.jsonl` | Keyless Sigstore OIDC signing requires optional `[trust-sign]` (`model-signing>=1.1.1`) and online Fulcio/Rekor access (offline keyed HMAC-SHA256 works air-gapped); autonomous promotion still requires frozen-holdout regression gates |
| **Design brief & certified part check (`certify.check_part_3d`)** | **Numerically Verified** *(single part, stated brief)* | [Design brief and certified part check](design-brief-and-part-check.md): Tier 0 admissibility, exact nonlinear solve, Tier 1.25 energy interval (a bound on straight-sided `TET4`/`TET10` meshes, an estimate with its reason elsewhere), held-out `+10%` load and `10°` direction-shift solves, ranked face sensitivities, deterministic receipt and a verifiable credibility passport | The safety factor uses the FEM peak stress after it settled on finer meshes, which the energy certificate does not bound; stress at clamp and load-face edges is left out where it has no highest value, and the radius named for a sharp inner corner is an estimate; load cycles are counted only until a crack starts, when the brief says how often the load comes, on a median S-N curve for smooth bars unless given; no plasticity, buckling, contact or joints; allowable and material numbers are the user's; claim stays `UNVALIDATED` experimentally |
| **Candidate ranking against a brief (`design.rank_candidates_3d`)** | **Numerically Verified** *(each candidate, stated brief)* | [Design brief and certified part check](design-brief-and-part-check.md#3-compare-candidates-against-the-brief): every candidate is solved as a single part is in the part check, matched to the brief by the place of its faces or by bounding-box side (no matching face means `UNMATCHED`, never a guess), ranked PASS before NEAR_MISS, UNPROVEN and FAIL, the leader with the full check: its peak stress followed onto finer meshes and the certificate of its energy, with a deterministic receipt, CSV and the exact solves spent per passing part | Only briefs whose faces are flat bounding-box sides can be carried to parts of another shape; safety factors compare only at the same mesh size, and those below the leader are not followed onto finer meshes; the order says nothing about service behaviour; a run stops at the solve budget or the per-call time limit and lists the rest as not run; claim stays `UNVALIDATED` experimentally |
| **Your own part with moved faces (`design.reshape_part_3d`)** | **Numerically Verified** *(each version, stated brief)* | [Reshape your own part](design-brief-and-part-check.md#5-reshape-your-own-part): each version is a STEP file made by the CAD kernel, solved and ranked like any other candidate; for a beam in bending the search finds the narrow and high section that theory asks for, with its height to 6 % | Flat faces only, moved along their normals, at most the 12 largest; no rounds, slopes or new features; the search goes by the stress on a coarse mesh with small strains and says nothing about buckling or vibration, so a version counts for what its own check says; claim stays `UNVALIDATED` experimentally |
| **Lighter versions of your own part (`design.lighten_part_3d`)** | **Numerically Verified** *(each version, stated brief)* | [Make your own part lighter](design-brief-and-part-check.md#4-make-your-own-part-lighter): each version is a STEP file with exact planes and cylinders, solved and ranked like any other candidate; the volume that is cut agrees with the drawn pockets to 1e-6 | Pockets go straight through flat walls along x, y or z, so no blind pockets and no freeform shapes; the search goes by stiffness on a coarse mesh and says nothing about stress, buckling or vibration, so a version counts for what its own check says; claim stays `UNVALIDATED` experimentally |
| **Sensor twin and brief from words (`identify.reconstruct_from_sensors_3d`, `cad.propose_brief_from_text`)** | **Numerically Verified** *(synthetic twins, one real beam, written statements)* | [Loads from sensors, and a brief from words](identify-from-sensors-and-words.md#3-how-these-were-checked-gate-g1): loads and full field from gauge, DIC or fibre readings by Bayesian fits of exact linear FEM responses, held-out five-fold ranking, `IDENTIFIED` / `AMBIGUOUS` / `REFUSED` with 90% bands; on synthetic cantilever twins (readings from a 2x finer mesh) the 90% load bands held the truth about 9 times in 10 and poor layouts, wrong supports and overloads were refused; 40 of 40 developer-written statements read exactly, none wrong without a flag | Linear elastic, small strain, static; uniform face loads only; the answer holds only for the explanations tested; stress near clamps and corners is mesh-dependent; on the SUM4Re beam, calibrated on one test that learned how each jack reaches each channel, the 90% bands held the true jack loads 64 times in 72 with the setup stated, and four channels mostly could not tell three jacks and the prop state apart (ambiguous); with one known-load test the change between tests is assumed, not measured; without a calibration the bands assume a 2% model error; the statement set was written by the developers, not users; claim stays `UNVALIDATED` experimentally |
| **Trained start of static solves (`surrogate.teach_solver_3d`)** | **Speed only**, the claim is that of the solve | [Teach the solver your part](teach-the-solver.md): on 96 loads it had not seen, results equal within 1e-9 of those without it, about 3 times fewer iterations in the median and at least 1.9 times, no solve lost | One part and one way of holding and loading it; static solves only, load histories gain almost nothing; a part that snaps through is not taught beyond that load |
| **Answers without a solve (`surrogate.predict_part_3d`, `surrogate.predict_self_heating_3d`)** | **Within a conformal band of the solver** (`CONFORMAL_BOUNDED`), for the stated share of loads | [Try other loads without a solve](quick-answers.md): 90 % bands with 95 % confidence, on 200 unseen loads each, 89 to 98.5 % within them, and 90.5 to 99.5 % for self-heating; all 460 loads and parts of other kinds went to the solver | One part, its mesh, material, supports and loaded faces; elastic parts under steady loads and self-heating of viscoelastic ones; the band says nothing about the mesh or the material model |
| **Buckling and snap-through of your part (`fem.solve_post_buckling_3d`)** | **Numerically Verified** *(stated brief, elastic)* | [Buckling and snap-through](buckling-and-snap-through.md): Euler load of a bowed column within 3 %, energy balance of a clamped arch within 1 % through its snap, limit load confirmed by an ordinary load-stepped solve | Elastic material, dead loads, fixed supports, no contact between faces; one imperfection shape, whose size is the user's; not compared with a buckling test |
| **Breaking load and crack of your part (`multiphysics.solve_phase_field_fracture_3d`)** | **Numerically Verified** *(stated brief, brittle material or cut rubber)* | [At which load does your part break?](breaking-load.md): notched plate within 3 % of the published 720 N, L-shaped concrete panel inside the scatter of its tests, notched mortar beam within 15 % of the mean of six tests, edge-cracked strip within 4 % of the handbook formula, a cut rubber sheet within 3 % of a sharp cut (9 % on a coarser mesh), staggered and monolithic solves equal within 0.01 % | Elastic until it cracks (metals that yield first: next row); slow loads that grow together, once; the same strength everywhere, while real brittle parts break at their worst flaw; the answer depends on the length over which the crack is smeared until that is about a tenth of the section; a crack that starts at a clamped face starts too early; the crack of the L-shaped panel runs a few millimetres flatter than published; rubber only from a cut that is there, with a tear energy that does not depend on speed; not compared with a test on your part |
| **Which of many designs breaks first (`surrogate.judge_designs_3d`, `surrogate.teach_design_judge_3d`)** | **Within a conformal band of the solver** (`CONFORMAL_BOUNDED`), for the stated share of designs | [Which of your designs breaks first?](judge-designs.md): on 45 jet engine brackets it had not seen, 3.8 % off the solver's breaking load in the median, 44 of 45 within the 90 % band, 41 of 45 broke within 10 mm of a place it named | Designs of one family that share the holes they are held and loaded at, one load, brittle material with nearly the same length E G / f²; other holes and shapes unlike the lessons are refused; the band is against the phase-field solver and not against tests, and the best of many designs comes out a little lower than judged; claim stays `UNVALIDATED` experimentally |
| **Highest load and tearing of a metal part that yields (`multiphysics.solve_phase_field_fracture_3d`, `ductile`)** | **FEM converged, not verified** *(stated brief, numbers of a datasheet)* | [Metal that yields before it tears](breaking-load.md#metal-that-yields-before-it-tears): simulated tensile tests of five metals carry their datasheet's strength within 2 % and stretch 0.73 to 1.01 times as far as it says, seven notched test bars of three metals tear after 0.8 to 1.7 times the measured movement, a steel lug carries the same within 3 % on two meshes | Not verified until two sets of notched tests agree with it; the highest load is firm unless a sharp inner corner tears first, the movement until the part tears is a guide; only the start of a tear that runs through at once is solved; shear without tension, welds, rolling direction and speed are not covered; slow loads that grow together, once |
| **Life of your part under load cycles (`multiphysics.solve_fatigue_life_3d`)** | **Numerically Verified** *(stated brief, elastic, one load that repeats)* | [How many load cycles does your part take?](load-cycles.md): cycles of a strip with an edge crack 1.07 to 1.20 times and of a bar with a small round flaw 0.68 times those of handbooks, with the same growth law; slope of the Paris law that follows from three wear laws within 5.3 % of the published one | The S-N curve is a median estimate for smooth bars unless given, the growth law an upper bound for metals in air; constant cycles only, no overloads, one crack, no corrosion or heat; elastic beside the crack, so stress above yield is only warned about; tests of equal parts differ by a factor of two and more; not compared with a fatigue test of a part |
| **Overload, contact, rubber and sudden loads on your part (`multiphysics.solve_stateful_j2_3d`, `fem.solve_follower_pressure_3d`, `fem.solve_visco_hysteresis_3d`, `fem.solve_sdf_contact_3d`, `multiphysics.solve_transient_dynamics_3d`)** | **Numerically Verified** *(stated brief)* | [Bend, squeeze, dent or hit your own part](analyses-on-your-part.md): neck radius of a pulled bar within 0.15 mm of Simo and Hughes for 1 to 6 mm, rigid ball and dome against [Hertz](contact-hertz-check.md) within 2.8 % in force at three depths, energy lost in a closed loop equal to the work put in, a sudden load at twice the slow one | No tearing here (the breaking load is a capability of its own), no friction on your part, no contact of a part with itself, isotropic hardening without rate or temperature; stress and yielding at sharp inner corners, at supports and on edges depend on the mesh; the softening and relaxation numbers of a rubber are typical ones unless given; not compared with a test on a part |
| **3D Rigid-to-Deformable Contact (`RigidSdfIndenter3D`, DiffMJX)** | **Numerically Verified** *(bounded scope)* | `R1`, `R6`, Stage 6 SDF contact (`TET10` primitives, regularized friction), the built-in test piece of `fem.solve_sdf_contact_3d` | Rigid indenters only; dynamic impact restitution remains future work |
| **3D Deformable-to-Deformable & Self-Contact with Friction (`piginot.fem.ipc_contact_3d`)** | **Implemented, not verified** *(library only)* | Pure-MIT CCD-filtered IPC: $C^2$ log-barrier, Eq. 12 parallel-edge mollification, lagged Coulomb friction, conservative CCD zero-tunneling filter, differentiable `ipc_barrier_energy_torch`; tests check barrier derivatives against finite differences, CCD tunneling prevention, and zero interpenetration with friction on a two-block case (`tests/test_track4_stateful_ipc_newton.py`) | Its force is 12 to 42 % above [Hertz](contact-hertz-check.md#the-ipc-barrier-solver), closer on finer meshes; no harness capability or Workbench page runs it (one part pressed into another has its own, in the row on your part), and self-contact has no test of its own; pure-Python/NumPy spatial-hash assembly is CPU-first and targeted at coarse-to-medium meshes |
| **Live Simulator Coupling (`LiveSimulatorCoupler`, `BatchedNewtonWarpCoupler`, MJCF / ROS 2 / FMU)** | **Numerically Verified** *(bounded scope)* | `R7` zero-copy `ctypes` C-ABI two-way wrench/stiffness callback with `stop_grad_residual` + batched `B`-environment zero-copy DLPack coupler (`step_dlpack`, exact `LiveSimulatorCoupler` parity, optional live `warp`/`newton` dispatch, SHA-256 Newton/Warp scene manifests) | Live GPU Warp/Newton execution requires user-installed optional `warp`/`newton` packages and CUDA hardware; CPU-first pure-PyTorch DLPack path is verified in CI |
| **Path-Dependent Neural Constitutive Law (`STATEFUL_NEURAL` GSM)** | **Numerically Verified** | `StatefulNeuralMaterial` (`piginot.stateful.neural_stateful`): explicit Gauss-point Mandel internal variables, polyconvex equilibrium + convex ICNN dual dissipation potential guaranteeing Second Law ($\mathcal{D} \ge 0$), exact IFT backward & consistent algorithmic tangent (`< 1e-5` FD parity), 3D stateful FEM stepper interop, tamper-checked `STATEFUL_NEURAL` `safetensors` + manifest round-trip (`G-INTEROP-5`) | Verified numerically against analytical `GeneralizedMaxwellViscoelastic` and 3D stateful FEM trajectories; physical cyclic elastomer/viscoplastic coupon experimental validation remains future work |
| **Viscoelastic Self-Heating & Energy-Balance Audit (`multiphysics.solve_cyclic_self_heating_3d`, `piginot.stateful.energy_audit`)** | **Numerically Verified** | [Cyclic self-heating](self-heating.md): per-step external work, stored energy and dissipation of a stateful law (per relaxation level) audited against the discrete model, with closure error first order in the step (`0.226 → 0.012` for `10 → 160` steps per cycle), second-law and closed-cycle-work checks; coupled `TET4`/`TET10` transient conduction closes the thermal ledger to `~1e-11`; Arrhenius-shifted Maxwell tangent matches finite differences (`< 1e-6`); temperature-independent configurations keep their hashes | Dissipation is the only heat source (no thermoelastic coupling, no thermal expansion); one-step-lagged staggered coupling; only `GeneralizedMaxwellViscoelastic` depends on temperature (neural GSM and J2 ignore it); resolved cycles only (12 per call, no cycle-jump); no experimental validation of any heating prediction |
| **Pure-MIT Packaging & Gmsh GPLv2+ Firewall** | **Verified (`v0.3.0` CI Gate)** | Root `THIRD_PARTY_LICENSES.md`: `[all-mit]` and `[verify-lite]` contain zero GPL/AGPL dependencies; GPLv2+ `gmsh` isolated into opt-in `[cad-gpl]`; MIT-safe `SubprocessGmshMesher` + `CadKernelProtocol` seam | Porting the internal `gmsh.model.occ` solid-construction helpers to LGPL/Apache `build123d`/`cadquery-ocp` + `netgen` is deferred to Phase 3 (`v0.4.0`); live STEP meshing without `[cad-gpl]` requires a user-supplied `gmsh` binary on `PATH` |
| **Regulatory Certification (FDA, EASA, FAA, ISO 26262)** | **Explicitly Out of Scope** | Emits traceable RFC 8785 / EU AI Act Annex IV / ReqIF 1.2 / ASME-aligned evidence bundles | **Non-claim:** FormaMech never grants regulatory certification or authority sign-off |

*Limitations Sign-Off Renewal:* Reviewed and renewed for the **`v0.4.0`** FormaMech 2.0 release (`2026-12-06`) covering all Phase 0–3 capabilities alongside the v0.3.0 baseline.

---

## Historical 0.1.0 & Core S4–S23 Verification Lineage

The detailed scope notes below document the **byte-frozen 0.1.0 baseline and
S4–S23 2D plane-stress reference verification lineage** (`DogBone` and
`centre-notched plate` bundles). Capabilities added in the v0.3–v0.4 (tracks V5–V7) 3D,
multiphysics, robotics, SNAP, and PANN releases carry their own dedicated
gate suites and limitations above and in their respective guides.

PI-GINOT performs numerical verification against finite element method (FEM)
solutions. That is not experimental validation, and it does not show that predictions
agree with measurements from physical specimens.

Verification for a bundle establishes nothing about geometries outside that bundle's
declared input envelope. Inputs outside the envelope must not be treated as covered by
the bundle's results. Finite verification sampling is evidence about the evaluated
cases, not a mathematical proof of a uniform error bound over every admissible input.

The verified S4 material envelope is `1 <= E <= 10000 MPa` and
`0 <= nu <= 0.49`; values outside it are unsupported. The S7 primary solver currently
supports only that compressible Neo-Hookean law in 2D finite-strain plane stress on
linear triangular reference meshes. It offers P1 and P2 displacement, sparse Newton
solves with load continuation, component-wise essential conditions, axis-aligned
implicit symmetry, dead nominal traction, and registered reference-volume body
forces. The plane-stress model uses a fixed reference thickness of 1 mm. It does not
yet support dynamics, contact, follower loads, mixed or nearly-incompressible
formulations, multiple materials, remeshing, or alternative constitutive laws.

S7 returns full 3D deformation-gradient and first-Piola tensors at quadrature points
and an L2-recovered first-Piola field. Boundary maximum and pointwise peak-stress QoIs
are refused at re-entrant or mixed-BC junctions and require P2 or a declared graded
mesh. A recovered peak remains mesh- and recovery-dependent; it is not a certified
physical maximum.
Reported external work covers assembled dead loads at the final state and excludes
work reconstructed along prescribed-displacement paths.

S8 adds manufactured-solution, patch, convergence, error-estimation, physical
balance, and seeded-defect checks for the primary FEM implementation. Those checks
verify the stated S8 population only. They are not experimental validation, not a
certificate for arbitrary geometries or load histories, and not evidence for a second
concrete FEM implementation. The accepted thresholds and passing G8 evidence apply
only to the exact recorded branch head and test population.

S5 accepts explicitly unitized, planar, linear triangle meshes with named line
boundary groups and positive named region groups. It rejects healing, defeaturing,
remeshing, inferred units, quads, high-order elements, mixed area elements, 3D
meshes, unclassified facets, duplicate nodes or cells, inverted elements,
non-manifold edges, and query points outside the mesh when containment is required.
S6 deforms an existing S5 reference mesh with interpolatory Gaussian RBF maps,
tensor-product Bernstein FFD maps, the exact circular-transition profile map of the
DogBone family, or the blended-notch map of the centre-notched plate. It preserves connectivity and accepts a
morph only when the declared topology and tags remain unchanged, feature-size and
mesh-quality bounds pass, and `det(grad(Phi))` is strictly above the configured margin
at every point of a fixed seven-point, degree-5 triangle rule. This finite check is an
executable acceptance predicate; it is not a mathematical proof of global injectivity
or of the Jacobian sign between quadrature points. A later cross-mesh comparison must
not call an RBF/FFD pullback verified solely because an S6 report passed. The circular
transition map separately exposes an analytic inverse and positive piecewise
determinant; that family-specific property does not strengthen the generic RBF/FFD
claim, and the blended-notch map is accepted only by the finite check above. S6 does not heal or remesh failed instances.

Family membership enforces exact named canonical quantities, inclusive primitive and
derived bounds, the reference mesh identity, and a hashed validity policy. S9 samples
that predicate only through a typed executable envelope with explicit non-empty
material and load bounds. Every primitive coordinate, including fixed coordinates,
is bound into the DOE; fixed axes use one stratum. Campaign closure verifies the
compiled-family and membership identities, then replays accepted cases and recorded
guard rejections against the same envelope. It also regenerates the complete design
from the private DOE seed and requires canonical byte identity before returning a
checkpoint. It reports a vector of finite coverage diagnostics. Those diagnostics
are evidence about the sampled population, not a proof that every admissible point
is covered. Version-one targeted guard points cross primitive bounds; derived-bound
failures remain visible in the rejection ledger but are not claimed as dense guard
strata.

S9 provides contracts for immutable case roles and transitive leakage groups,
deterministic non-holdout reserve replacement, and an exact-64 BLAKE2b-256 holdout
commitment. The production ceremony begins with three 32-byte OS-CSPRNG draws for the
DOE seed, allocation seed, and holdout salt; closure accepts only that generated
bundle and CP-ENVELOPE schema 1.1 binds its generator identity. This code path guards
against accidental caller-chosen secrets, but cannot attest that hostile code in the
same Python process was unmodified. The required near-duplicate tolerance and the
pre-role lineage, morph-seed, and normalized-coordinate descriptors are replayed at
design construction and campaign closure, then committed through the private DOE-plan
hash; they are finite campaign metadata, not proof that no unrecorded correlation
exists. The production `CP-ENVELOPE` and exact-64 commitment are now public, while
the reveal remains ignored and operator-only with a separately access-controlled
backup. A DogBone source direction is recorded and ADR 0010 ratifies its exact
production-family preimage.
The first campaign's family, material point, population budgets, DOE quotas, leakage
tolerance, reserve distribution, public identifiers, private reveal policy, and exact
10%–20% strain-controlled load envelope now have owner ratification. Fixed `1 mm`
displacement remains rejected because it makes nominal strain vary monotonically with
specimen length. The ratified strain-controlled load primitive removes that confound.
Its 16-step screen
recorded 21/24 successes, its 32-step follow-up recorded 23/24, and its final uniform
64-step qualification recorded 24/24. Those finite sentinels support the ratified
10%–20% envelope with the 64-step recipe; they are not a domain-wide solvability
proof. G9 is PASS, and its live order record deliberately witnesses zero downstream
artifacts at the pre-training boundary. S10 implements fail-closed public request
plans, role snapshots, store-verified FEM extraction, deterministic replayable
collocation, sample-scoped projection error artifacts, physical-domain cross-mesh
stress-integral comparison, and TRAIN-only normalization contracts. The first
production dataset is now materialized: 344 successful FEM cases, 88,064
collocation points, 344 projected fields, 343 physical-integral comparisons and
256 TRAIN-normalized samples. Normalization statistics retain the exact TRAIN
snapshot identity and require every input record to resolve to its successful FEM
result. G10 is PASS. Every later artifact batch must prove CP-ENVELOPE ancestry
and live file ordering. The absence of family-specific words and branches in `src/`
addresses only `G17.fixture-names`; it does not show that a second family verifies
(see S17 below).

The public DogBone FEM solvability pilot covers 12 preselected geometry sentinels at
one fixed material/load point. Its 12 successful solves support local campaign-cost
sizing only; they do not establish a domain-wide failure rate, portable runtime, or
approval of the fixed load value. The recorded payload sizes are for uncompressed
canonical FEM results, not a final dataset storage format. The public strain-load
qualification covers the same 12 sentinels at 10% and 20% nominal axial strain. The
final 64-step population recorded 24 successful solves, minimum deformation Jacobian
`0.9909092600273233`, and reaction-scaling departure from the linear reference of
5.46%–5.70%. Its 440-case host-local cost projection is 13.32 h at the median,
16.31 h at p95, and 1.915 GB decimal (1.784 GiB) of canonical result bytes. None of
those measurements proves every envelope point will converge or transfers as a
portable runtime guarantee.

S10 projection errors are conservative only over stored quadrature samples that
participate in the projection. They are not continuum error bounds. S10 cross-mesh
comparison deliberately uses physical-domain integrals and does not treat a generic
RBF or FFD S6 morph as a verified inverse pullback.

S11 fixes a contract-hardened PI-GINOT architecture. Its G11 evidence uses the
ratified DogBone reference mesh, one normalized parameter vector, 100 random
boundary permutations and one 320-versus-480 resampling comparison. Those finite
checks establish the named structural invariants, not full-envelope robustness.
The later four-candidate contingency is also limited: it used 192 TRAIN-fit and 64
TRAIN-screen cases, not HOLDOUT, and its registered fallback kept DEVELOPMENT
unopened. Candidate C materially improved all stress metrics but exceeded the 2%
displacement-regression guardrail, so the baseline remains authoritative for S12.
In the S11 operator the independent `P_predicted` head is the stress output; its
constitutive, angular and traction-free terms are registered by S12, subject to the
finite verification scope below. No bundle serves the S11 operator (ADR 0028). Hard distance lifting is unavailable without separate
full-range refinement evidence. The safetensors loader rejects pickle and validates
metadata, schema and exact byte layout before materialization, but it does not
authenticate learned tensor values.

[S12](https://github.com/BBahtiri/verified-neural-operators/blob/7f7127820e706a71543941e2d917ca84fc298aa9/docs/adr/0013-s12-objective-registry.md) fixes the nondimensional objective
registry, and G12 is PASS on finite fixtures. Its perturbation checks use
channel-isolated analytic residual fixtures rather than one coupled physical state,
and its parameter reachability evidence is a single deterministic probe, not a
guarantee of useful sensitivity after training. Constant spatial fields in
derivative-based checks must remain graph-connected as `0 * X + c`; detached
constants are outside the verified contract. The weak/strong check establishes
same-field integration-by-parts consistency on one recovered P2
manufactured-solution (MMS) field with one interior bubble test function. It proves
neither equilibrium of the recovered stress nor `1e-12` FEM discretization error.
S12 opened neither DEVELOPMENT nor HOLDOUT, ran no production training, and created
no checkpoint.

[S13](https://github.com/BBahtiri/verified-neural-operators/blob/7f7127820e706a71543941e2d917ca84fc298aa9/docs/adr/0018-s13c-energy-form-operator.md) freezes a different operator from the
S11 baseline described above. The frozen energy-form candidate serves the
constitutive stress `P_NH(I + grad u)` of its predicted displacement and has no
independent stress head; the `P_predicted` statement above applies to the S11
operator only. Its Dirichlet conditions are imposed by an exact affine lifting,
verified over the full primitive parameter box at three boundary refinements
(`artifacts/gates/S11-ENERGY.json`). It is conditioned on the five DogBone
parameters (`L_total`, `W_grip`, `W_gauge`, `R_fillet`, nominal axial strain) with
fixed `E` and `nu`, and does not encode an arbitrary boundary point cloud. Every
selection number is TRAIN-role evidence on 64 TRAIN-screen cases that were not
used for fitting; DEVELOPMENT and HOLDOUT were unopened at `CP-FREEZE`. Bitwise
determinism and resume are shown on one recorded Linux CPU profile, and a new
training run reproduces the pinned initial weights only on a CPU whose PyTorch
kernels dispatch AVX2 or AVX512.

S14 measured that candidate on 64 DEVELOPMENT and, once, on 64 HOLDOUT DogBone
cases under a signed protocol (ADRs 0019–0021). Its numbers carry these limits:

- The error budget is a slice statistic (p90, or the maximum for slices with
  fewer than ten cases), not a per-case guarantee. Two DEVELOPMENT cases exceed
  the 5% peak tolerance, and the two DEVELOPMENT slices they fail were
  accepted as passing by the decision owner after the result was seen
  (ADR 0021). HOLDOUT passes every slice under the unchanged rule.
- The FEM reference terms are conservative estimates from the S8 recovery and
  Richardson estimators on one coarser solve, applied to vertex values. The
  peak term is not a rigorous pointwise bound. The reference itself is the
  recovered P2 stress of the S10 mesh, not an exact solution.
- The confidence indicator ranks errors only moderately (pooled Spearman 0.641
  on DEVELOPMENT, 0.620 on HOLDOUT). Its 90% calibration curve, fitted on
  DEVELOPMENT, covers 86.8% of HOLDOUT vertices.
- Latency is measured on one Linux CPU thread at the 969 mesh vertices of a
  case, against the S10 P2 solve with 64 load steps; other query sets,
  hardware or solver settings change the ratio.
- G14 passes with the claim level `HOLDOUT_VERIFIED`. Its reducer runs over
  twelve verification families that the project defined itself (ADR 0022),
  because `IMPLEMENTATION-v1.0-OSS.md` is not available; they are the upstream
  gate artifacts, not an independent audit.

S15 serves that candidate as a bundle ([ADR 0023](https://github.com/BBahtiri/verified-neural-operators/blob/7f7127820e706a71543941e2d917ca84fc298aa9/docs/adr/0023-s15-bundle-and-cli.md),
[guide](bundle.md)). Its limits:

- A bundle proves that its bytes are the ones its manifest lists and that its
  parts agree. It does not prove that it was built from verified inputs; the
  DogBone build checks the `CP-FREEZE` weights hash and records the checkpoint
  identities, and bundle predictions inherit the S14 evidence because they
  reproduce the S14 serving path bit for bit on TRAIN cases.
- Each bundle serves one family, one material and the 10-20% strain-controlled
  load of its envelope, on the quarter model. Every other request is refused;
  so is a prediction whose deformation folds (`det F <= 1e-12`) anywhere it is
  evaluated.
- The served confidence bound inherits the S14 indicator's limits: moderate
  ranking and 86.8% HOLDOUT coverage of a nominal 90% quantile. Indicators above
  the calibrated range are flagged, not extrapolated.
- The S15 clean install was checked on Linux x86_64 with Python 3.11 only.

S16 checks the gates themselves with twenty mutants
([ADR 0024](https://github.com/BBahtiri/verified-neural-operators/blob/7f7127820e706a71543941e2d917ca84fc298aa9/docs/adr/0024-s16-mutation-suite.md)). Its limits:

- Each mutant is one deliberate defect from a fixed list. That every gate
  catches its listed defect does not show that the gates catch every defect.
- The detectors run each gate check's procedure on a small fixed fixture. They
  show that the procedure catches the defect, not that the original campaign
  evidence would have changed.
- Thirteen of the twenty mutants are caught only by their primary gate.
- Secondary detections can change with library versions; the release job
  reports such changes instead of hiding them.

S17 adds a second family, the centre-notched plate
([ADR 0025](https://github.com/BBahtiri/verified-neural-operators/blob/7f7127820e706a71543941e2d917ca84fc298aa9/docs/adr/0025-s17-examples-and-second-family.md),
[results](https://github.com/BBahtiri/verified-neural-operators/blob/7f7127820e706a71543941e2d917ca84fc298aa9/docs/campaigns/s17-plan.md#4-results)). Its limits:

- **The notched bundle is `DEVELOPMENT_VERIFIED`, not `HOLDOUT_VERIFIED`.**
  Its S14 DEVELOPMENT budget failed as computed (all-cases p90: stress field
  5.24%, peak 5.34% against 5%) and was accepted by the decision owner after
  the result was seen ([ADR 0030](https://github.com/BBahtiri/verified-neural-operators/blob/7f7127820e706a71543941e2d917ca84fc298aa9/docs/adr/0030-notched-development-budget-acceptance.md)).
  Its HOLDOUT budget, judged by the unchanged rule, fails: 6.01% and 6.40%,
  up to 10.7% on single slices, worst on the sharpest notches and the widest
  plates. Its predictions are not verified to the S14 tolerances on unseen
  cases.
- `G17.non-dogbone` computes FAIL and passes only through the decision owner's
  acceptance ([ADR 0031](https://github.com/BBahtiri/verified-neural-operators/blob/7f7127820e706a71543941e2d917ca84fc298aa9/docs/adr/0031-g17-non-dogbone-acceptance.md)); G17's PASS
  rests on that acceptance for this check.
- About half of each notched case's budget is the FEM discretisation term of
  the 24 + 24 × 16 reference mesh, so a better surrogate alone would not pass
  the tolerances.
- The notched confidence indicator ranks errors weakly (pooled Spearman 0.609
  on HOLDOUT); its DEVELOPMENT-calibrated 90% bound covers 87.7% of HOLDOUT
  vertices.
- The benchmark reproductions replay the first 400 of 2,400 optimizer steps
  and re-score TRAIN-screen cases; they do not re-measure DEVELOPMENT or
  HOLDOUT.
- Example 1 is a teaching example on a coarse mesh with one geometry; its
  held-out strains lie inside its training range.

Release 0.1.0 (S18, [ADR 0032](https://github.com/BBahtiri/verified-neural-operators/blob/7f7127820e706a71543941e2d917ca84fc298aa9/docs/adr/0032-release-0.1.0.md)) carries these limits:

- G18 requires the TestPyPI release to install and pass a smoke test on Linux,
  macOS and Windows with Python 3.11. Other platforms, and installs with Python
  3.12 or 3.13, are not checked by the release. The release is on TestPyPI, not
  PyPI.
- The smoke test checks the installed package, its version, its console
  script, its claim ceiling and one refusal. It does not serve a bundle.
- Bundles are not part of the Python distributions; they are distributed
  separately.
- The S1 spike needs five third-party GINOT modules that this repository does
  not redistribute. They are fetched from a pinned commit
  ([upstream sources](adr/upstream-sources.md)).
- The Git history was rewritten on 2026-10-06 to remove those modules from
  every commit. Evidence written before then names the original commit ids;
  they resolve through `artifacts/release/HISTORY-REWRITE.json`, and the
  rewritten commits no longer carry the original commit signatures. Copies of
  the old history (clones, forks, caches) are outside this repository's
  control.

The development line after 0.1.0 (S19–S23, `STEPS-v2.0.md`) is not part of
release 0.1.0 and carries these limits:

- S20 burned both 0.1.0 HOLDOUT sets and committed fresh sealed sets H1 and H2
  per family ([ADR 0101](https://github.com/BBahtiri/verified-neural-operators/blob/7f7127820e706a71543941e2d917ca84fc298aa9/docs/adr/0101-s20-fresh-holdouts-and-post-mortem.md)). The
  notched post-mortem used the revealed notched HOLDOUT descriptively only; its
  classification is evidence about the analysed cases, not a property of the
  whole envelope.
- The S21 certificate ([ADR 0102](https://github.com/BBahtiri/verified-neural-operators/blob/7f7127820e706a71543941e2d917ca84fc298aa9/docs/adr/0102-s21-per-prediction-certificate.md))
  estimates, with one Newton step, the distance from a prediction to the
  converged solution of the bundle's own discrete FEM problem (the mesh and
  settings of its reference data). It does not include the discretisation
  error of that mesh, so it is not an error bound against the continuum
  problem or against experiments. Its effectivity was measured on 64
  DEVELOPMENT cases per family; for a prediction far from the solution one step
  need not reach it, and the estimate is then only an indicator. A certificate
  with a failed guard gives no estimate.
- `exact` serving ([ADR 0103](https://github.com/BBahtiri/verified-neural-operators/blob/7f7127820e706a71543941e2d917ca84fc298aa9/docs/adr/0103-s22-verified-serving.md)) returns the FEM
  solution on that mesh, with the same discretisation error as the bundle's
  reference data and the S7 solver's limits stated above.
- Certified and exact serving need the bundle's FEM recipe sidecar
  (`bundles/fem-recipes/`), bound to the bundle's manifest hash; the recipe
  encodes one uniaxial strain-controlled load rule.
- Their timings and speed-ups were measured on one Linux reference machine,
  three solves in parallel, one run per case. S21 and S22 recorded no native
  Windows or macOS run.

S23 adds calibrated error bounds ([ADR 0104](https://github.com/BBahtiri/verified-neural-operators/blob/7f7127820e706a71543941e2d917ca84fc298aa9/docs/adr/0104-s23-calibrated-bounds.md)).
Their limits:

- A bound is one number per family and quantity, a split-conformal upper bound
  calibrated on the 64 DEVELOPMENT cases. Its 90% guarantee is marginal, over
  requests drawn like those cases; it is not a guarantee for a single request
  and does not adapt to how hard a request is.
- It bounds the S14 budgeted error, which includes a conservative estimate of
  the FEM reference's discretisation error; it is not a bound against the
  continuum solution or against experiments.
- DEVELOPMENT had been used before, to accept the notched model (ADR 0030); the
  fresh H1 sets are the unbiased test. On H1 every gated bound covered at
  least its acceptance count, but the reported DogBone displacement
  budget-total bound covered 46 of 63 cases and is not confirmed.
- The calibration gate is a Mahalanobis distance to the TRAIN cases on the
  varying primitive axes. Requests outside it get no bound; inside it, a
  request can still be unlike every calibration case in ways the distance
  does not measure.
- The gate statistics were computed on one CPU type; on another they agree
  within 1e-10 relative, not bit for bit (ADR 0104 decision 8).

The S10 production run recorded zero natural FEM failures. Failed-case visibility is
therefore exercised by one explicitly non-production canary through the same role
snapshot path; that proves the path represents the controlled failure but is not an
observed production failure. The execution-profile file was reconstructed after the
FEM run from its unique full-hash preimage and persisted before S10 closeout. Its hash
matches the request plan, ledger and report, but the file was not present during the
original solves.

The public commitment proves only that a later reveal matches the committed
coordinates. It cannot prove that the local holder never saw the
ignored private reveal. Git also does not preserve historical file mtimes, so live
ordering must be captured and committed with each artifact batch, while Git first-add
ancestry is verified separately. The project implements deterministic training,
one frozen, TRAIN-selected candidate per campaign, their S14 verification and their
S15 bundles; it does not certify a trained operator. The S21 certificate checks one
prediction against one discrete FEM problem, within the limits stated above.


## Own-CAD and compiler scope

The development version imports supported planar STEP/DXF profiles and
trains one operator for one fixed geometry over declared material and
prescribed-displacement ranges. The [CAD guide](campaigns/own-cad-workflow.md)
lists supported entities, units and boundary conditions. Essential boundaries
use straight line groups; force/Neumann loading, full 3D solids and
path-dependent materials are outside this workflow.

Material admission and lifting checks run before fitting. They test finite,
declared configurations; they do not establish that an arbitrary material
formula or new CAD setup is suitable for an application. Keep explicit
resource limits, material/load ranges and reference-solver settings with
each run.

CAD approximation, FEM discretization changes and model prediction error are
separate. The reference ladder refines a fixed polygon, and measured field
or peak changes between meshes are not continuum error bounds. A similar
field image or small displacement error alone does not establish accurate
local stress. Compare the quantities and regions required by the intended use.

New compiler candidates retain `NOT_VERIFIED`. They support uncalibrated
fast prediction and inherit no specimen bundle's calibrated bounds,
certificate or verified envelope. Candidate `certified` and `exact` serving
are unsupported; perform and inspect FEM comparisons as a separate workflow.
A successful command or bundle-integrity check establishes execution or
matching bytes, not a model-accuracy claim.

Keep experimental accuracy reports, run outputs, plots and trained weights
locally under `.formamech-runs/` (legacy `.piginot-runs/` is also gitignored) or
outside the source checkout. They are specific to the corresponding geometry,
material, loads, mesh and training setup.

*Historical provenance note: ADR links pinned at commit `7f71278` above reference
the pre-rename `BBahtiri/verified-neural-operators` archive from release `0.1.0`;
active development and releases live at `https://github.com/BBahtiri/formamech`.*
