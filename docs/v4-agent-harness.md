# FormaMech track V4 — AI-Ready Agent Harness & Production 3D Suite

FormaMech track V4 (shipped in 0.3.0) turns the entire pure-MIT solid mechanics and physics-AI stack into
an **AI-agent-native engineering platform** while closing the remaining production
physics, generative design, serving, and continual-qualification gaps.

## 1. AI-Ready Universal Agent Harness (`V4-0`)

Autonomous AI agents get uniform, sandboxed, budget-guarded, hash-chained access to
every FormaMech capability across 10 logical domains (`discover`, `cad`, `fem`,
`multiphysics`, `surrogate`, `optimize`, `robotics`, `ingest_validate`, `export`,
`governance`):

* **MCP Server (`formamech mcp serve`):** 18 tools (including progressive
  discovery `discover_capabilities`, `describe_capability`, `invoke_capability`,
  `session_status`, `describe_state_machines`), 6 read-only resources
  (`formamech://capabilities`, `formamech://state-machines`,
  `formamech://session/status`, `formamech://session/ledger`,
  `formamech://workspace/tree`, `formamech://artifact/{relpath}`), and 5
  engineering prompts (`cad-to-verified-surrogate`, `multiphysics-3d-audit`,
  `experimental-vv10-calibration`, `generative-lightweighting`,
  `diagnose-refusal-or-ood`). See [Connecting an agent](#connecting-an-agent)
  for protocol versions and the HTTP transport.
* **Machine-Readable CLI (`formamech agent`):**
  ```bash
  formamech agent capabilities --domain optimize
  formamech agent describe optimize.topology_simp_3d
  formamech agent invoke optimize.topology_simp_3d --workspace ./study --dry-run
  formamech agent verify-ledger --workspace ./study
  formamech agent export-tools --provider openai --mode progressive
  ```
* **Native LLM SDK Tool Exporters:** `export_tool_schemas` emits strict JSON Schema
  tool definitions for OpenAI, Anthropic, Gemini, and MCP in either `progressive`
  (4 meta-tools to avoid context bloat) or `full` mode.
* **Self-Healing Fail-Closed Envelopes & Persistent Sessions:** Every invocation
  returns `HarnessEnvelope` with `ok`, `error_code`, `recovery_hint`,
  `allowed_next_actions`, `receipt_sha256`, and a tamper-evident SHA-256
  hash-chained session ledger (`ledger.jsonl`). A project has one chain: the
  Workbench, the MCP server and the CLI join one session and append under its
  session lock, linking to the last entry, whoever wrote it. `verify-ledger`, `session_status` and
  `governance.verify_session_ledger` list the lines where an older FormaMech
  started a new chain for a new session (`chain_restarts`).
* **Unsolved is said out loud:** a nonlinear solve that did not converge keeps
  `ok` true and gets an `error_code`, a report of its residuals and how far it came,
  and `suggested_arguments` for the next call
  ([Did the solve converge?](convergence.md)).
* **Units at the boundary:** every numeric argument has a unit, read from the
  suffix of its name (`_mm`, `_mpa`, `_n`, `_s`, `_kg`, `_hz`, `_deg`,
  `_g_per_cm3`, `_n_per_mm` and the others in `piginot.harness.units`) or from the
  capability's own `units` map, against the registry in `piginot.contracts.units`
  (now also time, mass, frequency, density and stiffness). `discover.describe`
  lists them under `units` with the dimension and the QUDT unit IRI. A caller may
  pass `{"value": 0.06, "unit": "m"}` for `length_mm`: the harness converts it
  (60.0) before any check reads it and records the conversion in the ledger
  (`resolved_arguments.unit_conversions`). A quantity of another dimension, or an
  unknown unit, is refused with `UNIT_MISMATCH` before anything runs; a plan
  check reports it as invalid arguments. Names with a unit the registry does not
  list (`speed_mm_s`, `damping_n_s_per_mm`) or an ambiguous suffix (`_k`, `_nm`,
  `_min`) get no unit, and a plain number keeps meaning the argument's own unit.
* **File hashes and lineage:** each run's ledger entry records the SHA-256 of the
  files it read (`used_files`, hashed before it ran) and wrote (`generated_files`,
  after it ran; a folder is hashed as the sorted list of its files), and whether
  the capability declares what it reads (`inputs_declared`: when false, an empty
  `used_files` does not mean the run read nothing). Every built-in capability
  does; a plugin's that does not is marked in the graph as a trail that may be
  incomplete. `used_files` names every project file the call opened: the ones it
  needs, the ones it also reads when they are there (the last FEM result as a
  starting guess, an earlier report it replaces), the files that belong to them (a
  mesh beside its preview, a bundle's weights) and the ones only another file names
  (the base bundle of a retrained one). Entries
  written before this have no such fields and still verify. `governance.export_lineage`
  (also `GET /api/v1/ledger/lineage`) reads the session ledger and the serving and
  sign-off ledgers (`audit-ledger.jsonl`, `hitl-audit-ledger.jsonl`) and writes a
  W3C PROV-O graph in JSON-LD (`lineage/prov.jsonld`): runs and serving events are
  `prov:Activity`, file versions are `prov:Entity` named `urn:sha256:<hash>` with
  `wasGeneratedBy`, `used`, `wasDerivedFrom` and `wasRevisionOf`, and a sign-off
  uses the file version it approves. The origin of a version is the first run that
  wrote it; later runs that arrived at the same bytes are its `writtenAgainBy`. Its
  own terms sit under `https://formamech.dev/schemas/`, the domain the Credibility
  Passport and the PLM dossier (`piginot.governance`) use too. For each
  file it says whether the file on disk is the version the ledger last recorded,
  an older one, or one no run wrote. It shows which bytes a run, receipt or
  sign-off refers to, not that they are right.
* **Declared inputs and outputs, and a plan check:** every built-in capability
  declares which project files it reads and writes (`artifacts` in
  `discover.describe`; empty lists say it uses none). Four things use it:
  * the ledger entry of each run, and with it the lineage above;
  * a dry run lists the step's inputs (`result.inputs`) with `present`, `stale`
    (made for an older part) or `missing`, and names the capability that makes
    each missing one. `also_reads` lists files it uses when they are there; they
    never block it;
  * `discover.check_plan` (also `POST /api/v1/plan/check` in the Workbench API)
    checks a list of steps in order, counting files the earlier steps will write,
    and adds up the FEM solves against the budget. It returns `READY`, `BLOCKED`
    or `UNCHECKED` (a step whose inputs are not declared) and runs nothing;
  * `allowed_next_actions` adds the declared capabilities whose inputs the step
    just made, after the hand-written suggestions. After a robotics call it starts
    with the steps still open for that robot (`robotics.robot_status`).

  The Workbench shows the check on Certify (*Before you run*) and on every dry
  run. It checks that files exist and match the current part, not that their
  contents are right.

  A new capability gets its entry in `piginot.harness.artifacts` (a plugin sets
  `needs` and `produces` on its `CapabilitySpec`), and calls
  `ctx.record_input(path)` before it reads a file that only another file names. The
  test suite watches every call it makes (`tests/read_guard.py`) and fails when one
  opens a project file its ledger entry does not name.

## 2. Live Solver Oracles, CAD Connectors & Production Serving API (`V4-1`)

* **External Solver Oracles (`piginot.fem.external_solvers`):** Live adapters for
  CalculiX (`ccx` `.inp`/`.frd`), Abaqus CLI, PyAnsys MAPDL, and LGPL-isolated
  subprocess DOLFINx — all raising `OracleUnavailableError` fail-closed when the
  external binary is absent. CalculiX is the one verified against the real program
  and can be chosen as a project's reference solver (`validate.select_reference_solver`,
  `--reference-solver`, the Validate page; see [Workbench](workbench.md#the-reference-solver)).
  The Abaqus, DOLFINx and PyAnsys adapters are listed there with why they cannot be chosen yet.
* **Live CAD Connectors (`piginot.cad.connectors`):** Pluggable connectors for
  OpenCASCADE templates, CadQuery, FreeCAD headless subprocess, and Onshape REST
  STEP export.
* **Verified Serving API (`formamech serve-api`):** Zero-dependency HTTP/JSON
  microservice exposing `/health`, `/metrics` (Prometheus exposition),
  `/v1/capabilities`, `/v1/predict`, `/v1/verify-receipt`, `/v1/harness/invoke`,
  and `/v1/ledger/verify`, backed by an append-only SHA-256 hash-chained
  `SignedAuditLedger`.

## 3. Shipped 3D Foundation Checkpoint & Benchmarks (`V4-2`)

* **Compact Shipped Checkpoint (`bundles/foundation/struct3d-base-v1/`):** Multi-family
  16-channel GALE `Surface3DEnergyOperator` pretrained label-free across holed
  blocks, L-brackets, and mounting lugs with tamper-checked `weights.safetensors`
  and `GeometryOODDetector3D`, ready for budgeted 3D LoRA transfer.
* **Reproducible 3D Benchmark Suite (`formamech bench run`):** Runs B1 solver
  scaling, B2 foundation 3D LoRA transfer, B3 OOD stress testing, and B4
  cross-backend analytical uniaxial parity with canonical JSON + Markdown reports.

## 4. Structural Production Physics Pack (`V4-3`)

* **Shells & Beams (`piginot.fem.shells_beams_3d`):** Shear-locking-free 6-DOF/node
  DKT-CST triangular shells (matching thin plate Kirchhoff benchmarks at
  `t/L = 1/50`) and exact 3D Timoshenko beams.
* **Buckling & Post-Buckling (`piginot.fem.buckling_3d`):** Linearized 3D
  eigen-buckling `(K_0 + lambda K_G) phi = 0` and Crisfield spherical arc-length
  (Riks) continuation tracking snap-through past limit points (`RIKS_SOLVER_MACHINE`).
  On your own part: `fem.solve_post_buckling_3d`
  ([Buckling and snap-through](buckling-and-snap-through.md)).
* **Transient Dynamics (`piginot.fem.dynamics_3d`):** Implicit Newmark-beta,
  HHT-alpha with Rayleigh damping, and Explicit central-difference with automatic
  fail-closed `CflStabilityError` guards.
* **Fatigue & Fracture (`piginot.stateful.fatigue_fracture`):** ASTM E1049-85
  rainflow counting, Goodman/Gerber mean-stress correction, Basquin S-N &
  Coffin-Manson E-N life curves, Palmgren-Miner damage, and phase-field fracture
  (AT1, AT2, cohesive; staggered or monolithic BFGS; spectral or
  volumetric-deviatoric split). On your own part, past the highest load:
  `multiphysics.solve_phase_field_fracture_3d`
  ([At which load does your part break?](breaking-load.md)). Rubber with a cut is followed there
  at large strains (`piginot.stateful.crack_tearing_3d`), and metal past yield until it tears
  (`piginot.stateful.crack_yielding_3d`). The life of your part under load
  cycles, from the S-N curve to a crack that grows through it: `multiphysics.solve_fatigue_life_3d`
  ([How many load cycles does your part take?](load-cycles.md)).
* **Trained start (`surrogate.teach_solver_3d`):** a model of your part tells every
  static solve where to start, which saves about two thirds of its iterations and
  leaves the result as it is ([Teach the solver your part](teach-the-solver.md)).
* **Answers without a solve (`surrogate.predict_part_3d`, `surrogate.predict_self_heating_3d`):**
  peak stress, displacement and safety factor under other loads, and the temperature
  under repeated ones, each with an error band measured on the part
  (`surrogate.calibrate_part_3d`, `surrogate.map_self_heating_3d`). What the band does
  not hold for goes to the solver ([Try other loads without a solve](quick-answers.md)).
  `surrogate.recheck_bands_3d` checks with new solves whether the bands still hold, and
  stops these answers when they do not. `surrogate.choose_method_3d` picks the cheapest way
  to answer many loads within your tolerance: FEM, warm-started FEM, interpolation or a
  reduced-order model ([Which way is cheapest](quick-answers.md#which-way-is-cheapest)).
* **A judge of designs (`surrogate.judge_designs_3d`):** ranks many brittle designs with the
  same holes by the load at which they break, from their shapes, and names the places where
  the crack may start. `design.adopt_judged_design_3d` makes one of them a part, and the
  phase-field solver starts at those places. `surrogate.teach_design_judge_3d` teaches a judge
  for your own part ([Which of your designs breaks first?](judge-designs.md)).
* **Credibility table (`governance.credibility_table_3d`):** the evidence of the project
  about a checked part, sorted by the 13 credibility factors of ASME V&V 40, with the
  next step where something is missing
  ([How credible the result is](design-brief-and-part-check.md#how-credible-the-result-is)).

## 5. Multi-Topology 3D Operators & Verified Generative Design (`V4-4`)

* **Multi-Topology 3D Operators (`piginot.operators.multi_topology_3d`):**
  20-channel surface representation combining GALE features with local wall
  thickness, Laplacian spectral harmonic coordinates, and genus encoding, guarded
  by `MultiTopologyOODDetector3D`.
* **Verified 3D SIMP Topology Optimization (`piginot.optimization.topology_opt_3d`):**
  Exact self-adjoint compliance sensitivities, cone filtering, Heaviside projection,
  Optimality Criteria updates, and mandatory final exact 3D FEM certification
  (`TOPOLOGY_OPT_MACHINE`, RFC 8785 Trust Receipt).
* **Bernstein FFD Shape Optimization (`piginot.optimization.ffd_shape_opt_3d`):**
  Trivariate Bernstein cage morphing enforcing `min_det_j > 0` (`FfdMeshInversionError`)
  coupled to exact 3D FEM displacement bounds.
* **The finished design is solved again on finer meshes (`piginot.certify.finer_mesh`):**
  an optimiser works on a coarse mesh that gives way less in bending than the part.
  Both optimisers above solve the shape they end with on quadratic meshes, cut where the
  stress changes most, until the largest displacement and the compliance change by 5 %
  or less, and report it as `mesh_check`. It shows how far the numbers depend on the
  mesh and is not a proven bound on the error. If it does not hold, `ok` stays true and
  `error_code` is `LIMIT_EXCEEDED_ON_FINER_MESH`, `STILL_CHANGES_ON_FINER_MESH` or
  `NOT_CHECKED_ON_FINER_MESH` (not enough FEM solves, DOFs or time, or a thresholded
  solid whose pieces touch only along edges or at corners). For a broken limit
  `suggested_arguments` holds `design_mesh_limit_mm`: the optimiser's own mesh is held
  to that, and `max_displacement_limit_mm` is still what is checked. The idea of checking
  an optimum apart from what it was optimised on follows Halilovic & Heinzel
  ([arXiv:2612.36920](https://arxiv.org/abs/2612.36920)). The trust-region design loop
  of the Python API still checks on its own mesh.

## 6. Continual Qualification & Fleet Orchestration (`V4-5`)

* **Out-of-Core `ShardedMeshDataset3D` (`piginot.store.dataset_3d`):** Lazy
  one-shard-at-a-time streaming, SHA-256 shard tamper detection, and zero-leakage
  `TRAIN`/`DEV`/`HOLDOUT` split locking (`SplitLeakageError`).
* **Distributed Fleet Workers (`piginot.training.fleet`, `formamech fleet`):**
  `LocalMultiprocessFleet`, `SlurmScriptFleet`, and `KubernetesJobFleet` governed
  by `FLEET_JOB_MACHINE`.
* **Fail-Closed `ContinualQualificationLoop` (`piginot.training.continual_clpm`,
  `formamech continual`):** Ingests live `SignedAuditLedger` fallbacks into a
  replay-protected adaptation batch, evaluates isolated shadow checkpoints against
  frozen blind `HOLDOUT` cases, and atomically promotes only on zero regression
  (otherwise rolling back deterministically).

## Connecting an agent

`formamech mcp serve` speaks MCP revision **2026-07-28** and the older
revisions **2025-11-25, 2025-06-18, 2025-03-26 and 2024-11-05**, on stdio and
on HTTP alike:

* A client on 2026-07-28 sends its version, name and capabilities in every
  request's `_meta` and needs no handshake. `server/discover` lists the
  versions above; a version the server does not speak gets
  `UnsupportedProtocolVersionError` (`-32022`) with that list. Results carry
  `resultType`, the server's name in `_meta`, and `ttlMs`/`cacheScope` on lists.
* A client on an older revision sends `initialize`; the server answers with the
  version the client asked for, or 2025-11-25 if it does not speak that one.
  `formamech://session/status` shows the agreed version.
* The ledger's `client` field names the agent from `clientInfo` in either case.

### Over HTTP

```bash
formamech mcp serve --workspace ./study --transport http          # 127.0.0.1:8765
claude mcp add --transport http formamech http://localhost:8765/mcp \
  --header "Authorization: Bearer <token>"
```

The server prints a fresh token at start-up. Set `FORMAMECH_MCP_TOKEN` to keep
one token across restarts, so the client configuration does not change. The
HTTP server refuses, before any tool runs:

| Request | Answer | Why |
|---|---|---|
| No or wrong `Authorization: Bearer` token on `POST /mcp` | `401` | Only clients you configured can call tools |
| `Origin` header not in `--allow-origin` | `403` | Stops a web page in your browser from calling the server ([MCP transport security](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http#security-%26-endpoint)) |
| `Host` not a loopback name or `--allow-host` | `403` | Stops DNS rebinding |
| `Content-Type` other than `application/json` | `415` | A browser can send `text/plain` without a CORS preflight |
| 2026-07-28 request whose `MCP-Protocol-Version`, `Mcp-Method` or `Mcp-Name` header does not match the body | `400`, `HeaderMismatch` (`-32020`) | Required by the 2026-07-28 transport |
| `GET` or `DELETE` on `/mcp` | `405` | The server is stateless: no SSE stream, no sessions |

Desktop and command-line clients send no `Origin` and are not affected by the
origin list; add `--allow-origin http://localhost:6274` (for example) only for a
browser-based tool such as an MCP inspector. `GET /health` needs no token and
reports `"auth": "bearer"`. `--no-auth` turns the token off and is only allowed on
a loopback address; binding another address (`--host 0.0.0.0`) always needs the
token.

