# Unified Closed-Loop Architecture & Interoperability

FormaMech integrates constitutive discovery, material admission, physics-informed operator training, safeguarded neural preconditioning (SNAP), verified serving, optimization, and experimental V&V 10 into **one interoperable closed-loop architecture** rather than separate standalone tools.

## End-to-End Flow

```text
DIC / Experimental Data (or Synthetic Target)
   │
   ▼  validate.discover_neural_femu  /  formamech materials discover-femu
Finite-Strain PANN (PolyconvexNeuralMaterial)
   │
   ▼  materials.admit_neural_pann  /  formamech materials admit
Self-Contained MaterialArtifact (.safetensors + SHA-256 manifest)
   │  persisted in Workspace (active_material.json) & Session (state_kv)
   ├──► 3D Solid FEM (fem.solve_3d_solid, Workbench3DWorkspace)
   ├──► Physics-Informed Operator Training (surrogate.train_parametric_3d)
   │      └─► embeds neural_material.safetensors inside bundle manifest
   │          (survives fresh-process reload with fail-closed SHA-256 checks)
   └──► Verified Serving, Qualification, Optimization & Active Learning
          └─► SolverAccelerationPolicy (snap_mode="auto") automatically engages
              SNAP with Armijo / det(F) guards, RFC 8785 Trust Receipts, and
              orthogonal ASME V&V 10 validation (validate.experimental_vv10)
```

## 1. Self-Contained `MaterialArtifact` Contract (`piginot.materials.artifact`)

- **Schema:** `formamech.material-artifact-v1`
- **Supported Kinds (`MaterialArtifactKind`):**
  - `formula`: analytical or user-defined strain-energy formula.
  - `neural_pann`: finite-strain isotropic `PolyconvexNeuralMaterial` serialized to tamper-checked `safetensors` bytes (`serialize_neural_material_bytes` / `deserialize_neural_material_bytes`).
  - `stateful_neural`: forward-compatible artifact schema slot for path-dependent thermodynamically consistent neural constitutive models under `piginot.stateful`.
- **Cross-Process Bundle Embedding:**
  - **3D Surface Bundles (`bundle3d.json`)** and **3D Parametric Bundles (`bundle.json`)** embed `neural_material.safetensors` + `neural_material_sha256` whenever `model.startswith("pann-")`, verifying and auto-registering the PANN on load.
  - **2D Portable Bundles (`bundle.json`)** allow `materials/neural-material.safetensors` **strictly if and only if** `model.material_model.startswith("pann-")`, preserving `G15` exact 7-file integrity for all analytical bundles.
  - **3D Workspaces (`Workbench3DWorkspace`)** persist `active_material.json` + `materials/*.safetensors`, auto-resolved by `solve_preview_fem` and Harness capabilities.

## 2. Unified `SolverAccelerationPolicy` (`snap_mode="auto" | "on" | "off"`)

Defined in `piginot.serving.snap` (`SnapMode`, `SolverAccelerationPolicy`, `resolve_snap_config`) and wired across high-level FormaMech callers:

- **3D Serving (`predict_3d_bundle`, `predict_parametric_3d`):** defaults to `snap_mode="auto"`, engaging SNAP in `exact` and escalated `certified` modes, emitting `serving_path="snap_newton_3d"`, and recording `snap_preconditioning` inside the RFC 8785 Trust Receipt. When no solve from the prediction converges, the part is solved once more from its undeformed state (`serving_path="cold_newton_3d"`).
- **2D Serving, REST API & Qualification:** `FormaMechApiApplication` (`/v1/predict`), `qualify_bundle`, `formamech predict --snap auto`, and `formamech qualify run --snap auto` engage SNAP automatically while auditing `SNAP_NEWTON` as `AuditEventKind.FEM_FALLBACK` and tracking `formamech_snap_accelerated_total` in Prometheus `/metrics`. Low-level `serve()` / `solve_ladder()` remain backward-compatible (`snap_mode="off"` by default).
- **3D Optimization & Active Learning:** `optimize_3d_ffd_shape(..., snap_mode="auto")` warm-starts candidate morph solves from the previous feasible iterate, `Parametric3DDesignBridge(..., snap_mode="auto")` uses fast surrogate predictions as SNAP proposers during FEM checks, and `make_snap_active_oracle` accelerates TRAIN-only active-FEM campaigns.

## 3. Zero-Glue Agent Harness, MCP & CLI Workflow

- **Harness Session State:** `FormaMechAgentHarness.snapshot().metadata` tracks `last_3d_workspace`, `active_material_artifact`, `active_material_model`, `active_material_admitted`, and `active_parametric_bundle_3d`. Downstream calls (`materials.admit_neural_pann`, `fem.solve_3d_solid`, `surrogate.train_parametric_3d`, `surrogate.predict_parametric_3d`) inherit these automatically.
- **MCP Turnkey Prompt:** `discover-material-to-verified-twin` guides MCP clients through the complete closed loop from CAD and FEMU material discovery to SNAP-accelerated verified serving and ASME V&V 10 validation.
- **CLI Parity:**
  - `formamech materials admit <artifact.safetensors|manifest.json> [--check8-mms]`
  - `formamech materials discover-femu --workspace <dir> [--observations <json>]`
  - `formamech cad parametric-3d train --material-artifact <artifact> --output <bundle>`
  - `formamech cad parametric-3d predict <bundle> --cad-params <json> --mode exact --snap auto`
  - `formamech cad parametric-3d qualify <bundle> --count 3` (writes `qualification.json` beside the bundle)
  - `formamech export fmu <3d-bundle-dir> --output <file.fmu> [--require-qualified]` (embeds the bundle and carries its qualification)
  - `formamech predict <bundle> --request <json> --mode exact --snap auto --receipt`

## 4. Fail-Closed Interoperability Gates (`G-INTEROP-1..5`)

Run via `piginot.validation.evaluate_interoperability_gate()`:

| Gate | Scope | Verification Criteria |
| :--- | :--- | :--- |
| **`G-INTEROP-1`** | Cross-process `MaterialArtifact` bundles | Fresh Python subprocess reloads 3D surface, 3D parametric, and 2D PANN bundles with `< 1e-12` parity and rejects 1-byte tampering |
| **`G-INTEROP-2`** | Unified `snap="auto"` callers | 3D parametric serving, FFD shape optimization, active-FEM oracle, and `/v1/predict` REST API engage SNAP, match cold FEM to `< 1e-10`, and audit `FEM_FALLBACK` + Prometheus metrics |
| **`G-INTEROP-3`** | Zero-glue Harness closed loop | Single session executes `CAD -> FEMU -> Admit -> 3D FEM -> 3D Surrogate -> SNAP Serve -> Ledger Verify` with automatic artifact inheritance |
| **`G-INTEROP-4`** | CLI, MCP & 3D Workbench parity | `formamech materials admit`, `formamech predict --snap auto`, MCP `discover-material-to-verified-twin` prompt, and `Workbench3DWorkspace` active-material + SNAP warm cache |
| **`G-INTEROP-5`** | Forward compatibility & epistemic caps | `STATEFUL_NEURAL` `MaterialArtifactRef` round-trip and SHA-256 tamper rejection, preserving orthogonal ASME V&V 10 epistemic boundaries |

## 5. One project, many clients

A project folder is one harness session, whichever client drives it: the Workbench (its page calls and
its background jobs), an agent over MCP (`formamech mcp serve --workspace <project folder>`), the CLI
(`formamech agent invoke --workspace <project folder>`) and the Python SDK
(`FormaMechAgentHarness.open_project`). They share:

- **One ledger.** Every call holds `.formamech-agent/session.lock` and first takes over what other
  processes appended, so calls from several processes extend one SHA-256 chain instead of forking it.
  A call that cannot get the lock in time is refused with `SESSION_BUSY` and nothing is recorded
  (the Workbench's own page calls wait 5 s; jobs and agents wait up to one call's wall time).
- **One state.** The last 3D workspace, the last design, the adopted material and the FEM solves
  spent are the project's, not a client's. So is the budget: a client that joins keeps
  it, and only a recorded grant raises it (the Workbench's start with `--max-fem-solves`, its
  *Allow FEM solves* button, or `formamech agent invoke --extend-budget`). A grant made by one client counts for the others at
  their next call.
- **Who ran what.** Each ledger entry records its client (`workbench`, `mcp` with the MCP client's
  name and version, or `cli`). The Workbench ledger names calls that did not come from it.
- **Every result.** The result of each successful call is kept in
  `.formamech-agent/results/<sha256>.json`, and the ledger entry carries that hash. The Workbench API
  lists them (`GET /api/v1/runs`, `GET /api/v1/runs/{entry_sha256}`) and serves a result only while
  its bytes match the hash. Pages show the newest result of a capability from any client, and the
  bushing page lists every design search with who ran it, so an agent's search is inspected and
  adopted like one of your own. When another client finishes a call, the Workbench refreshes the
  views derived from the project.

