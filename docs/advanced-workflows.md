# Advanced workflows (P1–P6)

FormaMech provides six end-to-end physics-informed and FEM-guarded workflows
layered cleanly on top of its verified bundle, CAD, and compiler contracts. All
newly generated candidates, adapters, design reports, and trajectories carry
explicit `claim_level = "NOT_VERIFIED"` provenance until formally qualified.

## P1 — Hierarchical CAD mesh convergence & multi-level energy training

1. Import a 2D STEP or DXF profile and emit a verified `M0/M1/M2` `MeshHierarchy`:

```text
formamech cad import part.dxf --unit mm --mesh-size-mm 2.0 --hierarchy --output .formamech-runs/part-proj
formamech cad hierarchy .formamech-runs/part-proj --output .formamech-runs/part-hierarchy.json
```

2. Evaluate distinct-remesh geometric convergence across multiple mesh sizes:

```text
formamech cad convergence part.dxf --unit mm --mesh-sizes 3.0 1.5 0.75 \
  --output .formamech-runs/part-geom-conv.json
```

3. Activate hierarchical `M0 -> M1` energy training in a compiler config by
setting optional fields on `objective.energy` (`cross_mesh_weight`,
`local_physics_weight`, `quadrature_degree`, `use_deterministic_quadrature`).
Omitting them preserves exact v1 config hashes.

## P2 — Multi-CAD geometry tokens, OOD gate & low-rank adaptation

Adapt a pretrained `BoundaryEnergyOperator` checkpoint to a new CAD project
strictly within a budgeted low-rank step ceiling (`<= 10%` of from-scratch
steps by default), guarded by a fitted `GeometryOODDetector`:

```text
formamech cad adapt \
  --project .formamech-runs/part-proj \
  --checkpoint .formamech-runs/base-boundary-op \
  --config adapt-config.json \
  --ood-detector .formamech-runs/ood-detector.json \
  --output .formamech-runs/part-adapter
```

Unsupported topologies are refused with exit code `2`; accepted adapters are
saved as tamper-checked `adapter.safetensors` + canonical `adapter.json`.

## P3 — Certificate-driven active FEM & multi-fidelity learning

Rank and select the next `TRAIN`-only FEM acquisition batch deterministically
(pure standard library; refuses any `DEVELOPMENT` or `HOLDOUT` candidate and
forbids claiming `label_free` whenever acquired FEM targets supervise training):

```text
formamech active select \
  --plan examples/advanced_workflows/active_plan.json \
  --pool examples/advanced_workflows/active_train_pool.json \
  --output .formamech-runs/selected-batch.json
```

Programmatic multi-round orchestration with `FEMCostLedger` and
`multifidelity_energy_loss` is exposed via `formamech.active.run_active_fem_campaign`.

## P4 — CAD-level numerical trust report & live DWR adjoints

Attach a versioned `CADTrustReport` separating geometry, discretization,
discrete-surrogate, and statistical calibration status to any bundle prediction.
In `--mode certified` or `--mode exact`, live dual-weighted residual (DWR)
adjoints (`evaluate_cad_trust`) are evaluated automatically on the bundle's FEM
linearization:

```text
formamech predict bundles/notched-v1-cp-freeze \
  --request bundles/requests/notched-in-domain.json \
  --mode certified \
  --trust-report \
  --output .formamech-runs/notched-certified-trust.json
```

Pass `--trust-sidecar <path>` to bind persisted geometry/discretization
convergence reports; without qualified convergence and calibration evidence,
overall status fails closed to `DIAGNOSTIC_ONLY` (or `OUT_OF_ENVELOPE`).

## P5 — FEM-guarded differentiable design optimization

Run trust-region design optimization directly against any verified FormaMech
bundle and its FEM recipe — surrogate explores inside the executable envelope,
periodic FEM finite differences check gradient sign consistency, and the final
design is always independently verified by converged P2 FEM:

```text
formamech optimize bundles/notched-v1-cp-freeze \
  --problem examples/advanced_workflows/notched_design_problem.json \
  --output .formamech-runs/notched-opt-report.json
```

## P6 — Stateful finite-strain viscoelasticity & guarded rollout

Run a hash-bound trajectory rollout with thermodynamic admissibility checks and
tamper-checked `safetensors` checkpoints (`--checkpoint-out` / `--resume`):

```text
formamech stateful rollout \
  --artifact .formamech-runs/visco-artifact \
  --load-path examples/advanced_workflows/viscoelastic_load_path.json \
  --checkpoint-out .formamech-runs/visco-ckpt \
  --output .formamech-runs/visco-rollout.json
```

## Three-Tier Verification Funnel, Trust Receipts & Pluggable Backends

Every `predict` call can emit a canonical RFC 8785 Trust Receipt
(`formamech.trust-receipt-v1`) separating orthogonal `VerificationTier` from
release `ClaimLevel`, while enabling Tier 0 zero-FEM admissibility checks,
Tier 1 per-CAD conformal calibration, Tier 1.5 test-time physics LoRA, and
Tier 2 spectrally safe warm-start FEM across any registered `SolverBackend`
(`scikit-fem` or `torch-fem`):

```text
formamech calibrate bundles/notched-v1-cp-freeze \
  --scores cal-scores.json --alpha 0.05 \
  --output .formamech-runs/notched-cal.json

formamech predict bundles/notched-v1-cp-freeze \
  --request bundles/requests/notched-in-domain.json \
  --mode certified \
  --backend torch-fem \
  --tier0 \
  --cad-calibration .formamech-runs/notched-cal.json \
  --spectral-repair \
  --escalate \
  --receipt \
  --output .formamech-runs/verified-with-receipt.json
```

For portable user-owned CAD bundles, `--mode certified` and `--mode exact`
construct the discrete FEM problem directly from the bundle's embedded
`PortableProblem` specification without requiring an external recipe file.

## Verification & Trust Inspector UI, MCP Server & ONNX / FMI 3.0 Export

- **Interactive Inspector (`formamech[ui]`)**: launch the Streamlit/Plotly field,
  admissibility, FEM-diff, and downloadable dossier inspector:

```text
formamech ui --legacy --bundle bundles/notched-v1-cp-freeze --port 8501
```

- **MCP Server (`formamech mcp`)**: run the workspace-sandboxed JSON-RPC 2.0
  Model Context Protocol server exposing `inspect_bundle`, `inspect_cad_project`,
  `predict_verified`, `run_design_optimization`, and `verify_receipt`.
  `predict_verified` returns the verdict with its `reason_codes`, the claim level of this
  answer (`NOT_VERIFIED` on any refusal), the limitation text and `out_of_envelope` (each
  input outside the bundle's range, with the range), so an agent can say why it got no number:

```text
formamech mcp list-tools --workspace .
formamech mcp serve --workspace . --max-dofs 100000
```

- **ONNX & FMI 3.0 Co-Simulation FMU Export (`formamech export`)**:

```text
formamech export fmu bundles/notched-v1-cp-freeze --output .formamech-runs/notched.fmu
formamech export onnx bundles/notched-v1-cp-freeze --output .formamech-runs/notched.onnx
```

- **FMU from a trained 3D parametric surrogate**: `export fmu` also accepts a
  `formamech.parametric-3d-bundle-v1` directory (what `surrogate.train_parametric_3d`
  and `formamech cad parametric-3d train` write). The 3D FMU *embeds* the bundle, so
  the single `.fmu` file is self-contained, and it carries the claim the bundle has
  earned. A bundle is saved as `NOT_VERIFIED`; the claim comes from qualification
  against unseen designs (one exact FEM solve each) plus out-of-range refusal probes,
  stored as `qualification.json` beside the bundle and bound to it by content hash.

```text
formamech cad parametric-3d qualify runs/p3d --count 3          # writes runs/p3d/qualification.json
formamech export fmu runs/p3d --output runs/p3d.fmu --require-qualified
```

  The same steps are the harness capabilities `surrogate.qualify_parametric_3d`,
  `surrogate.inspect_bundle` and `export.fmu` (so MCP clients and the React Workbench
  use them too). The FMU inputs are the design parameters, bounded by the training
  envelope; each step runs the zero-FEM `fast` path and returns `in_envelope`,
  `admissible`, maximum displacement, peak von Mises stress, compliance, volume and
  minimum `det F`. A design outside the envelope is refused: the numbers read zero
  and both flags are false. The claim is numerical agreement with the discrete FEM
  model on unseen designs, never experimental validation, and the FMU runs through
  Python with FormaMech installed (it is not a native binary FMU).

- **Does the 3D surrogate still agree with FEM on a different mesh?** Qualification
  compares the surrogate with FEM on one mesh, the bundle's own. The mesh check
  remeshes held-out designs from CAD at several sizes (independent remeshes, not
  nested), solves each exactly with `TET10`, and evaluates the surrogate on the same
  mesh, all compared at shared probe points inside every mesh.

```text
formamech cad parametric-3d discretization runs/p3d --count 2 --mesh-scales 0.7 1.0 1.5
```

  It writes `discretization_check.json` beside the bundle (bound to it by content
  hash; `surrogate.inspect_bundle`, the FMU manifest and the Workbench Surrogate page
  read it), and is also the harness capability `surrogate.check_discretization_3d`.
  It reports the surrogate's error against FEM on the same mesh, how far the
  surrogate moves between meshes, and how far the FEM reference itself moves, so a
  surrogate problem can be told from an unconverged reference. The verdict
  (`MESH_STABLE`, `MESH_SENSITIVE`, `REFERENCE_NOT_CONVERGED` or `INCOMPLETE`) is
  judged against limits you declare. The reference solves use the project's reference
  solver (`--reference-solver`, the `reference_solver` argument, or the project's
  choice), and the report names it. It costs one FEM solve per design per mesh size
  and never changes the qualification claim. The claim is agreement across the tested
  mesh sizes only: it is not a continuum error bound, remeshing a curved part also
  changes how well its edges approximate the curve, and it is not experimental
  validation. FormaBench reports the same evidence as an optional, informational
  axis (`DiscretizationEvidence`).

- **Where is the 3D surrogate wrong?** Qualification checks a few random held-out
  designs. The red team looks for the worst ones instead: it screens the whole
  envelope with the surrogate alone (no FEM), then spends a fixed budget of exact FEM
  solves where the surrogate is most likely wrong (the design farthest from the
  training set first, then a spread over the envelope, then a small Gaussian-process
  search on the error), and refines around near misses.

```text
formamech cad parametric-3d red-team runs/p3d --fem-budget 12 --max-field-error 0.25
formamech cad parametric-3d red-team runs/p3d --propose '[{"lx": 16, "ly": 10, "hole_radius": 3.4}]'
```

  A design where the surrogate misses exact FEM beyond tolerance (displacement field,
  peak von Mises stress or maximum displacement) is a counterexample, with a SHA-256
  receipt. Each one fences a box around itself (±10% of each range by default); later
  probes go elsewhere, and a prediction inside a fence reads `NOT_VERIFIED` whatever
  the qualification earned: in `surrogate.predict_parametric_3d`
  (`earned_claim_level`, `red_team_fence`), in an exported FMU (which embeds the
  report and checks its hash) and in the Workbench. Designs you suspect, or that an
  agent proposes, are checked first against the same budget. The report is written as
  `red_team.json` beside the bundle, bound to it by hash, and the capability is
  `surrogate.red_team_3d`. The whole budget must fit before the first solve, and its dry
  run says so (`estimated_fem_solves` equals `fem_budget`), but only the solves that run
  are charged. Through the harness (MCP, `formamech agent invoke`, the Workbench) a
  search returns before the per-call time limit (85 % of `max_call_wall_time_s`, 120 s
  by default): when the next exact solve would not fit, it stops as `INCOMPLETE` with
  `summary.stopped_at_time_limit` and the time per solve. Run it again on the same
  bundle to continue: the earlier probes are kept in the report (marked `carried`),
  are not solved again and steer the new search. The MCP `verify_receipt` tool checks a
  `red_team.json` (its report hash, every counterexample receipt and its fence), and the
  MCP `inspect_bundle` tool reads parametric 3D bundles like
  `surrogate.inspect_bundle`. To close the loop, retrain like for
  like with the counterexamples added: pass the search's `retrain_arguments`
  (`base_bundle_dir` and `extra_designs`) to `surrogate.train_parametric_3d` with a new
  `output_dir`, or press **Retrain with the counterexamples** on the Surrogate page. The
  retrain repeats the base bundle's material, mesh, load, network, precision, sampled
  designs and training settings, keeps the designs it was already given, and records
  `retrained_from` in its manifest; a FEM-supervised retrain costs one solve per
  training design, which its dry run and the Workbench show before it starts. Through
  the harness, its FEM anchors and epochs are charged as they run, and a retrain that
  would pass the per-call time limit stops with `TRAINING_STOPPED_AT_TIME_LIMIT`,
  keeping its anchors and an epoch checkpoint under
  `.formamech-agent/training-progress/` (bound to a hash of the run). Calling it again
  with the same arguments (or **Continue training** in the Workbench) solves no anchor
  twice and gives the same bundle as an uninterrupted run. Then
  qualify and search the new bundle: its search first re-checks the base bundle's
  counterexamples (did retraining fix them?), then spends up to a third of its budget
  on designs the base refused and the new bundle answers, because retraining can widen
  the out-of-distribution limit, and reports both under `summary.lineage`. The
  verdict is `COUNTEREXAMPLES_FOUND`, `NONE_FOUND` (only when every budgeted solve
  was compared) or `INCOMPLETE`; the command exits with 0 only for `NONE_FOUND`.
  Searching the same bundle again keeps the earlier counterexamples and fences: only
  retraining lifts a fence. The file is read fail closed: one that fails its hash
  checks makes every prediction of the bundle `NOT_VERIFIED` and refuses a new search
  and the FMU export until it is restored or removed on purpose. A search that finds nothing raises no claim: it is
  evidence about the designs it tried, not a proof, and none of this is experimental
  validation. The MCP prompt `red-team-surrogate` walks an agent through the same
  loop, and [`examples/claude_red_team`](https://github.com/BBahtiri/formamech/tree/main/examples/claude_red_team)
  runs it with Claude through the MCP server.

- **When is a checked answer not enough?** A `certified` prediction of a parametric
  3D bundle carries its own error estimates: one linearised FEM step at the
  surrogate's field (`K du = -r`) gives the displacement field's change, and one
  adjoint per quantity (`K^T z = dQ/du`, `dQ ~ -z^T r`) gives compliance, strain
  energy (with its exact second-order term `du^T K du / 2`, since its Hessian is the
  tangent) and the smoothed peak von Mises stress. When any of them exceeds the
  tolerance, when the state is folded or the tangent indefinite, or when the design
  lies inside a red-team fence, the answer falls back to a warm-started exact FEM
  solve (`escalated`, `escalation_reason`, receipt tier `DISCRETE_FEM_VERIFIED`).
  The tolerance is `error_tolerance` when given, else the tightest tolerance of the
  bundle's red team, else 25 %, the default qualification and the red team use
  (`error_tolerance`, `error_tolerance_source`). `escalate: false` serves the
  surrogate answer anyway; its receipt is then not `DWR_BOUNDED`. A fallback whose
  solve does not converge says so (`serving_path` `solve_failed`) and claims no bound.
  The estimates are linearised, so they are estimates of the surrogate's error, not
  bounds on it. The Workbench shows them against the tolerance under the result.

```text
formamech cad parametric-3d predict runs/p3d --cad-params p.json --mode certified --error-tolerance 0.1
```

- **How far can a fast answer be from FEM?** A `fast` prediction runs no FEM, so on
  its own it says nothing about its error. `surrogate.calibrate_bands_3d` solves
  fresh designs inside the envelope with exact FEM (19 by default, one solve each),
  compares the surrogate's answers and fits split-conformal bands at the coverage you
  ask (90 % by default): an interval for the peak von Mises stress (Gauss points and
  nodes), the largest displacement and the compliance, a one-sided conservative peak,
  and one half-width for the whole von Mises field and one for the whole
  displacement field, as a fraction of the predicted peak, so every node of the part
  is covered at once. Designs the surrogate refuses are skipped and replaced, since it
  never serves them. The bands are written as `error_bands.json` beside the bundle,
  bound to it by content hash and to their own SHA-256; from then on every `fast` or
  checked answer of `surrogate.predict_parametric_3d` carries `error_bands`, and the
  Workbench shows them under the result (calibrate them under **Error bands** on the
  Surrogate page). A refused answer, an exact solve or a fallback to FEM carries none,
  because the bands describe the surrogate's error, and a file that fails its hash is
  ignored rather than trusted. At least `c / (1 - c)` designs are needed for coverage
  `c` (9 at 90 %, 19 at 95 %); fewer is refused with `BANDS_NOT_CALIBRATED`. The
  coverage is on average over designs drawn inside the envelope that the surrogate
  answers, against the reference solver named in the file. In the tests, bands
  calibrated on 19 designs at 90 % covered 18 of 19 fresh designs for both fields.
  This is numerical agreement with the FEM model, not experimental validation.

```text
formamech agent invoke surrogate.calibrate_bands_3d --workspace . --args-json '{"bundle_dir": "runs/p3d", "coverage": 0.9}'
```

## VVUQ Nonlinear Benchmark Suite (Levels 1–4)

Run the backend-agnostic ASME V&V 10 / NAFEMS nonlinear benchmark suite
(Level 1 MMS, Level 2 Cook's Membrane, Level 3a HGO arterial strip, Level 3b
non-conservative follower pressure cantilever, Level 3c axisymmetric pressurized
thick-walled cylinder, and Level 4 3D `TET10` / OOD conformal shift contracts):

```text
python -m campaigns.vvuq_suite
```

## Diagnostic CPU pilot harness

Run the reproducible CPU-sized pilot benchmark across all six features (writes
strictly to gitignored `.formamech-runs/pilots/`):

```text
python scripts/run_cpu_pilots.py
```

## Specialized workflows (M1–M5)

For full step-by-step walkthroughs, verified benchmark plots, CLI recipes, and
Python API examples of FormaMech's specialized engineering workflows, see:

- [Continuous model qualification & deployment gates](qualification.md)
- [Workbench and the classic 2D interface (`formamech ui`)](workbench.md)
- [Small-strain J2 elastoplasticity](plasticity.md)
- [Parametric CAD & geometry-aware exploration](parametric_cad.md)
- [End-to-end 3D CAD, nonlinear FEM & 3D PI-GINOT](workflow_3d.md)
