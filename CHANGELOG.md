# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed (long red-team searches on slower machines)

- **A red-team search returns before the per-call time limit instead of being cut off with nothing.** One exact 3D solve can take 40 to 50 s on a laptop, so a `surrogate.red_team_3d` call with a budget of 12 passed the harness's 120 s limit, returned no result and was still charged all 12 solves. The search now stops when the next solve would not finish within 85 % of `max_call_wall_time_s` (the screen may use a third of that time), reports `INCOMPLETE` with `summary.stopped_at_time_limit` and the time per solve, and writes `red_team.json` with what it measured. Only the solves that ran are charged; the whole budget must still fit before the first one (`HarnessContext.require_fem_solves`). The Workbench result says when a search stopped and that running it again continues.
- **Searching again continues where the last search stopped.** The probes of the earlier report of the same bundle are kept (marked `carried`, with `summary.carried_probes`); their designs are not solved again and their errors steer the next search. Worst errors include them; the budget and the verdict count only the new solves.
- **The MCP `inspect_bundle` tool reads parametric 3D bundles.** It refused them with `BUNDLE_MANIFEST_INVALID` while `surrogate.inspect_bundle` accepted the same folder; both now use `inspect_bundle_dir`.
- **The MCP `verify_receipt` tool checks a red-team report.** Given `red_team.json`, it checks the report hash, every counterexample receipt and its fence (`check_red_team_report`) and returns `kind: "red_team_report"`.
- **The `red-team-surrogate` prompt names the right arguments** (`bundle_path` for `surrogate.inspect_bundle`, `bundle_dir` for `surrogate.red_team_3d`) and tells the agent to continue a search stopped at the time limit and to verify `red_team.json`.

### Fixed (the 3D energy certificate)

- **TET10 parts get the energy of the field the solver returned.** The Tier 1.25 bridge (`piginot.certify.hypercircle_3d_bridge`) read only the corner nodes of quadratic cells, so its interval could miss the solve entirely: a TET10 cantilever solved at 12.77 mJ was given [30.0, 60.7] mJ and still labelled certified. Strain and stress now come from the element's own shape functions at a degree-2 rule, and the energy sum is enclosed in ball arithmetic. The same cantilever now reads [12.77, 13.18] mJ, and the finest TET10 solve of it reaches 13.05 mJ.
- **"Certified" now needs a stress that is measured to be in equilibrium.** The bridge passed zero for the equilibrium and traction residuals without measuring them, so every 3D part check read `HYPERCIRCLE_CERTIFIED`. It now takes the loads and supports, measures the divergence in each cell, the traction jump between cells and the mismatch with the applied traction on every face, and passes them to the admissibility audit. The averaged stress it recovers is not in equilibrium (off by about 40 % of the peak stress on free faces in the examples, on TET4 and TET10 alike), so the part check, `verify_cad_physics` and the Precision Dial now report the energy interval as an estimate and the claim as `DISCRETE_FEM_VERIFIED`. The report has `tier1_25.static_admissibility`, a warning says why, and the Workbench row reads *estimate* instead of *certified*. `certify_3d_elasticity_cre` now requires `traction_bcs` (and takes `dirichlet_bcs`); `max_equilibrium_violation` and `max_neumann_violation` are gone because they are measured.

### Added (one project, many clients)

- **An agent's bushing designs show up in the Workbench.** Step 3 of the bushing page lists every hysteresis-to-part search of the project under *Design searches in this project*: who ran it (you, an agent over MCP with the client's name, or the CLI), what it asked for and its receipt. An agent's newest search opens by itself with its loops and verified candidates, and *Make it the project's part* adopts that exact search. The latest calibration, design and adopted part on the page, and the latest solve on Deliver, now come from whichever client ran them last. When an agent or the CLI finishes a call, the Workbench refreshes its project views. See [One project, many clients](docs/architecture_interoperability.md#5-one-project-many-clients).
- **Every successful result is kept.** The harness writes it to `.formamech-agent/results/<sha256>.json` and records that hash on the ledger entry. New Workbench API endpoints `GET /api/v1/runs` and `GET /api/v1/runs/{entry_sha256}` list runs from every client and return a result only while it still matches the ledger.
- **Ledger entries name their client** (`workbench`, `mcp` with the name and version from the MCP `initialize` request, or `cli`; `formamech agent invoke --client`). The Workbench ledger shows calls that did not come from it.
- **`design.bushing_for_hysteresis` keeps each search** in `bushing_design/runs/<receipt>.json` (its `design_path`), besides the latest copy in `design.json`. `design.adopt_bushing_design` takes an optional `design_receipt_sha256` and refuses a file that holds another search; the Workbench passes it, so adopting from an older search no longer takes a candidate of the newest one.

### Fixed (one project, many clients)

- **An MCP server on a Workbench project no longer breaks its ledger.** `formamech mcp serve --workspace <project>` started a second session in the same folder: it overwrote the session state (the last workspace, the last design) and appended entries that restarted the hash chain, so the next Workbench job refused to resume a "tampered" ledger. The server now joins the project's session (`FormaMechAgentHarness.open_project`), and every call holds a cross-process session lock and continues the chain from the ledger's last entry. A call that cannot get the lock is refused with `SESSION_BUSY` without being recorded. A budget grant (`grant_headroom`, the Workbench's start, `--extend-budget`) takes the same lock, and a running MCP server picks it up at its next call.

### Fixed (3D runtime export on PyTorch 2.16)

- **The 3D runtime export works again on PyTorch 2.16**, which removed `torch.jit.trace`. When ONNX is not requested or `onnx`/`onnxruntime` are not installed, `export_surface_3d_runtime` now writes a `torch.export` program (`.pt2`, `format_kind: "torch_export"`, load with `torch.export.load(path).module()`) instead of TorchScript. It keeps a dynamic batch dimension and the same parity check. The report and its document gain `fallback_reason`, which says why ONNX was not written (not requested, wrong suffix, or the missing module), so a missing ONNX runtime is no longer silent.

### Fixed (what the red-team showcase showed)

- **Dry runs give the real FEM cost.** A dry run of `surrogate.red_team_3d` reported 0 FEM solves although the search reserves its whole `fem_budget`, and a FEM-supervised `surrogate.train_parametric_3d` reported 0 although it spent one solve per training design (24 in the showcase). Capabilities whose cost depends on their arguments now estimate it from them (`estimated_fem_solves`, with `estimate_basis: "arguments"`): the red team, qualification, the discretization check, training and certified or exact predictions. `discover.describe` says which ones do (`fem_solves_depend_on_arguments`).
- **Retrain like for like.** `surrogate.train_parametric_3d` takes `base_bundle_dir`: the retrain repeats that bundle's material (an embedded neural material too), mesh, load, network, precision, sampled designs and training mode, epochs and seed, keeps the designs it was already given, and refuses arguments that would make it differ. Before, the harness defaults trained a different surrogate (label free, float32, 10 epochs) than the one being fixed. Bundles now record their training settings (`training`) and where they were retrained from (`retrained_from`); neither enters the bundle hash. `surrogate.red_team_3d` returns `retrain_arguments`, the MCP prompt `red-team-surrogate` uses them, and the Workbench retrain button sends them and shows the FEM solves it will spend.
- **A retrained surrogate is checked where its base failed.** Its red-team search re-checks the base bundle's counterexamples first, then spends up to a third of its budget on designs the base refused and the retrained bundle answers (retraining had widened the out-of-distribution limit from 1.25 to 1.71 in the showcase), and reports both, with the limit change, under `summary.lineage` and on the Surrogate page.
- **Qualification is the same everywhere and says what it gates.** `formamech cad parametric-3d qualify` defaulted to a 35 % mean displacement error where the harness and the Workbench use 25 %; it now uses 25 %. The Gauss-point peak von Mises stress error, always measured, is shown in `surrogate.inspect_bundle` and on the Verification card with whether it decided the pass; `max_peak_stress_rel_error` (CLI `--max-peak-stress-error`, Workbench *Worst peak-stress error*) gates it too.
- **A refused prediction claims nothing.** `surrogate.predict_parametric_3d` returned the bundle's earned claim, and the Surrogate page showed "claim: holdout verified", on a prediction it had refused as out of distribution. Both now say `NOT_VERIFIED`.
- **One peak stress, named.** The prediction card showed the nodal peak von Mises stress while the red team compares the Gauss-point peak, so one design showed two numbers (0.7648 and 0.784 MPa). The card now shows both, labelled, Gauss points first; the red-team card names the Gauss-point peak.
- **A spent session no longer locks the Workbench.** The Workbench resumed an MCP agent's spent session and ignored its own `--max-fem-solves`, so even a fast surrogate prediction was refused. On start it now grants its budget on top of what the session spent when fewer solves are left (written to the ledger, never lowering a limit); `formamech agent invoke --extend-budget` does the same on request. Surrogate calls that need no FEM solve stay open when the budget is spent, and the refusal hint says how to get more.

### Added (requirement contracts)

- **State what the part must achieve, and close the task only when receipts prove it.** New capabilities `cad.set_requirement_contract_3d`, `certify.evaluate_contract_3d` and `certify.close_contract_3d` (module `piginot.certify.requirement_contract`). A contract holds windows on stiffness along the load, largest displacement, peak von Mises stress, safety factor or mass, each with the evidence that must prove it: exact FEM, exact FEM including the held-out loads, or the whole Tier 1.25 certified interval (stiffness only). Satisfaction is a pure function of the contract, the current brief and the saved part check, whose receipt is recomputed first. A certified interval that straddles a limit is `UNPROVEN`, not met. The interval counts only when the certificate's admissibility audit passed and it contains the solve's own strain energy; otherwise the window is unproven, with the measured equilibrium mismatch when the report has it, and the next step is to ask for FEM evidence. Closing refuses with `CONTRACT_NOT_SATISFIED`, naming what is missing and what to call next; when satisfied it writes a hashed `contract_closure.json`. The contract is bound to the load case (supports, loads, material, safety factor target), not the shape, so a redesign keeps it and a lighter load reopens it. Replacing a contract needs a reason and records the one it supersedes. A contract cannot request experimental validation. A harness session that set a contract cannot complete while it is open. `certify.check_part_3d` returns the contract status after a check. See [Requirement contracts](docs/requirement-contracts.md).
- **Requirements from words.** `cad.propose_brief_from_text` also returns `proposed_contract`, read from phrases such as "stiffness 180-220 N/mm", "deflect at most 0.5 mm" or "weigh under 150 g" (module `piginot.identify.requirement_text`); their words are blanked before the load case is read, so a stiffness is not taken for a line load.
- **Workbench.** The Geometry page has a *What must the part achieve?* card under the brief (windows with units, evidence, a reason when replacing). The Certify page has a *Requirements* section: each window against its evidence on a new `WindowBar` kit component, the status and next step, and *Close the task*. Saving a brief read from words also saves its requirements. The project scan lists contracts, and Home points to Certify when a checked part's contract is still open.
- **MCP.** New prompt `requirements-to-closed-task`.

### Added (bring your own robot)

- **Run FormaMech's controllers on your own robot.** Five new capabilities on the Robotics page (**Controllers → Your robot**), the CLI, MCP and the SDK. `robotics.import_robot` reads a URDF or MJCF file (or the built-in six-joint `demo_arm_6dof`) into a hashed project artefact, `robots/<name>.robot.json`; what cannot be modelled faithfully (floating bases, ball joints, includes, entity declarations) is refused with the reason, and what is left out (mimic joints, transmissions, tendons, joint friction) is listed. `robotics.robot_pose` reports the tool pose, joint limits, distance from a singular pose, gravity holding torques against the effort limits and the heaviest payload the arm can hold at that pose. `robotics.mount_part_on_robot` fixes the Geometry page's meshed part to a link with its exact mass, centre of mass and inertia at a stated density, so payload checks and controllers carry it. `control.robot_reach_clik` steers the tool to a target with the CLIK controller and adaptive conformal barrier filter of the tendon arm, inside the joint limits. `control.robot_mpc_track` drives the robot with torque MPC behind the rollout safety filter under an uncertain payload and returns the unfiltered run alongside: on the demo arm with an unexpected 4 kg payload the arm sags 86 mm into a table without the filter and stays above it with the filter. See [Bring your own robot](docs/bring-your-own-robot.md).
- **Rigid-body dynamics in PyTorch** (`piginot.robotics.rigid_body`): forward kinematics, point Jacobians, RNEA, CRBA and Cholesky forward dynamics in spatial algebra, batched in float64, with a payload point mass and a semi-implicit Euler step that integrates joint damping implicitly. Tested against a pendulum, the Lagrangian by autograd, energy conservation and finite differences, and against Pinocchio and MuJoCo where they are installed (about 1e-14); neither is a dependency.
- The Workbench accepts `.urdf` and `.xml` uploads, and the project file picker offers them for `robot_path`.

### Fixed (what an agent is told)

- **A refused surrogate prediction says why, and claims nothing.** Over MCP (`predict_verified`) and the harness (`surrogate.predict_verified`) a prediction now returns its `reason_codes`, its own `claim_level` (`NOT_VERIFIED` on any refusal), the bundle's limitation text, and `out_of_envelope`: each input outside the bundle's declared range, with that range. Before, a refusal came back with an empty reason, and its trust receipt still carried the bundle's claim level (for example `HOLDOUT_VERIFIED`); the receipt of a refused request now says `NOT_VERIFIED`. `piginot.bundle.inputs_outside_envelope` gives the same list from Python.
- **The bushing batch check works from the bundled data.** `validate.calibrate_bushing_twin` with `split: "specimen"` calibrates on the named specimen and checks its siblings in the same direction; before, the bundled table only ever loaded one specimen, so the split failed. It reports no split-conformal bound for this split (refits inside one specimen cannot bound the spread between specimens), and the Workbench chart draws one curve per specimen and says which specimen was calibrated and which were checked. A `csv_path` file that does not contain the named specimen is refused instead of calibrating on another one.

### Added (a bushing for a target hysteresis)

- **From the behaviour to the part.** New capability `design.bushing_for_hysteresis` takes a target dynamic stiffness and loss factor at an amplitude and a few frequencies (typed in, or read off a calibrated twin: a bundled Paderborn bushing or the project's own) and a package (inner and outer radius, length, kidney voids, thinnest wall), and finds bushings that have it: Halton screening and refinement over the geometry with every shortlisted rubber compound made harder or softer within a scale range, verification of the best on the design mesh, and a check of the fast solver against a direct factorisation. Each candidate gets `PASS`, `NEAR_MISS` or `FAIL` with reasons, and the verified ones are ranked by rubber strain, rubber volume or closeness. In the example (a part that behaves like bush1 at 0.1 mm and 5, 20 and 60 Hz, with an outer radius of at most 21 mm instead of 23) the three verified parts all meet the targets; the best is within 0.4 % in stiffness and 8.2 % in loss factor. About 6 FEM solve units and 30 to 50 s.
- **Rubber compounds inferred from calibrated twins** (`piginot.elastomer.compound`): the complex shear modulus at the twin's nominal shear strain, with a complex shape factor fitted until a 3D complex-modulus FEM of the reference bushing reproduces the twin (residual about 1e-6). Kept per project in `materials/compounds/`, keyed by a hash of what they depend on.
- **`design.adopt_bushing_design`** makes a verified candidate the project's part: the bushing mesh, a Prony card checked against the targets (it says when a linear viscoelastic card carries the damping only approximately), the rubber body as STEP (with the `cad-gpl` extra), the steady temperature rise, and `materials/bushing_design.json`, which `export.bushing_material` exports and marks as a designed part.
- **Workbench.** The Elastomer bushing page has a step *Or the other way round: design a bushing for a target behaviour*: the target and package form with its cost, the characteristics and loops of the designed part against the target, the verified candidates with a *Make it the project's part* button and its card check, the part away from the design amplitude, and the scope.
- `ComplexRateSolver` in `piginot.fem.bushing_stiffness_3d` solves the complex bushing system by GMRES preconditioned with one real factorisation (agrees with the direct solve to about 1e-10), and the bushing mesh generator orients its elements vectorised (same mesh, about 10 times faster).
- Scope: a numerical design, claim level `numerical-design`; nothing about the designed part is measured. The bundled compounds rest on an assumed geometry, scaling a compound keeps its loss factor, the bulk modulus is assumed, and Mullins softening, friction and temperature are not part of the search. See [Bushing for a target hysteresis](docs/bushing-design-for-hysteresis.md).

### Added (elastomer bushing workflow)

- **Elastomer bushing, from geometry to a solver material, on one Workbench page.** A new **Elastomer bushing** page (rail group *Workflows*, linked from Geometry, Validate and Deliver) runs three new capabilities on the project's 3D workspace. `cad.generate_bushing_3d` meshes a parametric rubber-metal bushing (sleeve radii, length, optional kidney voids; TET10, sleeves tagged, outer sleeve fixed and inner sleeve driven by default), so every 3D analysis runs on it. `validate.calibrate_bushing_twin` fits a component twin (spring, Maxwell arms, slip elements, plus a bounded data correction used only inside the calibrated range) on part of a dynamic test matrix and reports dynamic stiffness and loss factor errors on the runs it did not see, split-conformal bounds with their held-out coverage, measured and predicted hysteresis loops, and an operating point; on the project bushing it derives a Prony card checked with 3D complex-modulus FEM and the steady temperature field (`latest_bushing_self_heating.npz`, shown in the 3D viewer). `export.bushing_material` writes native Abaqus keywords, the same law as a small-strain UMAT with a CalculiX snippet (compiled with gfortran and compared with FormaMech at a material point), and the twin as a force-element card.
- **Bundled Paderborn rubber-metal bushing table** (Schütte and Wohlleben 2025, doi:10.5281/zenodo.14851317, CC BY 4.0; attribution and changes in `piginot/datasets/data/PADERBORN_BUSHINGS_NOTICE.md` and `THIRD_PARTY_LICENSES.md`): first-harmonic stiffness and loss angle of all 2,352 dynamic runs and phase-averaged loops, not the raw signals. `scripts/fetch_paderborn_bushings.py` rebuilds it from the MD5-checked archives; `scripts/benchmark_paderborn_bushings.py` prints the held-out errors per specimen. On held-out amplitudes the twin's dynamic stiffness is within 5 % on every run of all 14 specimen and direction sets; the loss factor is within 10 % on every run in 8 of them. Specimen-to-specimen transfer and extrapolation to the quasi-static loops miss the targets, and the page shows them missing. Claim level: calibrated and held out, not a geometry-plus-coupon prediction and not blind; Mullins softening, housing friction and self-heating cannot be tested with this data. See [Elastomer bushing](docs/elastomer-bushing.md).
- `Workbench3DWorkspace.import_canonical_mesh` persists a mesh built in FormaMech (not read from STEP) with its face tags and seeded boundary conditions, like an imported part.

### Documentation (architecture)

- **Architecture at the top of the README.** A diagram of the whole system (Workbench, CLI, MCP server, Serving REST API and Python SDK, the Agent Harness and its ledger, the capability registry and the engine packages) and a second one of a typical job from geometry to an exported FMU, in light and dark versions that follow the reader's GitHub theme. Interactive, self-contained HTML versions link every box to the source lines it was traced from (`docs/assets/architecture/`), and the same diagrams open `docs/architecture.md`.

### Added (red team for 3D surrogates)

- **Try to break a trained 3D parametric surrogate.** New capability `surrogate.red_team_3d` (module `piginot.training.parametric_3d_red_team`, CLI `formamech cad parametric-3d red-team`) screens the bundle's envelope with the surrogate alone (Sobol points and, up to four parameters, the corners; the out-of-distribution check refuses what it does not know), then spends a fixed budget of exact FEM solves where disagreement is most likely: the design farthest from the training set, a spread over the envelope, then a small Gaussian-process search on the log error, and local refinement around near misses. Designs proposed by a person or an agent are checked first, and proposals outside the envelope are recorded, not solved. A design where the surrogate misses exact FEM beyond tolerance (displacement field, peak von Mises stress, maximum displacement; 25% each by default) is a counterexample with a SHA-256 receipt; it fences a box around itself (±10% of each range), and later probes go elsewhere. Same seed, same report hash. The report is written as `red_team.json` beside the bundle and bound to it by hash; `surrogate.inspect_bundle` reads it, and the reference solves use the project's reference solver. Searching the same bundle again keeps every earlier counterexample and fence and spends its budget outside them, so only retraining lifts a fence. The verdict is `NONE_FOUND` only when every budgeted solve was compared; a failed reference solve (`REFERENCE_FAILED`) or a solve with no finite error (`NOT_COMPARED`) makes the search `INCOMPLETE`, never passing. Designs found while refining near misses are solved only within the DOF count already checked.
- **The claim follows the fences.** Inside a fence a prediction reads `NOT_VERIFIED` whatever the qualification earned: `surrogate.predict_parametric_3d` returns `earned_claim_level` and `red_team_fence`, and an exported 3D FMU embeds `red_team.json`, checks its digest when it loads, and reports `NOT_VERIFIED` with the counterexample's id inside a fence. A search that finds nothing never raises a claim. Because removing or breaking the file could otherwise raise the claim back, it is read fail closed: it carries the hash of its own report, each counterexample the hash of its body and each fence the hash of its counterexample; a file that fails any check (`RED_TEAM_REPORT_INVALID`) makes every prediction of the bundle `NOT_VERIFIED`, refuses another search and refuses the FMU export until it is restored or removed on purpose. This catches corruption and hand edits; it is not a signature.
- **Retrain on the counterexamples.** `surrogate.train_parametric_3d` takes `extra_designs` (up to 16, checked against the envelope before any budget is spent) and records them in the bundle manifest (`extra_designs`, only when there are any), and the red team returns `retrain_designs` to pass to it. The harness suggests qualify and red team after training, and retrain after a red team.
- **Workbench.** The Surrogate page has a **Red team** card under the explorer: the cost before the run, the worst error of each FEM probe against its tolerance, the counterexamples with their receipts and a **Show** button that loads the design into the explorer in Exact mode, the fences, and **Retrain with the counterexamples** (the worst 16 when there are more, plus the designs the bundle was already given, the same number of sampled designs, never the session's active material, into a new folder that never overwrites a bundle). A `red_team.json` that cannot be read is shown as such, never as "not searched". The explorer and the prediction result warn inside a fence. Deliver shows the same card read-only next to the FMU export, and the release readiness list on Certify and Deliver has an optional red-team item.
- **Claude as the red teamer.** The MCP prompt `red-team-surrogate` walks an agent through reading the envelope, proposing suspect designs, searching, reporting and retraining. `examples/claude_red_team` runs it with Claude (Anthropic Python SDK, Messages API) through `formamech mcp serve` over stdio; the key comes from the environment, the server enforces the FEM budget, and the script asks before every retrain.
- Scope: numerical disagreement with discrete FEM on the surrogate's own mesh; fences are declared neighbourhoods, not proven failure regions; finding no counterexample in a few solves is not evidence that none exist; not experimental validation. See [Advanced workflows](docs/advanced-workflows.md).

### Added (loads from sensors, and a brief from words)

- **Sensor twin for instrumented parts.** New capability `identify.reconstruct_from_sensors_3d` reads strain gauges, DIC points or an optical fibre (CSV, or a `formamech.observation-v1` JSON) and finds the loads that explain them, with the full stress field and its spread. Every candidate explanation (support set, one or two loaded faces, a force of any direction or a pressure on each) is fitted to exact linear FEM responses of the part (one factorization, one back-substitution per unit load) with a broad prior, the stated noise and a 2% allowance for the error of the model itself, then scored on readings it did not see (five folds). Explanations the readings cannot pin down are no answer; among those that predict as well as the best, the simplest wins. The verdict is `IDENTIFIED`, `AMBIGUOUS` (with the peak stress of each explanation) or `REFUSED` with the reason: too few readings, a load the sensors cannot see, another explanation that fits as well, a misfit beyond the noise (the worst sensors are named) or a result past the allowable stress or small strain. Loads, peak stress and safety factor come with 90% bands; a field file adds the stress spread and how much the data fix it at each node. Only an identified result becomes the workspace's latest field, and it comes with a proposed design brief, so the certified check can run on the loads the part really saw. Clamped faces and candidate load faces default to the design brief.
- **`identify.simulate_sensor_readings_3d`** places gauges or displacement sensors on the free faces (away from edges, loaded faces and the clamp), each along the direction the briefed load strains it most, and writes noisy readings marked as simulated, so a layout can be tried before anything is bonded.
- **A brief from words.** New capability `cad.propose_brief_from_text` reads a load case such as "S355 bracket, bolted at the left end, 2 kN down at the free end, safety factor 2" against the part's faces into the arguments of `cad.set_design_brief_3d`, with the words behind every value, the assumptions and the questions; status `COMPLETE`, `NEEDS_CONFIRMATION` or `INSUFFICIENT`. Every number with a unit is used or listed as unused. Nothing is applied by reading. A short edit keeps the supports, loads and material it does not mention.
- **Workbench.** Validate has a tab **Sensor readings of a part** (upload readings or simulate them, reconstruct, see the verdict, the bands, each sensor and the fields in 3D, and use the loads as the brief). The brief editor on Geometry has **Describe the load case in words**, which underlines the words that became each value and saves the brief only when asked. MCP clients get the prompts `sensors-to-certified-field` and `statement-to-brief`.
- New package `piginot.identify`: the observation and identification-report contracts, sensor file readers (`piginot.identify.sensors`), the linear response library and sensor operator (`piginot.identify.response`), the sensor twin (`piginot.identify.sensor_twin`) and the statement reader (`piginot.identify.statement`). A 40-statement test set lives in `tests/identify/data/statements_v0.json`.
- **Pins and rollers.** A face of the design brief can be `supported`: it holds only the directions in `fixed` (for example `["y", "z"]`) and lets the part slide along the others. The brief editor has *Support it* with a tick box per direction (it starts with the direction the face looks along), the face shows teal, and the solver gets a Dirichlet condition on those directions only. The sensor twin takes the same supports (`supported_faces: ["face-0051:yz"]`, and `tag:yz` entries in `alternative_supports`) and refuses supports that leave the part free to move as a rigid body. Briefs without supported faces keep their hash. Candidate ranking refuses a brief with a supported face rather than clamp it on the other parts.
- **Calibration from a test under known loads.** New capability `identify.calibrate_sensor_twin_3d` compares readings taken under known loads (a proof-load or lab test with load cells; the brief's loads times `load_scale` by default, or loads and supports per test) with the model and measures one response scale and the model error left after it, overall and per sensor, by maximum likelihood with the sensor noise taken off. Where the test put the loads on one after another, it also learns how each load reaches each sensor (a factor per load and sensor, with its spread), and it sizes how much the whole response may change from one test to the next: measured when two or more tests share the supports (`test` per case), assumed as large as the model error otherwise, and said so. The sensor twin of that part then uses all of it instead of the assumed 2% (`use_calibration`, on by default): readings follow the learned response where every load of an explanation was learned, the bands carry what the test left open and the test-to-test change, and its report and the Workbench say what was measured and what was assumed. Validate → *Sensor readings of a part* can calibrate from one uploaded test.
- **"Up to" loads on faces the answer leaves out.** The sensor twin lists every candidate face its answer leaves unloaded with the most load the readings still allow there (90%), so a small load next to a large one is not reported as a hard zero.
- **A stricter "identified".** The simplest explanation is only `IDENTIFIED` when no other explanation that fits the readings, and is not rejected or cannot be checked with this few readings, moves a load or the peak stress by more than its band; otherwise the verdict is `AMBIGUOUS` and the report lists it under `plausible_alternatives`. The twin also refuses fewer than three readings from two sensors instead of failing.
- **Checked on a real structure: the SUM4Re beam** (`scripts/studies_3d/sum4re_sensor_twin_check.py`, CC-BY-4.0 data). Calibrated on test 1, blind on tests 2 and 3 (60 moments), load cells as the truth. With the supports and jacks in use stated, 45 moments are identified (1 with the wrong jacks), the jack loads are within 0.78 kN RMS of jacks pushing up to about 10 kN, and the 90% bands hold the true jack load 64 times in 72 (89%); before the learned influence and the test-to-test spread the same moments gave 30 identified, 0.93 kN and 26 in 44. Every number comes from test 1, but the method was designed while looking at tests 2 and 3, so this is not a clean blind result; with the method frozen, calibrating on test 2 or on test 3 instead gives bands that hold the truth 31 in 35 and 57 in 57 (the latter wide, with a 35% model error). With only the candidate jacks and supports given, 9 are identified with the right jacks (one with the wrong prop state, its load right) and the rest are ambiguous or refused. Before these changes the twin could only clamp faces and refused every moment of this beam; with pins alone it gave 13 confident wrong answers out of 180.
- Scope: numerical inference under a linear-elastic model, checked on synthetic twins, on one real beam and on statements written by the developers; `experimental_validation` stays false. See [Loads from sensors, and a brief from words](docs/identify-from-sensors-and-words.md).

### Changed (wording of claims)

- **No result is reported as passing a draft standard.** SAE ARP6983 / EUROCAE ED-324 is unpublished (EUROCAE WG-114 lists ED-324 as "Draft", target 31 Dec 2026). The README, docs, `CITATION.cff` and the Workbench showcase panel now report the coverage number of the conservative one-sided conformal bound instead of "draft ARP6983/ED-324 PASS / aligned". Stored schema keys (`as6983_*`, `arp6983_ed324_*`) and study summaries are unchanged, so existing receipts and hashes still verify.
- **The EU AI Act Annex IV export is called a documentation template.** The exported `eu_ai_act_annex_iv.md` gains a status line saying it is not a conformity assessment, certification or authority sign-off. Function and file names are unchanged.
- **Track IDs replace future version numbers.** Tables and headings that said `v0.5`, `v0.6` and `v0.7` (inside a 0.4.0 release) now say `V5`, `V6` and `V7`, matching the module IDs (`V5-1`, `V6-R1`, `V7-R6`). The README explains that track IDs are not package versions.
- **Algorithm provenance.** `THIRD_PARTY_LICENSES.md` states which published ideas `Surface3DEnergyOperator` adopts (Transolver, Transolver++, LinearNO, AB-UPT anchor tokens, LRQ-Solver) and records a code-similarity check against six public reference repositories and their licences: no shared code lines or comments, at most 1.4 % generic token overlap.
- `tests/security/test_standards_terminology.py` fails when a draft standard appears next to "PASS", "aligned", "compliant" or "certified", when the Annex IV export is called a compliance export or certification, or when the README labels a track with a future version.

### Added (cyclic self-heating and energy audit)

- **Cyclic self-heating of a viscoelastic part.** New capability `multiphysics.solve_cyclic_self_heating_3d` (module `piginot.fem.self_heating_3d`) drives a finite-strain generalized-Maxwell part through a cyclic displacement, releases each step's dissipation as heat at the Gauss points, solves transient conduction with convection, and hands the temperature back to the law. It reports the hysteresis loop, dissipation per cycle and per relaxation level, the temperature field, the adiabatic rise per cycle and the entropy production. The budget is charged one solve per load cycle. The Analysis page shows it as **Cyclic self-heating**, with the loop, the temperature history, the energy per cycle and both energy verdicts, and the temperature rise as a field on the part.
- **Energy-balance audit for stateful laws** (`piginot.stateful.energy_audit`, exported from `piginot.stateful`). An `EnergyLedger` records external work (trapezoid and implicit end-point), stored free energy and dissipation per step, and checks the second law, the closure of `W - dPsi - D` (first order in the step, flagged when the step is too coarse) and the non-negative net work of a closed cycle from the virgin state. It carries per-cycle sums and the dissipation of each internal-variable level. `audit_material_path` audits any `ConstitutiveModel` at one material point; `EnergyLedgerBuilder` takes any driver.
- **Temperature-dependent relaxation.** `GeneralizedMaxwellConfig` takes `activation_temperature_k` and `reference_temperature_k` (Arrhenius shift of every relaxation time). The default of zero leaves the law, its tangent and its configuration hash unchanged. `MaterialUpdate` gained the optional `dissipation_by_level`, filled by the Maxwell law for each branch.
- `solve_incremental_fem_3d_trajectory` takes `temperature_provider`, `step_observer` and `record_energy`. Without them the run, its document and its hashes are unchanged.
- The thermal side of the self-heating solver uses a lumped heat capacity and element-wise heat distribution, so the temperature stays within its bounds on coarse `TET4` and `TET10` meshes where the consistent matrix undershoots the ambient temperature.
- Scope: dissipation is the only heat source (no thermoelastic coupling, no thermal expansion); the coupling is lagged by one step; only the Maxwell law depends on temperature; cycles are resolved one by one (12 per call). Numerical verification only. See [Cyclic self-heating](docs/self-heating.md).

### Fixed

- **UMAT export in CalculiX: stress rotated twice.** A one-element test in CalculiX 2.23 gave the right stress without rotation and the wrong stress with a 30-degree rotation (`Sxx` and `Syy` swapped), although the run converged. CalculiX's nonlinear Abaqus adapter (`ABAQUSNL`) hands the routine the corotational Cauchy stress and rotates it back itself, while the export returned the spatial Cauchy stress (the Abaqus convention), so the rotation was applied twice. `export.umat` now has a `target`: `abaqus` (default, the file is unchanged byte for byte) and `calculix`, which returns `RᵀσR` and the tangent rotated the same way, with `R` from `DFGRD1`. The check of the `calculix` target also asks that the corotational stress does not change when the body is rotated. Run in CalculiX 2.21 built from source (C3D8 and C3D10, rotations of 0 to 90 degrees, and a rotated equilibrium run), see `scripts/verify_umat_calculix.py`; not yet run in 2.23 or in Abaqus. The documentation no longer says that one file serves both solvers.
- **Re-running a static stress solve no longer fails on a stiff part.** From the second run on, `fem.solve_3d_solid` warm-starts from the previous result, and that warm-started (SNAP) solve was held to `SnapSolverConfig`'s fixed `1e-9` residual instead of the request's own tolerance, which is scaled with the modulus (`2.1e-7` for steel). A steel part converged on the first run and then stopped with "did not converge" at a residual near `2e-9` on every later run. `TorchFemBackend3D.solve` now always applies the request's `solver_tolerance` to a SNAP config, so the same inputs converge every time, and the warm-started runs are faster than the first. A modulus given in the call (`youngs_modulus_mpa`) scales the tolerance the same way a brief material does.
- **A solve that did not converge saves no fields.** `fem.solve_3d_solid` and `certify.check_part_3d` used to write the zero placeholder arrays of a failed solve to `latest_fem_3d.npz`, where the results viewer, export and the next warm start read them as a result. Now nothing is written (`fields_npz` is `null`) and the last converged result stays in place with its own timestamp. A warm cache of all zeros left by an older failed run is ignored, and a warm-started solve that fails is repeated cold before it is reported, so a stale cache can make a solve faster but never decide whether it converges.
- **Legacy Streamlit job history:** the recorded-job picker keeps the job you chose when a background job finishes and its label changes. A rebuilt picker that briefly reports no choice no longer sends you back to the newest job. The two browser tests that watch job polling now wait for the page to finish its run before they look at it, which removes a flake on slow runners.

### Added (design brief and certified part check)

- **State a real engineering problem on your own 3D part.** The Geometry page shows the part with every face coloured by its role; click a face (or use the table) to clamp it or load it with a force in N or a pressure in MPa, pick a material preset or enter the numbers, set the allowable von Mises stress and the safety factor to reach, and save the brief. Yellow arrows show the direction of each load. New capabilities `cad.list_faces_3d` and `cad.set_design_brief_3d` write `design_brief_3d.json` and set the workspace face assignments, so `fem.solve_3d_solid` solves the same problem (with the brief's material when the call names none; the ledger records it as a resolved argument). A brief naming an unknown face is refused, and a brief written for another geometry, or whose faces were changed elsewhere, is reported as stale or out of date instead of being applied.
- **`certify.check_part_3d` and the Certify page card "Check your part".** Tier 0 admissibility before any solve, an exact nonlinear solve, the Tier 1.25 Prager-Synge certificate, and two held-out solves (load +10%, load direction turned 10 degrees) give PASS, NEAR_MISS, FAIL or REFUSED with the safety factor of each solve, the hotspot face and, when the part does not pass, the free faces whose movement changes the peak stress most, ranked, one extra solve each, skipped rather than faked when the budget is out. The report (`part_check.json`), a credibility passport that `governance.verify_credibility_passport` verifies as it is, and the stress field (also as `latest_fem_3d.npz`, so export and the surrogate capabilities use it without another solve) are written beside the workspace. The receipt is deterministic: the same part under the same brief gets the same receipt, recomputable with `part_check_receipt`. The Home page recommends checking a part once it has a brief; the Analysis page says which supports and loads it solves. The scope statement says what the verdict does not: the energy certificate does not bound the peak stress, and the claim stays experimentally `UNVALIDATED`. See [Design brief and certified part check](docs/design-brief-and-part-check.md).
- The project scan lists `briefs` and `part_checks`. `Workbench3DWorkspace.boundary_conditions()` is the one place the persisted face assignments become solver boundary conditions, and face groups of new previews carry `kind` and `normal_mm`. `fem.solve_3d_solid` scales the Newton residual tolerance with the modulus when it uses a brief material (a 210 GPa steel stalled just above `1e-9` at the default).
- The material law of the MCP oracle `verify_cad_physics` and of the part check is defined once (`neo_hookean_material_spec`).

### Added (candidate ranking against the design brief)

- **Compare candidate parts against one brief and rank them.** `design.rank_candidates_3d` checks the current part, variants drawn from the three built-in parametric families and STEP files of the project against the design brief, each by the same certified check as `certify.check_part_3d`, and ranks PASS before NEAR_MISS before FAIL, then by `lightest` (default), `safety_factor` or `sf_per_volume`. A row reports the safety factor, the lowest held-out safety factor, the peak stress, the mass, the safety factor per cm3, the face count, the share of planar, cylindrical and conical faces, and the receipt of its own check. The Design page has a table for it ("Compare candidates against your brief") with the cost shown before the run, the reason behind every row, a CSV download and earlier rankings from the project.
- **Faces are matched by position, never guessed.** The brief becomes selectors, the side of the bounding box each briefed face lies on. A force keeps its total whatever the loaded area; a pressure follows each face's outward normal. A candidate with no face on a needed side is `UNMATCHED` and not solved, and a brief with a face on a cylinder or a slanted face (or a side only partly covered) is refused before any solve, naming the face.
- **It reports what the run found and what it cost.** The summary gives the passing parts and the exact solves per passing part, the number a cheaper screening step has to beat. The run ends gracefully, with the rest listed as `SKIPPED`, when the solve budget or the per-call time limit is reached; a budget that cannot pay for the first candidate refuses the call. `ranking.json` carries a deterministic receipt (`ranking_receipt`), and warnings say when the held-out loads were not run, when peaks sit on a clamped or loaded face, and that safety factors compare only at the same mesh size.
- **`design.adopt_candidate_3d` takes a ranked candidate into its own workspace with the brief applied** (button "Use this part"), so Analysis, Certify and export work on it; `certify.check_part_3d` there reproduces the ranked safety factor. It refuses a ranking whose receipt no longer matches and a candidate that was not checked.
- The project scan lists `rankings`. The variants a ranking writes under `candidates_3d/steps/` are not listed as project geometry and never make results look stale. `face_outward_normals(mesh)` is the one mesh-level helper for outward face normals. MCP agents reach both capabilities through `invoke_capability`.

### Added (reference solver)

- **Choose the solver a claim is stated against.** The Validate page has a Reference solver card: the built-in FEM (the default) or CalculiX when `ccx` is installed. Solvers that cannot be used are listed with the reason instead of being hidden (not installed, with what to do; or no adapter that could be trusted yet). New capabilities `validate.list_reference_solvers` and `validate.select_reference_solver`, a read-only `GET /api/v1/reference-solvers`, `--reference-solver` on `formamech cad parametric-3d qualify` and `predict`, and the solvers in `formamech doctor` and the Preflight report. `surrogate.qualify_parametric_3d` and exact `surrogate.predict_parametric_3d` take `reference_solver`, defaulting to the project's choice. The executable always comes from the machine (`PATH` or `FORMAMECH_CCX`), never from a request.
- The qualification report, the exact-prediction report and its trust receipt record the solver, its version, whether it is independent of the solver that shaped the surrogate, and that it was not warm-started. The Surrogate page shows "Checked against CalculiX 2.21" beside the claim, and the ledger records the resolved solver of each call (`resolved_arguments`), shown on Certify's audit trail. Reports written before this say they predate it.
- `FemResult3D.reference_solver` (optional, absent for the in-house solvers, so their result hashes do not change) and the `Solver3D` protocol the 3D engine drives.

### Fixed (reference solver)

- **The CalculiX oracle rejected every nonlinear run on the real program.** It treated the words `no convergence` and `divergence` in `ccx` output as failure, but `ccx` prints `no convergence` after every Newton iteration that is not the last and `divergence; the increment size is decreased` when it cuts back and carries on, so any run that needed more than one iteration was reported as failed. It was only ever tested against a stand-in that never prints them. A failure is now an `*ERROR` line (or a non-zero exit), and whether the step reached its end is read from the `.sta` file. Against `ccx` 2.21 the displacement agrees with the built-in solver to about 1.3 % on a neo-Hookean brick.
- The CalculiX result now carries the work of the surface loads (it was always 0, so a compliance read from it was wrong) and the real Newton iteration count from the status file.
- An exact solve by a solver that reports no Gauss-point stress no longer fills the stress hotspot with the surrogate's own value, which would have shown a perfect, false, 0 % stress error in a qualification.

### Added (Workbench v2, in progress)

- **React Workbench foundation** (`frontend/workbench`, served by the new `formamech workbench` command, optional `[workbench]` extra): Linear-based design tokens (dark default, light variant), UI kit, project-centred navigation, command palette (Ctrl/Cmd+K), jobs, preflight page, and a schema-driven form for every harness capability with cost chips and the epistemic scope on each result.
- **Workbench API** (`src/piginot/workbench_api`, FastAPI): capability catalogue and invocation over the same harness as the CLI and MCP server, serial background jobs with live log streaming and cancel, project scan that opens existing 2D/3D workspaces without migration, size-capped uploads, confined artifact downloads, ledger read and verify, and a dependency preflight. Loopback binding, per-session token, Host-header allow-list.
- `tests/workbench_api/test_pages_coverage.py` fails when a registered capability has no Workbench page.
- **Geometry page:** sample gallery (block, L bracket, mounting lug, 2D bracket), STEP/STP upload, and a lazy-loaded three.js viewer reading the mesh preview. Generation runs as a background job so the page never blocks.
- **Analysis page:** pick the physics (structural or multiphysics, with plain names), run it as a job, and see the nodal fields (von Mises, displacement) on the part with a colour legend, wireframe and exaggerated deformation. Results older than the geometry are flagged as stale.
- **Revision reuse gate:** live log-log cost curves (solve with FEM, retrain, LoRA adapt) over expected queries, break-even points, and timings pre-filled from this project's own ledger (marked measured or default). "Record this decision" invokes `governance.decide_reuse`, so the chart and the ledger entry come from the same function.
- Jobs refresh every dependent view on completion; the top bar shows running jobs, stale results and the suggested next step. New API routes: `GET /api/v1/project/measurements`, `GET /api/v1/project/fields`, `POST /api/v1/reuse/curves`.
- **Material page:** shows the active material and its admission state, and runs `identify.amortized_material` from a form. The result shows the admissibility checks (stress-free, frame-indifferent, finite), the uniaxial stress-stretch curve and the UNVALIDATED claim level, with the epistemic note.
- **Surrogate page:** a parametric explorer for trained bundles. Sliders are built from the bundle's own parameter ranges, with Fast, Certified and Exact modes and a trust banner that matches the serving path (surrogate only, checked against FEM, exact, or refused with a distance-to-training gauge). Training runs as a job from the same page. The session's FEM and epoch budgets are visible.
- **Design page:** pick a goal (lighten a part, reshape a part, create an exact CAD part), run it as a job, and see the outcome. Topology results are drawn in 3D with density colours and a convergence curve and say plainly when the FEM certificate was refused (for example "drops loaded boundary DOFs") with what to change; shape results toggle between the initial and optimised shape with a no-inverted-elements check; synthesized STEP parts can be downloaded or meshed straight into the Analysis page. Earlier designs in the project can be reopened.
- **Certify page:** a release-readiness checklist built from the project itself (part, current analysis, audit trail, engineer sign-off), a browsable audit ledger with a live hash-chain check and filters, and a sign-off form. The sign-off is bound to the SHA-256 of the chosen file (computed by the server, never typed), and an approval requires the reviewer's independent hand calculation, exactly as `governance.record_hitl_signoff` demands. Trust receipts on predictions can be verified or downloaded in one click; an edited receipt fails with the reason.
- **Deliver page:** the same readiness check before hand-off, ParaView (.vtu) and glTF (.glb) export of the 3D result with downloads, and FMU export of a trained surrogate (see the verification entry below).
- New API routes: `GET /api/v1/project/sha256`; `GET /api/v1/ledger` gained `tail=true` for the newest entries.
- **Path fields everywhere:** every `*_path` field in a capability form now suggests files already in the project and offers an upload (new `GET /api/v1/project/files`; `.safetensors` uploads are accepted; pickle-based `.pt` and `.pth` files are not).
- **Verified 3D surrogates and FMU export.** The 3D parametric bundle format (`formamech.parametric-3d-bundle-v1`) already existed, hash-verified and with an out-of-range guard; what was missing was a way to earn and carry a claim for it. New harness capability `surrogate.qualify_parametric_3d` (one exact FEM solve per unseen design, plus refusal probes; also `formamech cad parametric-3d qualify`) writes `qualification.json` beside the bundle, bound to it by content hash, so a bundle that still says `NOT_VERIFIED` at training time can show the claim it earned. `surrogate.inspect_bundle` and `export.fmu` (and `formamech export fmu`, with `--require-qualified`) now accept 3D bundle directories. The new `piginot.export.fmu_export_3d` writes an FMI 3.0 Co-Simulation FMU that embeds the bundle and its qualification, takes the design parameters as bounded inputs, and refuses designs outside the training envelope. Its scope stays numerical agreement with the discrete FEM model, never experimental validation, and it runs through Python with FormaMech installed rather than as a native binary. The qualification report now records the error limit it was judged against, and a holdout that could not be evaluated no longer makes the report impossible to hash.
- **Mesh-size check for 3D surrogates.** A trained 3D surrogate was only ever compared with FEM on one mesh, its own. New harness capability `surrogate.check_discretization_3d` (also `formamech cad parametric-3d discretization`) remeshes held-out designs from CAD at several mesh sizes (independent remeshes, not nested), runs exact TET10 FEM and the surrogate on each, and compares them at shared probe points. It reports the surrogate's error against FEM on the same mesh, how far the surrogate moves between meshes, how far the FEM itself moves (so a surrogate problem can be told from an unconverged reference), and any refusals, with a verdict (`MESH_STABLE`, `MESH_SENSITIVE`, `REFERENCE_NOT_CONVERGED`, `INCOMPLETE`) against limits the caller declares. The result is `discretization_check.json` beside the bundle, bound to it by content hash like `qualification.json`; `surrogate.inspect_bundle` reports it, the FMU manifest and archive carry it when present (and are unchanged when not), and the Workbench Surrogate page shows a per-mesh-size table with a form to run it (read-only on the Deliver page). The reference solves use the project's chosen reference solver (`reference_solver` argument, `--reference-solver`, or `validate.select_reference_solver`), the same choice qualification takes, and the report names the solver it was measured against. Solves and DOFs are charged to the harness budget before the first solve. It never changes the claim level and is agreement across the tested mesh sizes only: not a continuum error bound and not experimental validation. `predict_parametric_3d` gained an optional `instance` argument so a prebuilt remesh can be evaluated.
- **FormaBench: optional axis 7, discretization robustness.** `DiscretizationEvidence` (from your own predictions on several meshes via `from_arrays`, or from a `discretization_check.json` via `from_discretization_report`) is reported beside the six trust axes. It is informational: not counted in `axes_passed`/`axes_total`, no effect on ranking, and a leaderboard without it hashes exactly as before.
- **Workbench: verification and FMU.** The Surrogate page shows what a trained surrogate has earned (mean error against its limit, out-of-range refusals, the scope) and runs the qualification as a background job with a chosen number of unseen designs; predictions show the earned claim. The Deliver page exports a trained surrogate as an FMU and shows the claim it carries.
- **Robotics page (first slice).** The contact safety filter runs from a form on two built-in scenarios and draws the filtered run against the same run with the filter off, with the safe limit marked, the applied against the nominal command, and the first-step decision with its receipt. `control.filter_rollout_cbf` gained `compare_unfiltered` (with `simulate_steps`) to return that unfiltered run. Four cards open the soft-robot physics (tendon arm, pneumatic actuator, tactile contact, rate-dependent response) on the Analysis page through `?physics=`. The page says plainly that the controllers (MPC, shape control, tactile slip estimation) are not available from the Workbench yet.
- **Forms:** an optional list with a minimum length (the tendon arm's four tensions, the viscoelastic load history, fleet tasks, material hidden dimensions, scaling node counts) is no longer pre-filled with blank rows that could never validate, which had made those capabilities impossible to submit from a form. Required lists are still pre-filled.
- **Analysis:** a solver that stops without a solution (`converged: false`, which still completes as a job) now says so, a converged one shows its headline numbers, and the pneumatic actuator starts from a pressure and load-step count that converge (at its schema defaults it does not).
- **Validate page.** Four starting points in plain words: physical tests of a part (ground the simulation with calibration tests and judge it on held-back ones, with the error removed, the acceptance limit marked and the uncertainty budget; plus a ranked plan for the next tests), material coupon tests (calibrated parameters with standard errors, and a linear stand-in modulus that opens a 3D analysis already filled in), a surrogate built elsewhere (conformal coverage on a held-back set, checks, and the experimental tier shown as not validated), and an archive of CAE results (what was kept or set aside and why, with the leak-free split). Each tool can load a synthetic example file that shows the layout (`GET /api/v1/examples/{kind}`), clearly labelled as not measured data. Passing is worded as agreement with the tests you held back, within their uncertainty, never as a general claim.
- **Robot controllers from the Workbench.** Three controllers that existed only as library code are now harness capabilities (and so also available from the CLI and MCP server), with a Controllers section on the Robotics page. `control.mpc_track` runs a condensed QP-MPC on the built-in contact scenarios with the rollout safety filter between the controller and the plant, and by default also returns the same run without the filter. The page shows that a controller aiming past the wall goes through it unfiltered and is held at it filtered, with the solve time against the control period. The controller linearises the scenario's own step function with a secant over the control range, because a small step sees no effect of the command inside the stick zone of static friction and the planner never breaks away. `control.steer_tendon_arm_clik` steers the Cosserat tendon arm of `fem.solve_tendon_continuum_3d` to a target tip (or the tip of a reachable pose) with optional sphere obstacle and conformal barrier filter, drawn as before and after views with tip error and tension curves; it reports a target it cannot reach as not reached. `control.tactile_slip_sweep` shears the tactile pad of `fem.solve_sdf_contact_3d` in steps with the contact FEM, reports the shear at which the first taxel reaches the Coulomb limit and a per-taxel map, and spends one solve per step from the budget. Each run can be downloaded as CSV.
- **Simulator hand-off.** `robotics.import_wrench_trace` (CSV or JSON contact log from MuJoCo, Newton, Genesis or ROS 2: peaks, duration, file hash, thinned force and torque curves), `export.mujoco_compliance` (MJCF fragment plus hashed manifest) and `export.ros2_safety_node` (topic and fail-closed interface contract) were library code with no entry point. They are now capabilities, on the Robotics and Deliver pages. File names are restricted to letters, digits, underscore and hyphen. The example route is now `GET /api/v1/examples/{kind}` and also serves a synthetic wrench log.
- **`formamech ui` opens the Workbench.** The classic Streamlit interface moved behind `formamech ui --legacy` (same options as before, default port 8501) and stays for one release, because the 2D study flow (planar STEP/DXF import, boundary picker, compile, qualify, Trust Inspector) and the Showcase & Credibility Explorer have not moved to the Workbench yet. `--bundle` applies to `--legacy` only. `docker/Dockerfile.ui` runs the classic interface. `docs/workbench.md` describes the Workbench first and keeps the classic interface as a section.
- **Workbench polish.** A new project opens with a two-step guided start (add a sample block, then run a stress analysis) whose progress is read from the project itself. Tabs are keyboard-operable (arrow keys, Home and End, one tab stop, panels labelled by their tab), there is a skip-to-content link, each page sets the document title and moves focus to the content on navigation, and animations respect the reduced-motion setting. On narrow screens the navigation becomes one scrollable strip and tables scroll instead of overflowing. The light and dark themes were checked with axe-core on every page and on the Robotics results (WCAG 2 A and AA, best practice): hovered primary buttons, danger and warning text, success badges and the navigation counts were darkened or lightened to reach 4.5:1, and empty-state and card headings follow the page heading order.
- **Validate: results from the example file say so.** A run on a synthetic example file now shows a notice above its result ("not from measurements; whatever tier it shows describes those invented numbers"), so a passing example can never be read as evidence about a real part. The README gained a Workbench section with screenshots, and its install table lists the `[workbench]` extra next to `[ui]`.
- **Fixed:** a background job that finished between two polls of the job list (a short one, such as the sample block) did not refresh the project, so Home and the guided start still showed the old state until a reload. Finished jobs now refresh every derived view as soon as their card sees them finish.
- `formamech workbench` and `formamech ui` now name every missing dependency (the harness needs numpy and torch as well as fastapi and uvicorn) and point at `pip install 'formamech[verify,workbench]'`, instead of stopping on an import error.
- Reuse-gate timings only count fast predictions as inference, so certified and exact runs (which include a FEM solve) no longer skew it.

### Added (Run #4)

- **UMAT export of a neural material.** New harness capability `export.umat` (and `piginot.export.export_pann_umat`) writes a finite-strain hyperelastic neural material (`PolyconvexNeuralMaterial`, both invariant bases, any width and depth) as a free-form Fortran 90 user material for Abaqus 3D solid elements (CalculiX has its own target, see Fixed above), with an input-deck snippet and a JSON report. The weights are embedded as `DATA` statements, and one exact forward-mode pass gives the energy gradient and Hessian in `(I1, I2, J)`, so the Cauchy stress and the Abaqus Jacobian (Jaumann rate of the Kirchhoff stress over `J`, engineering shear columns) are analytic. `J <= 0` and non-finite results request a cutback through `PNEWDT`. When a Fortran compiler is installed the export compiles the file and compares it with the PyTorch material at random finite deformations (stress to `1e-9`, tangent to `1e-6`, both relative; measured about `1e-15` and `2e-10`), and a failed check raises an error. The Deliver page has a "Hand a material to your solver" card and the Material page points to it. CI installs gfortran on Linux so the check runs there. Not run inside Abaqus or CalculiX: the check is a material-point comparison, not an experimental validation. Hyperelastic and stateless only; the stateful viscoelastic neural material has no solver export yet. See `docs/umat-export.md`.

### Added (Run #3)

- **OpenUSD export.** New harness capability `export.usd_3d` (and `piginot.export.export_deformed_usd`) writes the solved 3D result as an ASCII `.usda` layer with the undeformed and deformed shape as two time samples, stress colours as `displayColor`, von Mises and displacement as primvars, and the provenance (FormaMech version, mesh and results hashes, scope statement) in the layer metadata. Written in pure Python, so it needs no USD install; the tests open the layer with `usd-core` when it is present. Units follow the study (`metersPerUnit`) and the up axis is Z. The Deliver page offers it next to ParaView and glTF. Not checked with `usdchecker`, and it carries no materials, only a colour per vertex. Scope: numerical output of the discrete FEM model, not an experimental validation.
- **Newton co-simulation card.** New harness capability `robotics.rollout_newton` presses a sphere into a clamped tetrahedral lattice and compares the one-way case (the tool ignores the object) with the two-way case (the object pushes back) over several push depths at once, with the built-in spring-damper stand-in or with the Newton plugin as the object model. The Robotics page has a "Co-simulate (Newton)" tab with the tool height, the tool shortfall, and the peak reaction force against push depth, with CSV download. `run_batched_newton_rollout(record_traces=True)` returns the curves without changing the receipt. The scene is a built-in test lattice, not the user's part. Limits that were measured, not assumed: on a CPU Newton runs about five environment-steps a second, so the capability caps Newton at batch 16, 120 steps and 240 batch-steps per call; and the Newton object model went unstable when the deepest push reached the node spacing, so `build_push_scenario` refuses that and a run whose objects diverge carries a warning. Asking for `backend: "newton"` without the optional packages returns `BACKEND_UNAVAILABLE` with the install line. The run goes through the job queue in the Workbench.
- **Newton co-simulation with your own part.** `robotics.rollout_newton` takes `scene: "project_part"`: the sphere presses the 3D mesh in the project (`study_3d` or the last meshed study), clamped at its bottom `support_height_fraction` of the height (default 10 %) and pressed from above over the middle of the top surface or a chosen `contact_xy_mm`. Contact acts on the upward-facing surface nodes only (new optional `contact_nodes` on `BatchedNewtonWarpCoupler` and `run_batched_newton_rollout`; left out, behaviour is unchanged). Quadratic tetrahedra are reduced to their corner nodes, a mesh in cm or m is converted to mm, and a hexahedral mesh is refused with the way forward. The mesh does not store the material, so `youngs_modulus_mpa` is required rather than guessed; it also sets the contact stiffness (E times the surface element length) unless `object_stiffness_n_per_mm` is given. Lengths left out follow the surface element length h: sphere radius 2 h, nominal push h/4, start gap h; a push of h or more is refused. The Newton object model blew up on every real-sized part with the lattice's contact damping (0.04 N s/mm, thousands of times what a millimetre-sized node can take once per step), so the part scene defaults to half of node mass over step (`part_contact_damping_n_s_per_mm`, overridable with `contact_damping_n_s_per_mm`); with it a 3 mm-element box stayed stable to a push of 0.75 h in the runs measured (at 0.97 h the objects ended as far apart as the push itself, which the warning flags). Newton integrates explicitly, so a stiff or finely meshed part is refused before it runs, with the substep count it would need and how many environment-steps one call can take (`newton_substeps_per_step` repeats the plugin's stable-step rule and is tested against it). The instability warning now also fires when the mean difference between the one-way and two-way objects exceeds the deepest push. The result records the mesh hash, element length, contact point, clamp height, material and contact settings; the Robotics page names the part and the assumed material. Not validated against a real part; the contact is a penalty force and the Newton solid is linear tetrahedra. Still not run on a GPU.
- **GPU runtime reporting.** `describe_torch_accelerator()` tells NVIDIA CUDA from AMD ROCm (and from a CPU-only or driverless build); `formamech doctor` and the Preflight page show it. CI covers CPU only, so ROCm is reported, not verified. The GPU fingerprint of replay receipts still reads `cuda_version` and shows `unknown` on ROCm; it was left unchanged on purpose because it is part of profile hashes.

### Added (Run #2, continued)

- `AmortizedPannOperator` and `train_amortized_operator`: one forward pass from DIC frames and reactions to an admissible polyconvex material. Reachable as the `identify.amortized_material` harness capability (CLI, MCP, tool export) and as Showcase tab 7; checkpoints use `save_amortized_operator` / `load_amortized_operator` and are `.safetensors` files (tensors plus the configuration in the header; pickle-based `.pt`/`.pth` are refused, and a pickle renamed to `.safetensors` fails the header check). The identified material is written as the standard authenticated neural-material artifact, so it can go straight to material admission. Measured on the EUCLID Isihara dataset (synthetic FEM with DIC noise): blind stress error 4.9% against 27.5% for the untrained template; claims stay `UNVALIDATED`.
- `run_batched_newton_rollout(object_step_fn="newton", object_backend_options=...)` resolves backends from the `formamech.robotics.backends` entry-point group.
- `plugins/formamech-newton`: Newton soft-body `object_step_fn` backend, validated against Timoshenko beam theory (within 12%). FormaMech's TET4 reference runs stiffer than both on the same mesh.

### Added

- **Break-even revision gate:** `ReuseCosts`, `RevisionKind`, `reuse_decision()` in `src/piginot/verification/amortization.py` pick the cheapest of serve, test-time LoRA, retrain, or exact FEM for the expected remaining query count (ties go to FEM). Enforced in `ContinualQualificationLoop` (`BREAK_EVEN_NOT_MET`), `adapt_*_at_test_time(reuse=...)`, and any `TRAINING_JOB` harness capability via an optional `reuse_gate` argument. New capability `governance.decide_reuse` (MCP, CLI, OpenAI/Anthropic/Gemini tool export). Decision is recorded in receipts, the PLM dossier (`DesignPopulationPackage.reuse_decision`) and the qualification report. All additions are opt-in; legacy receipts and dossier hashes are unchanged.
- **Derivative-free rollout safety filter:** `RolloutCbfSafetyFilter` (`src/piginot/robotics/rollout_cbf.py`), a Sim2CBF-style filter that needs only forward rollouts under a backup policy and bounded disturbance samples, verifies the control it emits, and fails closed to the backup action. Returns the standard `CbfFilterResult`. Built-in `block_wall` and `stick_slip_wall` scenarios, capability `control.filter_rollout_cbf`.
- **Workbench:** "Revision Reuse Gate" and "Contact Safety Filter" tabs in the Showcase explorer (`src/piginot/ui/workbench_3d/run2_panels.py`).

## [0.4.0] - 2026-12-06

FormaMech 2.0 architecture release delivering Phases 0–3 across all six layers (`L0–L5`): universal `.fmb` v2.0 proof-carrying containers, whole-field NFCP + 3D CRE, 5-primitive Sensitivity MCP Oracle + Streamable HTTP transport, standalone WebGPU Studio, SE(3)-invariant Canonical Region Graph + CANTO NURBS + Maxwell $H(\mathrm{div})$ stress head, unified `L0/L1/L2` Continuous Precision Dial + HINTS/FPNO + ADR-204 immutable continual loop, zero-FEM EUCLID + Bayesian PANN discovery, heap-free C99 / native FMI 3.0 / eFMI edge export, 1 kHz HOCBF + globally $C^2$ smooth contact, Federated FormaHub CLI, and optional Reduced-Basis IBP/CROWN plugin.

### Added

- **Phase 0 — Architectural Spine (`W0.1–W0.6`):**
  - Universal `.fmb` v2.0 container (`src/piginot/bundle/fmb_v2.py`) with ZIP/directory/OCI layouts, RFC 8785 digests, and lossless v1 readback (`src/piginot/bundle/compat.py`).
  - Unified JSON-LD `CredibilityPassport` (`src/piginot/certify/passport.py`, `formamech-verify passport`) integrating ASME V&V 10/40, EU AI Act Annex IV, and ReqIF 1.2 exports.
  - Pure-MIT/LGPL `[cad-occ]` OpenCASCADE STEP kernel seam (`src/piginot/cad/ocp_kernel.py`), modularized `src/piginot/harness/domains/`, lazy 9-plane `formamech.domains` facade, and `ShowcasePack` dual-purpose open-data runner contract.
- **Phase 1 — Wedge & Viral Proof (`W1.1–W1.4`):**
  - Whole-domain Banach sup-norm Normalized Functional Conformal Prediction (`src/piginot/bounds/nfcp.py`) and 3D Prager–Synge CRE bridge (`src/piginot/certify/hypercircle_3d_bridge.py`).
  - 5-Primitive Sensitivity MCP Oracle (`src/piginot/mcp/oracle_profile.py`, `brep_sensitivity.py`) and stateless Streamable HTTP transport (`src/piginot/mcp/http_transport.py`, `formamech mcp serve --profile oracle --transport http`).
  - WebGPU `.fmb` ONNX exporter (`src/piginot/export/webgpu_export.py`) and zero-install standalone `frontend/webgpu-studio/` SPA (`SubtleCrypto` local SHA-256 verification, ONNX Runtime Web, Three.js WebGPU/WebGL2).
- **Phase 2 — Core Technical Leap (`W2.1–W2.5`):**
  - SE(3)-invariant Canonical Region Graph (`src/piginot/cad/crg.py`, `ocp_nurbs.py`) with co-analytic face merging, stable `CanonicalFaceID` digests, and exact Cox–de Boor NURBS patches.
  - Energy-Form CANTO NURBS operator (`src/piginot/operators/canto_nurbs.py`), identically divergence-free Maxwell $H(\mathrm{div})$ stress head (`src/piginot/operators/dual_stress_head.py`), and FEM-free trainer (`src/piginot/training/canto_engine.py`).
  - Unified `L0/L1/L2` Continuous Precision Dial (`src/piginot/serving/dial.py`), symmetric two-level V-cycle HINTS/FPNO preconditioner (`src/piginot/serving/fpno_hints.py`), and ADR-204 immutable shadow continual buffer (`src/piginot/serving/shadow_buffer.py`).
  - Zero-FEM EUCLID weak-form DIC discovery (`src/piginot/validation/euclid_weak.py`), S25 symbolic distillation (`src/piginot/materials/symbolic_distill.py`), and polyconvex-preserving Bayesian PANN Laplace posterior & next-lab-test recommender (`src/piginot/materials/bayesian_pann.py`).
- **Phase 3 — Ecosystem Standard (`W3.1–W3.5`):**
  - Deterministic heap-free ISO C99 edge runtime emitter (`src/piginot/export/c99_codegen.py`), native FMI 3.0 `.fmu` exporter with Clocks/Event Mode/directional derivatives (`src/piginot/export/fmi3_native.py`), and eFMI MCU container (`src/piginot/export/efmi_export.py`).
  - Relative-degree-2 Conformal HOCBF + `BucklingRegimeGuard` (`src/piginot/robotics/hocbf.py`) and globally $C^2$-smooth separating-hyperplane contact with DLPack export (`src/piginot/fem/smooth_gap_contact.py`).
  - Federated FormaHub catalog, OCI/HF puller, and `formamech hub` CLI (`src/piginot/hub/`, `.github/workflows/formahub-verify.yml`).
  - Isolated optional MIT Reduced-Basis IBP/CROWN verifier plugin (`plugins/formamech-crown/`, ADR-205).
  - Reproducible dual-purpose open-data validation & showcase gates across Phases 0–3 (`benchmarks/phase_suites/phase_{0,1,2,3}/`).

## [0.3.0] - 2026-12-04

Consolidation, licensing compliance, deterministic certification, GPU FEM, and operational hardening release consolidating the `v0.3`–`v0.7` 3D/multiphysics/robotics/agent tracks, Tracks 2–4 real-world validation & stateful/IPC/Warp couplers, and Phase 1–2 strategic upgrades.

### Added

- **Pure-MIT License Firewall & Packaging Consolidation (`P1-A`):**
  - Isolated GPLv2+ Python `gmsh` into an explicit opt-in `[cad-gpl]` extra; added pure-permissive `[all-mit]`, `[verify-lite]`, `[trust-sign]`, and `[gpu-fem]` extras and pinned `scikit-fem>=12.0.2,<13`.
  - Added `CadKernelProtocol` (`src/piginot/cad/kernel_protocol.py`) and MIT-safe external CLI `SubprocessGmshMesher` (`src/piginot/cad/subprocess_gmsh.py`) + `formamech doctor --check-mesher`.
  - Added clean lazy top-level `import formamech` public facade (`src/formamech/api.py`), lightweight `formamech-verify` CLI (`src/formamech/verify_cli.py`), `THIRD_PARTY_LICENSES.md`, CI `license-audit.yml` GPL/AGPL gate, and PyPI OIDC Trusted Publishing + SLSA build provenance workflow (`release.yml`).
- **Multi-Granularity Case-Wise OOF Conformal UQ & Sigstore Provenance (`P1-C`):**
  - Pure-NumPy Laplacian-smoothed `CaseWiseConformalCalibrator` (`oof_casewise_v1` / `split_casewise_v1`) and `EpistemicVarianceDecomposition` (`src/piginot/bounds/multigranular.py`).
  - Adjacent DSSE provenance sidecars (`<bundle>.sigstore.json`) with optional keyless `model-signing>=1.1.1` OIDC and offline HMAC-SHA256 verification (`src/piginot/security/sigstore_provenance.py`, `formamech bundle sign`, and `--signature`/`--identity` gates on `bundle verify` & `predict`).
- **Tier 1.25 Deterministic Prager–Synge Hypercircle Certification (`P2-A`):**
  - Outward-rounded IEEE-754 ball quadrature (`BallScalar`, `BallArray`, Higham summation bounds, optional 256-bit `python-flint`) in `src/piginot/certify/ball_quadrature.py`.
  - `PragerSyngeCertifier`, `EquilibratedFluxReconstructor` (2D/3D scalar & Airy stress potential), `BoundRegime`, and `check_newton_kantorovich_contraction` in `src/piginot/certify/hypercircle.py`, integrated with `VerificationTier.HYPERCIRCLE_CERTIFIED` (bit-identical legacy v1 receipts when omitted), `--certify-hypercircle`, and [Deterministic Certification Guide](docs/deterministic-certification.md).
- **Device-Resident Pure-PyTorch GPU `TET10`/`TET4` Assembly & `torch-sla-3d` (`P2-B`):**
  - `TorchGpuGeometry3D`, `assemble_3d_hyperelastic_torch` (with multiplicative `F = F_m F_th F_ch` thermal + electrochemical swelling kinematics seam), `apply_tangent_matrix_free_3d`, and `TorchGpuFemBackend3D` (`torch-sla-3d` entry point) in `src/piginot/fem/gpu_assembly_3d.py` achieving `<= 1e-12` parity (`2.6e-15` on `TET10`) in `float64`.
  - Upgraded `src/piginot/fem/torch_sparse_solver.py` with `diagnose_torch_sla()`, warm-start `x0` passthrough, and `O(1)`-graph implicit adjoint solves, documented in [GPU FEM Backend](docs/gpu-fem-backend.md).
- **Operational Hardening — SNAP, 3D LoRA & CloakFEM MCP Circuit-Breaker (`P2-C`):**
  - Wall-clock merit-efficiency EMA gating inside `run_snap_solver` (`src/piginot/serving/snap.py`) transitioning cleanly to `SnapSolverState.COOLDOWN_CLASSICAL`.
  - NeuroForge residual-floor & independent higher-order quadrature-aliasing guard + 3D `adapt_surface_operator_3d_at_test_time` with optional Track 3A `PrePinoConfig` Sobolev preconditioning (`src/piginot/serving/test_time_lora.py`).
  - `AgentResourceCircuitBreaker` (`src/piginot/harness/circuit_breaker.py`) enforcing pre-assembly 2D/3D sliver/inversion mesh refusal (`PATHOLOGICAL_MESH_REFUSED`), pre-solve Gershgorin conditioning & projected memory checks, per-call wall-time/RSS ceilings (`CALL_RESOURCE_LIMIT`), and a hard epistemic-elevation firewall (`EPISTEMIC_ELEVATION_FORBIDDEN`) across both `FormaMechAgentHarness` and `FormaMechMcpServer`.
- **Vendor-Neutral `FormaBench` Trust Suite & Elastomer Hypercircle Showcase (`P2-D`):**
  - 6-axis `FormaBenchRunner` / `FormaBenchLeaderboard` (`src/piginot/benchmarks/formabench.py`, `formamech bench trust`) with RFC 8785 tamper-evident JSON/Markdown output.
  - Reproducible Flagship Case Study 1 upgrade (`scripts/validate_elastomer_hypercircle_showcase.py`) combining `PANN` + 8-check `admit()` + Tier 1.25 Prager–Synge hypercircle + multi-granularity OOF conformal bounds + `FormaBench`.
- **Tracks 2–4 Shipped Capabilities:** Real 6-hole rubber FE-DIC (`zenodo.10033038`) & 18-coupon polymer (`zenodo.18617429`) PANN/FEMU validation, model-agnostic `PI-CP` & `formamech qualify external`, Track 3 Pre-PINO Sobolev/L-BFGS & chunked 1M-node surface streaming, Track 4 `STATEFUL_NEURAL` Generalized Standard Materials ($\mathcal{D} \ge 0$), pure-MIT CCD-filtered 3D deformable IPC contact, and zero-copy `BatchedNewtonWarpCoupler`.

### Changed

- **Standards Terminology Alignment (`P1-B`):** Replaced premature `"AS6983"` references with accurate `"draft SAE ARP6983 / EUROCAE ED-324 (non-certified alignment)"` across schemas, docs, UI, and CLI while retaining backward-compatible legacy read-back aliases.
- Synchronized `pyproject.toml`, `CITATION.cff`, `README.md`, and `docs/limitations.md` to `0.3.0`.

### Fixed

- Removed empty `src/piginot/twin/` directory and fixed missing `cad-parametric-v1` entry-point registration in `scripts/release_smoke.py`.

## [0.2.0.dev0] - 2026-10-15 (Historical Pre-0.3 Development Line)

Development line S19–S29 (`STEPS-v2.0.md`, ADR 0105), forked from `v0.1.0`.

### Added

- FormaMech project, package and CLI name, with `formamech` Python imports
  and a retained `piginot` command/import alias for existing users and bundles.

- Optional `plot` extra and runnable prediction examples for displacement,
  first-Piola stress and load-response figures, including a saved-JSON plotter
  for users' own CAD candidates.
- Fixed-profile STEP/DXF import, boundary inspection, explicit material/load
  settings and per-geometry training through `formamech cad` and `formamech compile`.
- CAD local mesh controls, curve approximation checks, bounded pilot refinement
  and same-polygon FEM reference-convergence diagnostics.
- Installed campaign adapters, metadata-only plans, deterministic execution,
  explicit resume and portable candidate bundles with `NOT_VERIFIED` claims.
- Guides for [own CAD](docs/campaigns/own-cad-workflow.md),
  [meshing](docs/campaigns/own-cad-meshing.md),
  [compiler execution](docs/campaigns/s28-compiler-guide.md),
  [custom materials](docs/campaigns/s29-custom-material.md) and
  [bundle prediction](docs/campaigns/s29-fast-demo.md).

- **Anisotropic models with in-plane fibre families** (S26, ADR 0108
  accepted): fibre families in the formula language (full invariants `I4`,
  `I5` per family, `ramp` as the tension-only switch, angles in the new unit
  `deg`); built-in `hgo`, `hgo_single` and `goh`; admission against the
  declared symmetry rotations and an FEM check with fibres in tension; the
  ProblemSpec rule `material-symmetry` for quarter models; the preregistered
  HGO viability run (`artifacts/materials/S26-PROTOCOL.json`,
  `campaigns/dogbone_v1/s26_hgo.py`) and gate G26 (`campaigns/g26_gate.py`).
  The S19 fast goldens are now compared at their recorded thread count
  (`campaigns/fast_goldens.py`).
- **Material registry and admission gate** (S25, ADR 0107 accepted):
  strain-energy formulas as data (`piginot.contracts.energy_formula`, a
  whitelist parser with unit checks); built-in Mooney–Rivlin, Yeoh and Gent
  models; `piginot.materials`, which derives stress, tangent and the
  plane-stress closure of any formula by automatic differentiation; the
  `piginot.physics` functions, the FEM solver and the energy objective accept
  every registered model while the Neo-Hookean path stays bit-identical; the
  admission gate (eight checks, including optimal FEM convergence on a
  manufactured solution); `material.energy` and `material.stretch_range` in
  the ProblemSpec; the preregistered Mooney–Rivlin viability run
  (`artifacts/materials/S25-PROTOCOL.json`,
  `campaigns/dogbone_v1/s25_mooney_rivlin.py`), which passes every frozen
  guardrail at the accuracy of the Neo-Hookean run (P-field L2 0.93%
  against 0.91%), and gate G25 (`campaigns/g25_gate.py`).
- **ProblemSpec and exact liftings from the spec** (S24, ADR 0106 accepted):
  the contract `piginot.contracts.ProblemSpec` (`piginot.problem-spec-v1`, a
  validated JSON problem description with a BLAKE2b identity); the package
  `piginot.lifting` with the quarter lifting (moved without numerical change)
  and an ADF lifting over line segments and circular arcs; `piginot.problem`,
  which builds FEM requests, query frames and liftings from a spec and
  verifies a lifting over the parameter box; an optional `problem_spec_hash`
  in run bindings; the two shipped families as specs under `campaigns/`, which
  reproduce every DEVELOPMENT lifting bit for bit and every S10 FEM request
  byte for byte (`artifacts/problem/S24-REGRESSION.json`); the preregistered
  ADF viability run, which passes every frozen guardrail (P-field L2 2.04%),
  and the 400-step replays, byte-identical to same-CPU runs of the v0.2.0
  base for both families (`artifacts/problem/S24-PROTOCOL.json`, amendment
  `S24-REPLAY-AMENDMENT.json`, `campaigns/dogbone_v1/s24_adf.py`,
  `campaigns/s24_replay.py`) and gate G24 (`campaigns/g24_gate.py`).
- **Calibrated bounds** (S23, ADR 0104 accepted): the runtime package
  `piginot.bounds` (split-conformal bounds, Mahalanobis calibration gate,
  calibration sidecars), `piginot predict --bounds` and
  `serve(..., calibration=...)`; the preregistered protocol and the
  DEVELOPMENT calibration of both bundles (`bundles/calibration/`); the
  single H1 reveal command `campaigns/s23_reveal.py`; gate G23
  (`campaigns/g23_gate.py`). G23 PASS: every gated H1 coverage count passed;
  the reported DogBone displacement bound did not (46 of 63), so `--bounds`
  withholds it (H1 results in `bundles/h1-results/`).
- **Verified serving** (S22): `piginot predict --mode fast|certified|exact`,
  FEM recipe sidecars in `bundles/fem-recipes/`, warm-start FEM solves, the
  `verify` extra (ADR 0103).
- **Per-prediction physics certificate** (S21): `piginot.certify` (ADR 0102).
- **Evaluation harness, fresh sealed holdouts, notched post-mortem** (S20,
  ADR 0101).
- **Fork and baseline lock** (S19): a standalone fork of `v0.1.0` (ADR 0100),
  the fork manifest tool `scripts/verify_fork.py`, gate `G19`
  (`campaigns/g19_gate.py`) and the baseline records in `artifacts/fork/`.

### Changed

- **S22 follow-up**: ADR 0103 accepted; the G21 and G22 tables are in
  `STEPS-v2.0.md`; the user guide explains what the certified and exact modes
  measure and what they do not; `docs/limitations.md` states the limits of
  S20–S22, so the 0.1.0 limitations sign-off must be renewed before the next
  release; `piginot predict` documents `--tolerance` and the other serving
  options, and refuses `--escalate` or `--tolerance` where they would be
  ignored. Native Windows runs of S21–S22 are still to be recorded.

### Fixed

- The notched S13 protocol could not be rebuilt on the 0.2.0 line: its
  request plan bound the live package version (0.2.0.dev0 since the S19
  fork). It now binds the S10 profile the dataset was planned under, so the
  notched trainer, `s13_close` and `s14` start again.
- Gates G24 and G25 ignore each other's gate and suite records, so one
  suite run serves both.
- Full-suite findings of S24 and S25: contracts no longer evaluate
  expressions (the S2 rule; values moved to `piginot.problem.expressions`
  and `piginot.materials.values`); `piginot.problem.fem` renamed
  `piginot.problem.requests` (the S5 module rule); the confidence indicator,
  S14 evaluation code frozen by its protocol, restored unchanged; test
  repositories set their own Git identity.

## [0.1.0] - 2026-10-06

The first public release. It completes the STEPS-v1.0 plan (S0–S18). Read
[the limitations](docs/limitations.md) before using any number below.

### Added

- **Contracts and storage** (S2, S3): typed contracts with units,
  RFC 8785 canonical identity, and a content-addressed store with retention
  tiers and crash visibility.
- **Physics and FEM** (S4, S7, S8): a compressible Neo-Hookean plane-stress
  kernel; a primary P2 finite-element solver; manufactured-solution
  verification and recovery-based error estimators.
- **Geometry and families** (S5, S6): geometry ingestion with semantic
  boundary tags; morph maps (`CircularTransitionMap` for the DogBone, `BlendedNotchMap` for the notched plate) and family
  membership.
- **Evidence roles and datasets** (S9, S10): a preregistered design of
  experiments with a committed HOLDOUT, projection and collocation datasets,
  and normalisation fitted on TRAIN only.
- **Operator and objectives** (S11, S12): the S11 boundary cross-attention
  operator and a nondimensional objective registry with gradient checks. The
  served operator is the energy-form `pi-ginot-energy-parametric-film-v1`,
  with exact Dirichlet lifting and constitutive stress (S13c).
- **Training and selection** (S13): deterministic, resumable training under a
  preregistered protocol, with TRAIN-only selection and frozen candidates.
- **Verification** (S14): per-case error budgets that include the FEM
  reference terms, slice statistics, refusal envelopes, a confidence
  indicator, latency, and a twelve-family reducer. Claim levels stop at
  `HOLDOUT_VERIFIED`.
- **Bundles and command line** (S15): hash-closed bundles, `piginot predict`
  and `piginot inspect`, refusals with reason codes, and limitations on every
  response.
- **Mutation suite** (S16): twenty source-level mutants, each detected by its
  primary gate, with committed fired-gate signatures.
- **Examples, benchmarks and docs** (S17): a fixed-mesh example that runs end
  to end in CI, benchmark tables that reproduce from pinned seeds, a refusal
  suite over two families, and a strict mkdocs site.
- **Release** (S18): the upstream-sources record, claim-ceiling tests, a
  validated `CITATION.cff`, a TestPyPI publish-and-install workflow for Linux,
  macOS and Windows, and the G18 gate.
- **Bundles and user guide**: both trained bundles under `bundles/`, with
  example requests, and a [user guide](docs/user-guide.md) covering
  prediction, the end-to-end example and building a model for a new
  geometry.

### Verification results

| Family | Claim level | HOLDOUT p90 (stress field / peak / displacement) | Decisions |
| --- | --- | --- | --- |
| DogBone (`dogbone-v1`) | `HOLDOUT_VERIFIED` | 2.75% / 4.02% / 0.29% | DEVELOPMENT budget accepted by the decision owner (ADR 0021) |
| Centre-notched plate (`notched-v1`) | `DEVELOPMENT_VERIFIED` | 6.01% / 6.40% / 0.53% (fails the 5% tolerance) | DEVELOPMENT budget accepted (ADR 0030); `G17.non-dogbone` accepted (ADR 0031) |

Gates G0–G17 pass. G14's DogBone budget check, G14's notched budget check and
`G17.non-dogbone` pass through the decision owner's signed acceptances, which
record the computed results alongside.

### Changed

- The S1 spike no longer redistributes the third-party GINOT modules. They
  are pinned in `experiments/spike/upstream_pi_ginot/THIRD_PARTY.json` and
  fetched with `python -m experiments.spike.fetch_upstream`
  ([upstream sources](docs/adr/upstream-sources.md)).
- The Git history is rewritten to remove the same modules from every commit
  after `6f5f0cb`. `artifacts/release/HISTORY-REWRITE.json` maps the original
  commit ids recorded in earlier evidence to the rewritten ones, and
  `campaigns/history.py` resolves them.
- The repository moved to `github.com/BBahtiri/verified-neural-operators`
  with the rewritten history. The project, the package and the command keep
  the name PI-GINOT (`piginot`). The S0–S8 gate records link to CI runs of
  the former repository, `BBahtiri/PI-GINOT-Agentic-Framework`; recorded
  evidence is not edited.
- `uv.lock` is regenerated; it had not been updated for the S15 `runtime`
  extra.
- The sdist holds the package, licence, README, citation, changelog,
  `pyproject.toml` and `uv.lock` only.

### Removed

- The agent prompts (`AGENT-PROMPT-*.md`) and the S1 coding review
  (`S1-iteration8-review.md`) are no longer tracked.

[0.1.0]: https://github.com/BBahtiri/verified-neural-operators/releases/tag/v0.1.0
