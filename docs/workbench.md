# Workbench (`formamech ui`)

The Workbench is a browser app over the same capabilities as the command line and the MCP server. Every
capability has a form generated from its own schema, so nothing is out of reach, and the tasks people do most
have a page built for them. It works on one project folder and everything it writes lands there.

> **Epistemic scope (ASME V&V 10):** the Workbench shows what each result has earned and what it has not.
> Agreement with a converged FEM solve is numerical agreement and is never presented as validation against
> physical tests. Only the Validate page can raise the experimental tier, and only from tests held back from
> calibration.

## 1. Launch

```text
python -m pip install -e ".[cad-gpl,verify,workbench]"
formamech ui --workspace .formamech-runs/workbench/my-project
```

`cad-gpl` adds Gmsh (GPL), which the sample block, STEP upload and 3D meshing need. The `workbench` extra is
on `main` and not yet in a PyPI release; see [installation](installation.md).

The command prints a local address and opens it. The address carries a one-time session token after `#token=`,
and the API refuses requests without it. `--no-open` prints the address without opening a browser,
`--port` changes the port (default 8765), and `--max-fem-solves` and `--max-dofs` set the budget of the session.
When the project already holds a session that another client spent (an MCP agent or `formamech agent invoke`), the
Workbench resumes it and, if fewer FEM solves are left than `--max-fem-solves`, grants that many on top of what was
spent; the grant is written to the session ledger. Where a run needs more solves than are left, the page shows *Allow
FEM solves* next to it, which writes the same kind of grant. Fast surrogate predictions and inspection keep working when the FEM
budget is spent; certified and exact predictions, solves and training wait for more budget.
The server listens on the loopback interface only unless you give another `--host`. `formamech workbench` is the
same command with the full set of options.

The built app ships inside the wheel. To rebuild it from source, use Node.js 24 or later:

```text
npm --prefix frontend/workbench ci
npm --prefix frontend/workbench run build
```

## 2. The pages

| Page | What you do there |
| --- | --- |
| **Geometry** | Start from a sample part, or upload STEP/STP. See the mesh in 3D, then click faces to say which are clamped, which sit on a pin or roller and which are loaded, what the part is made of, the safety factor it must reach and how often the load comes (the [design brief](design-brief-and-part-check.md)), or describe the load case in words and check what was read before using it ([a brief from words](identify-from-sensors-and-words.md#2-a-brief-from-words)). Under the brief, state what the part must achieve as windows with the evidence each needs ([requirement contracts](requirement-contracts.md)). |
| **Material** | See which material is active and admitted. Identify a hyperelastic material from a full-field measurement. |
| **Analysis** | Choose the physics (structural, multiphysics, cyclic self-heating, soft-robot actuators and arms), run it as a job and see the fields on the part. Self-heating also shows the hysteresis loop, the temperature history and the energy accounts ([details](self-heating.md)). |
| **Surrogate** | Rank many brittle designs by the load at which they break ([Which of your designs breaks first?](judge-designs.md)), train a parametric surrogate, drag its parameters and watch the trust tier, qualify it on unseen designs, check it across mesh sizes (agreement with FEM on independent remeshes, not an error bound), and decide with the reuse gate whether serving, adapting or re-solving is cheapest. |
| **Design** | Lighten your own part: pockets are cut into its CAD file where your loads need the least material, and every version is checked ([details](design-brief-and-part-check.md#4-make-your-own-part-lighter)). Reshape it: its flat faces move outwards where it is too weak and inwards where it is stronger than it has to be ([details](design-brief-and-part-check.md#5-reshape-your-own-part)). Or create an exact CAD part, checked by a final FEM solve and exported as STEP. Or compare candidate parts (variants of the built-in families, STEP files of the project, the current part) against your design brief: each is checked as one part is on Certify, then ranked, and one click takes a candidate into its own workspace with the brief applied (see [Design brief and certified part check](design-brief-and-part-check.md#3-compare-candidates-against-the-brief)). |
| **Validate** | Choose the reference solver your accuracy claims are stated against (the built-in FEM or CalculiX), then bring physical evidence in: ground a simulation with tests and plan the next ones, calibrate a material from coupons, qualify a surrogate built elsewhere, screen an archive of CAE results. Each tool can load a synthetic example file that shows the layout. On **Sensor readings of a part**, upload gauge, DIC or fibre readings of an instrumented part to get the loads it really carries and the stress everywhere with its spread, calibrate the part's model from a test under known loads, or try a sensor layout on simulated readings first ([sensor twin](identify-from-sensors-and-words.md#1-the-sensor-twin)). |
| **Certify** | Check your part against its design brief (exact solve, Tier 0 and Tier 1.25 checks, load turned up and turned, the load cycles until a crack starts, ranked face edits when it does not pass; see [Design brief and certified part check](design-brief-and-part-check.md)), each window of the requirement contract against its evidence with **Close the task** (see [Requirement contracts](requirement-contracts.md)), **Check a new version** of a part whose CAD you changed, old against new for each requirement (see [CAD revisions](cad-revisions.md)), then release readiness (ready only while the last part check passes with its contract closed, and the approved file and what it was made from are still the copies in the project), a browsable audit ledger with a live hash-chain check and a **File lineage** tab (which run made each file, from which input versions, who signed it off, and whether the file on disk is still that version; download as W3C PROV JSON-LD) and a **Provenance graph** tab (the runs and file versions a certificate or any other file was made from, drawn back to where the trail starts, with what has changed since), receipt verification and engineer sign-off. |
| **Robotics** | Soft-robot physics, MPC behind the contact safety filter, tendon-arm shape control around an obstacle, tactile slip, a one-way against two-way tool and object co-simulation (with the Newton solver when installed), and import of contact logs from MuJoCo, Newton or ROS 2. Under **Controllers → Your robot**, a card shows where your robot stands (what is done, what no longer fits because the robot changed, and what to do next); import your own robot, mount your part on it, drive it with MPC behind a safety filter you can then ship as a ROS 2 node, or let it stand and walk, and see how long it can keep repeating that before a motor overheats ([your robot's motors](motor-heat.md)). |
| **Elastomer bushing** | A workflow page: build a parametric rubber-metal bushing, calibrate its twin on component tests (the bundled Paderborn table or your CSV) and check it on runs it did not see, then export an Abaqus Prony card, a checked small-strain UMAT and a force-element card. Or the other way round: give a target dynamic stiffness and loss factor and a package, get verified parts, and make one the project's part (mesh, card, STEP). See [Elastomer bushing](elastomer-bushing.md) and [Bushing for a target hysteresis](bushing-design-for-hysteresis.md). |
| **Deliver** | Export the 3D result (ParaView, glTF, OpenUSD), a surrogate as an FMU, an identified neural material as an Abaqus/CalculiX UMAT, and MuJoCo or ROS 2 interface files. |

### A material in your own solver

The Deliver page's **Hand a material to your solver** card turns a material from the Material page into a Fortran
UMAT for Abaqus or CalculiX (you choose the target, they expect the stress in different frames), compiles it when gfortran is installed and shows whether it matches FormaMech at random
finite deformations. See [Neural materials as a user material](umat-export.md) for what that check does and does
not establish.

### The reference solver

"Agrees with the solver" is only as meaningful as the solver. By default a surrogate is compared with FormaMech's own
finite-strain FEM, which is also the program that shaped it. The **Reference solver** card at the top of the Validate
page lets a project name another program instead, for teams whose users already trust it:

| Solver | State |
| --- | --- |
| FormaMech finite-strain FEM | Always the default. Warm-started from the surrogate, so it is fast. |
| CalculiX (`ccx`) | Offered when `ccx` is on `PATH`, or when `FORMAMECH_CCX` holds its full path (restart the Workbench after setting it). Each reference solve writes an input deck, runs `ccx` once and reads the displacement and stress back, with no warm start. The adapter was exercised against CalculiX 2.21, and CI installs `calculix-ccx` so those tests run there. |
| Abaqus, DOLFINx, Ansys MAPDL | Listed with the reason they cannot be chosen yet. The Abaqus adapter starts the job like CalculiX and reads a CalculiX result file, which Abaqus does not write, and it has not been run against a licensed install. The DOLFINx 3D worker and the PyAnsys runner are not written. |

A solver that is missing is shown as "not installed" with what to do, and a choice is refused (and the previous one kept)
if the solver cannot run. The choice applies to qualification on the Surrogate page and to exact predictions, and a call
can name another solver for itself. It is a ledger entry, and every call that used it records the solver on its ledger
entry (`resolved_arguments`), so Certify's audit trail shows which solver each run rested on.

What the choice does to a claim:

- The qualification report (`qualification.json`) and the trust receipt of an exact prediction record the solver, its
  version, whether it is an independent program, and that it was not warm-started. The Surrogate page shows
  "Checked against CalculiX 2.21" next to the claim; a report written before this existed says so.
- A claim earned against a solver is numerical agreement with that solver on unseen designs inside the trained
  range. It is not experimental validation, whichever solver it names. Changing the solver does not change earlier
  claims: qualify again to earn the claim against the new one.
- CalculiX reports no Gauss-point stress, so against it the displacement is compared and the stress hotspot is left
  out rather than compared with the surrogate's own number. It also cannot express every material: its deck covers
  neo-Hookean and linear elastic models, so a bundle with another material is refused before a solve is spent.
- The DWR estimate and the conformal intervals are still computed on FormaMech's own discretisation. A black-box solver
  has no adjoint to differentiate, so those two are not restated against CalculiX; what is restated is the direct
  comparison.

The same choice is available outside the Workbench:

```text
formamech doctor                                   # which solvers are installed, with versions and reasons
formamech cad parametric-3d qualify <bundle> --reference-solver calculix-ccx
formamech cad parametric-3d predict <bundle> --cad-params p.json --mode exact --reference-solver calculix-ccx
formamech agent invoke validate.select_reference_solver --workspace . --args-json '{"solver": "calculix-ccx"}'
```

Only a solver identifier is ever accepted, never a path: the executable comes from `PATH` or `FORMAMECH_CCX` on the
machine, so naming a solver cannot run an arbitrary program.

### OpenUSD and the robotics simulators

The Deliver page writes the solved 3D result as an OpenUSD layer (`.usda`). It holds the part twice, undeformed at
frame 0 and deformed at frame 1, with the von Mises stress as vertex colour and as a primvar, the displacement as a
vector primvar, and the hashes of the mesh and results it came from in the layer metadata. Open it in Omniverse,
Isaac Sim, `usdview` or any USD tool; the stage declares its length unit and its up axis (Z). It is a numerical
output of the discrete FEM model, not an experimental validation, and it has no materials beyond the vertex colours.

The Robotics page's **Co-simulate (Newton)** tab presses a sphere into an elastic object and shows what feeding the
contact force back to the tool changes. The scene is a built-in test lattice by default. Set the scene to
**project part** and it is the 3D mesh from the Geometry page instead: the bottom tenth of its height is clamped, the
sphere comes down over the middle of the top surface (or the x and y you give), and only the upward-facing surface
takes contact. The mesh does not store what the part is made of, so you type its Young's modulus; the result says
which mesh (by hash), which material and which contact settings it used. A tetrahedral mesh is required, and a push
of an element length or more is refused. The built-in object model answers in seconds; the Newton solver needs
`pip install newton warp-lang` and `pip install -e plugins/formamech-newton`, and on a CPU it runs about five
environment-steps a second, so a run of 4 environments by 60 steps takes about a minute. Newton steps explicitly, so
it suits soft parts (pads, grippers): a stiff or finely meshed part is refused up front with the number of substeps it
would need. It stays stable only while the deepest push is shallower than the element size; the page warns when a run
diverged. It is a simulation of a penalty contact on linear tetrahedra, not a validation of the part.

Longer work (FEM, training, calibration, CAD generation) runs as a background job with a live log; the **Jobs**
page lists them, and the top bar shows what is running. A nonlinear solve that stopped without a solution is
marked *did not converge* or *solved in part*; its result shows why, how much of the load was solved and the
residual at every iteration, and a button runs it again with the suggested change
([Did the solve converge?](convergence.md)). **All capabilities** lists everything with its cost
class, and **Preflight** checks the optional dependencies of your install. Press `Ctrl K` to jump to any page or
capability. A light theme is available from the top bar. A new project opens with a two-step guided start on Home (add a
sample block, then run a stress analysis). The app works from the keyboard (skip link, arrow keys in tab lists), and
both themes were checked with axe-core on every page for WCAG 2 A and AA issues.

## 3. How a project hangs together

Pages share the project folder, so work flows between them: a geometry made on the Geometry page is what the
Analysis page solves (with the supports, loads and material of its design brief when one is saved, and the Certify
page checks the part against the same brief), a calibrated material on the Validate page suggests the modulus for an analysis, a trained
surrogate appears on the Surrogate and Deliver pages, and every invocation, whichever page made it, lands in the
same hash-chained ledger that Certify verifies.

The same invocations are available from the command line, for example in CI:

```text
formamech agent invoke fem.solve_3d_solid --workspace .formamech-runs/workbench/my-project --args-json '{"youngs_modulus_mpa": 100}'
formamech agent verify-ledger --workspace .formamech-runs/workbench/my-project
```

## 4. What the Workbench does not do yet

The 2D plane-stress study flow (import a planar STEP or DXF profile, pick boundary conditions on its edges,
compile, qualify and inspect a bundle) and the Showcase & Credibility Explorer are still in the classic interface
below. The Geometry page can generate the 2D sample part and says so for the formats it cannot import yet.

## Classic interface (`formamech ui --legacy`)

The classic interface (Streamlit) removes the manual JSON and CLI
onboarding barrier while preserving FormaMech's exact canonical file contracts
and epistemic verification boundaries.

The workbench prepares the same hash-bound project files (`geometry/`,
`physics.json`, `inputs/`, `preview/plan.json`, `run/`, `qualification/`) read by
`formamech cad`, `formamech compile`, and `formamech qualify`. Boundary Picker
selection, zoom, and unapplied edits stay in the browser.

> **Epistemic scope (ASME V&V 10):** Newly compiled candidates remain
> `NOT_VERIFIED` until they pass policy-driven numerical qualification against
> converged FEM. The workbench displays claim levels, deployment gates, and
> admissibility verdicts prominently at every stage.

### 1. Launch the workbench

Install the CAD, verification, and UI extras, then launch the Streamlit app.

```text
python -m pip install -e ".[cad-gpl,verify,ui]"
formamech ui --legacy --workspace .formamech-runs/workbench/my-bracket --bundle bundles/notched-v1-cp-freeze
```

FormaMech wheels and source distributions include the built Boundary Picker.
An installed workbench can serve it offline with Streamlit 1.51 or later. Use
Node.js 24 or later when rebuilding the picker from frontend source.

```text
npm --prefix frontend/boundary-picker ci
npm --prefix frontend/boundary-picker run build
```

### 2. Five guided workflow stages

The study name and **Workbench stage** selector appear at the top of the page.
The same five names appear in **Study progress**. To reopen a study, enter its
path under **Workspace details**. A suggested action takes you directly to the
relevant stage or control. For example, **Update plan** opens **Material & Plan**
when the prepared plan is stale. You can visit any stage from the selector.

```mermaid
flowchart LR
    S1["Import CAD"] --> S2["Boundary Picker"]
    S2 --> S3["Material & Plan"]
    S3 --> S4["Train & Qualify"]
    S4 --> S5["Trust Inspector"]
```

#### Stage 1 · Import CAD

Upload a planar `.step`, `.stp`, or `.dxf` profile, choose its length unit and
target mesh size, then select **Import Uploaded CAD**. The mesh summary reports
nodes, triangles, and boundary groups. If meshing fails, open **Technical
details** for the diagnostic. The upload and settings stay available for retry.

**Generate Sample 2D Bracket** opens the 40 × 20 mm example in an empty
workspace. In a populated study, **Open Sample in New Workspace** saves the
example to a unique sibling directory and opens it there.

An uploaded replacement lists the current part and its dependent artifacts.
Choose **Keep current study** to cancel, or **Replace geometry** to mesh the
new part and clear the listed artifacts after a successful import. Finish or
cancel active study jobs before replacing geometry.

![Workbench Stage 1: CAD upload, OpenCASCADE sample generator, and live mesh summary](assets/workflows/workbench_tab1_import.png)

#### Stage 2 · Boundary Picker

Choose an edge with the keyboard-accessible selector or by clicking a segment
or midpoint in the drawing. The outline, editor, and active assignment row
follow the same edge. Conditions labelled **Suggested from geometry** are
starting points to review.

Edit the condition and select **Apply boundary condition** to save it. The
assignment table shows the applied conditions. You can visit another stage and
return to the same selected edge, unapplied edit, and zoom during the same
browser session. Field errors
appear next to the fields. If another session has changed the study, use
**Reload accepted conditions** and compare your draft before applying again.

#### Stage 3 · Material & Plan

Choose from all seven built-in hyperelastic constitutive models (Neo-Hookean,
Mooney–Rivlin, Yeoh, Gent, HGO, single-family HGO, GOH), configure parameter
ranges and training budgets, and execute `formamech cad prepare` followed by
`formamech compile --plan-only` to review `preview/plan.json` without hand-editing
JSON.

Reopening a workspace restores its saved settings. An applied boundary change
identifies the edited edge and makes the previous plan stale. **Changes since
last prepared plan** compares applied boundary edits and the form values you
can see against the last successful preparation. New studies show an **Initial
plan summary**. The comparison is read-only. The canonical `physics.json` and
compiler plan remain available below it.

Choose **Update plan** to prepare the proposed settings. A successful update
becomes the comparison baseline. If preparation fails, the last complete set
of prepared files stays available and the comparison still shows the proposed
changes.

![Workbench Stage 3: Constitutive material selector, load envelope controls, and dry-run plan preview](assets/workflows/workbench_tab3_material_plan.png)

#### Stage 4 · Train & Qualify

Launch detached `formamech compile` and `formamech qualify run` jobs directly
from the browser. **Start Compile Job** and **Resume Compile** require a plan
that matches the current geometry and saved draft. The **Prepared revision**
beside the controls identifies what they will use while form edits are pending.
Resume also requires a compatible checkpoint. You can qualify a selected
external bundle independently.

The job monitor keeps active jobs visible, with a cancel action for each one.
Filter **Job history** by kind or outcome and choose a **Recorded job** to see
its own log tail, exit status, checkpoint, and report. Your selection stays
in place while jobs update. A failed or cancelled compile offers **Resume
compile** when its recorded checkpoint still matches the current plan and run.
**Report unavailable for this run** means the workbench has no report it can
attribute to that job. New jobs retain their own reports even when a later run
uses the same output directory.

#### Stage 5 · Trust Inspector

Load a trained or shipped bundle. **Deployment evidence** shows its identity,
policy, granted claim, and available FMU action. A verified gate enables
**Export qualified FMU**. When no manifest is supplied and there is no default
evidence, **Export unchecked FMU** remains available for exploratory packaging.
Choose the correct manifest or rerun qualification to recover from invalid,
refused, or mismatched evidence. Export rechecks the selected bundle and evidence.
**Receipt integrity** independently reports whether the evaluation receipt is
verified, invalid, or absent. Study progress shows qualification for the
workspace candidate when you inspect a different bundle.

In **Field & Admissibility Maps**, choose **Probe location** to find a vertex,
field extremum, or quantity of interest. Picking a point on the determinant map
updates the same probe. The readout shows coordinates in mm, values, units,
and data sources. Moving the probe uses the displayed result. The surrogate
determinant map marks finite values at or below the active floor and lists the
sample minimum and flagged count. The recorded admissibility verdict and its
failed checks stay visible alongside that summary. **Run Warm-Start FEM &
Compare** switches the evaluation mode to Exact and provides reference fields
where the bundle supports them.

When a background job replaces the selected bundle or its calibration while the
Inspector is hidden, choose **Evaluate selected bundle** to refresh the fields.

![Workbench Stage 5: Verification and Trust Inspector with field plots, admissibility metrics, and export controls](assets/workflows/workbench_tab5_trust_inspector.png)

### 3. Reproducing a GUI workspace in CI

Once the workbench has prepared a current plan, run the same pipeline
headlessly with the files under `--workspace`.

```text
formamech compile --spec <workspace>/inputs/problem.json --config <workspace>/inputs/config.json --output <workspace>/run
formamech qualify run <workspace>/run/candidate-bundle --preset holdout --output <workspace>/qualification
formamech qualify verify <workspace>/run/candidate-bundle --manifest <workspace>/qualification/qualification-manifest.json --min-claim HOLDOUT_VERIFIED
```
