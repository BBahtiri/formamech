# Compatibility with other tools

Reading a solver's files, writing files for it and running it are three different things. This page keeps them
apart.

## Outside solvers

<!-- solver-table:start (python scripts/sync_doc_facts.py) -->
| Solver | FormaMech reads | FormaMech writes | FormaMech runs it |
| --- | --- | --- | --- |
| CalculiX | `.inp` mesh with `.frd` results | `.inp` input file, for its own reference solves | **yes**, as the reference solver (install it yourself) |
| Abaqus | `.inp` mesh with results as CSV or JSON (not `.odb`) | shares the CalculiX writer, not tested in Abaqus | no, the adapter has not been tested against it |
| Ansys | `.cdb` mesh with results as CSV or JSON (Python only) | no | no, the adapter is not written yet |
| LS-DYNA | `.k` mesh with results as CSV or JSON (Python only) | no | no |
| Nastran | `.bdf` mesh with results as CSV or JSON | no | no |
| DOLFINx | no | no | no, the adapter is not written yet |
<!-- solver-table:end -->

- **Reads** means that a finished analysis (mesh and results) is turned into FormaMech's own data format, for
  screening and training. The other program is not run. VTU and XDMF files from any solver are read too.
- **Writes** means that FormaMech produces an input file for that solver.
- **Runs** means that FormaMech starts the program and reads its results to check its own answers. Without one,
  the check uses the built-in FEM, which needs no other software.

### Reading an archive

```bash
formamech ingest --format calculix-frd job.inp --fields job.frd
formamech ingest --format nastran-bdf job.bdf --fields results.csv
```

Ansys `.cdb` and LS-DYNA `.k` files are read by the Python functions in `piginot.ingest.simops_fabric`.

### Checking against CalculiX

Install CalculiX (`sudo apt install calculix-ccx` on Debian and Ubuntu), or set `FORMAMECH_CCX` to the full path
of `ccx`. `formamech doctor` then shows it. FormaMech writes the deck for neo-Hookean and linear elastic
materials on 4-node and 10-node tetrahedra. Choose it for a project with the harness capability
`validate.select_reference_solver`:

```bash
formamech agent invoke validate.select_reference_solver --workspace ./study --args-json '{"solver":"calculix-ccx"}'
```

## Geometry you can import

| File | Extra needed | Guide |
| :--- | :--- | :--- |
| STEP (`.step`, `.stp`), 3D solids | `cad-gpl` | [3D CAD and nonlinear FEM](workflow_3d.md) |
| STEP or DXF, 2D profiles | `cad-gpl` | [Own 2D CAD](campaigns/own-cad-workflow.md) |
| STL, and STEP files with faces but no solid | `cad-skin` (STEP also `cad-gpl`) | [Parts that are only a skin](workflow_3d.md#parts-that-are-only-a-skin) |

## Files you can export

An export is a file in the named format. Each guide says what it was tested with.

| Output | How | Guide |
| :--- | :--- | :--- |
| VTU and glTF of a solved 3D part | `export.vtu_or_glb_3d` | [Analyses on your part](analyses-on-your-part.md) |
| OpenUSD of a solved 3D part | `export.usd_3d` | [Analyses on your part](analyses-on-your-part.md) |
| URDF, MJCF, OpenUSD and ROS 2 of a robot | `export.robot_model`, `export.ros2_safety_node` | [Robot exports](robot-exports.md) |
| FMI 3.0 co-simulation unit (FMU) | `formamech export fmu`, `export.fmu` | [Advanced workflows](advanced-workflows.md) |
| ONNX | `formamech export onnx` | [Advanced workflows](advanced-workflows.md) |
| C99 for a controller | `export.c99_edge_runtime` | [Surrogate on a controller](c99-edge-runtime.md) |
| User material (UMAT) | `export.umat` | [UMAT export](umat-export.md) |

Names such as `export.umat` are harness capabilities: run them with `formamech agent invoke`, from an MCP client,
or from the Workbench page that offers them.
