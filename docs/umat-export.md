# Neural materials as a user material (UMAT)

A material identified in FormaMech does not have to stay in FormaMech. The `export.umat` capability writes a
finite-strain hyperelastic neural material (`PolyconvexNeuralMaterial`, the `pann-…` artifact that
`identify.amortized_material` and the FEMU tools produce) as a Fortran 90 user material for 3D solid elements. There
are two targets, because Abaqus and CalculiX do not agree on the frame the stress is in (see
[Abaqus or CalculiX](#abaqus-or-calculix)): `abaqus`, the default, and `calculix`.

> **Epistemic scope (ASME V&V 10):** the check described below compares the generated Fortran with the PyTorch
> material at single material points. It is separate from testing in a solver and does not establish that
> the material describes a real specimen. For that, use `validate.experimental_vv10` on tests held back from
> calibration.

## The route

1. **Material page:** identify a material from a full-field measurement (or load one from the FEMU tools). The result
   is saved as a `.safetensors` artifact in the project.
2. **Deliver page, "Hand a material to your solver":** pick the artifact and export. The same call is
   `export.umat` over the CLI (`formamech agent invoke export.umat …`), the MCP server and the Python harness.
3. **Abaqus/Standard:** compile and link the `.f90` file, and paste the input-deck snippet into a one-element
   verification model before using it in a larger analysis.
   **CalculiX:** export with `"target": "calculix"` (the Deliver page has a target field), build CalculiX with the
   file linked in and run a one-element check, as described below.

```text
formamech agent invoke export.umat --workspace ./study --args-json \
  '{"material_path": "materials/identified.safetensors", "name": "rubber"}'
```

It writes three files to `exports/umat/` (or `output_dir`): `umat_<name>.f90`, `<name>_material.inp` and
`<name>_umat_report.json`. A CalculiX export has `_calculix` in the names (`umat_<name>_calculix.f90`, …), so both
targets can sit in one directory. The report holds the hashes of the material and of the source, the conventions and the
result of the check, and the capability's receipt is the SHA-256 of the source.

## What is in the file

* The weights of the input-convex network are embedded as `DATA` statements (the non-negative effective weights, in
  float64), so `PROPS` carries nothing. The snippet declares one placeholder constant because Abaqus wants at
  least one.
* One exact forward-mode pass through the network gives the energy and its gradient and Hessian with respect to the
  invariants `(I1, I2, J)`. The first Piola stress and the first elasticity tensor follow analytically, so the solver
  never sees a finite difference.
* `STRESS` is the Cauchy stress in Abaqus order (11, 22, 33, 12, 13, 23). With `target=calculix` it is the Cauchy stress
  in the corotational frame, `RᵀσR` with `F = R·U`.
* `DDSDDE` is the Abaqus finite-strain Jacobian: the Jaumann rate of the Kirchhoff stress divided by `J`, with
  engineering shear strains in the columns. It is symmetric to round-off for a hyperelastic law. With
  `target=calculix` it is rotated with `R` the same way.
* A deformation with `J <= 0`, a non-finite result or an element that is not a 3D solid sets `PNEWDT = 0.25`, which
  asks the solver for a smaller increment instead of handing it a stress.
* Both invariant bases of the neural material are supported (`coupled` and `isochoric_polyconvex`), at any width and
  depth.

## Abaqus or CalculiX

Abaqus stores the Cauchy stress of a solid element in the fixed global basis and rotates it before calling the
routine, so a routine that computes `σ` from `DFGRD1` returns the spatial stress. CalculiX's nonlinear Abaqus adapter
(material names starting with `ABAQUSNL`, `umat_abaqusnl.f`) works differently: it passes the routine the corotational
Cauchy stress `RᵀσR` and turns what comes back into a second Piola-Kirchhoff stress with `S = J·U⁻¹·s′·U⁻ᵀ`, which the
solver pushes forward with `F = R·U`. A routine that returns the spatial stress is therefore rotated twice. That is
right for a pure stretch (`R = I`) and wrong as soon as the deformation contains a rotation, for example a body that
turns, or shear and bending inside the part. This was reported from a one-element CalculiX 2.23 run, where `Sxx` and
`Syy` came out swapped at 30 degrees (30° + 30° = 60°), and reproduced here.

| | `target=abaqus` (default) | `target=calculix` |
|---|---|---|
| `STRESS` | spatial Cauchy stress | `RᵀσR`, the corotational Cauchy stress |
| `DDSDDE` | Jaumann rate of the Kirchhoff stress / `J` | the same tangent rotated with `R` |
| Deck | `*MATERIAL, NAME=<NAME>` | `*MATERIAL, NAME=ABAQUSNL_<NAME>` |
| Extra routine | none | `fm_pann_polar`: `R` from `DFGRD1` by a scaled Newton iteration, a cutback when it does not settle |

`R` comes from the deformation gradient the adapter passes in, so the file needs nothing but `DFGRD1`. The
material-point check of the `calculix` target compares both references rotated with `R` and also calls the routine at
`Q·F` for a random rotation `Q`: the corotational stress and tangent must not change (`max_relative_objectivity_error`).
An Abaqus file checked as a CalculiX target, and the other way round, fails that check.

CalculiX only calls a user material that is linked into the executable, so build CalculiX with the file in (the
Debian and Ubuntu source package, `apt-get source calculix-ccx`, builds with its own flags; use those) and link the
export ahead of the archive, where it takes the place of the stub `umat.f`. The routine keeps the name `umat`.

```text
gfortran -O2 -c umat_rubber_calculix.f90
gfortran -o ccx_rubber ccx_2.21.o umat_rubber_calculix.o ccx_2.21.a \
  -lspooles -lpthread -larpack -llapack -lblas -lm -fopenmp
```

`scripts/verify_umat_calculix.py --ccx-build <ccx src dir>` does this and runs the one-element checks below
(`FORMAMECH_CCX_BUILD` makes `tests/export/test_umat_calculix_solver.py` run it in the test suite).

**What was run (CalculiX 2.21 built from source, one C3D8 or C3D10 element, `NLGEOM`):**

* `F = Rz(θ)·diag(1.25, 0.9, 0.95)` prescribed at every node, θ = 0, 30, 60, 90 and −45 degrees. With `target=calculix`
  the stress at every integration point and the resultant nodal force on the loaded face agree with PyTorch to
  `4e-7` (the precision of the solver's printed output). The Abaqus file from the same material is right at 0 degrees
  and wrong by 71 % of the largest stress at 30 degrees (`Sxx` and `Syy` swapped) and by 52 % in the face force.
* A rotated equilibrium run (fixed face follows a rigid rotation, loaded face pulled along the rotated axis with free
  lateral motion, 20 increments): the stress at 30 and 60 degrees equals the rotated stress of the unrotated run to
  `1.1e-4`, with 40, 41 and 45 Newton iterations for 0, 30 and 60 degrees. The Abaqus file gives 12 % and 80 % errors
  and 54 and 91 iterations.

## The material-point check

When a Fortran compiler (`gfortran`, `ifx` or `ifort`) is on the path, the export compiles the file into a shared
library and calls the `UMAT` at 24 random finite deformations (rotations and stretches between about 0.6 and 1.7).
It compares

* the stress with the PyTorch Cauchy stress, and
* `DDSDDE` with a central difference of the PyTorch Kirchhoff stress for a symmetric strain increment
  `F' = (I + ε) F`, which is how Abaqus defines the Jacobian,

and requires the stress to agree to `1e-9` and the tangent to `1e-6`, both relative to the largest value seen. It also
checks that `J <= 0` triggers the cutback. The measured agreement on the networks used in the tests is about `1e-15`
for the stress and `2e-10` for the tangent (limited by the finite-difference reference). A failed check raises an
error after the report is written, so a bad export is never mistaken for a good one. Without a compiler the export
still writes the files and the report says `not_run`; the Workbench shows "not checked" in that case.

## What it does not do

* **3D solid elements only.** Plane stress, shells and beams are refused with a cutback request.
* **Hyperelastic and stateless.** The stateful viscoelastic neural material (`StatefulNeuralMaterial`) has no
  solver export yet: its implicit update would have to be ported to Fortran with its own algorithmic tangent.
* **No energy output.** `SSE`, `SPD` and `SCD` are not set, so the solver's energy balance (`ALLSE`) does not include
  this material.
* **Abaqus integration not yet verified.** An Abaqus/Standard one-element stretch, rotated stretch, and a
  traction-driven convergence test are still needed. The numerical material-point tangent check is not a solver run.
* **CalculiX: the `calculix` target only, and what was run is narrow.** The `abaqus` file must not be used in
  CalculiX (see above). The `calculix` target was run in CalculiX 2.21, not in 2.23 where the problem was first
  seen, in one-element tests with C3D8 and C3D10 and a random-weight network; the adapter source was read in 2.21 only.
  Not covered: `*ORIENTATION` (the adapter would rotate the stress with a local system the routine cannot see, so
  do not combine them), thermal strains and models with many elements. Newton's behaviour is checked through iteration counts, not through the tangent itself.
* **Units.** The numbers are in the units of the identified material. A material identified in MPa and mm belongs in
  an N-mm-MPa model.

## Python

```python
from piginot.export import export_pann_umat
from piginot.materials.neural_polyconvex import load_neural_material

material = load_neural_material("materials/identified.safetensors")
report = export_pann_umat(material, "exports/umat", name="rubber")
assert report["parity"]["status"] in {"verified", "not_run"}
```
