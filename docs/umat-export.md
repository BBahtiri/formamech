# Neural materials in Abaqus and CalculiX (UMAT)

A material identified in FormaMech does not have to stay in FormaMech. The `export.umat` capability writes a
finite-strain hyperelastic neural material (`PolyconvexNeuralMaterial`, the `pann-…` artifact that
`identify.amortized_material` and the FEMU tools produce) as a Fortran 90 user material for 3D solid elements, so the
solver of record can run the same law.

> **Epistemic scope (ASME V&V 10):** the check described below compares the generated Fortran with the PyTorch
> material at single material points. It does not run inside Abaqus or CalculiX, and it says nothing about whether
> the material describes a real specimen. For that, use `validate.experimental_vv10` on tests held back from
> calibration.

## The route

1. **Material page:** identify a material from a full-field measurement (or load one from the FEMU tools). The result
   is saved as a `.safetensors` artifact in the project.
2. **Deliver page, "Hand a material to your solver":** pick the artifact and export. The same call is
   `export.umat` over the CLI (`formamech agent invoke export.umat …`), the MCP server and the Python harness.
3. **Your solver:** compile and link the `.f90` file, and paste the input-deck snippet into the model.

```text
formamech agent invoke export.umat --workspace ./study --args-json \
  '{"material_path": "materials/identified.safetensors", "name": "rubber"}'
```

It writes three files to `exports/umat/` (or `output_dir`): `umat_<name>.f90`, `<name>_material.inp` and
`<name>_umat_report.json`. The report holds the hashes of the material and of the source, the conventions and the
result of the check, and the capability's receipt is the SHA-256 of the source.

## What is in the file

* The weights of the input-convex network are embedded as `DATA` statements (the non-negative effective weights, in
  float64), so `PROPS` carries nothing. The snippet declares one placeholder constant because Abaqus wants at
  least one.
* One exact forward-mode pass through the network gives the energy and its gradient and Hessian with respect to the
  invariants `(I1, I2, J)`. The first Piola stress and the first elasticity tensor follow analytically, so the solver
  never sees a finite difference.
* `STRESS` is the Cauchy stress in Abaqus order (11, 22, 33, 12, 13, 23).
* `DDSDDE` is the Abaqus finite-strain Jacobian: the Jaumann rate of the Kirchhoff stress divided by `J`, with
  engineering shear strains in the columns. It is symmetric to round-off for a hyperelastic law.
* A deformation with `J <= 0`, a non-finite result or an element that is not a 3D solid sets `PNEWDT = 0.25`, which
  asks the solver for a smaller increment instead of handing it a stress.
* Both invariant bases of the neural material are supported (`coupled` and `isochoric_polyconvex`), at any width and
  depth.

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
* **Not run in Abaqus or CalculiX.** The convention of `DDSDDE` follows the Abaqus documentation and is checked
  against its numerical definition, but the file has not been run inside either solver here. Abaqus needs a licence,
  and CalculiX only runs a user material if its executable is rebuilt with the subroutine linked in and the routine
  renamed to what that build expects. Run a one-element patch test in your solver before relying on it.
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
