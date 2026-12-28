# Elastomer bushing: calibrate, check on held-out runs, export

A rubber-metal bushing is a rubber sleeve bonded between two metal tubes. Its dynamic stiffness and
its damping depend on how far and how fast it is moved, and that is what a suspension, engine-mount
or robot-joint model needs from it. This workflow takes a bushing from geometry to a material your
solver can use, calibrated on component tests and checked on tests it did not see:

1. **Geometry.** `cad.generate_bushing_3d` meshes a member of a parametric bushing family (sleeve
   radii, length, optional kidney voids) into the project's 3D workspace, with the sleeves tagged and
   the boundary conditions seeded (outer sleeve fixed, inner sleeve driven). Every 3D analysis runs on
   it, like on any imported part.
2. **Calibrate and check.** `validate.calibrate_bushing_twin` fits a component twin on part of a
   dynamic test matrix and reports its error on the rest, with error bounds. On the project's bushing
   it also derives a Prony material card checked with 3D FEM, and the steady temperature rise at an
   operating point.
3. **Export.** `export.bushing_material` writes the card for Abaqus (native keywords), the same law as
   a small-strain UMAT for CalculiX or any solver with the Abaqus interface, compiled and compared
   with FormaMech, and the twin itself as a force-element card.

In the Workbench all three are on the **Elastomer bushing** page (rail group *Workflows*); the
Geometry, Validate and Deliver pages link to it. The same page also goes the other way: from a target
dynamic stiffness and loss factor to a part that has them, see
[Bushing for a target hysteresis](bushing-design-for-hysteresis.md). The temperature field appears in the 3D viewer on
the Analysis page as `nodal_temperature_rise_k`.

> **What this is and is not.** This is a *calibrated-and-held-out* check: the twin is fitted to part
> of the tests of one specimen and compared with the other runs of the same specimen. It is not a
> prediction of a bushing from its drawing and coupon tests, and it is not an ASME V&V 10 blind
> validation. The bundled data cannot show Mullins softening (no virgin loading is documented),
> friction against the housing (the bushings are pressed in and do not slip) or self-heating (there
> is no temperature channel): the temperature rise is a model prediction. Every result carries this
> statement and the list of what it cannot test.

## 1. The data

The bundled table comes from the Paderborn rubber-metal bushing dataset
([Schütte and Wohlleben, 2025, doi:10.5281/zenodo.14851317](https://doi.org/10.5281/zenodo.14851317),
CC BY 4.0), used as published. Four passenger-car bushings were driven radially with harmonic
displacement at 8 amplitudes (0.04 to 0.30 mm) and 21 frequencies (2 to 100 Hz), 3 specimens each
of bushings 1 and 2 and 2 specimens in two directions each of bushings 3 and 4: 2,352 dynamic runs,
plus quasi-static loops of about 1 mm at 0.05 Hz.

`scripts/fetch_paderborn_bushings.py` downloads the four archives (about 2.2 GB), refuses any file
whose MD5 differs from the one Zenodo publishes, and reduces every run to its first harmonic:

- force 5 kN/V; the displacement gain is matched to the nominal amplitude of the 2 Hz run of each
  amplitude folder (the dataset's own scripts fit the gain phase-locked to the trigger, which gives 1
  to 2 % less, and the table records both);
- the steady second half of each 10 s record, linear trend removed;
- the excitation frequency estimated per run (the rig runs below nominal at high frequency, for
  example 90.9 Hz for a nominal 95 Hz);
- dynamic stiffness `|F1|/|s1|` and loss angle `arg(F1/s1)`, with the force's third harmonic as a
  measure of nonlinearity; overrange samples are dropped and counted.

The result is a 1 MB JSON table in `piginot/datasets/data`, with the attribution and the list of
changes beside it. The raw signals are not in the repository.

Your own tests work the same way: a CSV with the columns `amplitude_mm`, `frequency_hz`,
`dynamic_stiffness_n_per_mm`, `loss_angle_deg` (optionally `specimen` and `direction`).

## 2. The twin

The physics part is a generalised Berg model: a spring, Maxwell arms (relaxation times 0.1 ms to
1 s) for the frequency dependence, and Jenkins slip elements for the amplitude dependence (the Payne
effect and the rate-independent part of the damping). Its first-harmonic stiffness is linear in the
element stiffnesses, so the fit is a non-negative least-squares problem with residuals scaled by the
targets. The describing function agrees with a time-domain simulation of the same elements to
better than 0.1 %.

On top sits a bounded data correction: a low-order polynomial in log amplitude and log frequency
on the stiffness and on the loss factor, capped at 25 %, and used only inside the calibrated
amplitude and frequency range. The range allows 2 % beyond each bound, because measured amplitudes
and frequencies sit slightly off the nominal settings. Outside it, the twin falls back to the
physics part for everything it reports (stiffness, loss factor, heat power and the temperature
rise at that operating point), and the Workbench says so. The fallback is an extrapolation of the
physics part, not a validated prediction.

The split is decided by position before any fit: the *amplitude-interleaved* split holds out the
interior amplitudes 0.08, 0.12 and 0.20 mm (63 of 168 runs); the *frequency-interleaved* split holds
out every third frequency (56 runs); the *specimen* split calibrates on the named specimen (`specimen`, the first by default) and
checks its siblings in the same direction. Split-conformal bounds come from refits that leave one interior amplitude (or frequency)
of the calibration runs out; the held-out coverage is reported next to them, because runs of one
specimen are not exchangeable in the strict sense.

## 3. Results on the published data

Targets: dynamic stiffness within 5 % and loss factor within 10 % on runs the twin did not see.
The table and the counts below are written from the results by
`python scripts/benchmark_paderborn_bushings.py --write`, and a test fails when they differ. The table is the
amplitude-interleaved split.

<!-- benchmark:begin, written by scripts/benchmark_paderborn_bushings.py -->

| Bushing | Specimen | Stiffness max (%) | Loss factor max (%) | Loss factor runs within 10 % | Physics only: stiffness max (%) | loss factor max (%) |
| --- | --- | --- | --- | --- | --- | --- |
| bush1 | DYN1 | 2.7 | 15.5 | 95 % | 5.6 | 17.1 |
| bush1 | DYN2 | 2.4 | 15.8 | 95 % | 5.1 | 17.0 |
| bush1 | DYN3 | 1.4 | 7.7 | 100 % | 5.1 | 12.6 |
| bush2 | DYN1 | 3.5 | 32.8 | 86 % | 5.3 | 35.3 |
| bush2 | DYN2 | 0.8 | 4.9 | 100 % | 4.4 | 8.1 |
| bush2 | DYN3 | 3.6 | 8.0 | 100 % | 8.8 | 8.3 |
| bush3 | DYN1_X | 2.2 | 7.6 | 100 % | 6.6 | 16.3 |
| bush3 | DYN1_Y | 1.2 | 4.2 | 100 % | 6.9 | 12.5 |
| bush3 | DYN2_X | 4.0 | 8.7 | 100 % | 6.4 | 14.3 |
| bush3 | DYN2_Y | 2.0 | 37.6 | 97 % | 4.3 | 34.8 |
| bush4 | DYN1_X | 1.1 | 7.5 | 100 % | 6.5 | 8.3 |
| bush4 | DYN1_Y | 3.5 | 9.4 | 100 % | 6.5 | 8.0 |
| bush4 | DYN2_X | 0.9 | 7.0 | 100 % | 3.3 | 8.2 |
| bush4 | DYN2_Y | 1.8 | 10.3 | 98 % | 5.4 | 9.9 |

What this shows:

- **Dynamic stiffness meets the 5 % target on every held-out run of all 14 specimen and direction
  sets** (largest error 4.0 %). A test keeps it that way.
- **The loss factor meets 10 % on every held-out run in 9 of the 14 sets**, and on 86 to 98 % of the
  runs in the others. 15 of the 18 missed runs are at 80 Hz or above, where the measured loss
  factor of some specimens bends away from its trend (bush3 DYN2_Y and bush2 DYN1, up to 38 %); the twin follows
  the trend. Whether that is the rubber or the rig is not something this data can decide.
- The data correction improves on the physics part, which alone misses the stiffness target in 11 of
  the 14 sets.
- The frequency-interleaved split gives the same picture (stiffness within 4.8 % everywhere).
- **Specimen to specimen is outside the targets.** Calibrated on one specimen and checked on its
  siblings, the stiffness error reaches 3 to 11 % and the loss factor error 9 to 71 %: two
  nominally identical bushings differ by more than the targets. A twin is a twin of the part it was
  calibrated on. (2 sibling runs fall outside the calibrated range and get the physics part alone.)

### Against plain interpolation

The baseline draws a straight line between the two calibration runs next to each held-out run, along the
amplitude or frequency that was held out. It has no model and answers nothing outside the tested settings.

| Held out | Method | Runs meeting both targets | Mean stiffness error (%) | Mean loss factor error (%) |
| --- | --- | --- | --- | --- |
| Three amplitudes | Physics part alone | 810 of 882 | 2.36 | 4.02 |
| Three amplitudes | Twin (hybrid) | 864 of 882 | 0.62 | 2.77 |
| Three amplitudes | Interpolation | 877 of 882 | 0.77 | 1.02 |
| Every third frequency | Physics part alone | 674 of 784 | 2.53 | 4.50 |
| Every third frequency | Twin (hybrid) | 764 of 784 | 0.54 | 2.29 |
| Every third frequency | Interpolation | 772 of 784 | 0.33 | 1.31 |

**Plain interpolation meets both targets on more held-out runs than the twin, on both splits.** If
you only need stiffness and loss factor between the settings of a full test grid, interpolate. The twin
is what the workflow builds its hysteresis loops and solver material card on.

<!-- benchmark:end -->

### Outside the calibrated range

**Extrapolation fails, and is shown failing.** The quasi-static loops (about 1 mm at 0.05 Hz, far
outside the calibrated range) are drawn against the physics part, which gives 13 kN/mm against a
measured 17 to 19 kN/mm, and a loss angle of 14° against 5 to 12°. The quasi-static loss angle also
falls from 12° to 5° over repeated runs, a sign of conditioning.

## 4. From the twin to a material card, and the temperature

The Paderborn data give no dimensions, so the workflow uses an assumed bushing (inner radius 15 mm,
outer 23 mm, length 60 mm, Poisson ratio 0.495), which you change to your own drawing. On that
geometry:

- a small-strain 3D FEM gives the shape factors of the five rigid sleeve motions (radial x and y,
  axial, torsional, conical). The torsional rate agrees with the exact formula
  `4 pi G L / (1/r_i^2 - 1/r_o^2)`; voids make the two radial rates differ;
- the implied shear modulus of bush1 is 2.1 MPa, inside the range checked as plausible for filled
  rubber (0.3 to 3 MPa); outside it the result says to check the geometry;
- a Prony series in shear (bulk elastic) is fitted at the design amplitude, then corrected once
  against a 3D complex-modulus FEM, because only the shear part relaxes. For bush1 DYN1 the FEM
  reproduces the twin to 3.8 % in stiffness and 7.6 % in loss factor over 2 to 100 Hz (from the
  shape factor alone the loss factor was 13 to 23 % off). The card is amplitude matched: the
  amplitude dependence stays in the twin. When a Prony series cannot carry the damping (much
  friction-like loss), the result says so;
- at 0.1 mm and 20 Hz the twin dissipates 1.45 W; released where the FEM puts the loss, with the
  sleeves as heat sinks and convection on the free rubber, the steady peak temperature rise is
  1.3 K. This is a prediction only.

The 3D solves use a symmetric minimum-degree factorisation; the whole calibration with the material
card and the temperature field takes about 15 s on the default mesh (13,000 degrees of freedom).

## 5. Export

`export.bushing_material` writes into `exports/bushing/`:

| File | For |
| --- | --- |
| `<name>_abaqus.inp` | Abaqus: `*HYPERELASTIC, NEO HOOKE, MODULI=INSTANTANEOUS` and `*VISCOELASTIC, TIME=PRONY`, no user code |
| `<name>_umat.f90` | The same law as a small-strain Abaqus-interface UMAT (exact exponential update per branch, consistent tangent, six state variables per branch) |
| `<name>_calculix.inp` | CalculiX deck snippet: material `ABAQUS_<NAME>` for CalculiX's small-strain Abaqus adapter, with `*DEPVAR` |
| `<name>_twin.json` | The twin with its calibrated range, the rule for using it and its claim, for multibody force elements |

With gfortran on the path the UMAT is compiled and driven along a strain path next to a NumPy
implementation of the same update; the stresses agree to about 1e-16. That checks the generated
code at a material point; it has not been run inside Abaqus or CalculiX. The neural hyperelastic
UMAT of [Neural materials as a user material](umat-export.md) is a separate, finite-strain export.

## 6. Use it from code

```python
from piginot.harness import FormaMechAgentHarness

h = FormaMechAgentHarness("./study")
h.invoke(
    "cad.generate_bushing_3d",
    {"inner_radius_mm": 15, "outer_radius_mm": 23, "length_mm": 60},
)
env = h.invoke(
    "validate.calibrate_bushing_twin", {"bushing": "bush1", "specimen": "DYN1"}
)
print(env.result["claim"]["statement"])
h.invoke("export.bushing_material", {"name": "bush1"})
```

The same capabilities run from `formamech agent invoke` and over MCP.

## 7. Limits

- Calibrated and held out on one specimen; not a geometry-plus-coupon prediction, not blind.
- Radial direction only (the dataset); the other sleeve motions come from the FEM shape factors of an
  assumed geometry, not from tests.
- Small strain, amplitudes up to 0.3 mm; the material card is linear viscoelastic at one amplitude.
- Mullins softening, housing friction and the temperature rise are not in the data.
- The UMAT is checked at a material point, not in a solver run.
