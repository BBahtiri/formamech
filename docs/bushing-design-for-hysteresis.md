# Bushing for a target hysteresis: from the behaviour to the part

The [elastomer bushing workflow](elastomer-bushing.md) goes from a bushing to its behaviour:
calibrate a twin on component tests, derive a material card, export it. This page goes the other
way. You say what the bushing must do (its dynamic stiffness and loss factor at an amplitude and a
few frequencies) and the space it must fit in, and FormaMech finds parts that do it: sleeve radii,
length, kidney voids and the rubber, each checked with 3D FEM. The part you pick becomes the
project's part, with a mesh, a material card, a STEP file of the rubber body and the steady
temperature rise, so the analysis, export and delivery steps pick it up.

Two capabilities, both on the **Elastomer bushing** page (step 3, *Or the other way round*), from
`formamech agent invoke` and over MCP:

1. `design.bushing_for_hysteresis` searches and verifies the candidates and writes
   `bushing_design/runs/<receipt>.json` (this search, kept), `bushing_design/design.json` (a copy
   of the latest) and `candidates.csv`.
2. `design.adopt_bushing_design` makes one verified candidate the project's part.

> **What this is and is not.** A *numerical design*: every number about a candidate is a 3D
> complex-modulus FEM of a geometry that has not been built, with rubber inferred from calibrated
> component tests. Nothing about the designed part is measured. Build and test it before relying on
> it. The result lists what it cannot test.

## 1. The target

Targets are dynamic stiffness `|K*|` (N/mm) and, optionally, loss factor `tan δ` at one amplitude,
for up to eight frequencies and load cases (`radial_x`, `radial_y`, `axial`). They come from one of:

- `typed`: numbers you type in, for example from a specification;
- `bundled_twin`: read off a twin of one of the bundled Paderborn bushings (*a part that behaves like
  bush1*), at the frequencies you name;
- `project_twin`: read off the twin you calibrated in step 2 of the bushing page.

Each target is stored as a window `value × (1 ± tolerance)`, 5 % on stiffness and 10 % on loss
factor by default. A twin target outside the twin's calibrated amplitude or frequency range is
refused.

## 2. The rubber

The Paderborn tests give the behaviour of four bushings, not of their rubber. FormaMech infers a
compound from each calibrated twin, on the assumed reference geometry of the bushing workflow
(inner radius 15 mm, outer 23 mm, length 60 mm):

- the complex shear modulus is `G*(f, γ) = c(f) · K_twin(γ · t_ref, f)`, the twin's complex stiffness at
  the same nominal shear strain `γ = amplitude / wall thickness`, times a complex shape factor `c(f)`;
- `c(f)` is found by a secant iteration until a 3D complex-modulus FEM of the reference bushing
  reproduces the twin; the residual is about 1e-6 at every frequency;
- the bulk modulus is elastic and follows from the Poisson ratio (0.495 by default).

Mapping the amplitude through the nominal shear strain keeps the Payne effect (the rubber softening
and damping more with strain) when the wall gets thinner or thicker. A compound is kept in
`materials/compounds/<name>.json`, keyed by a hash of the twin, geometry, Poisson ratio and mesh, so
it is inferred once per project. `compounds: ["project"]` uses the compound of your own calibration.

Each compound may be made harder or softer by a scale `s` within `scale_range` (0.5 to 2 by
default). Scaling `G` and `K` together scales the stiffness of a part exactly by `s`, so `s` has a
closed form and the loss factor does not depend on it: **the loss factor comes from the choice of
compound and the geometry, the stiffness from the hardness and the geometry.**

## 3. The search

1. **Shortlist the compounds.** Every compound is evaluated on the centre of the design space. The
   ones whose loss factor is within twice its tolerance are kept (at most `max_compounds`); if none
   is, the closest is kept and the result says so.
2. **Screen.** `n_screen` geometries from a Halton sequence over the space (inner and outer radius,
   length, void half angle in 15° steps), each with every shortlisted compound, on a coarse mesh.
3. **Refine.** `n_refine` more in a box of ±30 % around the best.
4. **Verify.** The best `n_verify` on the design mesh (3 × 24 × 6 TET10 elements), with the RMS
   shear strain of the rubber from the FEM field.
5. **Check the solver.** The best part is solved again with a direct factorisation.

Each candidate gets a verdict: `PASS` (every target in its window), `NEAR_MISS` (within twice the
windows) or `FAIL`, with reasons such as *the stiffness needed ×2.4, outside the allowed range: the
rubber has to change*. Verified candidates are ranked by `rank_by`: `lowest_strain` (default, the
part that works its rubber least), `least_rubber` or `closest`.

The fast solver factorises the real matrix `g · A_dev + A_vol` once per geometry and solves the
complex system with preconditioned GMRES; it agrees with the direct solver to about 1e-10. The whole
search takes 30 to 50 s on a laptop CPU, plus about 25 s the first time the bundled compounds are
inferred. It charges 6 FEM solve units by default and stops cleanly at the call's time limit.

## 4. An example

*A bushing that behaves like bush1 at 0.1 mm and 5, 20 and 60 Hz, in a smaller package: outer
radius 18 to 21 mm instead of 23, length 30 to 60 mm, inner radius 15 mm.*

- 15 parts evaluated, 3 verified on the design mesh, all three `PASS`.
- The best (lowest strain) is 15.0 / 20.9 mm, 51.8 mm long, in the bush1 compound scaled by 0.74:
  largest stiffness error 0.4 %, largest loss factor error 8.2 %, RMS shear strain 5.6 %, 34 cm³ of
  rubber. Its shear modulus is 1.44 MPa at 5 Hz, inside the plausible range for filled rubber.
- The coarse screening mesh and the design mesh differ by 0.3 %; the fast and the direct solver by
  8e-11.

The result shows `|K*|(f)` and `tan δ(f)` of the designed part against the targets and the twin, the
hysteresis loops and the energy lost per cycle (61.5 mJ asked, 57.2 mJ designed at 5 Hz), the part
away from the design amplitude, why each compound was or was not tried, and every part of the
search.

## 5. Make it the project's part

`design.adopt_bushing_design` (the *Make it the project's part* button) takes a verified candidate
and:

- meshes it into the project's 3D workspace with the bushing generator (sleeves tagged, outer sleeve
  fixed, inner sleeve driven);
- fits a Prony card for the compound at the design amplitude and checks it with the direct solver
  against the targets;
- writes the rubber body as STEP (`geometry_3d/bushing_design.step`, true cylinders and the voids as
  meshed; 1.2 % more volume than the 24-sided mesh), with the `cad-gpl` extra;
- solves the steady temperature rise at the first target (`nodal_temperature_rise_k` on the
  Analysis page) and writes `materials/bushing_design.json`, which `export.bushing_material` then
  exports like a calibrated card. The export says it is a designed part: a material card only, no
  component twin.

It refuses a design file whose receipt does not match, a design file that holds another search than
the one named by `design_receipt_sha256` (the Workbench always names it), a candidate that was not
verified, and replacing a project part that is not a bushing.

**The card is not the design.** A Prony series is linear viscoelastic: its loss factor rises and
falls with frequency, while filled rubber also has a rate-independent, friction-like loss that the
search uses in full. In the example the card reproduces the stiffness to 2.7 % but the loss factor
only to 14.7 %, and the result says so (*material card only close to the targets*). The design meets
the targets; a linear viscoelastic model of it in another solver does so only this closely.

## 6. Searches an agent ran

An agent can run the search over MCP on the same project the Workbench has open:

```bash
formamech mcp serve --workspace <project folder>
```

The MCP server joins the project's session instead of starting its own, so the agent's calls land in
the same hash-chained ledger as yours, marked with the client that made them (`mcp` and the name the
MCP client gave in `initialize`). Step 3 of the bushing page lists every search of the project under
*Design searches in this project*, with who ran it, what it asked for and its receipt. An agent's
newest search opens by itself: its loops, its verified candidates, and *Make it the project's part*,
which adopts that exact search (the request names its file and its receipt). A part the agent
adopted is shown as taken over, and step 4 exports its card.

The harness keeps the result of every successful call in `.formamech-agent/results/<sha256>.json`
and writes that hash on the ledger entry. The Workbench shows a kept result only when its bytes
still hash to it; an edited one is withheld and the page says so. See
[One project, many clients](architecture_interoperability.md#5-one-project-many-clients).

## 7. The bulk modulus

The rubber is assumed nearly incompressible, Poisson ratio 0.495, both when the compound is inferred
and when a part is solved. The assumption mostly cancels in stiffness (the hardness scale absorbs
it) but not in loss factor, because the elastic bulk part dilutes the shear damping by an amount that
depends on the wall. For the example part, and for a thin-walled one (same targets):

| Part | Poisson ratio | Hardness scale | Largest stiffness error | Largest loss factor error |
| --- | --- | --- | --- | --- |
| 15.0 / 20.9 mm, 51.8 mm | 0.490 | 0.77 | 0.5 % | 11.7 % |
| 15.0 / 20.9 mm, 51.8 mm | 0.495 | 0.73 | 0.4 % | 8.5 % |
| 15.0 / 20.9 mm, 51.8 mm | 0.499 | 0.68 | 0.3 % | 3.2 % |
| 15 / 18 mm, 60 mm | 0.490 | 0.24 | 1.7 % | 56.7 % |
| 15 / 18 mm, 60 mm | 0.495 | 0.19 | 1.5 % | 51.3 % |
| 15 / 18 mm, 60 mm | 0.499 | 0.12 | 1.0 % | 30.4 % |

So a few percent of loss factor on a 6 mm wall, more on thin walls, can move a part across its
window. If you know the bulk modulus of your rubber, set `poisson_ratio`. (Numbers from the design
mesh with the dimensions rounded as shown and the compound inferred at each ratio; the thin-walled
part needs a scale outside the default range and is shown only for the trend.)

## 8. Use it from code

```python
from piginot.harness import FormaMechAgentHarness

h = FormaMechAgentHarness("./study")
env = h.invoke(
    "design.bushing_for_hysteresis",
    {
        "target_source": "bundled_twin",
        "target_bushing": "bush1",
        "target_frequencies_hz": [5, 20, 60],
        "amplitude_mm": 0.1,
        "outer_radius_range_mm": [18, 21],
        "length_range_mm": [30, 60],
    },
)
print(env.result["claim"]["statement"])
h.invoke("design.adopt_bushing_design", {})  # the best verified part
h.invoke("export.bushing_material", {"name": "designed"})
```

Typed targets look like
`{"targets": [{"frequency_hz": 20, "dynamic_stiffness_n_per_mm": 24000, "loss_factor": 0.1}]}`.

## 9. Limits

- Nothing about the designed part is measured; it is FEM with an inferred compound.
- The bundled compounds are inferred on an assumed geometry, because the Paderborn data give no
  dimensions. With your own calibrated bushing and its real drawing, `compounds: ["project"]` removes
  that assumption.
- Scaling a compound keeps its loss factor and amplitude dependence. Real stiffer grades usually damp
  more, so a scale far from 1 is less trustworthy than one near it.
- Small strain and linear viscoelastic per amplitude: the amplitude dependence enters through the
  nominal shear strain, not through a nonlinear FEM.
- The bulk modulus is assumed (section 6).
- Mullins softening (first-cycle targets), housing friction and temperature are not part of the
  search.
- The exported Prony card carries the design only as closely as its card check says.
