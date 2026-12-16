# Loads from sensors, and a brief from words

Two ways to state what a part really carries, without typing every number into the brief by hand:

- **From its sensors.** A part already in service has strain gauges, a DIC camera or an optical fibre on it. The
  *sensor twin* finds the loads that explain those readings, the stress everywhere (not only where a gauge sits) with
  its spread, and says whether the readings are enough to tell.
- **From words.** "S355 bracket, bolted at the left end, 2 kN down at the free end, safety factor 2" is read into a
  proposed design brief, with every value linked to the words it came from.

Both end in the same place: a [design brief](design-brief-and-part-check.md) that the certified part check, the
analyses and an agent all use. Nothing is applied until you (or your agent) say so.

| Capability | Cost | What it does |
| --- | --- | --- |
| `identify.reconstruct_from_sensors_3d` | 1 factorization per support set | Loads and full field from sensor readings, with a verdict. |
| `identify.simulate_sensor_readings_3d` | 1 factorization | Places sensors on the part and writes the readings its brief would give, with noise. |
| `cad.propose_brief_from_text` | no solve | Reads a load case written in words into a proposed brief. |

In the Workbench: **Validate → Sensor readings of a part**, and **Geometry → How is it held and loaded? → Describe
the load case in words**. Over MCP, the prompts `sensors-to-certified-field` and `statement-to-brief` walk an agent
through each flow.

## 1. The sensor twin

### What goes in

A sensor file in the project, UTF-8, one of four layouts. Column names use the ASTM spelling *gage*. Positions are in the part's own coordinates (the frame of
the STEP file), in mm unless a column says `_cm`, `_m` or `_in`.

| Layout | Columns | Notes |
| --- | --- | --- |
| Gage table | `sensor_id, kind, x_mm, y_mm, z_mm, dx, dy, dz, value, unit` and optionally `sigma`, `gage_length_mm`, `group` | `kind` is `strain` or `displacement`; `(dx, dy, dz)` is the measuring direction. Strain units: `microstrain` (`ue`, `µε`), `strain`, `mm/m`, `%`. Displacement units: `mm`, `um`, `m`, `in`. |
| DIC points | `x_mm, y_mm, z_mm, ux_mm, uy_mm, uz_mm` and optionally `sigma_mm`, `point_id` | Each point gives three readings that are held out together. |
| Fibre line | `x_mm, y_mm, z_mm, microstrain` and optionally `sigma_microstrain`, `gage_length_mm` | The points of one fibre in order; the direction follows the fibre. |
| Observation JSON | a `formamech.observation-v1` document | What the readers produce, for exchange with other tools. |

`sigma` is the standard deviation of the measurement noise, in the unit of `value`. Without it, a fibre's noise is
estimated from second differences along it, and otherwise from the residual of the most flexible explanation; the
report says which was used.

The part also needs its clamped faces and its material. Both come from the design brief, so the usual order is:
import the part, save a brief (by clicking faces or in words), then bring the readings. The faces the brief loads are
the first candidates for where the load acts; name others with `candidate_load_faces`, and test other ways the part
could be held with `alternative_supports`.

### What it does

For each candidate explanation (a support set, one or two loaded faces, each carrying a force of any direction or a
pressure), the readings are fitted to exact linear FEM responses of your part: one factorization of the stiffness, one
back-substitution per unit load. The fit is Bayesian: a broad prior on every load, the stated noise, plus an
allowance for the error of the FEM model itself (2% of each reading by default, `model_error_fraction`), so a mesh
that is not perfect is not mistaken for a wrong explanation.

Explanations are compared on readings they did not see: five folds, each holding out a fifth of the sensors (the
three components of a DIC point stay together). An explanation whose loads the readings cannot pin down is not an
answer, however well it scores. Among the explanations that predict the held-out readings as well as the best one,
within the sampling noise of the score, the one with the fewest unknowns wins.

### What comes out

| Verdict | Means | What is written |
| --- | --- | --- |
| `IDENTIFIED` | One explanation, its loads fixed by the data, consistent with the noise, in the elastic small-strain range. | The field becomes the workspace's latest result, so export, the viewer and the surrogate capabilities use it. A proposed brief is returned. |
| `AMBIGUOUS` | Several equally simple explanations fit. The report says how far their peak stresses differ. | Report and twin fields only. A proposed brief for the first is returned, marked as one of several. |
| `REFUSED` | Too few readings, a load the sensors cannot see, an explanation they cannot single out, a misfit beyond the noise (the worst sensors are named), or a result past the allowable stress or small strain. | Report and twin fields only. |

Every result carries the loads with 90% bands, the peak von Mises stress and the safety factor with 90% bands (from
200 posterior draws), each sensor's measured and predicted value, the ranked explanations, the noise used and a
receipt. The fields file `results_3d/sensor_twin_fields.npz` holds the mean displacement and von Mises stress, their
spread, and `nodal_data_informed`: how much the readings fix the stress at each node (1 fixed by the data, 0 only the
prior). The viewer draws all of them.

**Use these loads as the design brief** saves the proposed brief; the certified check then answers "does the part
meet its target under the loads it really saw?".

### No readings yet

`identify.simulate_sensor_readings_3d` places gauges on the free faces (away from edges, from the loaded faces and
from the clamp, where the stress depends on the mesh), each along the direction the briefed load strains it most, and
writes their readings with noise to `identification/simulated_readings.csv`. The file says it is simulated. Reconstruct
from it to see whether a layout recovers the loads before anything is bonded: four gauges on a cantilever are
refused as too few, twelve recover the tip load within a few percent.

### Try it in five minutes

1. Geometry: **Generate sample** (box). In **Describe the load case in words** type
   `S355 bar clamped at the left end, 500 N down at the right end` and use the result.
2. Validate → **Sensor readings of a part** → *No readings yet?* → **Simulate readings** → **Use these readings**.
3. **Reconstruct**. The verdict should be `IDENTIFIED` with about -500 N on the right end, inside its band.
4. **Use these loads as the design brief**, then Certify → **Check the part**.

## 2. A brief from words

`cad.propose_brief_from_text` reads the statement against the faces of the imported part and returns the arguments of
`cad.set_design_brief_3d`, the words each value came from, what it assumed and what it could not read:

- `COMPLETE`: every piece was read and nothing was assumed.
- `NEEDS_CONFIRMATION`: complete, but something was assumed (a generic "steel" read as S355, "pinned" read as
  clamped, "the free end" read as the side across from the clamp, a comma read as a thousands separator, two forces on
  one face added). The Workbench highlights assumed words in amber.
- `INSUFFICIENT`: no support, no load, no material, or a load without a direction. The questions say what to add.

It reads forces (N, kN, MN, lbf, kip), pressures and stresses (Pa to GPa, bar, psi, ksi, N/mm²), masses (kg, turned
into their weight), explicit vectors `(100, -200, -400) N` and components `Fx = 100 N`; sides (left/right,
front/back, bottom/top, `x_min`, `-x face`), ends ("both ends", "the free end", "the tip"), holes ("the left hole")
and face tags (`face-0003`); directions (down, upward, to the right, `+y`, `in -z`, tension, compression, axial);
material presets and E, Poisson's ratio, allowable or yield stress; and the safety factor.

Directions follow the part's frame: left and right are -x and +x, front and back -y and +y, bottom and top -z and +z.
The ends of a part are the two sides of its longest dimension.

Every number with a unit in the text is either used, with its words shown, or listed as unused, so no number is
dropped silently. Angles, moments and loads per length are not turned into a brief; the reader asks for the force and
its direction instead. With a brief already saved, supports, loads and material the text does not mention are kept,
so "now 3 kN down at the right end" changes only the load.

The reader is deterministic and small on purpose. Any language model connected over MCP can call it, show the
person its findings and questions, and pass the confirmed brief on; nothing in FormaMech depends on a language model.

## 3. How these were checked (gate G1)

- **Synthetic twins.** Readings made on a mesh twice as fine as the one that explains them, with 2 µε noise, on a
  100 × 10 × 10 mm steel cantilever (`tests/identify/test_sensor_twin.py`). With twelve placed gauges the tip load was
  `IDENTIFIED` in every one of twelve noise draws, the vertical component within 1.5%, and the 90% bands held the true
  components about nine times in ten. Six gauges on one line, four gauges, gauges on the clamped face, a wrong support
  and a load past yield were all refused, and a pressure on either side face was reported as ambiguous with the peak
  stresses of both explanations.
- **Through the harness** on the generated box (`tests/identify/test_identify_capabilities.py`): simulate, reconstruct,
  apply the proposed brief; a refused run leaves the latest field alone.
- **Statements.** Twenty load cases on a bar and a lug, each written two ways (`tests/identify/data/statements_v0.json`).
  All 40 are read exactly, and no wrong brief is ever reported as complete. The statements were written by the
  developers, not collected from users, so the score shows how these phrasings are read, not how any user's text is.
- **Not yet checked on a real structure.** The public SUM4Re digital-twin dataset (CC-BY-4.0, Zenodo) is the planned
  first real check; it was not run for this release.

## 4. Limits

- Linear elastic, small strain, static loads. Each loaded face carries a uniform force or pressure; point loads,
  moments, bolt preload, contact and thermal strain are not among the explanations.
- The answer holds only for the explanations that were tested. A load on a face that is not a candidate can be
  explained by a wrong one; the held-out check catches many such cases, not all.
- Stress near a clamp or a sharp corner depends on the mesh. Keep gauges away from both, or expect a refusal that
  names them.
- A result is a numerical inference from the readings under the model, not a measurement of the field and not an
  experimental validation (`experimental_validation = false`).
