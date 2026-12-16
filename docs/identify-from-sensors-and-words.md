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

The part also needs its supports and its material. Both come from the design brief, so the usual order is:
import the part, save a brief (by clicking faces or in words), then bring the readings. A support is a clamp (x, y and
z held) or a pin or roller that holds only some directions: in the brief a face with role `supported` and
`"fixed": ["y", "z"]`, and in the capability arguments `supported_faces: ["face-0051:yz"]`. Model a beam on a pin as a
pin, not as a clamp; on the SUM4Re beam below, clamping both column feet made the model 30 to 70% too stiff. The faces
the brief loads are the first candidates for where the load acts; name others with `candidate_load_faces`, and test
other ways the part could be held with `alternative_supports` (each a list of faces, `tag` or `tag:yz`).

### What it does

For each candidate explanation (a support set, one or two loaded faces, each carrying a force of any direction or a
pressure), the readings are fitted to exact linear FEM responses of your part: one factorization of the stiffness, one
back-substitution per unit load. The fit is Bayesian: a broad prior on every load, the stated noise, plus an
allowance for the error of the FEM model itself, so a mesh that is not perfect is not mistaken for a wrong
explanation. Without a calibration the allowance is assumed, 2% of each reading (`model_error_fraction`). A real
structure is usually further off than that; measure it with a test under known loads (below).

Explanations are compared on readings they did not see: five folds, each holding out a fifth of the sensors (the
three components of a DIC point stay together). An explanation whose loads the readings cannot pin down is not an
answer, however well it scores. Among the explanations that predict the held-out readings as well as the best one,
within the sampling noise of the score, the one with the fewest unknowns wins.

Simplicity is a preference, not evidence. So the winner is only `IDENTIFIED` when no other explanation that also fits
the readings, and is not rejected by the held-out check or cannot be checked with this few readings, moves a load or
the peak stress by more than the winner's own 90% band (plus the model error). Otherwise the verdict is `AMBIGUOUS`
and names that explanation, its peak stress and the loads that differ. On the SUM4Re beam this rule turned 13
confident wrong answers (a third jack missed, the prop state mixed up) into ambiguous ones.

### What comes out

| Verdict | Means | What is written |
| --- | --- | --- |
| `IDENTIFIED` | One explanation, its loads fixed by the data, consistent with the noise, in the elastic small-strain range. | The field becomes the workspace's latest result, so export, the viewer and the surrogate capabilities use it. A proposed brief is returned. |
| `AMBIGUOUS` | Several equally simple explanations fit, or another explanation the readings cannot rule out gives different loads or a different peak stress. The report names it (`plausible_alternatives`) and says how far the peak stresses differ. | Report and twin fields only. A proposed brief for the first is returned, marked as one of several. |
| `REFUSED` | Too few readings, a load the sensors cannot see, an explanation they cannot single out, a misfit beyond the noise (the worst sensors are named), or a result past the allowable stress or small strain. | Report and twin fields only. |

Every result carries the loads with 90% bands, the peak von Mises stress and the safety factor with 90% bands (from
200 posterior draws), each sensor's measured and predicted value, the ranked explanations, the noise used and a
receipt. The fields file `results_3d/sensor_twin_fields.npz` holds the mean displacement and von Mises stress, their
spread, and `nodal_data_informed`: how much the readings fix the stress at each node (1 fixed by the data, 0 only the
prior). The viewer draws all of them.

**Use these loads as the design brief** saves the proposed brief; the certified check then answers "does the part
meet its target under the loads it really saw?".

### Calibrate with a test under known loads

`identify.calibrate_sensor_twin_3d` takes readings taken while known loads acted on the part: a proof-load test, a lab
test with load cells, a crane lifting a known weight. For each test it compares the readings with the model under
those loads and returns:

- `response_scale`: how many times the model's reading the part reads, one factor for all sensors (a modulus or a gage
  factor the model does not have);
- `model_error_fraction`: what is left after that factor, less the sensor noise, as a share of each reading, found by
  maximum likelihood so readings the noise swamps count little;
- the same share per sensor, for sensors with ten or more readings.

It writes `identification/sensor_twin_calibration.json`. From then on `identify.reconstruct_from_sensors_3d` uses the
scale and the per-sensor model error for this part (same geometry, same modulus); `use_calibration: false` turns it
off, and an explicit `model_error_fraction` overrides it. The report says which calibration it used, and the Workbench
says whether the bands rest on a measured or an assumed model error. Loads default to the brief's, times
`load_scale`; each test can name its own loads and supports, so tests with and without a prop go into one
calibration. On Validate → **Sensor readings of a part**, *Have readings under known loads?* calibrates from one
uploaded test at a share of the brief's loads.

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
- **A real structure: the SUM4Re beam.** A reclaimed IPE 200 steel beam, 4.9 m, on two stub columns, loaded by three
  hydraulic jacks with load cells and read by four fibre-optic strain channels on the bottom flange, in six tests with
  and without a removable prop (J. C. Jiménez Fernández and M. Ezquerro, [doi:10.5281/zenodo.22686007](https://doi.org/10.5281/zenodo.22686007),
  CC-BY-4.0). Same geometry as [Study 3](open-source-3d-studies.md), TET10 mesh at 64 mm, E = 210 GPa; the left column
  foot clamped, the right one a pin (y, z held), the prop feet held in z. Test 1 (120 moments, 480 readings) calibrates;
  tests 2 and 3 (40 moments) are blind. The jack load cells are the truth and the twin never sees them.
    - Calibration: the beam reads 0.96 times the model, and the model error left is 6.9% of a reading (3 to 10% by
      channel). The clamped-only model of the first release was 30 to 70% off and refused every moment.
    - Open question (which of the three jacks push, and is the prop in?): four channels cannot tell three jacks and
      two support states apart within a 7% model error, and the twin says so. No moment is identified, so none is
      wrong; the twin names the explanations it cannot separate.
    - Known setup (the supports and the jacks in use are stated, the twin finds how much each pushes): about half the
      moments are identified, and their jack loads are within 0.8 kN RMS of jacks pushing up to about 10 kN.
    - The 90% bands are still too narrow on this beam: they held the true jack load about 6 times in 10, not 9. The
      model error depends on where the load sits, and one calibration test averages over that. Calibrating with each
      jack alone, or adding a channel, is the way to tighter honest bands.

  | Blind, tests 2 and 3, 40 moments | Open question | Known setup |
  |---|---|---|
  | Identified / ambiguous / refused | 0 / 20 / 20 | 21 / 0 / 19 |
  | Identified with the wrong jacks or supports | 0 | 1 of 21 |
  | Jack load error, RMS | | 0.82 kN |
  | Total load error, median | | 6.7% |
  | True jack load inside the 90% band | | 18 of 31 |

  The run is in `scripts/studies_3d/sum4re_sensor_twin_check.py`; its output is
  [`sum4re_sensor_twin_summary.json`](assets/studies_3d/sum4re_sensor_twin_summary.json).

## 4. Limits

- Linear elastic, small strain, static loads. Each loaded face carries a uniform force or pressure; point loads,
  moments, bolt preload, contact and thermal strain are not among the explanations.
- The answer holds only for the explanations that were tested. A load on a face that is not a candidate can be
  explained by a wrong one; the held-out check catches many such cases, not all.
- Stress near a clamp or a sharp corner depends on the mesh. Keep gauges away from both, or expect a refusal that
  names them.
- Without a calibration the bands assume a 2% model error, which a real structure can exceed several times. With a
  calibration the model error is measured, but as independent noise per reading; an error that depends on the load
  pattern makes the bands narrower than they should be (6 in 10 instead of 9 in 10 on the SUM4Re beam).
- Candidate ranking (`design.rank_candidates_3d`) does not carry pins and rollers over to other parts yet; it refuses
  a brief with a supported face rather than clamp it.
- A result is a numerical inference from the readings under the model, not a measurement of the field and not an
  experimental validation (`experimental_validation = false`).
