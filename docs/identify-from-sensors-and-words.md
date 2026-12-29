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
| `identify.replay_sensor_log_3d` | 1 factorization per support set, for the whole log | The loads and peak stress at every moment of a sensor log over time, with a verdict per moment. |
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
confident wrong answers (a third jack missed, the prop state mixed up) into ambiguous ones. When another support set
fits as well and changes neither the loads nor the peak stress, the answer stays `IDENTIFIED` with a warning that
where the part is held is not established.

### What comes out

| Verdict | Means | What is written |
| --- | --- | --- |
| `IDENTIFIED` | One explanation, its loads fixed by the data, consistent with the noise, in the elastic small-strain range. | The field becomes the workspace's latest result, so export, the viewer and the surrogate capabilities use it. A proposed brief is returned. |
| `AMBIGUOUS` | Several equally simple explanations fit, or another explanation the readings cannot rule out gives different loads or a different peak stress. The report names it (`plausible_alternatives`) and says how far the peak stresses differ. | Report and twin fields only. A proposed brief for the first is returned, marked as one of several. |
| `REFUSED` | Too few readings, a load the sensors cannot see, an explanation they cannot single out, a misfit beyond the noise (the worst sensors are named), or a result past the allowable stress or small strain. | Report and twin fields only. |

Every result carries the loads with 90% bands, the peak von Mises stress and the safety factor with 90% bands (from
200 posterior draws), each sensor's measured and predicted value, the ranked explanations, the noise used and a
receipt. A candidate face the answer leaves unloaded is listed too, with the most load the readings still allow on it
(`unloaded_candidate_faces`: the same explanation plus that face, 90% upper bound), so a small load next to a large
one shows up as "no load needed; up to 2.4 kN still fits" rather than as a hard zero. The fields file `results_3d/sensor_twin_fields.npz` holds the mean displacement and von Mises stress, their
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
  maximum likelihood so readings the noise swamps count little; the same share per sensor, for sensors with ten or
  more readings;
- `influence`: how each load of the test reaches each sensor, one factor per load and sensor on the model's reading,
  learned by a Bayesian fit where the test varied that load enough to tell (a factor whose spread stays above 25% is
  left out and that sensor keeps the model). Load the faces one after another in the test, as jacks usually are, so
  each one can be learned. `influence_error_by_sensor` is the error left after these factors;
- `between_test_scale`: how much the whole response may change from one test to the next, as a share of every load
  together. Two or more tests on the same supports (cases carry a `test` name) measure it from one factor per test.
  With one test it is assumed as large as `model_error_fraction`, and the calibration says so.

Take at least thirteen sets of readings under known loads for each loaded face, on each set of supports, at different
levels and mixes of the loads. With fewer, the calibration says that it is short, and so does every answer that uses
what it measured. The reason is that too little is then known about how far the part is from its model: on a steel beam with three jacks,
the confident answers of blind tests (supports and jacks in use stated) named the wrong jacks in 15 of 28 cases
with 10 sets on each set of supports, in 10 of 35 with 20, in 3 of 28 with 30, and in 1 of 31 with 40.

It writes `identification/sensor_twin_calibration.json`. From then on `identify.reconstruct_from_sensors_3d` uses all
of it for this part (same geometry, same modulus):

- a reading follows the learned influence when every load of the explanation has a factor for its sensor, and its
  error is the error left after the factors plus what the test left open about them, at the loads this explanation
  needs; otherwise it follows the model with the model error;
- the load bands, the peak stress and the safety factor also carry `between_test_scale`. A change of the whole
  response moves every load together, so the fit cannot see it and the held-out checks do not use it.

`use_calibration: false` turns it off, and an explicit `model_error_fraction` keeps only the scale. The report says which calibration it used, and the Workbench
says whether the bands rest on a measured or an assumed model error. Loads default to the brief's, times
`load_scale`; each test can name its own loads and supports, so tests with and without a prop go into one
calibration. On Validate → **Sensor readings of a part**, *Have readings under known loads?* calibrates from one
uploaded test at a share of the brief's loads.

### Replay a log over time

A part in service, or on a test rig, is logged: a fibre interrogator or a gauge amplifier writes one row per moment.
`identify.replay_sensor_log_3d` reads every selected moment of such a log with the same twin as a single set of
readings, on one FEM factorization, with the calibration of the part when there is one.

What goes in:

- `layout_path`: a readings file of the part (gage table, DIC points, fibre line or observation JSON) that says where
  each sensor sits, along which direction and over which gage length. Its values are not used.
- `log_path`: a CSV with an optional time column (`t_s`, `time_s`, `time` or `t`; otherwise the row number is the
  time) and one column per sensor id of the layout, matched without regard to case. `#` lines are comments; an empty
  or non-numeric cell is a gap. Strains are in `strain_unit` (microstrain by default), displacements in
  `displacement_unit`. `zero_at_start: true` subtracts each channel's first reading.
- `start_s`, `end_s`, `every` and `max_frames` (200 by default, at most 2000) choose the moments; a longer window is
  thinned evenly.
- `reference_loads`: log columns that measured a load, such as a load cell, each with the face it acts on, its unit
  and `component` (`magnitude`, `x`, `y` or `z`). The twin never sees them; they are compared afterwards.
- Supports, candidate faces, material and the twin settings as for `identify.reconstruct_from_sensors_3d`. `draws`
  defaults to 100 per moment.

Each channel's noise is the layout's stated `sigma`, then `noise_sigma_microstrain` or `noise_sigma_mm`, and otherwise
estimated from the log itself from second differences along time (robust to a few steps). The report says which.

What comes out, in `identification/`:

- `sensor_log_replay.json`: per moment the verdict, and for an identified moment the loads with their 90% bands, the
  peak von Mises stress with its 5-95% range and the safety factor. A moment with a gap is `GAP`; a moment the twin
  refuses (a gauge came loose, a load the sensors cannot see) is `REFUSED` with its reason and carries no loads. The
  summary counts the verdicts and names the moment of the highest stress; each reference column gets its RMS error and
  how many moments fall inside the 90% band (for a face the answer leaves unloaded, inside the most load the readings
  still allow on it).
- `sensor_log_replay.csv`: the same over time, one row per moment, for a spreadsheet or a dashboard.
- `sensor_log_replay_peak_readings.csv`: the readings of the highest-stress moment as a gage table. Pass it as
  `readings_path` to `identify.reconstruct_from_sensors_3d` for that moment's full field, a proposed brief and the
  certified part check.

If the call nears its time limit, it stops after the moments it has read and says so; narrow the window or lower
`max_frames` to read the rest. On Validate → **Sensor readings of a part**, *Have a log over time?* uploads the log
against the readings shown above and plots the load with its band against the load cells, the peak stress and a strip
of verdicts, with **Reconstruct the highest-stress moment**.

Each moment is read on its own: no dynamics and no smoothing between moments. Agreement with a load cell is a check of
the twin on that log, not an experimental validation of the model. To read the log as a whole, add `track_loads`.

### Track the loads across the log

With `track_loads: true` the replay also reads every row of the window together (up to 20,000 rows, thinned evenly
beyond), with the explanation the per-moment twin chose most often (where the part is held and which faces are
loaded). Neighbouring moments inform each other, so the loads are steadier than moment by moment, and a gauge that
starts to disagree with the others is caught at the moment it does.

How it works (module `piginot.identify.tracking`):

- **Model.** The loads of the explanation follow a random walk, `theta_k = theta_(k-1) + w_k`, with a variance that grows
  with the time step. The readings are the part's exact linear FEM response to those loads, `y_k = G theta_k + v_k`, with
  the same channel noise, model error and calibration as the per-moment twin. The part responds quasi-statically: its
  inertia is left out, which holds when the loads change slowly compared with the part's first natural frequency (a
  test rig, a structure in service under slowly varying loads), not for impacts or resonance.
- **Rate.** The load-change rate is not guessed. It is the value on a grid (from 1e-4 to 3 times each load's size per
  sample step) under which the log is most likely, with each moment's term capped so a fault cannot drive the choice.
- **Filter and smoother.** A Kalman filter runs forward over the rows, and a Rauch-Tung-Striebel smoother runs back, so
  each moment's smoothed load uses the whole log. A gap in a channel only removes that channel for the moment; a row with
  no reading carries the prediction over, and its band widens.
- **Faults.** Each moment's innovation (the readings minus what the loads so far predict) is tested against its
  covariance: above the `1 - fault_false_alarm` quantile (0.001 by default) of the chi-square law, the readings disagree
  with the prediction more than the noise allows. The gauge with the largest standardized innovation is left out and the
  test repeated; when the rest agree, the moment is `TRACKED_WITHOUT` that gauge. When they still disagree, the moment is
  `REFUSED` and the loads carry over. A gauge left out at most moments since it first was is reported as staying off
  from then on, as a loose or broken gauge does.
- **Noise check.** For a consistent tracker about 2.5% of the moments fall above the 97.5% range of their chi-square law.
  More than that (beyond sampling spread) makes the status `INCONSISTENT`: the bands are too narrow, or a gauge or the
  model is off. Many below the 2.5% range mean the stated noise or model error is larger than the log shows, so the bands
  are wider than needed (`conservative`). A gauge whose standardized innovations average far from zero has a systematic
  offset against the model, which a calibration with known loads would measure.

What comes out: a `tracking` section in `sensor_log_replay.json` (status, the explanation tracked, the fitted rate, the
noise check, every gauge left out with when and how often, smoothed loads with 90% bands and filtered loads at the
replayed moments, the peak von Mises stress, and the reference columns compared with the smoothed loads), and
`sensor_log_tracking.csv` with every tracked row. On the Workbench, switch on *track loads* in the replay form; the
result shows the tracked load against the load cells over a strip of verdicts, the table of gauges left out and the
noise check, beside the per-moment answer.

Checked on simulated truth: on a random-walk load with known rate, the smoothed loads have about 25% less RMS error than
per-moment least squares and their error stays inside its own covariance (normalized estimation error squared within
the 95% band); every 8-sigma gauge fault injected at 40 moments is caught and the right gauge left out, with no false
alarm in the 340 healthy moments (smaller faults are caught less often: about half at 5 sigma). On the simulated
cantilever log a gauge that debonds at 3 s is left out from that moment on and the held 500 N reads within 3%. These
are numerical checks of the tracker on simulated data; a physical log is not yet part of them.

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
material presets and E, Poisson's ratio, allowable or yield stress; the safety factor; and how often the load comes
("2 million load cycles", "10^7 cycles", "fully reversed", "R = 0.1").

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
  it puts the jacks on one after another. Tests 2 and 3 (60 moments) are blind. The jack load cells are the truth and
  the twin never sees them.
    - Calibration: the beam reads 0.96 times the model, and the model error left is 6.9% of a reading (3 to 10% by
      channel). The model has some jack-to-channel paths badly wrong: the channel nearest the left column reads 0.25
      times what the model says for the far jack with the prop in. The test learns all 24 jack-channel paths (three
      jacks, four channels, prop in and out), leaving 2.6 to 5.8% of a reading. With one test, the change from test to
      test is assumed at 6.9%; the blind tests do read mostly 5 to 13% less than test 1 for the same jack loads.
    - Open question (which of the three jacks push, and is the prop in?): four channels mostly cannot tell three jacks
      and two prop states apart, and the twin says so. The 9 identified moments have the right jacks and loads within
      their bands; one of them names the wrong prop state (with the right load, 8.1 kN against 8.3 kN).
    - Known setup (the supports and the jacks in use are stated, the twin finds how much each pushes): three moments
      in four are identified, and the 90% bands hold the true jack load 64 times in 72 (89%), counting the "up to"
      load for a jack the answer leaves out. Ten of the 13 refusals are on test 3 without the prop, which departs from
      test 1's response more than the others; the twin says no explanation predicts the held-out readings.
    - Before the learned influence and the test-to-test spread, the same 60 moments gave 30 identified, a jack error
      of 0.93 kN RMS and bands that held the truth 26 times in 44 (59%).
    - How blind this is: every number the twin uses comes from test 1 alone, including the 6.9% test-to-test
      allowance (test 1's model error). But the method was designed while looking at tests 2 and 3: the rule that sets
      the allowance equal to the model error, the 25% limit on a learned factor's spread and the spread of the
      learned factors in the reading errors were each chosen after comparing options on them. So 64 of 72 is not a
      clean blind result. With the method frozen, two splits not looked at during the design give: calibrated on
      test 2, blind on tests 1 and 3, 18 of 60 identified and the bands hold the truth 31 times in 35; calibrated on
      test 3, blind on tests 1 and 2, 37 of 60 identified and 57 of 57, but with wide bands (test 3's model error,
      and so the assumed allowance, is 35%) and a jack error of 2.0 kN RMS.

  | Blind, tests 2 and 3, 60 moments | Open question | Known setup |
  |---|---|---|
  | Identified / ambiguous / refused | 9 / 44 / 7 | 45 / 2 / 13 |
  | Identified with the wrong jacks | 0 | 1 of 45 |
  | Identified with the wrong prop state | 1 of 9 (load right) | stated |
  | Jack load error, RMS | 0.26 kN | 0.78 kN |
  | Total load error, median | 2.7% | 3.9% |
  | True jack load inside the 90% band | 14 of 14 | 64 of 72 |

  The run is in `scripts/studies_3d/sum4re_sensor_twin_check.py`; its output is
  [`sum4re_sensor_twin_summary.json`](assets/studies_3d/sum4re_sensor_twin_summary.json).

## 4. Limits

- Linear elastic, small strain, static loads. Each loaded face carries a uniform force or pressure; point loads,
  moments, bolt preload, contact and thermal strain are not among the explanations.
- The answer holds only for the explanations that were tested. A load on a face that is not a candidate can be
  explained by a wrong one; the held-out check catches many such cases, not all.
- Stress near a clamp or a sharp corner depends on the mesh. Keep gauges away from both, or expect a refusal that
  names them.
- Without a calibration the bands assume a 2% model error, which a real structure can exceed several times.
- The learned influence holds for the loads, supports and sensors of the known-load test. A load on another face, in
  another direction, or a moved sensor falls back to the model and its error.
- With one known-load test, the change from test to test is assumed, not measured. If the part changes more between
  tests than the model was off, the bands are too narrow; a second test on the same supports measures it.
- Candidate ranking (`design.rank_candidates_3d`) does not carry pins and rollers over to other parts yet; it refuses
  a brief with a supported face rather than clamp it.
- A result is a numerical inference from the readings under the model, not a measurement of the field and not an
  experimental validation (`experimental_validation = false`).
