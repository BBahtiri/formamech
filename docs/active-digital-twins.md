# Active digital twins and experiment planning

A passive sensor reconstruction ([loads from sensors, and a brief from words](identify-from-sensors-and-words.md))
returns `AMBIGUOUS` when several load or support hypotheses explain the existing channels
equally well. Knowing that the twin is ambiguous is useful, but it does not say *which*
measurement to take next—or whether taking another measurement is worth its cost at all.

FormaMech v0.8 adds three capabilities for closing that loop honestly:

- `identify.recommend_next_measurement_3d` — ranks candidate sensor placements, support
  inspections, and stopping on the current posterior by expected decision value of
  information (EVSI) or information gain per unit cost.
- `governance.run_active_twin_benchmark` — runs an equal-cost frozen-policy 3-channel
  benchmark comparing `decision_voi` against matched-budget information gain, always
  reading a fourth channel, and never asking.
- `identify.audit_band_identifiability` — zero-solve diagnostic that scores prediction-band
  width alongside coverage, flags missing-band motions, and inspects raw joint-log CSV
  headers for signed bidirectional torque telemetry.

## Decision-driven experiment planning

`identify.recommend_next_measurement_3d` builds on the exact linear-elastic sensor twin
(`LinearPartModel` + `reconstruct`), evaluates competing hypotheses (including optional
`alternative_supports`), and writes a signed report to
`identification/active_twin_request.json` with a SHA-256 `receipt_sha256` and
`policy_sha256`.

### Asymmetric Bayes decision risk

Instead of treating all mistakes equally, the planner scores `PASS`, `FAIL`, and
`UNRESOLVED` decisions with an asymmetric loss matrix:

| Parameter | Default | Role |
| --- | --- | --- |
| `false_pass_cost` | `15.0` | Penalty for reporting `PASS` when the true stress or displacement exceeds its limit. |
| `false_fail_cost` | `5.0` | Penalty for reporting `FAIL` when the part actually passes. |
| `unresolved_cost` | `2.0` | Penalty for deferring with `UNRESOLVED` (must stay below `(false_pass_cost * false_fail_cost) / (false_pass_cost + false_fail_cost)` so the unresolved region is non-empty). |
| `min_net_benefit` | `0.0` | Minimum `EVSI - cost` required before recommending any new measurement. |

Typical safety-critical workflows keep `false_pass_cost > false_fail_cost > unresolved_cost`.

### EVSI vs. pure information gain

- **`policy_mode: "decision_voi"`** ranks actions by net expected value of sample
  information (`evsi - cost`), using stratified common random numbers across hypotheses
  and the posterior predictive distribution of each candidate measurement.
- **`policy_mode: "information_gain"`** ranks actions by expected mutual information and
  parameter information gain per unit cost (`total_info_gain_nats / cost`), ignoring the
  asymmetric pass/fail threshold.

Pure information gain can prefer a channel that lowers uncertainty far from the decision
boundary, whereas `decision_voi` asks for evidence only when it is expected to change a
costly safety decision.

### Irreducible `between_test_scale` and stopping

When a part calibration provides `between_test_scale` (τ > 0), the planner propagates
that irreducible test-to-test multiplicative uncertainty through every stress draw and
posterior predictive check. A single new channel cannot erase τ. When no candidate
action clears `min_net_benefit` (or `min_info_gain_per_cost` in `information_gain` mode),
the planner recommends `"no_further_evidence"` at zero cost—valid only within the tested
hypothesis set and stated loss model.

### Candidate actions

- **Auto-generated surface candidates** (`auto_surface_candidates: true`, default): places
  up to `max_surface_candidates` strain or displacement sensors on free faces oriented
  along the field difference between the leading competing hypotheses.
- **Value-free candidate files** (`candidate_sensors_path`): accepts a CSV or JSON file
  listing sensor positions, directions, and optional `sigma` with *no* measured `value`
  column so held-out readings cannot leak into planning. Standard observation files that
  already include a `value` column have their `value` zeroed when loaded as candidate
  locations.
- **Support inspection** (`include_support_inspection: true`, default): when two or more
  support configurations are included via `alternative_supports`, adds a
  `"support_inspection"` action at `support_inspection_cost` (default `1.0`).

### Fail-closed refusal

When `reconstruct()` refuses the current observation because of a falsified held-out fit
(`heldout.calibrated_misfit > max_heldout_misfit`), a yield breach
(`estimate.peak_von_mises_mpa.mean > allowable_von_mises_mpa`), or a small-strain limit breach,
`identify.recommend_next_measurement_3d` emits `current_decision: "REFUSED"`, blocks
`"no_further_evidence"`, and produces no action ranking. Unilateral `pin: true` loaded
faces in the design brief are refused up front because they are not linearly superposable.
If `reconstruct()` refuses solely because the observation is under-determined, planning
continues with warnings so the next separating measurement can be requested.

## Frozen-policy 3-channel benchmark and SUM4Re study

`governance.run_active_twin_benchmark` runs a built-in 3D linear-elastic steel beam
benchmark (`moments=12`, default policy `false_pass_cost=30.0`, `false_fail_cost=10.0`,
`unresolved_cost=4.0`, `mc_outer_samples=64`, `stress_draws_per_hypothesis=256`)
comparing four policies under identical candidate costs (`fourth_channel_cost` and
`support_inspection_cost`):

1. `decision_voi` — EVSI with asymmetric decision loss.
2. `information_gain_matched` — information gain constrained to matched measurement cost.
3. `always_fourth_channel` — unconditionally acquires the held-out fourth channel.
4. `never_ask` — acts immediately on the 3-channel posterior.

The signed report is saved to `benchmarks/active_twin_benchmark.json` and enforces zero
leakage of the held-out fourth channel's reading value into planning (`value=0.0`).

For recorded laboratory beam data, `scripts/studies_3d/study7_active_twin_sum4re.py`
supports both the zero-download synthetic benchmark and leave-one-channel-out evaluation
on the CC-BY-4.0 SUM4Re dataset (retrospective `test1` split and `test2` / `test3`
splits). Pass `--stress-limit-mpa` and `--allowable-von-mises-mpa` (default `275.0` MPa
for S275 steel) independently so tightening the serviceability stress limit adjusts
`safety_factor_target = allowable_von_mises_mpa / stress_limit_mpa` without shrinking
the material yield refusal threshold. Note that `CHANNEL_X_MM` reuses Study 3's
`TEST1`-calibrated fiber x-coordinates (`study3_digital_twin_3d.py`), so `test2` and
`test3` splits isolate `between_test_scale` and influence calibration from `TEST1` while
sharing those geometric channel coordinates (recorded under `sensor_position_provenance`
in the JSON output):

```powershell
python scripts/studies_3d/study7_active_twin_sum4re.py --mode synthetic
python scripts/studies_3d/study7_active_twin_sum4re.py --mode sum4re
```

## Band-width and signed-torque identifiability audit

High coverage alone does not make a prediction band useful: a band spanning 140° around a
joint command can contain every sample while revealing almost nothing about the arm's
dynamics. Conversely, position-only logs cannot separate friction, backlash, and
compliance causes when a joint goes out of band.

`identify.audit_band_identifiability` is a zero-solve diagnostic that audits either a
saved JSON report (such as `docs/assets/validation/e2e_robot_arm_check.json`) or inline
`motions`, plus an optional raw joint-log CSV:

- Flags `OUTSIDE_BAND` when `outside_share > max_outside_share` (default `0.05`).
- Flags `UNINFORMATIVE_WIDE` when `widest_band` exceeds `max_informative_band_deg`
  (default `45.0°`) or `max_informative_band_mm` (default `10.0 mm`).
- Reports `missing_band_motions` when a motion contains `no_band` or is listed in
  `expected_motions` without band entries.
- Inspects raw CSV headers and torque columns directly (never bypassing torque checks) to
  classify torque telemetry as `present`, `missing`, `unidirectional_only` (below
  `min_sign_share`, default `0.05`), or `not_provided`.
- Sets `overall_status` to `CAUSE_UNIDENTIFIABLE` when torque is missing or
  unidirectional, `COVERAGE_OR_WIDTH_DEFICIENT` when coverage/width/missing-band flags
  fire, or `INFORMATIVE_AND_IDENTIFIABLE` otherwise, and saves a signed report to
  `identification/band_identifiability_audit.json`.

## Example workflow

```bash
formamech agent invoke identify.recommend_next_measurement_3d --workspace ./study --args-json '{"workspace_dir":"study_3d","readings_path":"study_3d/identification/simulated_readings.csv"}'
formamech agent invoke identify.audit_band_identifiability --workspace ./study --args-json '{"report_path":"e2e_robot_arm_check.json","joint_log_path":"pos_only.csv"}'
formamech agent invoke governance.run_active_twin_benchmark --workspace ./study --args-json '{"output_dir":"benchmarks","moments":12,"seed":0}'
```

## Epistemic boundaries (ASME V&V 10)

- All three capabilities report `claim.numerical_only: true` and
  `claim.experimental_validation_tier: "UNVALIDATED"`.
- `identify.recommend_next_measurement_3d` computes expected value of information and
  information gain solely over the stated linear-elastic FEM hypothesis set, material,
  supports, and loss model. Unmodelled supports, yielding, contact, and installation
  errors remain outside scope.
- `governance.run_active_twin_benchmark` and `study7_active_twin_sum4re.py` perform
  numerical verification or retrospective evaluation only—they do not establish blind
  physical experimental validation.
- `identify.audit_band_identifiability` audits reported band statistics and logged CSV
  telemetry; passing it does not validate a robot dynamic model or safety case.
