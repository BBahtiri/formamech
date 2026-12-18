# Put a surrogate on a controller (C99)

A trained parametric 3D surrogate answers in about a tenth of a second through Python. A controller
that runs at 1 kHz on a microcontroller has a few microseconds and no Python. `export.c99_edge_runtime`
turns the surrogate into one heap-free C99 file a controller can call every cycle, tells you how long
a call takes, and says what the C is and is not worth.

It is on the **Deliver** page (**Put a surrogate on a controller**), the CLI, the MCP server and the
SDK, as one capability:

```bash
formamech agent invoke export.c99_edge_runtime --workspace ./study \
  --args-json '{"bundle_path": "bundle", "guard_limit": 180, "control_rate_hz": 1000}'
```

## What you get

In `exports/c99/<name>/` (default `exports/c99/formamech_edge/`):

| File | What it is |
|---|---|
| `c99/<name>.h`, `c99/<name>.c` | The runtime: ISO C99, no heap, no recursion, static buffers only. Compile it with your firmware. |
| `c99/<name>_manifest.json` | The emitter's manifest: layer shapes, guard constants and the source hash. |
| `c99/bench.c` | The benchmark that timed it here; compile it on your target to time it there. |
| `efmi/` | The same code as an eFMI production code container, with reference vectors for SIL and PIL tests. |
| `<name>.edge.json` | The export manifest: inputs and outputs with units, margins, the guard, parity, latency, warnings, the bundle's hash and claim level. Its `manifest_sha256` is the receipt. |

The controller makes two calls:

```c
/* y: outputs in their units, y_upper: y plus the calibrated margin, ood: distance from the served region */
int <name>_eval(const <name>_real_t *x, <name>_real_t *y, <name>_real_t *y_upper, <name>_real_t *ood);

/* Second-order HOCBF on y_upper[0]: keeps it under guard_limit, holds when ood is too large */
int <name>_hocbf_filter(const <name>_real_t *q, const <name>_real_t *qdot, const <name>_real_t *u_nom,
                        <name>_real_t *u_safe, <name>_real_t *h, int *state);
```

The inputs are the bundle's design parameters in their order and units (millimetres for the
parametric plate). The outputs are the ones you chose, peak von Mises stress (MPa) and largest
displacement (mm) by default; compliance (N mm) and volume (mm³) are also available. The first
output is the one the safety filter guards. The filter treats the inputs as states driven by the
controller's command (`q̈ = u`) and changes the command as little as possible to keep the upper bound
under the limit; outside the served region it holds (`SAFE_HOLD_OOD`).

## How it is made

The project's 3D surrogates are attention operators over a meshed surface, which the C99 emitter
cannot compile. A controller needs a few numbers, not the field, so the export distils those numbers:

1. **Designs.** Training designs are a Halton sequence over the bundle's parameter box; calibration
   designs are drawn uniformly at random from it. Each is served by the surrogate's fast path. No FEM
   is solved.
2. **Network.** A two-hidden-layer tanh network (`hidden` units, 16 by default) is fitted in float64
   by L-BFGS on standardised outputs. The output scaling is folded into its last layer, so the C
   computes physical units directly.
3. **Margin.** A split-conformal margin is calibrated on the calibration designs. The score of a
   design is its largest standardised error over all outputs, so one quantile bounds every output at
   once, at the stated `coverage` (95 % by default). It is written into the C as
   `y_upper = y + margin`.
4. **Guard.** The C refuses inputs outside a ball around the designs the surrogate served, in
   coordinates scaled by their spread.
5. **Checks.** The source is audited for heap use; when `gcc` or `clang` is on the path it is
   compiled and compared with the distilled network (parity, tolerance 1e-8 in double precision),
   and the benchmark is compiled with `-std=c99 -O2` and run: 200 batches of 500 calls, median and
   99th percentile of the time per call, for `eval` and for `eval` plus the filter.

On the small test bundle in the test suite (three parameters, two outputs, 16 hidden units) one
evaluation takes 0.4 µs and evaluation plus filter 1.3 µs on an x86-64 CI machine, with 1064 bytes of
static memory and 725 floating-point operations per step.

## What the numbers mean, and what they do not

- **The margin covers the C against the surrogate, not the surrogate against FEM.** How far the
  surrogate is from FEM is what its qualification reports. The export carries the bundle's claim
  level and never raises it; an unqualified bundle stays `NOT_VERIFIED` and the result says so.
- **Coverage is for designs the surrogate serves.** The surrogate's own out-of-distribution detector
  works on the meshed geometry and its latent features, which cannot run in C. So the export counts
  the designs the surrogate refused (`guard.surrogate_refused`, with `guard.refusal_reasons`) and how
  many of them the C's ball still admits (`guard.refused_admitted_by_guard`). When that is above zero
  a warning says so: the C answers there where the surrogate would not, so keep the controller's
  inputs to designs the surrogate serves, or train the surrogate on a wider set.
- **Latency is measured on the machine that ran the export, not on your controller.** The eFMI
  estimate for the target (by default an Arm Cortex-M7 at 400 MHz) is the FLOP count divided by the
  clock and the FLOPs per cycle, an estimate rather than a measurement. Compile `bench.c` on the
  target for a real number. Without a C compiler on the export machine, latency reads "not
  measured" with the reason, and parity is checked against the emitter's Python reference instead.
- **A parity failure is a stop.** If the compiled C does not match the network, the export is
  refused with `C99_PARITY_FAILED` and the C files are removed, so nothing that was not checked can
  be handed on.

All of it is numerical verification, not experimental validation.

## Options

| Argument | Default | Meaning |
|---|---|---|
| `bundle_path` | (required) | Folder of a trained parametric 3D surrogate. |
| `outputs` | peak stress, largest displacement | Outputs to compute; the first is guarded. |
| `guard_limit` | none | Limit on the first output, in its unit. Without it the filter passes the command through. |
| `samples`, `calibration` | 160, 60 | Training and calibration designs (16 to 2048, 20 to 1024). |
| `hidden` | 16 | Units per hidden layer (4 to 64). |
| `coverage` | 0.95 | Conformal coverage of the margin. |
| `precision` | `double` | `float` for single-precision targets (parity tolerance 1e-3). |
| `efmi` | true | Also write the eFMI container. |
| `control_rate_hz`, `target_clock_mhz` | 1000, 400 | Timing budget and clock for the eFMI estimate. |
| `name`, `output_dir` | `formamech_edge`, `exports/c99/<name>` | C symbol prefix and where the files go. |
| `measure_latency` | true | Compile and run the benchmark. |

A bundle whose red-team report fails its checks is refused (`RED_TEAM_REPORT_INVALID`), as it is for
the FMU export: its fences are unknown, so nothing about it is verified.

The export costs about 220 surrogate predictions with the defaults (around 20 seconds on a CPU), so
the Workbench runs it as a background job.
