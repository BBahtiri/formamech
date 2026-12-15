# Design brief and certified part check

Most engineering questions are not "solve this sample block". They are *"will my part carry this load?"*. A design
brief states that question once, on your own 3D part, and the certified part check answers it with a verdict you
can audit.

The brief and the check are available everywhere the rest of FormaMech is: the Workbench (Geometry and Certify
pages), the command line (`formamech agent invoke`), the Python harness and any MCP client (through
`invoke_capability`). They are the same three capabilities underneath.

## 1. State the problem once: the design brief

| Capability | Cost | What it does |
| --- | --- | --- |
| `cad.list_faces_3d` | no solve | Lists the faces of the imported part: kind (plane, cylinder, ...), area, outward normal, which side of the bounding box it lies on, and its current role. |
| `cad.set_design_brief_3d` | no solve | Writes `design_brief_3d.json` beside the workspace and sets the face assignments from it. |
| `certify.check_part_3d` | 3 exact solves (more with sensitivities) | Checks the part against the brief. |

A brief names:

- **Clamped faces.** Held fixed in all three directions.
- **Loaded faces.** Either a total *force* in N, spread evenly over the face, or a *pressure* in MPa pushing into
  the face. A load on a face is the force divided by that face's area, so the number you type is the number the part
  carries.
- **Material.** A preset (aluminium 6061-T6 and 7075-T6, titanium Ti-6Al-4V, steel S355, stainless 316L) or your own
  Young's modulus, Poisson's ratio and density. The preset numbers are typical handbook values, not a material
  certificate.
- **Allowable von Mises stress.** Your decision. A preset suggests the yield strength; derate it as your standard
  requires.
- **Safety factor to reach** (default 1.5, between 1 and 20).

Every face you do not name is free. Faces are referred to by tag (`face-0004`), and a brief that names a face the
part does not have is refused rather than guessed. The brief is tied to the geometry it was written for: change the
part and it is reported as stale instead of being applied to different faces.

Saving a brief also sets the supports and loads of the workspace. `fem.solve_3d_solid` then solves the same
problem, and when the call names no material of its own, with the brief's material (the ledger records that as a
resolved argument). A material identified from data (`active_material.json`) or named in the call wins over the
brief.

!!! note "One statement of the problem"
    If another surface changes the face assignments after the brief was saved (for example the classic
    interface), the brief and the analysis no longer agree. The check then refuses and the Workbench shows the
    brief as out of date, so a verdict is never stated for a different problem than the one solved.

### In the Workbench

On the **Geometry** page the part is shown with every face coloured by its role (blue clamped, orange loaded, grey
free). Click a face, or use the table, and choose *Clamp it* or *Load it*. Yellow arrows show the direction of each
load, so a wrong sign shows up in the picture before it shows up in a result. **Save brief** writes it. The
**Analysis** page says which supports and loads the next solve uses.

### On the command line

```text
formamech agent invoke cad.generate_sample_3d --workspace ./study --args-json '{"workspace_dir":"box","template":"box"}'
formamech agent invoke cad.list_faces_3d       --workspace ./study --args-json '{"workspace_dir":"box"}'
formamech agent invoke cad.set_design_brief_3d --workspace ./study --args-json '{
  "workspace_dir": "box",
  "faces": [
    {"face_tag": "face-0001", "role": "clamped"},
    {"face_tag": "face-0002", "role": "loaded", "force_n": [0, 0, -500]}
  ],
  "material": {"preset": "steel-s355"},
  "safety_factor_target": 1.5
}'
formamech agent invoke certify.check_part_3d   --workspace ./study --args-json '{"workspace_dir":"box"}'
```

## 2. The check

`certify.check_part_3d` runs, in order:

1. **Tier 0, before any solve.** Mesh health (no slivers or inverted elements), a locking check for linear
   tetrahedra at a high Poisson's ratio. A part that fails is **refused** with the reason and no solve is spent.
2. **An exact nonlinear FEM solve** under the briefed loads. Tier 0 continues on the result: the solver converged,
   no element inverted, the clamped faces did not move.
3. **Tier 1.25**: the Prager-Synge hypercircle certificate on the strain energy of that solution (see
   [Deterministic certification](deterministic-certification.md)).
4. **Two held-out solves**, warm-started from the first: the load scaled up (default +10%) and every load vector
   turned (default 10 degrees about one fixed axis). They test whether the answer survives a load that is a little
   off, which is the usual way a part that passes on paper fails in service.
5. **The hotspot**: the face where the stress peaks, and a warning when that face is clamped or loaded.
6. **Face sensitivities**, only when the part does not pass (or when asked for): for the free faces nearest the
   hotspot, how much moving each face along its normal changes the peak stress and the mass, ranked, with a plain
   edit ("offset face-0005 outward"). Each face costs one more exact solve and is skipped, not faked, when the
   solve budget is out.

### The verdict

| Verdict | Meaning |
| --- | --- |
| **PASS** | The safety factor under your load meets the target **and** both held-out solves keep at least 95% of it. |
| **NEAR_MISS** | The nominal safety factor is within 15% below the target, **or** it meets the target but a held-out load does not keep the margin. |
| **FAIL** | The nominal safety factor is more than 15% below the target. |
| **REFUSED** | A Tier 0 check failed, so no safety factor is claimed. |

The safety factor is the allowable stress divided by the *larger* of the nodal peak and the Gauss-point peak von
Mises stress, so it errs on the safe side of the two. With `held_out` switched off the check solves once and says
that the margin to a changed load was not checked.

The held-out numbers are fixed in the request (`overload_factor`, `direction_shift_deg`, `held_out_margin`) and
recorded in the report. The direction shift is one deterministic axis, perpendicular to the resultant load, not a
sweep of directions.

### What it writes

Under `<workspace>/certification_3d/`:

- `part_check.json`: the report, with the numbers of every solve, the checks that ran, the verdict and its reasons.
- `credibility_passport.json`: an ASME V&V 40 style credibility passport that
  `governance.verify_credibility_passport` verifies as it is.

and under `<workspace>/results_3d/`: `part_check_fields.npz` (and `latest_fem_3d.npz`, so
`export.vtu_or_glb_3d` and the surrogate capabilities can use the certified solution without a second solve).

The report's `receipt_sha256` is the SHA-256 of its canonical JSON without the fields that change from run to run
(`receipt_excludes`: the time the certificate took, its own hash, and the passport hash, which carries a
timestamp). The same part under the same brief therefore gets the same receipt, and
`piginot.certify.part_check.part_check_receipt(report)` recomputes it from a saved file to show it was not edited.
The call also lands in the hash-chained session ledger like any other capability.

## 3. What the verdict does not say

!!! warning "Numerical verification, not experimental validation"
    A PASS means: *the discrete FEM model of this part, under this brief, meets the margin, and that model's strain
    energy is enclosed by a deterministic bound.* The claim stays at `UNVALIDATED` on the experimental side (ASME
    V&V 10). Specifically:

    - **The Tier 1.25 certificate bounds the strain energy, not the peak stress.** The safety factor rests on the
      peak stress of the FEM solution on this mesh, which is a local value the certificate does not bound.
    - **Stress at a rigid clamp edge, or at the edge of a loaded face, depends on the mesh** and grows as it is
      refined. When the hotspot is on such a face the report warns and says to re-check on a smaller mesh size.
    - The model is finite-strain hyperelastic, equal to linear elasticity at small strain. There is **no plasticity,
      fatigue, buckling, contact or thermal** assessment, and no welded or bolted joint model.
    - The allowable stress and the material numbers are inputs you chose. FormaMech does not check them against a
      standard.
    - It is **not a regulatory certificate** and not a substitute for the sign-off your process requires. The
      Certify page's engineer sign-off is the place where a person takes that responsibility.

## 4. Related

- [Workbench](workbench.md): the pages these capabilities appear on.
- [Deterministic certification](deterministic-certification.md): what Tier 1.25 does and does not bound.
- [AI-ready agent harness](v4-agent-harness.md): budgets, the ledger and `allowed_next_actions`.
