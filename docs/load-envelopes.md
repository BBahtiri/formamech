# Load envelopes and self-challenging designs

A standard part check ([design brief and certified part check](design-brief-and-part-check.md))
solves three fixed load scenarios: nominal, overload, and one rotated direction. Real parts
often fail under *combined* loads that sit at a corner of the allowed operating envelope
without violating any single scenario alone.

`certify.hunt_worst_load_3d` searches a convex polytope of load combinations to find
governing stress and displacement failures, maps the 2D operating envelope, suggests
geometry edits, and records verified failure load cases into a permanent regression suite
that survives geometry changes and material upgrades.

## How the hunt works

1. **One linear factorization screens every polytope vertex.** Given 2 to 6 named basis
   loads (or an automatic `axial` + orthogonal `lateral` basis derived from the design
   brief), FormaMech solves the basis cases once with `LinearPart` and superposes their
   exact 3×3 Cauchy stress tensors (`LinearPart.stress_tensors`) and nodal displacements
   across every vertex of the convex load polytope. On the small-strain linear model, peak
   von Mises stress and displacement norm attain their maxima at polytope vertices.
2. **Direct nonlinear 3D FEM verifies the governing vertices.** The worst linear stress
   vertex, worst linear displacement vertex, and any additional vertices allowed by
   `max_verified_vertices` are solved with direct nonlinear 3D FEM via `run_part_check`,
   including optional finer-mesh peak checks (`peak_check="auto"`).
3. **Signed report written atomically.** The report is saved to
   `certification_3d/load_envelope.json` with a SHA-256 `receipt_sha256` covering the
   canonical payload and its epistemic scope.

When `basis_loads` is omitted, `axial_range` (default `[0.0, 1.15]`) and
`lateral_share` (default `0.30`) define a 2D axial-plus-lateral rectangle around the
briefed load (or supply `polygon_vertices` directly with the automatic `axial`/`lateral`
basis).

Each verified vertex also reports `linear_vs_nonlinear_stress_ratio`, which compares
the linear quadrature peak von Mises stress against the nonlinear `stress_for_sf_mpa`
(which excludes support singularities under `SetAside`).

## 2D operating envelopes

When there are two basis loads, `operating_envelope_2d` records:

| Field | Meaning |
| --- | --- |
| `allowed_polygon` | Normalized counter-clockwise convex polygon of allowed basis-load coefficients. |
| `linear_safe_contour` | Radial safe scale factors sampled across `envelope_rays` (plus exact polygon corner angles) from linear tensor superposition. |
| `safe_region_polygon` | Intersection of the linear safe contour and `allowed_polygon`, clipped with Sutherland-Hodgman. |
| `linear_safe_area_fraction` | Area ratio of `safe_region_polygon` to `allowed_polygon` (linear screening estimate only). |
| `verified_points` | Governing vertices checked with direct nonlinear 3D FEM, each tagged `verification_basis: "direct_nonlinear_fem"`. |

## Candidate edit hints

When a verified vertex fails or encounters a sharp inner corner, `candidate_edit_hints`
proposes targeted next calls in priority order:

- **`round_corners`** (`design.round_corners_3d`): rounds sharp inner corners flagged by
  the governing solve to a standard fillet radius.
- **`move_face`** (`design.reshape_part_3d`): offsets free faces along first-order peak
  stress sensitivities where available.
- **`reshape_part`** (`design.reshape_part_3d`): suggests overall stiffness/strength
  reshaping when no single corner or face sensitivity resolves the failure.

## Permanent failure regression suite

By default (`save_failures_as_regression=True`), every verified stress failure,
displacement failure, or non-converged solve (excluding Tier 0 input refusals) is saved
as physical face forces in newton to `certification_3d/failure_regression_cases.json`.

- **Tamper-evident and fail-closed:** Every suite carries a SHA-256 `suite_sha256`. A
  subsequent hunt refuses to overwrite a tampered or geometry-mismatched suite unless
  `replace_regression_suite=True` is passed explicitly. Duplicate load signatures are
  merged without duplication.
- **In-place CAD remapping:** `design.round_corners_3d` and `cad.import_3d` remap saved
  faces to the new mesh by physical location, splitting forces proportionally by area. If
  a loaded face vanishes, `regression_suite.status` is reported as `lost`, and replay
  fails closed.
- **Replay after a material upgrade:** Call `certify.replay_regression_loads_3d` after
  updating the design brief (for example with a stronger alloy). It replays every saved
  case with direct nonlinear 3D FEM, records `brief_changed_since_discovery`, and writes
  `certification_3d/regression_replay.json`.
- **Automatic check in CAD revisions:** `certify.check_revision_3d`
  ([check a new version of a part](cad-revisions.md)) automatically carries and replays a
  saved regression suite against each new revision.

## Example workflow

```bash
formamech agent invoke certify.hunt_worst_load_3d --workspace ./study --args-json '{"workspace_dir":"study_3d","peak_check":"never"}'
formamech agent invoke certify.replay_regression_loads_3d --workspace ./study --args-json '{"workspace_dir":"study_3d","peak_check":"never"}'
```

## Epistemic limits

- **`NO_FAILURE_FOUND` is not a proof of safety.** Linear screening holds only on the
  fixed mesh with small strains; nonlinear effects in the interior of the polytope can
  remain unverified.
- **Excluded physics:** Unilateral pin loads, contact, buckling, and fracture are not
  linearly superposable and require separate checks (unilateral pins are refused).
- **Numerical verification only:** Reports verify agreement with the discrete 3D FEM
  model (`experimental_validation_tier: "UNVALIDATED"`). They are not physical
  experimental validation and not a regulatory certificate.
- If a nonlinear solve fails to converge, see [did the solve converge?](convergence.md).
