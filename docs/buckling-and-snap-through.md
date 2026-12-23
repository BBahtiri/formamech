# Does the part buckle or snap through?

A slender or thin part can give way long before its stress is high. A static solve does not show it:
under too much load it either fails to converge, or it jumps to the snapped shape and reports that as
the answer. `fem.solve_post_buckling_3d` follows the part up to the load it cannot be pushed past, and
beyond it.

## Run it on your part

It uses the mesh, supports, loads and material of the
[design brief](design-brief-and-part-check.md), so nothing has to be entered again.

```bash
formamech agent invoke fem.solve_post_buckling_3d --workspace ./study \
  --args-json '{"workspace_dir": "bracket"}'
```

In the Workbench it is **Analysis > Buckling and snap-through**. The result shows the load at which the
part gives way, the load curve with your stated load on it, and the part at true scale, as it gives way
and at the end of the path.

| In the result | Meaning |
|---|---|
| `limit_load_factor` | The part gives way at this multiple of the stated load. `null`: it did not, up to the end of the path |
| `linear_buckling_factor` | What linear buckling says for the perfect shape. The real limit can be far lower for shells and arches |
| `meaning` | The outcome in one or two sentences |
| `path` | Load, travel, largest displacement and strain energy at every solved step |
| `peak_von_mises_mpa_at_limit` | Compare it with the allowable stress: if it is higher, the part fails before it buckles |
| `ended_by` | `load` (reached `max_load_factor`), `displacement`, `steps` (raise `max_steps`) or `stalled` |
| `energy_balance_error_rel` | Work of the loads against the energy stored in the part. Large values mean steps that are too coarse |
| `limit_fields_npz`, `fields_npz` | Displacement and stress at the limit load and at the end |

Both shapes go on into other tools: `export.vtu_or_glb_3d` and `export.usd_3d` take either file as
`fields_npz`.

## The imperfection decides

A perfectly straight column does not know which way to bend. Real parts are never perfect, so the path
starts from a shape that is slightly off, in the form of the lowest buckling mode. By default the largest
offset is a thousandth of the longest edge. Set `imperfection_mm` to the flatness or straightness your
process holds: for arches and shells it changes the limit load a lot.

## How it is checked

| Check | Result |
|---|---|
| Straight column with a small bow | Reaches its Euler load within 3 % and goes on carrying |
| Shallow clamped arch | Work of the loads equals the stored energy within 1 %, through the snap |
| Same arch, ordinary load steps | Solves up to 3 % below the limit load, and no longer follows the same shape 3 % above it |
| Direct and multigrid equation solver | The same path |

This is numerical verification. It has not been compared with a buckling test.

## What it does not cover

- The material stays elastic. A part that yields first gives way earlier; compare the stress at the limit
  with your allowable.
- Loads keep their direction, supports are fixed, and faces that come to touch pass through each other.
- One imperfection shape is tried, the lowest mode. Where several modes are close, another one may give a
  lower load.
- After a snap a real part moves on by its inertia. The path shows the states of balance, not the motion.
