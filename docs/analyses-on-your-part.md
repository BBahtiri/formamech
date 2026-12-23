# Bend, squeeze, dent or hit your own part

A linear check says whether a part stays below its allowable stress. It does not say what happens
beyond that: how far a bracket stays bent after an overload, how much a rubber mount softens after the
first load, how deep a ball dents a surface, or how much more a sudden load moves the part than a slow
one. Five analyses answer this on the part you already have in the project.

| Your question | In the Workbench, under **Analysis** | Capability |
|---|---|---|
| Does it yield, and what stays bent when the load is off? | Plasticity (past yield) | `multiphysics.solve_stateful_j2_3d` |
| What does pressure do to it when the surface turns? | Follower pressure | `fem.solve_follower_pressure_3d` |
| How does my rubber part behave from one load to the next? | Rubber under repeated load | `fem.solve_visco_hysteresis_3d` |
| What does a tool, or another part, do where it presses? | Contact with a tool or another part | `fem.solve_sdf_contact_3d` |
| What if the load comes at once? | Sudden load (dynamics) | `multiphysics.solve_transient_dynamics_3d` |

For the load at which a brittle part, a metal part that yields or a cut rubber part breaks, see [At which load does your
part break?](breaking-load.md), for one that takes its load again and again,
[How many load cycles does your part take?](load-cycles.md), and for one that gives way sideways or snaps
through, [Buckling and snap-through](buckling-and-snap-through.md). If you solve the same part statically again and
again, [teach the solver your part](teach-the-solver.md).

## Run one

Mesh, supports, loads and material come from the [design brief](design-brief-and-part-check.md), so
nothing has to be entered again. In the Workbench, choose the analysis, leave **Run on** at *Your part*
and run it. On the command line, name the folder of the part:

```bash
formamech agent invoke cad.generate_sample_3d --workspace ./study \
  --args-json '{"workspace_dir": "bracket", "template": "l-bracket", "mesh_size_mm": 5}'
formamech agent invoke cad.set_design_brief_3d --workspace ./study --args-json '{
  "workspace_dir": "bracket", "material": {"preset": "steel-s355"},
  "faces": [{"face_tag": "face-0004", "role": "clamped"},
            {"face_tag": "face-0006", "role": "loaded", "force_n": [0, -3500, 0]}]}'
formamech agent invoke multiphysics.solve_stateful_j2_3d --workspace ./study \
  --args-json '{"workspace_dir": "bracket"}'
```

The answer begins with a sentence (`meaning`):

> The part begins to yield at about 0.482 times the stated load. Under the stated load it has moved by
> 1.03 mm, with a plastic strain of up to 0.64%. After unloading it stays bent by 0.476 mm.

Without `workspace_dir`, or with **Run on** at *A built-in test piece*, each of them runs on a small
block instead, with its own arguments. That shows what the analysis does before you have a part.

## What you get

| In the result | Meaning |
|---|---|
| `meaning` | The answer in a few sentences |
| `findings` | The numbers behind it. `null` where the solve can not tell |
| `history` | Load, movement, stress and energies at every solved step, drawn as a curve in the Workbench |
| `states` | The part under load, unloaded, at its farthest and so on, each with the file of its fields |
| `close_up` | Contact only: the finer mesh under the tool, with its own fields |
| `settings` | What was used, and where it came from, such as a yield stress that is typical for the material |
| `warnings`, `limits` | What to watch in this run, and what the analysis does not cover |
| `energy_balance_error_rel` | Work put in against energy stored and lost. Large values mean steps that are too coarse |
| `convergence` | [How the solve ended](convergence.md) |

The fields (movement, von Mises stress, plastic strain, contact pressure, softening) show on the part in
the viewer. They fit the mesh of the project, so `export.vtu_or_glb_3d` and `export.usd_3d` take any of
the files as `fields_npz`.

## Past yield

The metal yields at the stress that is typical for the material of the brief, or at
`yield_stress_mpa`. Beyond it the stress goes on rising by `tangent_modulus_mpa`, by default a hundredth
of Young's modulus. Large strains are covered. `unload: false` leaves the load on, and `load_factor`
applies a multiple of the loads of the brief.

At a sharp inner corner a small spot yields from a low load on. Judge the plastic strain on the part, not
the first yield alone. How much the part carries at most, and when it tears, is
[an analysis of its own](breaking-load.md#metal-that-yields-before-it-tears).

## Pressure that turns with the surface

The pressures of the brief stay square to the surface while the part bends. The same part is also solved
with loads that keep their direction, and the result says what the difference is. Where it is small, the
ordinary static solve is enough.

## Rubber from load to load

The loads of the brief are put on and taken off a few times (`cycles`, `cycle_time_s`). Softening after
the first load (Mullins effect, Ogden-Roxburgh) and relaxation are included. For every cycle you get the
movement, the share of the work that is lost and what stays out of shape.

The softening and relaxation numbers are typical for a filled rubber. They decide the energy lost, so give
your own where you have them: `softening_r`, `softening_m_mpa`, `softening_beta`, `stiffness_ratios`,
`relaxation_times_s`.

## A tool or another part

`tool_shape` is a `ball`, `roller`, `round_punch`, `block` or `plate`, all rigid, or `part` for another
part of the project. Give the force (`force_n`) or the travel (`depth_mm`). Without either, the load of the
brief on that face is taken.

- **Where it presses.** The middle of the loaded face, or of `contact_face`. Where the middle is a hole,
  the widest place of the face is taken, and the result says so. `aim_mm` and `press_direction` set
  another place and way.
- **The mesh gets finer there by itself,** four elements across the contact. Where that is not possible,
  the pressure, the area and the dent are `null`, a formula gives an estimate of the pressure, and a
  warning names the `contact_mesh_size_mm` that would show the contact.
- **On an edge.** A tool that rests on the edge of a hole gets no pressure either: the model has the edge
  perfectly sharp.
- **A metal keeps a dent.** The tool is lifted again, and `dent_mm` is what stays.
- **Round faces are round.** The mesh of a project shows a round face as flat facets. For contact they are
  made round again, because a facet touches with its corner.

**Another part.** Name its folder in `tool_part_dir`. It needs a brief of its own, with its material and
the faces it is held by. Those faces move it. It is turned so that they are behind it and brought in line
with the point aimed at; `tool_part_in_place: true` leaves it where it is modelled. Both parts deform, and
both can yield. In the Workbench, **Geometry** adds a second CAD file *beside* the first, and the result
shows either part or both.

## A load that comes at once

The loads of the brief are there from the first moment (`load_shape: "sudden"`), or rise and fall within
`pulse_duration_s` (`"half_sine"`). The result compares the largest movement with that under the same load
applied slowly. A sudden load that stays counts up to twice. The part needs a density, which the brief has.

## When it takes too long

A call ends after the time the session allows (`--max-call-seconds`, 120 s by default). The steps solved
until then are kept and marked as [a part of the load path](convergence.md). Use a coarser mesh or fewer
steps, or allow more time. The Workbench gives its jobs more time.

On a computer with 4 cores, the bracket above (6,258 unknowns) takes 9 s past yield, about 50 s with a
ball pressed in and lifted, and 46 s for the sudden load.

## How it is checked

| Check | Result |
|---|---|
| Necking of a round bar, 1 to 6 mm of pull | Neck radius within 0.15 mm of Simo and Hughes |
| Rigid ball on a block, three depths | Force within 2.8 % of Hertz, and within 1.7 % on a finer mesh ([mesh study](contact-hertz-check.md)) |
| Dome on a block, both deforming, three depths | Force within 1.1 % of Hertz |
| Round flat punch on a block | Within 8 % of the closed form for a half space |
| Follower pressure and Mullins softening | The same movement as the earlier solvers within 1 % |
| Energy lost by a metal, a softening rubber and a relaxing one in a closed loop | Equals the work put in |
| Sudden load on a beam | Moves it twice as far as the slow load, at its natural frequency |

This is numerical verification. None of these analyses has been compared with a test on a real part.

## What they do not cover

- Tearing. A large plastic strain is a warning, not a crack. The [breaking load](breaking-load.md) is an
  analysis of its own, for metals that yield first and for brittle materials.
- Friction between tool or part and the surface. The built-in test piece of the contact analysis has it.
- A part whose own faces come to touch each other.
- Metals that harden differently in tension and compression, or with speed.
- Heat. For a rubber that warms up under load, see [self-heating](self-heating.md).
