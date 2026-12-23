# At which load does your part break?

A brittle part does not bend first. A cast iron bracket, a concrete beam or a ceramic holder carries its
load, and then it is in two pieces. The stress of a linear check does not tell when: at a sharp inner
corner it grows without end the finer the mesh is, and a crack that is there already makes it useless.

This analysis raises the loads of your part until it breaks. You get the breaking load, the place where
the crack starts and the way it goes through the part. It is there for materials that crack before they
yield: cast iron, concrete, ceramics, glass, brittle plastics. It also says when a cut in a
[rubber part](#rubber-that-is-cut) tears on. For a metal that yields first, see
[past yield](analyses-on-your-part.md#past-yield), and for a load that comes again and again,
[How many load cycles does your part take?](load-cycles.md)

## Run it

Mesh, supports and loads come from the [design brief](design-brief-and-part-check.md). In the Workbench,
open **Analysis**, choose *Breaking load and crack (phase field)*, leave **Run on** at *Your part* and run
it. On the command line:

```bash
formamech agent invoke cad.generate_sample_3d --workspace ./study \
  --args-json '{"workspace_dir": "bracket", "template": "l-bracket", "mesh_size_mm": 5}'
formamech agent invoke cad.set_design_brief_3d --workspace ./study --args-json '{
  "workspace_dir": "bracket", "material": {"preset": "cast-iron-gjl-250"},
  "faces": [{"face_tag": "face-0004", "role": "clamped"},
            {"face_tag": "face-0006", "role": "loaded", "force_n": [0, -3500, 0]}]}'
formamech agent invoke multiphysics.solve_phase_field_fracture_3d --workspace ./study \
  --args-json '{"workspace_dir": "bracket"}'
```

> The part does not carry the stated load: it breaks at 0.49 times that, 1720 N. The crack starts at
> (10, 10.8, 5.47) mm, at face-0009 and face-0008. Just before it breaks it gives way 3% more than when it
> is whole.

![The breaking load of the cast iron bracket in the Workbench: the load over the travel with every solved step, and the crack inside the part](assets/workbench/workbench-breaking-load.png)

Without `workspace_dir` the same capability pulls a small built-in brick in even steps, which shows how
damage grows before you have a part.

## What the material resists a crack with

Two numbers, and they are not the yield stress:

| Number | Argument | Without it |
|---|---|---|
| Tensile strength | `tensile_strength_mpa` | Typical value, for grey cast iron and concrete in the brief |
| Fracture toughness K_Ic, as datasheets give it | `fracture_toughness_kic_mpa_sqrt_m` | The same |
| or the fracture energy G_c | `fracture_toughness_gc_n_per_mm` | The same |

For any other material the analysis asks for them. The result says which values it used and where they came
from.

**A part that is cracked already.** Set `with_crack` and give the middle of the crack, the direction
straight out of it and its radius. The breaking load then follows from the toughness alone, so the strength
can be left out. For how many load cycles it lasts below that load, see
[How many load cycles does your part take?](load-cycles.md)

## Rubber that is cut

Rubber stretches to twice its length before it tears, so it is followed at large strains, with its own
stress-strain law. Materials with a Young's modulus below 100 MPa take this way by themselves
(`large_strains`). The analysis needs two things:

- **The cut** that the part has, or the largest one that an inspection may miss: `with_crack` with
  `crack_center_mm`, `crack_normal` and `crack_radius_mm`. For a straight cut in an edge, take a large radius
  and put the middle outside of the part.
- **The tear energy** as `fracture_toughness_gc_n_per_mm`. 1 N/mm is 1 kJ/m². A slow trouser test
  (ISO 34-1) gives it as twice the tearing force over the thickness.

A rubber sheet of 60 x 30 x 4 mm with a cut of 5 mm in its edge, pulled with 60 N, a tear energy of 5 N/mm:

> The cut tears on at 1.75 times the stated load, 105 N. The loaded faces have moved by 23.4 mm then.

The movement at that load is `movement_at_highest_load_mm`. The mesh has a node on every edge of its elements
here, so a run starts with `max_nodes` / 8 corners and takes three to eight minutes. On the command line, give
it that time with `--max-call-seconds 600`. The solve ends once the part carries 90 % of its highest load.
`crack_model`, `softening`, `tension_split` and `tensile_strength_mpa` are not used.

## Reading the result

| In `findings` | Meaning |
|---|---|
| `highest_load_factor`, `highest_load_n` | The load at which the part breaks, as a multiple of yours and in newtons |
| `highest_load_known` | `false` when the solve ended before the part broke. The load is then one that it still holds |
| `breaks_suddenly` | The crack runs by itself once it goes, even if nothing moves the part further |
| `crack_starts_at_mm`, `crack_starts_at_faces` | Where it starts |
| `softer_at_highest_load` | How much more the part gives way just before it breaks. Near 0, nothing warns you |
| `crack_area_mm2`, `energy_taken_n_mm` | Cracked area at the end, and the energy that took |
| `length_scale_mm`, `element_size_at_crack_mm`, `nodes` | How finely the crack was followed |

The Workbench draws the load over the travel with a dot for every solved step, and the crack as a surface
inside the see-through part, at the highest load, while it breaks and at the end. The damage (0 is whole, 1
is broken) and the share of the strength that each place has used show as colours. Both fit the mesh of the
project, so `export.vtu_or_glb_3d` and `export.usd_3d` take the files as `fields_npz`.

## When to look twice

- **The crack starts at a support.** A clamped face in the model does not give way at all, so its edge has
  more stress than the real part. The result warns you. Name the face in `intact_faces` to see where the
  part breaks otherwise.
- **"Followed with 224 MPa".** A brittle material needs very small elements. Where `max_nodes` does not
  allow them, the crack is followed with less strength than you gave, the result says with how much, and
  the breaking load comes out too low. The bracket above breaks at 0.48 times its load with 5,000 nodes and
  at 0.495 times with 20,000.
- **Leave a margin.** The model has the same strength everywhere. Real cast iron, concrete and ceramics
  break at their worst flaw, and their strength scatters.

## How it works

The crack is not a gap in the mesh. A damage field, spread over a few elements, takes the stiffness away
where the energy that this sets free pays for the new crack (phase-field fracture). So the crack finds its
own start and its own way.

- **The load may go down.** Many parts snap: the longer the crack, the less load it needs. A solve that
  raises the load or the movement jumps over that. Here each step says how much energy the crack takes, and
  the load comes out. Every point of the curve is in balance.
- **The mesh gets finer ahead of the crack by itself,** at the most stretched places at first and then
  wherever the crack goes.
- **Cracks do not heal, and pressure does not open any.** `tension_split` says what counts as opening: the
  stretched principal directions (`spectral`), or growth in volume and shear (`volumetric_deviatoric`).
- **Three models** (`crack_model`). `cohesive`, the default, starts a crack at the tensile strength and lets
  the stress across it fade while it opens (PF-CZM), along a line, an exponential or the curve measured on
  concrete (`softening`). `at1` and `at2` are the classic brittle ones. Their strength follows from the
  length over which the crack is smeared, so they fit parts that are cracked already.

For loads or movements that are given step by step, as on the built-in brick, `method` picks how a step is
solved: displacement and damage in turn (`staggered`), or both at once by BFGS (`monolithic`). Both give the
same loads. A step that only just makes the crack run is hard on the first: on the notched plate below it did
not settle within 2,000 passes, and BFGS needed 321.

## How it is checked

| Check | Result |
|---|---|
| Notched plate in tension (1 mm, AT2, length scale 0.0075 mm), 0.0015 and 0.001 mm elements | 738 and 737 N, published 720 N |
| The same plate (length scale 0.03 mm), 10 steps of movement | Staggered 652.31 N, monolithic 652.30 N |
| L-shaped concrete panel (Winkler), cohesive | 7.3 kN, tests 6.8 to 7.6 kN |
| The same panel run as a part of a project, 12,000 and 25,000 nodes at the start | 7.6 and 7.4 kN |
| Notched mortar beam (CARPIUC), length scale 10 and 5 mm | 1,512 and 1,381 N, tests 1,605 ± 142 N |
| Strip with an edge crack, against the handbook formula | 0.97, 1.01 and 0.99 times that, with 6,000, 12,000 and 24,000 nodes |
| Wide rubber strip cut along its middle, against the energy that a sharp cut gives off | Tears on at 1.02 to 1.07 times the tear energy, on two meshes |
| Rubber sheet with a cut in its edge, against a sharp cut in a much finer mesh | 1.01 and 1.03 times the load, for cuts of 5 and 9 mm. 0.91 times with two thirds of the nodes |
| Even bar in tension | Breaks at its strength within 0.1 % |

Two things are not as good as the table looks. The crack in the L-shaped panel goes the right way, up and
to the side, but a little flatter than published: 165 mm from the corner it has risen 14 mm, against about
20 mm in a published run with the same length scale. And the breaking load of the mortar beam falls with a
shorter length scale, to 14 % below the mean of the tests.

The numbers are in `crack_growth_check.json` and `rubber_tearing_check.json` in `docs/assets/validation`.
`python scripts/verify_crack_growth.py` makes the first again in about an hour, and
`python -m scripts.verify_rubber_tearing` the second in about twenty minutes. The mortar beam is a
comparison with six published tests of one shape. For your part the result is numerically verified, not
tested.

## What it does not cover

- Metals that tear after they have yielded. The result warns you where a metal of the brief would yield
  first.
- Rubber without a cut, rubber whose tear energy depends on the speed of the tear, and rubber that softened
  under earlier loads.
- Impact. The loads rise slowly.
- The two sides of an open crack rubbing on each other.
- Wood, layered and printed parts that are weaker in one direction.
