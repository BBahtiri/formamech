# How many load cycles does your part take?

A part that carries its load once may still break under it, after ten thousand times. A crack starts at the
most stressed place, grows a little with every cycle, and one day the part can not hold the load any more.
A stress check does not show this, and an S-N curve only says when the crack starts. This analysis follows
the whole life of the part in your project: until a crack starts, while it grows, and until the part breaks.

It also answers the question of an inspection: **the part has a crack. How long does it last?**

## Run it

Mesh, supports and loads come from the [design brief](design-brief-and-part-check.md). So do the load cycles, the load
ratio and the S-N curve when it [says how often the load comes](design-brief-and-part-check.md#a-load-that-comes-again-and-again),
unless you give others here. In the Workbench, open **Analysis**, choose *Load cycles until it breaks (crack growth)* and run it. On the command line:

```bash
formamech agent invoke cad.generate_sample_3d --workspace ./study \
  --args-json '{"workspace_dir": "bracket", "template": "l-bracket", "mesh_size_mm": 5}'
formamech agent invoke cad.set_design_brief_3d --workspace ./study --args-json '{
  "workspace_dir": "bracket", "material": {"preset": "aluminium-6061-t6"},
  "faces": [{"face_tag": "face-0004", "role": "clamped"},
            {"face_tag": "face-0006", "role": "loaded", "force_n": [0, -900, 0]}]}'
formamech agent invoke multiphysics.solve_fatigue_life_3d --workspace ./study \
  --max-call-seconds 600 --args-json '{"workspace_dir": "bracket", "planned_cycles": 100000}'
```

> A crack starts at (24.4, 9.7, 2.81) mm, on face-0007 and face-0008, after about 92,000 load cycles. The part
> takes at least 220,000 load cycles: its crack is about 41 mm² large then, and was not followed any further.
> That is 2.22 times the 100,000 it has to take.

The time of the call was over there. The part held up to then, so the answer to the question is known anyway.

The load goes away and comes back in each cycle. `load_ratio` is the lowest load over the highest: 0 is that,
-1 turns the load around, 0.5 only halves it. `load_factor` makes the cycles larger or smaller than the
loads of the brief, and with `planned_cycles` the answer says whether the part takes as many as it has to.

**As a requirement.** *At least 1 million load cycles until it breaks* is a window of the
[requirement contract](requirement-contracts.md#until-it-cracks-until-it-breaks). This solve is the evidence for it.

**A part that is cracked already.** Set `with_crack` and give the middle of the crack, the direction straight
out of it and its radius. Take the largest crack that your inspection may miss, and you have the cycles until
the next one is due. With less than `threshold_delta_k_mpa_sqrt_m` at its tip a crack does not grow at all, and
the answer says that too.

**A pin in a hole.** With a [pin load](design-brief-and-part-check.md#a-pin-or-bolt-in-a-hole) the S-N curve
says far too long for when a crack starts, so give the crack to follow (`with_crack`): its middle and direction are in
`pin_hole` of the part check, and a radius of 0.5 mm will do.

## What the material takes

| Number | Argument | Without it |
|---|---|---|
| S-N curve: when a crack starts | `fatigue_strength_coeff_mpa`, `fatigue_strength_exp`, `ultimate_tensile_mpa`, `endurance_limit_mpa` | Estimated from the tensile strength, for the metals of the brief, and the result warns of it |
| Growth law: how fast it grows, da/dN = C ΔK^m | `paris_c_mm_per_cycle`, `paris_m`, `threshold_delta_k_mpa_sqrt_m` | Upper bound of BS 7910 for steel, and for aluminium and titanium by their stiffness |
| Toughness: how large it is when the part breaks | `fracture_toughness_kic_mpa_sqrt_m` | Typical value for steel S355, aluminium 6061-T6 and 7075-T6, cast iron and concrete |

For another metal give `alloy_family`, its tensile strength and its toughness. For a plastic give its own curve
and growth law. Every value that was used is in `settings`, with where it came from.

With an S-N curve and no growth law, the analysis gives the cycles until a crack starts and stops there. A part
that is cracked already needs the growth law: a growth rate that is worked out from an S-N curve would be
hundreds of times too slow for steel.

## Reading the result

| In `findings` | Meaning |
|---|---|
| `cycles_to_break` | The life of the part. `null` when it was not followed to the end |
| `cycles_until_crack` | Until a crack of `starting_crack_mm` is there. 0 for a part that is cracked already |
| `cycles_while_small` | From there until the crack is large enough to be followed through the part |
| `cycles_until_through_wall` | Until the crack is through the part where that comes before it breaks |
| `cycles_solved` | How many were followed. The part takes at least these |
| `never_breaks` | The crack does not start, or does not grow |
| `takes_planned_cycles` | Whether the part takes `planned_cycles`. `null` when that was not found out |
| `crack_starts_at_mm`, `stress_at_start_mpa` | Where the crack starts, and the highest stress there |
| `stress_intensity_at_start_mpa_sqrt_m` | How hard the load pulls at the crack when it starts to grow |
| `crack_area_before_breaking_mm2` | How large the crack is just before the part breaks: what an inspection has to find |

The Workbench draws the size of the crack over the cycles, and the crack as a surface inside the part. When the
time of the call runs out, the result says how many cycles the part took up to then. On the command line
`--max-call-seconds` gives it more. In the Workbench a run may take ten minutes.

## When to look twice

- **A life is a rough number.** Two equal parts differ by a factor of two and more. The growth law without your
  own numbers is an upper bound, so the time from crack to break comes out on the safe side. The S-N curve
  is a median: half of the smooth test bars break before it.
- **Surfaces.** The S-N curve is that of polished bars. A rough, welded or rusty surface starts a crack much
  sooner. To be on the safe side, start from a crack (`with_crack`) and count only its growth.
- **Stress above yield.** The result warns you. Where the metal flows in every cycle, the S-N curve counts too
  many of them.
- **Loads that vary.** Here every cycle is the same. `multiphysics.evaluate_fatigue_rainflow` counts the stresses
  of a mix of loads.

## How it works

1. **Until a crack starts.** The largest principal stress at the surface, with Goodman's correction for the mean
   stress, on the S-N curve.
2. **While it is small.** A crack of 1 mm is too small for the mesh of a whole part. It is round and flat then, so
   the stress at its place gives ΔK, and the growth law adds up the cycles.
3. **Through the part.** The same phase-field solve as for the [breaking load](breaking-load.md) finds the way of
   the crack and the load at which each length of it would break the part. The load of your cycles over that
   load is the stress intensity over the toughness, so the growth law gives the cycles for each step of the way.

In Python, `piginot.stateful.crack_fatigue_path_3d` also has the classic phase-field model of fatigue, in which
each cycle wears down the toughness of the material (`FatiguePath3D`, and `cycle_by_cycle` for every single cycle,
solved by BFGS). Its growth law is an outcome, with the slope that theory predicts (see below). The analysis of
your part does not use it, because it needs a wear law that no datasheet gives.

## How it is checked

| Check | Result |
|---|---|
| Growth by wear of the toughness: slope of the Paris law for three wear laws, against 2n + 1 ([arXiv 2612.32290](https://arxiv.org/abs/2612.32290)) | 3.16, 5.25 and 7.33, published 3, 5 and 7: within 5.3 % |
| The same, 60 cycles one by one against 13 or 14 steps of many | 6 and 7 % more growth in steps |
| Strip with an edge crack, growth law given, against the handbook | 1.07 and 1.20 times the cycles, on two meshes |
| Bar with a round flaw of 1.5 mm inside, against the handbook | 0.68 times the cycles |
| Load ratio, threshold, one cycle that breaks the part, no growth at all | As the laws say |

A life goes with the third power of the stress intensity, so 20 % of the cycles are 6 % of that. The flaw inside
the bar comes out short, on the safe side: once it is large, its smeared edge reaches the surface early.

The numbers are in `docs/assets/validation/fatigue_crack_check.json`, and
`python scripts/verify_fatigue_crack.py` makes them again in about a quarter of an hour. This is numerical
verification. It has not been compared with a fatigue test of a part.

## What it does not cover

- A mix of large and small loads, and the slower growth after an overload.
- Several cracks that grow together.
- Cracks under pressure and shear alone. A crack grows where it is pulled open.
- Corrosion, heat and holding times.
- Rubber. Its [breaking load with a cut](breaking-load.md#rubber-that-is-cut) is there, its life is not.
