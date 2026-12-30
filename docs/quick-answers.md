# Try other loads without a solve

*What if the load is 20 % higher? What if it comes from the side? How far can I go before the part misses its
safety factor? How warm does the rubber get at 8 Hz instead of 1 Hz?* Each of these is a new solve, and the
answer comes when you have stopped wondering.

After you [teach the solver your part](teach-the-solver.md), FormaMech can answer such questions from what it
learned, in about a second, on your part's own mesh. Every number comes with an error band that was measured
against the solver on your part. A load that the band does not hold for is given to the solver, and the
answer says why.

| You ask | Get ready once | Then ask |
|---|---|---|
| Peak stress, displacement and safety factor under other loads | `surrogate.teach_solver_3d`, then `surrogate.calibrate_part_3d` | `surrogate.predict_part_3d` |
| Which way of answering many loads is [the cheapest that is accurate enough](#which-way-is-cheapest) | `surrogate.choose_method_3d` | `surrogate.predict_part_3d` |
| How warm a part gets when it is loaded again and again | `surrogate.map_self_heating_3d` | `surrogate.predict_self_heating_3d` |

## Other loads

In the Workbench, open **Surrogate** and go to **Try other loads on your part**. Measure the error bands once.
From then on, move the sliders and read the answer, or let it find the largest safe load. On the command line,
with the bracket of [the lesson](teach-the-solver.md#run-it):

```bash
formamech agent invoke surrogate.calibrate_part_3d --workspace ./study --dry-run
formamech agent invoke surrogate.calibrate_part_3d --workspace ./study --extend-budget --max-fem-solves 40
formamech agent invoke surrogate.predict_part_3d --workspace ./study --args-json '{
  "loads": [{"scale": 1.2}, {"tilt_deg": [10, 0]}, {"scale": 3}]}'
formamech agent invoke surrogate.predict_part_3d --workspace ./study --args-json '{"find_largest_load": true}'
```

![Loads on a bracket answered from the model: sliders for size and tilt, safety factor with its error band, the curve over the load and the stress on the part](assets/workbench/workbench-quick-answers.png)

A load is given as a multiple of the load in your brief (`scale`), turned (`tilt_deg`, towards the directions
that the result names), larger on single faces (`face_scales`), or as forces in newton (`forces_n`). The
largest load is where the lower end of the band meets the safety factor of your brief, and one solve confirms
it. A part with a [pin load](design-brief-and-part-check.md#a-pin-or-bolt-in-a-hole) has one direction to turn
it in, around the hole.

The bands take 29 solves of your part, and 8 more when it was taught on a coarser mesh. For the bracket with
4,577 nodes that is about two minutes. They came out as ± 1.3 % for the peak stress at the nodes, ± 0.8 % at
the Gauss points and ± 0.6 % for the displacement.

## Which way is cheapest

Are quick answers worth it for your loads, and with which model? Say how many loads you expect to ask about
(`expected_loads`) and how far an answer may be from the solver (`tolerance`, 5 % unless you say otherwise), and
`surrogate.choose_method_3d` compares:

| Way | What it does |
|---|---|
| FEM | Solves every load |
| Accelerated FEM | Solves every load from the prediction of a [taught solver](teach-the-solver.md): the same result, sooner |
| Interpolation | Fills in between solved loads with a thin-plate spline |
| Reduced-order model | The model of the quick answers above: a few typical shapes of the deformation, and a Gaussian process for how much of each a load calls for |
| Neural operator | For other shapes of a template part, not other loads (below) |

With few loads it says to solve them, and spends no solve on finding that out. With enough of them it solves
loads on your part and picks interpolation or the reduced-order model by how far each is off on the loads it
learned from, left out one at a time: the faster of those within your tolerance, and the closer one when they
answer in about the same time. Only then it solves new loads and measures the error band of the pick, so the
band comes from loads that played no part in the choice. It takes the cheapest way within your tolerance.

In the Workbench it is **Choose how to answer many loads** on **Surrogate**. On the command line:

```bash
formamech agent invoke surrogate.choose_method_3d --workspace ./study --dry-run \
  --args-json '{"expected_loads": 1000}'
formamech agent invoke surrogate.choose_method_3d --workspace ./study --extend-budget --max-fem-solves 100 \
  --args-json '{"expected_loads": 1000}'
```

![The ways of answering 1,000 loads on the bracket, each with its error band, time per load, solves and why it was or was not chosen](assets/workbench/workbench-choose-method.png)

For the bracket of the lesson and 1,000 loads it picked the reduced-order model, within ± 1.2 %. Measuring
that took 45 solves, which paid off after 60 loads, and all 1,000 take about 3 minutes instead of the 48 that
solving them from a prediction takes. The times are those of one computer. A call that runs out of time keeps
its solves: call it again with the same arguments.

The model is then what `surrogate.predict_part_3d` answers with, at the tolerance of the choice, until you give
it another one. When the model is not within the tolerance, the choice says so, and the loads are solved.

For other shapes of a template part, give the folder of a parametric bundle:
`--args-json '{"bundle_dir": "bundle", "expected_loads": 50}'` compares its neural operator with FEM, from the
bands of `surrogate.calibrate_bands_3d`.

## How warm it gets

Rubber and soft plastics turn part of each load cycle into heat. How much depends on how far and how fast you
load them, and one [cyclic self-heating run](self-heating.md) answers for one pair of the two.
`surrogate.map_self_heating_3d` follows the part through its cycles for 16 pairs, learns what lies between them
and tests that on 29 others:

```bash
formamech agent invoke surrogate.map_self_heating_3d --workspace ./study --dry-run \
  --args-json '{"strain_from": 0.01, "strain_to": 0.1, "frequency_from_hz": 0.1, "frequency_to_hz": 10}'
formamech agent invoke surrogate.map_self_heating_3d --workspace ./study --extend-budget --max-fem-solves 100
formamech agent invoke surrogate.predict_self_heating_3d --workspace ./study --args-json '{
  "loads": [{"peak_strain": 0.05, "frequency_hz": 3}], "allowed_rise_k": 0.02}'
```

It takes the same material numbers and cycles as the single run. The answer has the peak temperature rise after
those cycles, the dissipated energy, the rise per cycle if no heat left the part, and the temperature on the part. With
`allowed_rise_k` it also says up to which peak strain the part stays below that at each frequency.

![How warm a bracket gets: sliders for peak strain and frequency, the rise with its error band, the curve over the frequency and the temperature on the part](assets/workbench/workbench-heating-map.png)

A map takes as long as 45 single runs, which for a large part is an hour or more. It keeps every run, so a call
that runs out of time goes on where it stopped. Fewer tests give a band sooner that promises less: with
`coverage` 0.8 and `confidence` 0.9 it needs 11 instead of 29.

## When an answer counts

An answer from the model is given only when all of these hold. Otherwise `doubts` says which did not, and the
load is solved (`mode: "certified"`, the default) or left open (`mode: "fast"`). `mode: "exact"` solves every
load.

| Check | Other loads | How warm it gets |
|---|---|---|
| The same part | Mesh, material, supports and loaded faces | Mesh. The material and the cycles are those of the map |
| Of what was learned | Size and direction of the loads | Peak strain and frequency |
| Possible | No material turned inside out | |
| In balance | Forces out of balance no more than in the test loads | Heat released, held and given off add up within the band |
| Good enough | The widest band is within `tolerance`: 5 % unless you say otherwise, or the tolerance of your last [choice](#which-way-is-cheapest) | The widest band is within `tolerance`, 5 % unless you say otherwise |

The trust receipt of such an answer has the tier `CONFORMAL_BOUNDED` and the statement
`surrogate_within_conformal_bound`, with the share of loads that may be outside (`alpha`), the share of the part
where a field may be (`gamma`) and the confidence. A solved load has the tier of any exact solve.

**A new part starts from nothing.** Bands measured on one part say nothing about another, so another shape,
mesh or material is always solved until it has bands of its own.

## What a band means

Of all loads in the range that was learned, at least 90 % are within the band, and there is a 95 % chance that
this is true. Both numbers are yours to choose (`coverage`, `confidence`). They hold however good the model is,
because the test loads were drawn at random and the model never saw them: a poor model gets a wide band, not a
false one.

The usual conformal band is narrower, and right *on average* over many calibrations. Yours is one calibration,
so the band here is the one that holds with the stated confidence for that one: with 29 test loads, the largest
gap of them.

## Do the bands still hold?

A band is measured once and used for a long time, perhaps after an update of the software, or only for loads in one
corner of its range. `surrogate.recheck_bands_3d` finds out. It solves loads that the bands were not measured on, 10
unless you say otherwise, and counts the answers that were outside. Half of the loads are picked at random from what
you asked and the model answered, the others from the whole range. In the Workbench this is *Check the error bands with
new solves*, under the band of your part.

```bash
formamech agent invoke surrogate.recheck_bands_3d --workspace ./study --args-json '{"workspace_dir": "bracket"}'
```

| Status | Meaning | Quick answers |
|---|---|---|
| `NOTHING_AGAINST` | Not more outside than the bands allow | go on |
| `CONFIRMED` | The new loads alone show again, with 95 % confidence, that the bands hold. 43 loads from the range without a miss are enough | go on |
| `BROKEN` | More outside than can be bad luck | stop: every load is solved until you measure the bands again |

**You can look as often as you like.** The counts of every check add up. A test that is repeated until something shows
finds something sooner or later, so this one is built for repeated looks: bands that hold are called broken in at most
5 % of projects, however many checks you make. The price is patience with small faults. If 30 % of the answers were
outside instead of 10 %, half of the time 37 loads are enough to notice; if 50 % were outside, 11.

The promise is for the whole range, and the loads you ask may lie where the model is weakest. They are therefore
counted apart, and too many misses among them stop the quick answers as well.

Every check is kept in `band_checks.json` beside the bands, and its counts are in the ledger. Quick answers also stop
when the two do not agree, so a check with a bad outcome cannot be taken back. `governance.verify_session_ledger` lists them, and the
[credibility table](design-brief-and-part-check.md#how-credible-the-result-is) of a part check counts them.

## How well it does

A bracket with 1,576 nodes, its bands measured as the defaults do it, then 200 more loads solved and compared.
`scripts/verify_part_answers.py` repeats it. The [replay of the rubber part](https://bbahtiri.github.io/formamech/)
shows each of its 200 loads in the browser, from saved results.

| Answer, 90 % band | Band | Within it, of 200 | Of those the model answered |
|---|---|---|---|
| Rubber, displacement | ± 1.1 % | 98.5 % | 99.4 % |
| Rubber, peak stress at nodes and at Gauss points | ± 0.92 %, ± 0.95 % | 95.5 %, 95 % | 100 %, 100 % |
| Stiff plastic, displacement | ± 0.30 % | 97 % | 100 % |
| Stiff plastic, peak stress at nodes and at Gauss points | ± 0.10 %, ± 0.11 % | 90 %, 89 % | 92.3 %, 91.8 % |
| Self-heating, peak temperature rise | ± 0.95 % | 90.5 % | 90.6 % |
| Self-heating, dissipated energy | ± 1.5 % | 96.5 % | 96.4 % |
| Self-heating, rise per cycle without heat loss | ± 0.63 % | 99.5 % | 100 % |

In a count of 200, 89 % is no contradiction to at least 90 % of all loads.

The model answered 159 of the 200 loads on the rubber part, 182 on the stiff one, and 192 of 200 for the heat.
The rest failed the balance check and went to the solver. Loads and parts of other kinds were asked 20 times
each: larger, smaller, turned further, pushed the other way, other proportions, another mesh, material, face
and support, and for the heat larger, smaller, faster, slower and another mesh. All 460 went to the solver.

An answer takes about 10 ms on this part, and less than 1 ms for the heat. A solve takes 0.3 to 0.5 s with a
trained start, and a cyclic run 17 s.

## Limits

- The band is about the solver on the same mesh. It says nothing about the mesh, the material model or a test
  in the lab. When the last [part check](design-brief-and-part-check.md#a-peak-stress-that-holds) found a higher
  peak on finer meshes, the answer says by how much.
- It holds for loads drawn evenly from the range, one quantity at a time. At the corners of the range the
  answers are less good than in its middle. If a load near the edge matters, solve it.
- Only elastic parts under steady loads, and self-heating of viscoelastic parts. Yielding, contact and cracks
  are always solved, because no model is reliable enough there yet.
- The rise is the one after the load cycles of the map, 12 at most. A part that is loaded for longer gets warmer,
  until as much heat leaves it as it makes. The rise per cycle without heat loss says how fast it can go on.
- The heating map needs a part that starts at the temperature of its surroundings.
