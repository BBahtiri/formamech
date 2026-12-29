# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added (check your own model)

- **A model built elsewhere can be checked against the solver.** `validate.prepare_model_test_3d` writes load cases of your part without answers, your model saves its displacement or stress to a file, and `validate.check_outside_model_3d` solves the same loads and reports how close it came, which loads it can answer and which have to be solved ([check your own model](docs/check-your-own-model.md)). FormaMech never runs your model, and the solves are kept for its next version.
- **Workbench.** *A surrogate from elsewhere* on Validate has both steps, the worst case on the part in 3D and the last check.
- **External qualification can bound the wrong answers.** The policy `max_wrong_answer_rate` fails a model when too many of the holdout cases it would answer are off by more than the tolerance. It is off unless set.
- **A downloadable example**, `examples/check_your_model`: a plain PyTorch model for a rubber bracket, and the input files of its check, which can be re-run without training or solving.

### Added (a pin or bolt in a hole)

- **A load through a pin presses where the pin does.** `"pin": true` on a loaded face of the design brief, or *Force from a pin or bolt in the hole* in the Workbench, spreads the force over the side of the hole that faces it instead of evenly over the face ([design brief](docs/design-brief-and-part-check.md#a-pin-or-bolt-in-a-hole)).
- **The life of a rubbed hole is counted by crack growth, as a lower bound.** The S-N curve of smooth bars gave test lugs 42 times their life. A 0.127 mm crack grown by the BS 7910 law came out 8 to 14 times short, so it errs on the safe side. Nothing is fitted to the tests.

### Fixed (refused part checks)

- **A part check refused for memory or time could leave a result behind.** The limit was judged only after the report, passport and result fields were saved, so a refused check could show PASS. It is now judged before anything is saved, also for `certify.check_revision_3d` and candidate ranking.

### Fixed (method choice for other shapes)

- **`surrogate.choose_method_3d` could pick FEM although the neural operator was several times faster.** It timed the operator on its first answer, which also pays for starting up. It now times a later one.

### Added (check a new version of a part)

- **Changed a part in CAD? FormaMech says which requirements it still meets.** `certify.check_revision_3d` takes the new STEP file, carries supports, loads, material and the requirement contract over to it, checks it where no saved result holds any more, and compares old against new: pass, review, fail, solve again or test needed ([CAD revisions](docs/cad-revisions.md)). The old version is not touched.
- **Command line for CI.** `formamech check-revision new.step --project study --part box` prints the table and exits 3 when something needs a person.
- **Workbench.** *Check a new version* on Certify: choose the new file and see the table and the changed faces.

### Added (end-to-end tests with real data)

- **Five runs from a real file to the passport**: a CAD part, stress against tested specimens and a tested beam, fatigue lives and a breaking load, a robot arm with recorded motions, and a walking robot with 277 s of real walking (`python -m scripts.e2e`, data downloaded on demand and pinned by SHA-256).
- **Limits fixed before the first run**, and the ones that a run misses listed with their numbers in [the results](docs/end-to-end-tests.md).
- **On every change**, each run on a small stand-in and a check of the committed result files.

### Added (a warning where a number may be wrong)

- **A fatigue life from an estimated curve says so.** The metals of the design brief have no measured S-N curve: theirs is estimated from the tensile strength. The part check, the life under load cycles, and the part checks of arm moves, walks and `robotics.part_life` now warn of it, say how far such an estimate can be off, and ask for a measured curve.
- **A short calibration of the sensor twin says so.** Below thirteen sets of readings under known loads for each loaded face, the calibration, every reconstruction that uses what it measured and the log replay now warn that the answer can name the wrong load positions with confidence.

## [0.5.0] - 2026-12-28

FormaMech is now one flow for your own part and your own robot, with a browser Workbench in the released package.

- **Workbench.** Install the `workbench` extra and run `formamech ui`.
- **Your part.** Teach the solver your part, try other loads without a solve, and let FormaMech pick the cheapest accurate way to answer many loads. Ask at which load it breaks, how many load cycles it takes and which of your designs breaks first.
- **Your robot.** Bring your own robot, find how heavy and fast it can work, keep the part on it within its limit, and take the controller out as C code or a ROS 2 package.
- **Evidence.** Part checks against a design brief, a credibility table after ASME V&V 40, and the evidence for a robot for the person who judges its safety.

**If you come from 0.4.0:**

- `formamech ui` opens the Workbench. The classic Streamlit interface is `formamech ui --legacy`, with the `ui` extra.
- The MCP server over HTTP now needs a bearer token and refuses unlisted origins.
- Topology optimisation is checked again on finer meshes, so its compliance and displacement numbers differ from 0.4.0.
- `optimize.ffd_shape_3d` in 0.4.0 could shrink a pressure-loaded face and so lower the total load without saying so. 0.5.0 keeps the force, so a displacement limit that a shape kept in 0.4.0 may now be reported as not kept. Run such results again.

**Known limits:**

- A breaking load can come out too high on a coarse mesh. On a notched mortar beam it was 26 % high with the default mesh, and the result warned. Allow more nodes when it warns.
- On a detailed real part, such as an SO-101 plate, a part check can stay `UNPROVEN` at the default settings, because the peak stress cannot be followed onto a finer mesh within 150,000 unknowns. Raising that limit can run into the 4 GB memory limit, and the check is then refused. Files that a refused check leaves in the project are not a result.
- A fatigue curve estimated from the tensile strength can give a life that is off by a factor of up to about 3, too long or too short, and nothing warns that the curve is an estimate. For smooth 6061-T6 bars at 180 MPa it gave 2.97 million cycles where the tests had a median of 1.5 million. Enter a measured fatigue curve for real decisions.
- For a notched part such as a lug on a pin, `certify.check_part_3d` can give a fatigue life far too short, and nothing warns about it. At 12 kN it gave about 760 cycles where the tested lugs had a median of 73,878, and at 20 kN less than one cycle where they had 18,302. The error is on the safe side.
- Load identification can name the wrong load positions when its calibration test is short, and nothing warns about it. Calibrated on a third of a test, it named the wrong jacks in 3 of 12 cases.
- The band of `robotics.run_band` was confirmed on simulated robots only. On 7 motions recorded on a real SO-101 arm, none stayed inside it, where it states a 90 % chance. In a fast sweep a joint was up to 15 degrees off its command where its band was 5 degrees wide. Do not rely on the band for a real arm.
- The life of a part on a walking robot comes back as "unsure", with a very wide range, when the joint log is slow compared with the impacts. A real 500 Hz walking log with impacts of 5 g did this.

### Fixed (how much further a lighter part gives way)

- **`design.lighten_part_3d` could state a lighter part to be far softer than it is.** The number came from the model that the search for pockets works on, not from the part it cuts: a mounting plate 27 % lighter was said to give way 34.7 times as far, and its exact solves say 1.8 times. The number (`times_softer`) is now the ratio of the strain energies of the two exact solves, and is left out when one of the parts was not solved. Every candidate of a ranking states its `strain_energy_mj`.

### Fixed (a new shape is judged with the whole load)

- **A smaller loaded face no longer means a smaller load.** A pressure pushes on an area, so a design step that made a loaded face smaller also made the load smaller, and the new shape could pass for that reason. `design.reshape_part_3d`, the ranking and taking over of candidates and `design.round_corners_3d` now raise the pressure on such a face so that the total force stays, and state both. `optimize.ffd_shape_3d` keeps the force on its loaded end, which it used to narrow from 8 mm to 6 mm and so take 44 % of the load away, in 0.4.0 too. A displacement limit that its shape kept with the smaller load may now be reported as not kept.

### Fixed (breaking load of a part on two supports)

- **A part on two supports could get a breaking load far too high, with no warning.** Where the load sits on
  the section that breaks, as on a beam bent in the middle, the width of the crack came from a section four
  times too large: a notched mortar beam came out at 2,610 N, and the tests broke at 1,605 N. The right
  section is taken now, which gives 2,020 N with the default mesh and 1,730 N with 40,000 nodes. The result
  says when the crack is wide for the section that it has to break through.

### Fixed (optimised designs are solved again on finer meshes)

- **The optimisers no longer call the numbers of their own mesh verified.** An optimiser works on a coarse mesh that gives way less in bending than the part. On small test blocks in bending, the same shape moved about three times as far on a fine mesh. `optimize.topology_simp_3d` and `optimize.ffd_shape_3d` now solve the shape they end with on finer meshes until the displacement and the compliance change by 5 % or less (`mesh_check`). This is not a proven bound on the error.
- **What you see when it does not hold.** The call keeps `ok` true and gets `LIMIT_EXCEEDED_ON_FINER_MESH`, `STILL_CHANGES_ON_FINER_MESH` or `NOT_CHECKED_ON_FINER_MESH`. A topology result then claims `NOT_VERIFIED`.
- **A topology result that is not one piece is no longer called verified.** Some results were held together only along edges or at corners. They now get `NOT_CHECKED_ON_FINER_MESH`, and the hint says which settings to change. The agent example under `examples/` had such a result and now uses settings that give one piece.
- **A limit that the shape optimiser's mesh kept and the finer mesh broke** comes with `design_mesh_limit_mm`, which holds the optimiser's own mesh to less while your limit is still what is checked.
- **Topology numbers are different from before.** `certified_fem_compliance_mj` and `certified_max_displacement_mm` are now those of the finest mesh. Numbers saved from an earlier version are too small.
- **Workbench.** The page of an optimiser run shows the design, the verdict and the table of the finer meshes.

### Added (which way of answering many loads is cheapest?)

- **FormaMech picks how to answer your loads, by accuracy and cost.** `surrogate.choose_method_3d` compares FEM, FEM started from a prediction, interpolation between solved loads and a reduced-order model for the number of loads you expect and the error you allow. With few loads it says to solve them, without spending a solve. Otherwise it picks a model by how it does on the loads it learns from, measures the pick on new loads, and keeps it for quick answers ([Which way is cheapest](docs/quick-answers.md#which-way-is-cheapest)). For other shapes of a template part it compares the neural operator with FEM.
- **Interpolation as a quick-answer model**, a thin-plate spline between solved loads, with the same error bands, checks and fallback to the solver as the reduced-order model.
- **Workbench.** *Choose how to answer many loads* on Surrogate: each way with its error, time per load, solves, and why it was or was not chosen. The quick answers below say which model answers.

### Fixed (a run that stops at the time limit)

- The next step offered after `TRAINING_STOPPED_AT_TIME_LIMIT` is the capability that stopped. It was *Teach the solver your part* also when something else had run out of time, such as measuring the error bands of a part.

### Changed (your first visit)

- **A short README with a runnable example at the top.** `python -m examples.first_prediction` asks a shipped model two questions: it answers one with error bounds and refuses the other. The long material is now in the docs: [install](docs/installation.md), [capabilities](docs/capabilities.md), [what FormaMech reads, writes and runs](docs/compatibility.md), [validation studies](docs/validation.md) and [use from an AI agent](docs/agents.md).
- **The capability count and the solver table come from the code.** `scripts/sync_doc_facts.py` writes them, and a test fails when a page disagrees.

### Fixed (first install)

- `formamech ui` starts the Workbench again. It stopped with an `AttributeError`.
- With only `formamech[runtime]` installed, `formamech predict` works again. It asked for SciPy.
- `formamech predict --output` creates the folder for the result.
- The install commands for CAD now use `cad-gpl`, which brings the mesher that CAD import needs. `cad` alone does not.

### Added (the evidence for a robot, for the person who judges its safety)

- **One page and one ZIP.** `export.robot_evidence_package` collects your requirements with the checks that answer them, and every check with its answer, its assumptions, the model it holds for and the run behind it ([Evidence for a safety engineer](docs/bring-your-own-robot.md#evidence-for-a-safety-engineer)). Nothing is computed again, and the package can be checked with `sha256sum`.
- **What is open comes first.** Checks that said no, requirements without a check, results that are out of date, and what no check looked at, each with the step that closes it. Earlier runs on the same robot that did not hold are named too, also when a newer one holds.
- **It claims no more than there is.** A requirement gets at most *its checks hold*, a log counts as the real robot's only when it was given as one, and no clause of a standard is named.
- **The credibility table knows the robot.** The life that your part has used on the robot is a third statement in it, with the evidence for each ASME V&V 40 factor.
- **Workbench.** Step 29 on Robotics, linked from Deliver. The robot card says when newer runs are not in the package. Lists of rows in every form can have their own names, and choices show their labels.

### Added (how far your real robot may be off from the plan)

- **A band instead of one simulation.** `robotics.run_band` drives a planned run of an arm with 200 robots that could all be the real one, and says how far the tool may leave its path, how close the joints and your part may come to their limits, and which unknown makes the band wide, so that you know what is worth measuring ([How far the real robot may be off](docs/bring-your-own-robot.md#how-far-the-real-robot-may-be-off)). Fitted drives, the payload and the part come from the project.
- **A log of the real robot against it.** The torque is predicted along the motion that was measured. When it does not fit, the result names what explains it, such as a payload that is 1.3 kg too heavy or an elbow that drags, and what to do.
- **Not confirmed on a real robot.** The chance that the band states was confirmed on simulated robots only. On 7 motions recorded on a real SO-101 arm, none stayed inside it ([the numbers](docs/bring-your-own-robot.md#how-much-the-band-is-worth)). The result says so.
- **Checked against MuJoCo.** Of 400 hidden robots, 367 stayed within the distance that was stated for 90% of them, and all 400 logs fit. A payload that was too heavy was found in 78 of 80 logs, a joint that rubs in 63 of 63.
- **Joints that friction holds still are named.** Where friction can hold a light joint although the run moves it, the result warns that the band of that joint says little. Where no robot that shapes the band moves it, the stated chance does not cover that joint.
- **Workbench.** Step 28 on Robotics shows the band, the log in it and what to do next, and hands the log on to the life of your part. The robot card says whether the robot fits.
- **A check that anyone can repeat** (`scripts/verify_run_band.py`).

### Fixed (elastomer bushing)

- **The data correction of the bushing twin stops at its calibrated range.** Outside it (2 % allowed at each bound) the twin now answers with its physics part alone, as the guide promised: stiffness, loss factor, heat power and temperature rise. For bush1 DYN1 at 0.5 mm and 20 Hz it gave 15,679 N/mm where the physics part gives 17,647 N/mm. The design view says when a target curve leaves its twin's band.
- **The guide's count of sets that meet the loss factor target is 9 of 14, not 8.** The results section of the [bushing guide](docs/elastomer-bushing.md) is now written from the benchmark, and a test fails when it differs.

### Added (does your bushing need a model at all?)

- **Plain interpolation as a baseline.** `validate.calibrate_bushing_twin` scores linear interpolation of the calibration runs on the same held-out runs, and the Workbench shows it next to the twin. On the published data it meets both targets on more runs than the twin: 877 against 864 of 882 with amplitudes held out, 772 against 764 of 784 with frequencies held out.

### Added (see the bracket study without installing anything)

- **A page that replays the study behind quick answers.** Every one of the 200 loads on the rubber bracket: what the model said, what FEM found, the stress on the part, and why 41 loads went to the solver. It also shows the 180 questions of other kinds that the model declined. The results are saved ones, and the page says so. It is built from the Workbench's own viewer and cards into one file that opens in any browser (`npm run build:replay` in `frontend/workbench`), and GitHub Pages publishes it.
- `scripts/verify_part_answers.py --replay` records every load for it.

### Fixed (where a brittle part breaks)

- **The breaking load no longer misses a weak place beside a sharper one.** The solver made its mesh fine where one point was stretched the most, and left the mesh elsewhere stiffer than the part. It now averages the energy that opens a crack over the length of the crack, makes the mesh fine at every place that is nearly as stressed as the first one, up to three, and lets the solve find which gives way ([When you know where it breaks](docs/breaking-load.md#when-you-know-where-it-breaks)). On 20 jet engine brackets, with meshes that start within 60,000 nodes, the load is now lower than or the same as before, by 3 % in the median and up to 9 %, in about the same time. At the default of 12,000 nodes, six of them changed by about 1 % at most, up or down. `places_checked_mm` names the places.
- **Breaking loads saved before can be higher than a new solve gives.** Solve again where it matters.

### Added (which of your designs breaks first?)

- **Many designs of a brittle part ranked by the load at which they break, from their STL files and without a solve.** `surrogate.judge_designs_3d` gives each one its breaking load with an error band and the three places where the crack is most likely to start ([Which of your designs breaks first?](docs/judge-designs.md)). A neural operator has learned the stress in such parts. A design with other holes or a shape unlike the lessons gets no load, and the reason.
- **From the ranking to the solver.** `design.adopt_judged_design_3d` makes a design a part of its own, held and loaded as its family is. The breaking load then starts with a fine mesh at the places the judge named (`judged_start`), and says how far off the judge was. If you know the place yourself, give it as `starts_near_mm`.
- **A judge for your own part.** `surrogate.teach_design_judge_3d` learns from your designs with FormaMech's own solvers, breaks some of them for the error band, and goes on where it stopped.
- **Workbench.** *Rank your designs by the load that breaks them* on Surrogate: the ranking against the load you need, each design in 3D with its places, and the solve that confirms it.
- **Study 5** ([open data](docs/open-source-3d-studies.md)): on 45 jet engine brackets of the DeepJEB dataset that it had not seen, the judge was 3.8 % off the solver's breaking load in the median, and 41 of 45 broke within 10 mm of a place it named.

### Added (how heavy and how fast your robot can work)

- **The edge of what the robot can do, and what is behind it.** `robotics.working_limits` finds for each payload the fastest move of an arm or the fastest walk of a humanoid, the heaviest payload, and which limit stops the robot there: joint speed, torque, motor heat, the part you mounted, the grip or balance ([How heavy and how fast it can work](docs/bring-your-own-robot.md#how-heavy-and-how-fast-it-can-work)). It takes all of them from the project and names what is missing.
- **The edge is driven, not only computed.** An arm is driven at up to three points of it with position control, torque limits and friction. A walk has to hold in FormaMech's simulation and in MuJoCo.
- **Checked against MuJoCo.** In 108 random moves of the demo arm, no joint came to its full torque limit 10% slower than the edge. In 12 random walks of the demo biped, all hold in both simulations with 10% shorter steps than the edge.
- **Workbench.** Step 27 on Robotics draws payload against speed, with the curve of each limit, says what was judged and what is missing, and takes a point of the edge to the arm's or the walk's own step. The robot card shows the result.
- **Longer steps.** `control.humanoid_walk` takes steps up to 1 m, for robots larger than the demo biped.
- **A check that anyone can repeat** (`scripts/verify_working_limits.py`).

### Added (how much of its life the part on your robot has used)

- **A record of what the part has been through.** `robotics.part_life_used` takes a joint log of the real robot, or a simulated run, and adds the damage it did to the part you mounted. You get how much of its life is used, how many hours are left at this work, whether to go on, plan a replacement, replace or inspect it, and what would make the answer surer ([What the part has been through](docs/bring-your-own-robot.md#what-the-part-has-been-through)).
- **It says how good your log is.** Slow samples hide shocks, and encoder steps look like them. In 240 noisy logs of simulated runs the true damage always lay in the range that the log's own report gives. An IMU on the part makes that range thousands of times narrower.
- **A rough surface lasts less long.** `surface_roughness_rz_um` in `part_health_settings` counts it in every part check on a robot (FKM guideline).
- **Joint logs of runs carry the base's IMU, the locked joints and the payload**, and the log reader takes such columns from your robot.
- **Workbench.** *Keep count while the robot works* on Robotics, with the record, the logs and their shares, and the state of the part on the robot card.
- **A check that anyone can repeat** (`scripts/verify_part_life_used.py`).

### Added (a humanoid keeps your part below its limit)

- **The pace that your part survives.** With `part_health`, `control.humanoid_walk` takes the steps you ask for more slowly when they would take the part you mounted over the limit from its design brief, until the part survives them, and says how fast that is ([The part on a walking robot](docs/bring-your-own-robot.md#the-part-on-a-walking-robot)). In 20 random walks of the demo biped with a loaded bracket on its pelvis, all 20 took the bracket over its limit before and none does now; the steps took 1.25 times as long in the middle case, twice at most.
- **The limit in the balance controller.** `control.humanoid_walk` and `control.humanoid_stand` choose the joints' motion so that it does not overload the part, and give way only when the robot would fall otherwise. When that changed the motion, the same run is made without it, and the result shows both.
- **A stand checks the part too.** `control.humanoid_stand` takes a `payload` and `part_health`, and says how many runs like that one, push and all, the part lasts.
- **The same limit in the C code.** `export.humanoid_controller_c99` writes the controller with the part's limit in it, reports the part's stress at every step, and refuses when the design brief changed since the test.
- **Workbench.** Steps 14 and 15 on Robotics show the part with and without the limit, the pace it survives, the stress over the run and its life, and step 18 says what the C code keeps.
- **A check that anyone can repeat** (`scripts/verify_part_limit_walking.py`).

### Added (the arm knows what your part survives)

- **The stress limit of your own part is a limit of the robot.** `control.robot_mpc_track` takes `part_health` for arms: the fast filter then keeps the part that you mounted below the limit from its design brief, at any payload in the range, and stops the robot only as hard as the part takes ([The part on an arm](docs/bring-your-own-robot.md#the-part-on-an-arm)). In 80 random moves of the demo arm, 57 took a bracket over its limit without the filter and none with it.
- **The fastest move that the part survives.** The controller plans the straight move time-optimally for the part and the joints, and says how long it takes for each.
- **The same limit in the ROS 2 node.** `export.ros2_robot_safety_package` ships it with the tested filter and publishes the part's stress as a share of its limit. It refuses a filter behind which the part went over its limit, or whose design brief changed since.
- **Life over the moves.** The part's fatigue damage over the number of moves it has to last, with the move there and back as one cycle, and how much the weight alone loads it.
- **Workbench.** Step 10 on Robotics shows the part's stress with and without the filter, the time the part takes and its life. The robot card names the part's peak.
- **A check that anyone can repeat** (`scripts/verify_part_limit_filter.py`).

### Changed (the arm knows what your part survives)

- **The part's own vibration is in its stress, and in its life.** A walk or a move was refused a verdict whenever the part's first frequency was below five times that of its load. Now the part swings with its load at its own frequencies, and there is no verdict only when the peak hangs on how soft the real joint is and how much it damps.
- **The stress of a landing no longer depends on the time step of the simulation.** It was the robot's change of speed over one step, so half the step gave twice the stress.
- **A walk on soft soles starts with the soles pressed in by the robot's weight.** It started a little too deep and threw the robot up, which was the hardest jolt a part on it saw.
- **The part feels the jolt when the robot starts.** A run took the part as calm under its first load, so the first push of a move was missing. The plan for an arm now pushes and brakes over one swing of the part, which leaves it calm.
- **The controller of an arm with a part follows its plan exactly** as long as no torque limit is reached. It stopped its search after 60 iterations, some way off the plan in the first steps.

### Added (what a result rests on)

- **A credibility table with every part check.** It puts the evidence of your project under the 13 credibility factors of ASME V&V 40-2018 and names the next step where something is missing ([How credible the result is](docs/design-brief-and-part-check.md#how-credible-the-result-is)). `governance.credibility_table_3d` takes in what came later, such as a test of the part or a sign-off, without a new solve. The passport carries the table, and is written as a page to hand over as well. The table grades nothing and claims no conformity.
- **Error bands are checked again.** `surrogate.recheck_bands_3d` solves new loads and counts how many quick answers were outside of their band, for other loads and for self-heating. When there are more than the bands allow, quick answers stop until the bands are measured again ([Do the bands still hold?](docs/quick-answers.md#do-the-bands-still-hold)). The counts are in the ledger.
- **A part no longer passes on the stress of a single mesh.** When its peak stress cannot be followed onto a finer mesh, for example because that mesh is too large, `certify.check_part_3d` says `UNPROVEN` and what was in the way. Before, it passed with a note ([A peak stress that holds](docs/design-brief-and-part-check.md#a-peak-stress-that-holds)). With `peak_check: "never"` it still answers for the mesh of the part only. A session with a higher `--max-dofs` now also allows the finer meshes of the check to be as large.
- **Only a measurement is a test.** A calibration of the sensor twin now records which of its readings were simulated.
- **Workbench.** The table on Certify, with links to the next steps and a sign-off form that opens with the report filled in. The state of the error bands and new checks of them on Surrogate and in the audit trail.

### Added (how long a part on a walking robot lasts)

- **Many different walks instead of one repeated.** `robotics.part_life` walks your humanoid 24 times or more, each time with its own payload, steps, pace and push, and adds up what they do to the part on it. You get the steps until a crack starts with a likely range, what wears the part most, and the hardest walk to look at ([Many walks instead of one](docs/bring-your-own-robot.md#many-walks-instead-of-one)). In the example of the guide a step of the varied walks does 140,000 times the damage of a step of the middle walk, which one walk repeated does not show. The part's own vibration counts, and its stress limit is in the controller as in a single walk.
- **A walk can be pushed.** `control.humanoid_walk` takes a `push` like the stand does, also on MuJoCo's floor and in the check of the exported controller.
- **Workbench.** *Walk many times, never twice the same* on Robotics, a link to it from the part check of a walk, and the life of the part on the robot card.

### Fixed (labels of the Robotics page)

- **A label belongs to its own field.** The forms on one page used the same field names, so a click on a label, or a screen reader, went to the first form of the page.

### Added (load cycles as a requirement)

- **"It has to take 1 million load cycles" is part of the design brief.** The part check then compares the peak stress with what the S-N curve of the material gives for that many cycles, and says after how many a crack starts ([A load that comes again and again](docs/design-brief-and-part-check.md#a-load-that-comes-again-and-again)). For steel S355 and two million cycles that is 268 MPa instead of 355 MPa. The ranking of candidates, *Lighten a part*, *Reshape a part* and the radius of a sharp corner go by the same limit. A brief that does not say it is checked as before.
- **Three more windows for a requirement contract:** the load cycles until a crack starts, the load cycles until the part breaks, and the breaking load ([Until it cracks, until it breaks](docs/requirement-contracts.md#until-it-cracks-until-it-breaks)). The last two rest on the saved solve of your part, and only while it fits the part, the brief and its receipt.
- **In words.** "Has to take 2 million load cycles, fully reversed" goes into the brief and into the contract.
- **The same cycles everywhere.** The solve of the load cycles and the part health check of the humanoid's walk take the S-N curve of the brief, unless you give another.
- **Workbench.** The brief on Geometry asks how often the load comes. Certify and *Compare candidates* show the load cycles, and a requirement that waits for a solve links to it.

### Added (lighter versions of your own part)

- **Pockets where your loads need the least material.** `design.lighten_part_3d` cuts them into your STEP file with straight sides and the corner radius of your cutter, for each reduction you ask for, and checks every version against your design brief. The lightest one that passes is on top, and one click takes it over with your supports and loads ([Make your own part lighter](docs/design-brief-and-part-check.md#4-make-your-own-part-lighter)).
- **Workbench.** *Lighten a part* on Design works on the part of your project and draws the pockets of every version. Before, it made a block of its own; `optimize.topology_simp_3d` still does.

### Added (your own part, reshaped)

- **A part that is too weak gets strong enough, with little material.** `design.reshape_part_3d` moves the flat faces of your STEP file, outwards where the part is too weak and inwards where it is stronger than it has to be. Held and loaded faces, holes and rounds keep their place. Each version is checked against your design brief like any other candidate ([Reshape your own part](docs/design-brief-and-part-check.md#5-reshape-your-own-part)). A plate that reached 1.16 of the 1.5 it was asked for passes with 24 % more mass.
- **Workbench.** *Reshape a part* on Design works on the part of your project. You tick the faces that have to stay, in a list or in the picture, and see how far each face moved in every version. Before, it reshaped a sample block; `optimize.ffd_shape_3d` still does.
- **From a result to the change.** A part check that comes out too weak, or far stronger than asked for, links to the step on Design that changes the part. So does a requirement that the part cannot meet, which used to name the sample block.
- **A part is no longer refused for a single flat element.** The mesher leaves one now and then, in about one mesh of ten of a thin plate, and it is mended now, also when you import a part.
- **Faces of the brief are found on coarse meshes as well.** How much of a face is left was judged by the middles of its triangles, which is too rough where it has only a few.

### Changed (candidate ranking)

- **A ranking takes about a third of the time.** Only the parts that lead get the certificate of their energy, together with the peak stress on finer meshes. The safety factors are the same as before.

### Fixed (the fracture study)

- **Study 4 no longer claims a speed-up that does not hold.** It said that an operator's first guess makes a 3D fracture solve 1.33 times faster with the same end state. With the present solver the guess saves nothing on one mesh and 59 % of the solves on another, and once the crack has run through, the two starts end in different cracks. The page now says so, with new numbers and a new figure ([Study 4](docs/open-source-3d-studies.md#study-4-3d-phase-field-fracture-with-a-predicted-start-carpiuc)).
- **The study's script runs to the end again.** It allowed fewer passes for each load step than the step in which the crack runs through can need. It also reports up to which step both starts give the same crack.

### Added (a peak stress that holds)

- **The part check follows the peak stress onto finer meshes until it holds.** `certify.check_part_3d` meshes your CAD file again with smaller elements where the stress is high, and takes the safety factor from the finest mesh ([A peak stress that holds](docs/design-brief-and-part-check.md#a-peak-stress-that-holds)). A plate with a hole settles at 34.1 MPa, where its 5 mm mesh shows 31.3 MPa and the handbook has 34.6 MPa.
- **Which radius a sharp inner corner needs.** A model has no highest stress in an inner corner that is drawn without a radius. The check says how large the radius has to be to carry your load. When the real part is not known to have that much, the verdict is the new `UNPROVEN` instead of `PASS`. `corner_radius_mm` states the smallest radius the part has.
- **The same number everywhere.** The ranking of candidates follows the part that leads, a requirement contract accepts a safety factor or a peak stress only when it holds, and answers without a solve say when finer meshes read higher.
- **Workbench.** The result of a check shows the peak on each mesh and a table of the sharp corners with the radius each one needs.
- **A comparison that anyone can repeat** (`scripts/verify_corner_radius.py`).
- **Round a sharp corner in your CAD file.** `design.round_corners_3d` writes the radius that the check asks for, or your own, into a copy of your STEP file and keeps your supports and loads, so the next check is one click away.
- **A changed version of your part keeps its supports and loads.** Import it again, or rank it as a candidate, and every face of the brief is found by its place, also in a bore or on a slope. Before, the brief had to be written again, and only faces on the sides of the bounding box could be carried over.

### Changed (a peak stress that holds)

- **Stress at the edge of a clamp or a load is left out of the safety factor** where it rises with every finer mesh, and the report names the edge. Before, it was counted and came with a warning.
- **A part check costs 2 to 6 more solves.** `peak_check: "never"` keeps to the mesh of the part, as before. The check plans its time by the size of each finer mesh, so on a slow computer it ends with the meshes it got to instead of running over the limit of the call.
- **Contracts with a window on the safety factor or the peak stress need a new part check,** because earlier reports do not say whether the peak holds.

### Fixed (jobs on Windows)

- **A running job no longer fails to load, or drops out of the list,** while its record is being replaced.

### Fixed (the robot card after a part is mounted)

- **A part you just mounted counts as done.** The robot card and `robotics.robot_status` said "the part was meshed again since" right after mounting, because the mesh was compared with its preview file. The step now goes out of date only when the part is meshed again, and mounting is no longer offered as the next step for a part that is already on the robot.

### Changed (breaking load)

- **The way to the break takes fewer steps.** The first step goes to where a place has begun to take damage, as the part moves as if it were whole until then. A jet engine bracket took 5 steps instead of 9, and the L bracket of the guide 5 instead of 11. Their breaking loads stayed within 1 %.
- **`intact_within_mm`**, the width that stays whole around `intact_faces`, such as under the head of a bolt, for the breaking load and for load cycles. Without it the width follows the length scale of the crack, so that it changed with the mesh. The result warns where that keeps more than a third of the part whole ([When to look twice](docs/breaking-load.md#when-to-look-twice)).
- **A part that stays whole nearly everywhere is refused.** On a very coarse mesh the kept faces used to cover all of a bracket, and it "held" 44,821 times its load.

### Added (parts that are only a skin)

- **STL files, and STEP files that hold faces but no solid, open like any other part.** Shapes from topology optimisation, scans and shape databases used to be refused with "requires exactly 1 solid volume, found 0". With `formamech[cad-skin]` they are filled, on the Geometry page, in `cad.import_3d`, over MCP and with `formamech cad import-3d` ([Parts that are only a skin](docs/workflow_3d.md#parts-that-are-only-a-skin)).
- **Holes, pins and flat faces are found on the skin and named,** with the diameter of the round ones, so that supports and loads can refer to them.
- A skin that does not close, several parts in one file, and a mesh that would lose more than 3 % of the skin are refused, each with what to do.

### Added (how many load cycles does your part take?)

- **The life of the part in your project under a load that repeats.** `multiphysics.solve_fatigue_life_3d` says after how many cycles a crack starts, where, how it grows through the part and when the part breaks ([How many load cycles does your part take?](docs/load-cycles.md)). It takes the S-N curve, the growth law of the crack and the toughness of the metal in the design brief, or your own, and says which it used.
- **How long a part lasts that is cracked already.** Give the largest crack that an inspection may miss, and the answer is the time until the next one, or that the crack does not grow at all.
- **`planned_cycles`:** whether the part takes as many cycles as it has to.
- **When a cut in a rubber part tears on.** `multiphysics.solve_phase_field_fracture_3d` follows a cut in soft materials at large strains, with their own stress-strain law, from the tear energy ([Rubber that is cut](docs/breaking-load.md#rubber-that-is-cut)).
- **A phase-field model in which each load cycle wears down the toughness** (`piginot.stateful.crack_fatigue_path_3d`), cycle by cycle or many at a time, whose crack growth has the published slope of the Paris law.
- **Workbench.** *Load cycles until it breaks* on Analysis: the size of the crack over the cycles, and the crack inside the part.
- **Comparisons that anyone can repeat** (`scripts/verify_fatigue_crack.py`, `scripts/verify_rubber_tearing.py`).

### Changed (how many load cycles does your part take?)

- **The breaking load of a part that is cracked already is closer to the handbook.** The smeared crack counted as longer than the one that was given, so such parts broke up to 18 % too early. A strip with an edge crack now breaks within 4 % of the formula. The comparison itself was corrected too: it held the strip in a way that the formula is not for.
- **Direct solves of large parts take a third of the time or less,** with an ordering made for finite elements.

### Added (try other loads without a solve)

- **What other loads do to your part, at once and with an error band.** `surrogate.predict_part_3d` answers peak stress, displacement, safety factor and the fields for other sizes and directions of the load in about a second, from the model of `surrogate.teach_solver_3d`, and finds the largest load that keeps the safety factor ([Try other loads without a solve](docs/quick-answers.md)). `surrogate.calibrate_part_3d` measures the bands on the part's own mesh: at least 90 % of loads are within them, with 95 % confidence. On 200 loads the model had not seen, 89 to 98.5 % were.
- **How warm a part gets at any peak strain and frequency.** `surrogate.map_self_heating_3d` makes a map from cyclic runs, with bands of the same kind, and `surrogate.predict_self_heating_3d` answers from it, with the peak strain up to which the part stays below an allowed temperature rise. On 200 runs it had not seen, the peak rise was within its band of ± 0.95 % in 90.5 %.
- **What a band does not hold for goes to the solver.** Another part, mesh, material, support or face, a load outside of what was learned, forces or heat that do not add up, and a band wider than asked for: each is recognised, solved, and said in `doubts`. All 460 loads and parts of other kinds that were tried went there.
- **Bands that hold for the calibration you have** (`piginot.bounds.conformal.confident_bound`), not only on average over many.
- **Workbench.** *Try other loads on your part* and *How warm your part gets* on Surrogate: sliders, the answer with its band, the curve and the field on the part. Where a run needs more FEM solves than the session has left, *Allow FEM solves* grants them there, recorded in the ledger. Before, the Workbench had to be started again.
- **A check that anyone can repeat** (`scripts/verify_part_answers.py`).

### Changed (try other loads without a solve)

- **Viscoelastic and plastic load histories on meshes above 2,300 nodes are faster,** because one multigrid serves many tangents. A cycle of the self-heating run on a bracket with 4,577 nodes takes 27 s instead of 44 s, with the same result.

### Added (teach the solver your part)

- **Every further static solve of a part in about a third of the iterations.** `surrogate.teach_solver_3d` solves the part on a coarse mesh under loads around its own, learns from that where a solve ends, and from then on the stress analysis, the part check and the candidate ranking start there ([Teach the solver your part](docs/teach-the-solver.md)). The results are the same: over 96 loads it had not seen they differ by less than 1e-9, each took at most 54 % of the iterations, and none lost its solution.
- **A dry run says when it has paid off,** from the time of the last static solve. Dry runs of any capability can now carry such `details`.
- **A start is chosen, not trusted.** The solver takes the prediction or the last solution, whichever has less energy, gives up a start that leads nowhere after 12 iterations, and solves again from the undeformed part. `start` in the result says what happened.
- **Workbench.** *Teach the solver your part* on Surrogate and in the next steps of a static solve, with a solve before and after. Each static solve says where it started.
- **A check that anyone can repeat** (`scripts/verify_trained_start.py`).

### Fixed (teach the solver your part)

- **A surrogate whose prediction was no good start could cost the exact answer.** When the FEM fallback of `surrogate.predict_parametric_3d` did not converge from the prediction, the unchecked surrogate answer was served. It is now solved again from the undeformed part (`serving_path: "cold_newton_3d"`).
- **A solve from a start no longer takes a first step that raises the energy,** which threw some good starts far off.

### Added (at which load does your part break?)

- **The breaking load of the part in your project.** `multiphysics.solve_phase_field_fracture_3d` takes `workspace_dir`: it raises the loads of the design brief until the part breaks and says at which load that is, where the crack starts, which way it goes and whether anything warns you before ([At which load does your part break?](docs/breaking-load.md)). It ran on a built-in brick only. The crack is followed past the highest load, also where it runs by itself, and the mesh gets finer ahead of it.
- **Cohesive cracks (PF-CZM), AT1 and a volumetric-deviatoric split** beside AT2 and the spectral one, in the one energy formula. A cohesive crack starts at the tensile strength that you give, and its answer hardly depends on the length over which it is smeared.
- **A part that is cracked already:** name the place, direction and radius of the crack, and the toughness from the datasheet.
- **A monolithic solver** (`method: "monolithic"`, BFGS on displacement and damage together) for loads that are given step by step. It gives the same loads, and settles steps that only just make the crack run, where solving in turn can need thousands of passes.
- **Grey cast iron GJL-250 and concrete C30/37** as materials, with typical strength and fracture energy.
- **Workbench.** *Breaking load and crack* on Analysis: the load over the travel with every solved step, and the crack as a surface inside the see-through part.
- **A comparison with published numbers** that anyone can repeat (`scripts/verify_crack_growth.py`): notched plate, L-shaped panel, mortar beam, cracked strip.

### Fixed (at which load does your part break?)

- **The advice after an unsolved run on a part named arguments of the built-in test piece,** such as `load_steps`. It now names those that a run on a part takes.

### Added (the humanoid's controller as C code)

- **`export.humanoid_controller_c99`: put the stand or walk you tested on the robot's own computer.** It writes the whole-body balance and walking controller as C99 without a heap or any library but the C maths library, for your robot, its gait and its soles. The folder builds with CMake or as a package in a ROS 2 workspace, and has a test to run on the robot's computer and a README on how to connect it ([The humanoid's controller as C code](docs/robot-exports.md#the-humanoids-controller-as-c-code)).
- **Checked before it is written.** The C code has to give the torques of the tested run at every step, and then drives the simulated robot through that run by itself, with `mujoco_check` also in MuJoCo. On the Unitree G1 it walks the same four steps as the Python controller (180 mm, and 179 mm in MuJoCo) in 0.1 ms per control step.
- **Made for a real start.** The robot may stand anywhere and face any way. A wrong start pose is refused, and the torques go off when the robot falls.
- **Connected.** A stand or walk that gets there is kept for the export and links to it. The robot's status lists the export as a step and says when the robot changed since. In the Workbench it is step 18 on *Robotics*; the steps after it move up by one.

### Added (bend, squeeze, dent or hit your own part)

- **Five nonlinear analyses run on the part in your project,** with the mesh, supports, loads and material of its design brief: plasticity (`multiphysics.solve_stateful_j2_3d`), pressure that turns with the surface (`fem.solve_follower_pressure_3d`), rubber that softens and relaxes under repeated load (`fem.solve_visco_hysteresis_3d`), a tool or another part pressed in (`fem.solve_sdf_contact_3d`) and a load that comes at once (`multiphysics.solve_transient_dynamics_3d`). They ran on built-in test pieces only. Each answers in sentences, with a load curve, the states of the part and their fields for the viewer and for export ([Bend, squeeze, dent or hit your own part](docs/analyses-on-your-part.md)).
- **Contact with a ball, roller, punch, block, plate or a second part of the project.** The mesh gets finer where they touch, round faces are made round again, a metal keeps its dent, and the result leaves out what the mesh can not show. The force is within 2.8 % of Hertz at three depths, for a rigid ball and for two parts that both deform ([mesh study](docs/contact-hertz-check.md)).
- **Workbench.** *Run on: Your part* for the five analyses, with the result on the part, its load curve and its states. *Geometry* adds a second CAD file beside the first. Points and directions are entered as x, y and z.
- **An analysis on a part ends before the time limit of the call** and keeps the steps it solved (`time_limit`).

### Changed (bend, squeeze, dent or hit your own part)

- **Metals past yield need about half the solver iterations** under a small contact: the tangent of finite-strain J2 plasticity is guided by the stress that the iteration expects, which keeps points from going back and forth between flowing and springing back. The results are the same.
- **Load histories keep their multigrid from step to step,** and use it from 7,000 unknowns on.
- **Direct solves of finite-element systems take a third of the time or less,** the element stiffness is summed up five times as fast, and the hyperelastic tangent takes half the time.
- The older 3D stepper for materials with memory uses the same assembly as the new analyses.

### Fixed (bend, squeeze, dent or hit your own part)

- **The energy a softening rubber loses was always reported as zero** by the 3D rubber solver. It now counts what the Mullins effect takes.

### Fixed (release readiness after a part changed)

- **An approval counts only for the file it was given for.** *Release readiness* on Certify and Deliver said "ready to release" as soon as the project held any approved sign-off, also after the CAD file was replaced. It now compares the approved file, and every file it was made from, with the copies in the project, names what changed and links to it in the provenance graph. A later rejection of the same file takes its approval back, and a sign-off in an altered ledger does not count.
- **A part check that does not pass blocks the release**, and so does a requirement contract that is open or was closed on an earlier check. The card looks at the approved part, or at the last one checked when nothing is approved. Projects without a part check or a contract are not asked for one.
- **"Inputs changed since" no longer appears when the steps were run again with the same result.** A part checked again has other timings but the same receipt, and a new export of the same CAD file gives the same mesh. The provenance graph and the card follow the last run that arrived at a file; the lineage lists such runs as `writtenAgainBy` and keeps the first one as the origin.

### Fixed (3D contact of stiff parts)

- **3D contact (`piginot.fem.ipc_contact_3d`) stopped just above its tolerance on stiff or large parts** although the next step solved it. The last steps change the energy by less than its rounding error, and the solver took that for a rise and gave up with `line_search_failed`. It now works out the rounding error from the stiffness and volume of the parts. Of 36 test problems with two pressed blocks (1,000 and 10,000 MPa), 6 stopped before and none does now. The tolerance is the same, and a step must still lower the residual.

### Added (large parts, and parts that buckle)

- **`fem.solve_post_buckling_3d`: at which load does your part buckle or snap through?** It takes the mesh, supports, loads and material of the design brief, follows the part up to the load it cannot be pushed past and beyond it, and compares that load with linear buckling and the stress there with the allowable. It saves the load curve and the shape at the limit load and at the end ([Buckling and snap-through](docs/buckling-and-snap-through.md)).
- **Workbench.** *Analysis > Buckling and snap-through* shows the load at which the part gives way, the load curve with your load on it, and the part at true scale. The 3D viewer now names the factor by which it exaggerates the displacement, has a true-scale switch, and keeps the camera when another field is chosen. A job opened later shows the same result view as right after its run.
- **`export.vtu_or_glb_3d` and `export.usd_3d` take `fields_npz`,** so any saved state of the part goes to ParaView, glTF or Omniverse. A file from another mesh is refused.
- **`gmres-amg`,** multigrid for systems that are not symmetric, and `FactoredTangent`, one tangent for several right-hand sides.
- **Benchmarks.** Exact patch tests at large strain, and Cook's membrane: 23.9 mm at small load as published, and within 0.2 % of the 2D plane-stress solver when its tip moves by 18 mm. `scripts/benchmark_million_dof_3d.py` solves 1.03 million unknowns in 3 minutes and 5.2 GB on 4 cores.

### Changed (large parts, and parts that buckle)

- **The static 3D solve takes smaller load steps by itself** where one fails, and grows them again. If it still cannot carry the whole load it returns the last solved state with `LOAD_PATH_INCOMPLETE`, where it used to return zeros, and saves its fields as `stopped_fields_npz`, apart from the normal result.
- **Multigrid now knows which way every node can move.** Its number of iterations no longer grows with the mesh, also with sliding supports. All 3D displacement solvers use it beyond 15,000 unknowns.
- **3D assembly is faster and needs less memory.** The tangent is built in 3x3 blocks on a pattern that is worked out once per mesh.
- **Arc length works on parts of your size.** Its tangent is sparse; it was a dense matrix before.
- CI installs the `scale` extra, so the multigrid tests run there.

### Fixed (large parts, and parts that buckle)

- **Thin steel parts stopped just above the tolerance** although they were solved as well as double precision allows. A residual that no longer falls and is at its rounding level now counts as converged.
- **A Young's modulus above 10,000 MPa was refused as an argument** of `fem.solve_3d_solid`; the limit is now 1,000,000 MPa, as in the design brief.

### Added (did the solve converge?)

- **Every nonlinear 3D solver says how it ended.** New contract `piginot.contracts.ConvergenceReport`: solved or not, what stopped it, the part of the load up to which every step was solved, and the residual at every iteration over its tolerance. 18 solvers carry it on their result, and tests drive each of them out of iterations and into divergence ([Did the solve converge?](docs/convergence.md)).
- **A solve without a solution has an error code.** `NONLINEAR_MAX_ITER`, `NONLINEAR_DIVERGED` or `LOAD_PATH_INCOMPLETE` on the envelope and in the ledger, with `suggested_arguments` for the next call. `ok` stays true, because the call ran; the CLI exits with 3, and the run no longer counts as evidence, for example for a step of a robot's status. A nonlinear capability that returns no report is marked `CONVERGENCE_NOT_REPORTED`.
- **A fracture run goes on where it stopped.** `multiphysics.solve_phase_field_fracture_3d` saves its solved steps and takes `resume_from`; the result is the same as from a run that never stopped. It also returns the curve of force and damage against displacement.
- **Workbench.** A stopped solve shows the reason, how much of the load was solved and the residual history, with unsolved load steps greyed out, and one button runs it again with the suggested change. Jobs, the ledger and the provenance graph mark it, where a job used to say *succeeded*. The fracture analysis shows its force and damage curves.
- `PROBLEM_TOO_LARGE` replaces the general resource error where a mesh has more unknowns than the session allows.

### Fixed (solves that stopped without saying so)

- **Phase-field fracture went on after a load step that had not settled**, and reported the damage as if it had. It now stops there and returns the steps it solved.
- **Contact by augmented Lagrange accepted a penetration above its own tolerance** once its passes ran out. It now runs up to 20 passes and otherwise says that it did not converge.
- **The electro-thermal, Cosserat rod, tendon and contact solvers crashed on an overload** (a folded element, a residual that is not a number). They now report that they diverged.
- **The tactile probe and the soft arm's shape model used a shape that had not converged.** They now refuse.
- `fem.solve_follower_pressure_3d` did not converge on its own default problem with the default 2 load steps; the default is now 4.

### Fixed (every call refused after one large one)

- **One call that needs a lot of memory no longer blocks the ones after it.** On Linux and macOS the memory limit of a call (`max_call_rss_mb`, 4 GB unless you set it) was compared with the highest value since FormaMech started. Once that went over the limit, every later call was refused with `CALL_RESOURCE_LIMIT` until a restart, in the Workbench, over MCP and in Python. It is now compared with what the process holds. A call that itself goes over the limit is still refused, on Windows too, where the memory was read only after the call had ended.

### Changed (one JSON-LD domain for the dossier, the passport and the lineage)

- **The PLM dossier's JSON-LD terms move to `https://formamech.dev/schemas/plm/v1#`** (was `https://formamech.org/schema/plm/v1#`), the domain the Credibility Passport and the file lineage already use, so a tool that loads all three sees one publisher. The domain now lives in one place, `piginot.contracts.jsonld`.
- **Every new dossier gets a new `package_sha256`,** also for an unchanged design. Dossiers already exported still verify with `verify_plm_compliance_package`. A sign-off given for a dossier that was not exported yet names the old hash and has to be given again. The passport and lineage formats are unchanged; a passport made from a dossier records its hash and so differs with it.

### Changed (every run names the files it read)

- **All 124 built-in capabilities declare the project files they read and write.** 70 declared nothing, so the provenance graph marked most trails as possibly incomplete. Most of the other 54 left files out while the graph showed their trails as complete: the mesh beside the part's preview, the loads and supports, a bundle's weights and its qualification and red-team reports, the design brief a sensor or contact check falls back on, the last FEM result a solve starts from.
- **`used_files` follows the file a call really opened.** Adopting a bushing design, exporting its material card, simulating a joint log and the motor-heat steps read the file the session, the plan or the log points at; the ledger named the usual place instead.
- **`HarnessContext.record_input`** for a file that only another file names: the base bundle of a retrained one, a STEP file listed for ranking, a robot's mesh files, the readings of each calibration case. It is hashed before it is read.
- **Files a call uses when they are there** (`side_input`) are listed in dry runs and plan checks as `also_reads` and never block a step. The Workbench shows them on a dry run. After `design.adopt_candidate_3d`, a plan goes on with the workspace the candidate was taken into.
- **"Inputs changed since" looks at who read the old copy.** A copy that the step reading it updated itself (saving a brief writes into the loads and supports) no longer counts as changed; one that a step relied on and something else replaced still does. The robot page names a changed part once, not once more for its mesh.
- **The test suite checks it.** Every capability call in the tests is watched, and a test fails when a call opens a project file that its ledger entry does not name (`tests/read_guard.py`). Files opened by native code are not seen.
- Runs recorded before this keep the shorter list they were recorded with; run a step again for a complete trail.

### Changed (the humanoid runs in real time)

- **`control.humanoid_stand` and `control.humanoid_walk` now run faster than real time.** A 2 ms step of the G1's walk takes about 1 ms on one CPU core instead of 8.5 ms, the simulated floor included, and all 29 joints still fit. Four steps take about 3 seconds to compute instead of 24, and joint friction, soft soles, sensors, a mounted part and MuJoCo as the floor stay faster than real time too ([How it runs in real time](docs/bring-your-own-robot.md#how-it-runs-in-real-time)).
- **Each run says how fast it was.** `real_time` gives the speed against real time, the mean, 99th percentile and slowest step, and how many steps took longer than they simulate. The Workbench shows it as *Speed of the run*.
- **The balance QP is now solved exactly, so results change a little.** The earlier solver stopped at a looser tolerance. The G1's worst landing over four steps goes from 9.7 mm to 0.2 mm off its spot, and its most loaded joint from its limit to 63% of it.
- **Pushes no longer make the load swing between the feet.** The controller keeps the floor forces that cancel out small (`internal_force_weight`). Of 24 pushes on the demo biped, from the front, the back and the sides, it now falls at 3 instead of 9, and its feet slide less than 8 mm instead of up to 50 mm. The strongest forward push the G1 takes stays the same.
- **With the new optional extra `realtime`, no control step is late because of its own work** (`pip install 'formamech[realtime]'`). The same code runs compiled with Numba (BSD-2-Clause) and gives the same results. The hardest step of the G1's walk, at a foot strike, takes 1.1 ms instead of 2.3 ms. The late steps that are left, 0 to 7 of 2,850 on a shared computer, are that computer pausing or slowing the run; `real_time.paused_steps` counts the clear cases. The first run on a computer takes about half a minute longer to compile. Without the extra everything works as before.
- **A simulation that breaks down says so.** A run whose numbers ran away ended in an internal error; it now ends at its last sound step and reports that it became unstable and that a shorter time step may help.
- **Every control step has an end.** The balance QP stops after 30 linear solves and the floor's after 24 (25 and 20 are the most any run needed), and a step that ends there is counted. Compiling, loading and drawing up the charts happen outside the timed steps.
- New modules `piginot.robotics.tree_state` (the robot's state in one pass) and a rewritten `piginot.robotics.dense_qp` (a proximal Newton method, no new dependency). The floors' `step` and the balance controller now take that state and NumPy arrays instead of tensors.

### Added (did the contact slip or jam?)

- **`robotics.contact_log_check` reads a contact-force log from a robot test or a simulator.** New module `piginot.robotics.contact_log`: slip where the sideways force stays at the friction limit, or at the limit of your own soft fingertip, with how hard to press instead; a jam where the loaded tool stands while its command moves on. `robotics.import_wrench_trace` used to end in a plot and now leads here.
- **It says when it cannot tell.** More sideways force than one surface with that friction can carry is reported as unclear, not as slip, and a log without a commanded position is not judged for jams. Tried on 300 real insertions of an open dataset ([Did the contact slip or jam?](docs/contact-log-check.md)).
- **Contact logs may bring the tool's position and its commanded one** (`x, y, z`, `x_cmd, y_cmd, z_cmd`). A missing column or value is named instead of failing with a bare error.
- **Workbench.** *Robotics > Controllers > Check a contact log* has the import and the check, with slips and jams shaded in the plots. The robot card lists the log as its last step.

### Added (your own soft fingertip on your robot)

- **`robotics.fingertip_pad`: how much does your fingertip hold before it slips?** New module `piginot.robotics.fingertip`: the part meshed on the Geometry page, flat or domed, is bonded to the finger where the design brief holds it, a ball of the object's radius is pressed into it at three squeezes and dragged until half the contact slips. The law is saved beside the robot (`robots/<name>.fingertip.json`).
- **`robotics.robot_grasp_check` uses it (`own_fingertip`).** Every contact is checked on your fingertip without another FEM solve, and `pads_hold_from` gives the smallest squeeze the pads hold at, which the recommended squeeze starts from. The built-in brick stays for a first look.
- **`fem.diff_contact_3d` can place the indenter step by step** (`next_indenter`): press to a force, then drag at that depth, going back to the last solved step when one does not converge.
- **The robot's status follows it through.** *Your fingertip* is a step of its own, and a grip whose pads slip, or whose object swivels, is marked to check instead of done.
- **Workbench.** Step 11 of *Your robot* measures the fingertip, and its result hands over to the grip check.

### Added (the safety filter you test is the one your robot runs)

- **A fast safety filter for `control.robot_mpc_track` (`filter_type: "fast"`).** New module `piginot.robotics.command_guard`: it follows the controller's joint targets within position, speed and acceleration limits, changes them as little as a second-order control barrier function for the floor, the keep-out sphere and the robot's own links asks for, and sends a target only if the robot could still stop from it clear of everything. A step takes about 2 ms instead of the 0.1 to 0.3 s of the rollout filter, which stays the default. The run drives the robot through a joint servo, is repeated with the lightest and the heaviest payload (`payload_checks`), takes `velocity_limits` and `acceleration_limits`, and saves the filter as `robots/<name>.guard.json`. On 48 random swings of the demo arm with an unexpected 4 kg, 14 hit something without the filter and none with it.
- **`export.ros2_robot_safety_package` ships that filter.** The node used to clamp joint targets to the position and speed limits and knew nothing of the floor or of the filter you had tested. It now runs the same code from the same file, at the rate it was tested at, and refuses when the robot changed since or touched something in the test. Without a tested filter it keeps the joint limits and the robot's own links and says that no run has tested it. `control_rate_hz` is now optional; the manifest's schema is `formamech.ros2-safety-package-v2` with `keeps` and `tested_in`; the node also publishes `~/clearance_mm`.
- **The robot's status follows it through.** The node is out of date when you test a new filter, and a move that stops more than 10 degrees (mm) short of its target is marked to check instead of done.
- **Workbench.** Step 10 of *Your robot* has the choice of filter, how the same move went with other payloads, and *Put this filter in a ROS 2 node*. Step 16 lists what the node keeps and whether a run has tested it.

### Changed

- `piginot.robotics.hocbf` takes the nearest allowed control (Dykstra's projection, shared with the fast filter). It used plain alternating projection, which ends at an allowed control but not at the nearest one.

### Added (one flow for your robot)

- **`robotics.robot_status`: where does your robot stand, and what next?** New module `piginot.harness.robot_status` lists the steps from the robot file to hardware (part mounted, real joint friction, pose, motion, grip, standing, walking, motor heat, contact with a person, exports) as `done` with the answer, `check` when the answer was no, `out_of_date` when the robot or a file the step read has changed since, or `to_do` with what it still needs. It is read from the session ledger, so runs from the Workbench, an agent and the CLI all count.
- **The robotics capabilities declare what they read and write.** 14 new kinds of project file in `piginot.harness.artifacts` (the saved robot, its fitted drives, recorded runs, motor values, sole pad and others). `discover.check_plan` and dry runs now cover robot chains, a step that changes the robot makes the runs recorded before it stale, and ledger entries record which robot file each run read.
- **`robotics` is a capability domain.** `discover.capabilities` with `domain: "robotics"` lists everything on the Robotics page; these were filed under `surrogate` and `export`.
- **Next steps after a robotics call are the ones still open for that robot**, instead of a generic list.
- **Workbench.** A robot card above step 1 of *Robotics > Controllers > Your robot*, with a link to each step and a choice between the project's robots. Texts that named steps by an old number now link to the step. Home and the menu count the project's robots, and a project that starts from a robot is sent to it instead of to a sample part.

### Added (joint friction acts in every robot run)

- **Dry joint friction in the dynamics.** The Coulomb friction in your robot file, or fitted from a log with `robotics.identify_joint_drives`, was stored and exported but left out of every run. It now acts in `control.robot_mpc_track` and its safety filter, `control.humanoid_stand`, `control.humanoid_walk` and their MuJoCo checks. New module `piginot.robotics.joint_friction` solves sticking and sliding exactly inside the step (and together with the floor forces), so a held joint does not creep. Replayed in MuJoCo, the tool paths stay within 0.001 mm on the demo arm with joints sticking and sliding. Robots without joint friction give the same numbers as before.
- **The controllers push against it.** The MPC and the balance controller add the friction torque in the direction the plan moves each joint. On `control.robot_mpc_track`, `friction_compensation: false` shows the run without it, and `friction_range` sets the shares of the friction the safety filter has to cope with (default 0.7 to 1.3). Results gain a `joint_friction` block and `friction_loss_j` per joint.
- **`robotics.robot_pose` says what the arm can start to move.** `starting_torques`, `can_start_moving` and `max_moving_payload_kg` add the friction to the holding torques.
- **Workbench.** The pose check has the payload the arm can start to lift and the torque to start each joint; the MPC result has a *Joint friction* card.

### Fixed (the MPC's safety filter could let the arm cross the floor)

- **The filter falls back only on a hold it has checked.** Its hold point moved to wherever the arm was after each step that needed no change, before any rollout had shown that holding there was safe, and the hold itself rang under a heavy payload. On fast swings with a heavy unexpected payload that left the filter without a safe command. The hold point now moves to where the joints can stop, and only once a rollout shows that works; its gains follow the mass matrix, so it settles without ringing; and the rollouts are longer (`filter_horizon` 25, was 15) and never shorter than the braking time. Over 23 random swings of the demo arm with 4 kg it did not expect, which all cross the table without a filter, the old filter still crossed it in 17 (by up to 7 mm) and the new one kept its full 5 mm margin in all 23. A run takes about as long as before.
- **The filter spares light joints.** A change to the torque is weighed by the motion it causes (`control_scale` on `RolloutCbfSafetyFilter`), so the wrist is no longer thrown about to spare the shoulder.

### Added (how long can your robot keep going before a motor overheats)

- **`robotics.motor_heat`: repeat a run and follow every motor's temperature.** New module `piginot.robotics.actuator_thermal`: a winding and a housing per joint, heated by the copper loss of the run's torques (with copper's rising resistance) and by the joint's friction, from the drives fitted with `robotics.identify_joint_drives` or the robot file. A cycle is one exact linear map, so the forecast over hours needs no time step. The result names the motor that passes its limit first and when, the temperature each settles at or that it never settles, the torque each can hold for ever, and the shortest rest per cycle that makes the run sustainable. `PASS` or `FAIL` only with your motors' values; made-up example motors, missing values and a limit inside the fitted values' spread are `REFUSED`.
- **MPC, stand and walk runs leave their joint torques behind.** `control.robot_mpc_track`, `control.humanoid_stand` and `control.humanoid_walk` write `robots/<name>.run.csv` (joint angles and drive torques in the joint-log format) and list it as `joint_run`; a walk marks one steady stride as the part to repeat. The MPC receipt now also covers `robot_file`.
- **`robotics.identify_motor_thermal`: the motors as built into your robot.** New module `piginot.identify.motor_thermal` fits both heat capacities and both thermal resistances to a logged warm-up and cool-down (winding or housing temperatures beside the joint log), with `IDENTIFIED`, `AMBIGUOUS` or `REFUSED` per joint, held-out parts of the log, an optional second log and a reason that says what to log instead. Identified values are kept with their spread in `robots/<name>.motors.json`, and the heat check shows them as a 90 % band. `robotics.simulate_motor_temperature_log` writes a warm-up log with known motors to try it on; values fitted to it are never kept as the robot's.
- **Workbench.** Steps 20 to 22 under *Robotics > Controllers > Your robot*: a verdict with the first motor to give up, temperatures over time against the limit, a table of all motors, and *Put this rest into the form*. The MPC, stand and walk results link to it.
- Scope: a model estimate without heat passing between joints, iron losses, load-dependent gear losses or changing air flow. Checked against simulated logs and exact solutions of the model; no measured motor log has been used. See [Your robot's motors](docs/motor-heat.md).

### Fixed (a certified interval lost on some processors)

- **The certified part check no longer loses its certificate when one singular value decomposition fails.** On processors with AVX-512, the routine NumPy calls (`gesdd` in OpenBLAS) can report *SVD did not converge* for a valid matrix. One such matrix made `certify.check_part_3d` fall back to the recovered stress, whose interval is an estimate, so the part was reported as not certified. It happened for 1 of 19 sample parts (the mounting lug at 8 mm). The refused matrix is now solved with LAPACK's slower QR-iteration routine; the other 18 parts keep the same numbers to the last bit.

### Added (the provenance of a file as a graph)

- **Workbench: *Provenance graph* tab in the ledger panel on Certify.** Pick a file, or let it open on the newest certificate, and see the runs and file versions it was made from, back to where the trail starts, with its sign-offs: newest on top, each arrow pointing from a step to what it rests on. Selecting a step shows its details (path, hash, capability, who ran it, receipt, what it read and wrote) and marks the way back to it; any file can be traced in turn, and the view turns around to *What was made from it*. Above the picture it says in words which inputs are no longer the copy in the project, which files have no recorded origin, and which runs did not record what they read.
- **Linked from where the question comes up.** The part check result (*See what it was made from*), the sign-off form (*See what this version was made from*, for the exact hash being approved) and each version in *File lineage*. The address holds the traced file (`/p/certify?ledger=graph&trace=<path or sha256>`), so a graph can be shared.
- It reads the same PROV-O document that *Download PROV (JSON-LD)* saves. Layout by `@dagrejs/dagre` (MIT), loaded only when the tab is opened.
- **Ledger entries say whether a capability declares what it reads (`inputs_declared`).** An empty `used_files` used to look the same for a run that read nothing and for one whose capability does not declare its inputs. The PROV graph carries it as `fm:inputsDeclared`, and older entries without it are treated as not known. File versions in the graph also have an `rdfs:label` (*part check*, *meshed part*, or the file name).

### Fixed (who made a file)

- **A run that saves a file it had read, unchanged, is no longer named as its origin.** `governance.export_lineage` gave an imported file a `wasGeneratedBy` pointing at the first later run that wrote the same bytes, which also made the graph loop. Such a file now has no recorded origin.
- **`wasDerivedFrom` names the inputs of the run that made the version**, not those of a later run that wrote identical bytes.

### Added (units checked where a call enters the harness)

- **Every numeric capability argument has a known unit.** New module `piginot.harness.units` reads the unit from the argument's name (`youngs_modulus_mpa`, `load_n`, `duration_s`, `density_g_per_cm3`, `k1_n_per_mm` and the rest) against the in-house unit registry, with an explicit `units` map on `CapabilitySpec` for names that mislead (`torque_unit_scale_to_n_mm` is a plain factor). Compound units the registry does not list (`speed_mm_s`, `damping_n_s_per_mm`) and ambiguous suffixes (`_k`, `_nm`, `_min`) get no unit rather than a wrong one. `discover.describe` lists them under `units` with the dimension and the QUDT unit IRI.
- **Pass a quantity, get it converted.** `invoke_capability` (and `discover.check_plan`) accept `{"value": 2.5, "unit": "kN"}` for an argument in N, also inside nested objects and for lists. It is converted in decimal arithmetic before the circuit breaker or the schema check reads it; the ledger keeps the converted arguments and, under `resolved_arguments.unit_conversions`, what was given. An integer argument takes only a whole number after conversion.
- **Wrong units are refused before a solve.** A quantity of another dimension (a force for a length) or an unknown unit returns `UNIT_MISMATCH` with a hint that names the argument, its unit and dimension. Unit symbols are matched exactly (`MPa` is not `mPa`), with a short list of aliases (`N*mm`, `kg/m3`, `sec`).
- **Unit registry.** `piginot.contracts.units` adds the dimensions time, mass, frequency, density and stiffness, the units rad, s, ms, min, h, kg, g, t, Hz, kHz, MHz, kg/m³, g/cm³, N/mm and N/m, and `convert` / `Quantity.to_unit` between units of one dimension.
- **Workbench.** Capability forms label each field with the unit the harness lists, falling back to the name.
- A plain number keeps meaning the argument's own unit, so existing calls are unchanged.

### Added (which run made each file, and is it still that file)

- **Ledger entries record file hashes.** Each run's session-ledger entry now carries `used_files` (the SHA-256 and size of each declared input, hashed before the call) and `generated_files` (each file the call recorded and each declared output that changed, hashed after it). A folder, such as a surrogate bundle, is hashed as the sorted list of its files with their hashes. Files over 1 GiB, or past 2 GiB in one call, are listed with `not_hashed` and no hash. The fields are part of the hashed entry, so the chain covers them; older entries have none and still verify. New module `piginot.harness.file_hashes`.
- **`governance.export_lineage`: W3C PROV-O lineage from both ledgers.** New module `piginot.governance.lineage` reads the session ledger and the serving and sign-off ledgers (`audit-ledger.jsonl`, `hitl-audit-ledger.jsonl`, or the ones named) and writes `lineage/prov.jsonld`: runs and serving events as `prov:Activity`, each file version as a `prov:Entity` named by its hash with `wasGeneratedBy`, `used`, `wasDerivedFrom` and `wasRevisionOf`, clients and reviewers as `prov:Agent`, and each sign-off using the file version it approves. The terms sit under `https://formamech.dev/schemas/`, the domain of the Credibility Passport's context. The result lists each file's versions and whether the file on disk is `current`, an `older_version`, `changed_outside_a_run`, `missing`, or `unhashed` (named only by runs from before file hashes, never matched by guess). Also served read-only at `GET /api/v1/ledger/lineage`.
- **Workbench.** The ledger panel on Certify has a *File lineage* tab: each file with its state on disk, its versions newest first with the run that made each one, the input versions it was made from, the runs that read it and its sign-offs; *Download PROV (JSON-LD)* and *Save to project*.
- Scope: lineage shows which bytes a run, receipt or sign-off refers to. It does not show that they are right.

### Added (check a plan before running it)

- **Capabilities declare the project files they read and write.** New module `piginot.harness.artifacts` names 19 kinds of project file (meshed part, CAD file, design brief, requirement contract, part check, contract closure, ranking, 3D FEM result, sensor readings and twin, bushing twin and design, 3D surrogate bundle, and others) and declares, for 27 capabilities of the main chains, which of them each needs and writes. `discover.describe` shows them under `artifacts`.
- **`discover.check_plan`: is this chain ready to run?** New module `piginot.harness.plan` checks a list of steps in order without running them: each input is `present`, `planned` (an earlier step writes it), `stale` (made for an older part, or about to be, because an earlier step makes a new part) or `missing`, with the capability that makes it; arguments are checked against the schema; FEM solves are added up against the budget. The verdict is `READY`, `BLOCKED` or `UNCHECKED` when a step does not declare its inputs. Also served at `POST /api/v1/plan/check` in the Workbench API (read-only, not written to the ledger).
- **Dry runs list their inputs.** A dry run of a declared capability returns `result.inputs`, and its FEM-solve estimate now comes from the same estimator as a real run.
- **`allowed_next_actions` follows the declarations.** After the hand-written suggestions, a step now suggests the declared capabilities whose inputs it just wrote (up to 8 in all).
- **Workbench.** Certify shows *Before you run*: the part check, contract check and closure of the current brief, checked together, with each missing input linked to the capability that makes it. Every dry run shows *What this run needs*, and a dry run with missing inputs reads *dry run: inputs missing* instead of passed.
- Scope: the check looks at which files exist and whether they match the current part, not at what is in them. Capabilities outside the main chains are reported as not declared and are never shown as ready.
### Added (the part on a walking robot)

- **`control.humanoid_walk` checks the part mounted on the robot (`part_health`).** The part from the Geometry page, mounted with `robotics.mount_part_on_robot`, is held at its brief's clamped and supported faces and loaded by its own inertia and weight and by a payload the walk carries on it, from the motion of its link at every control step. The stress is a sum of twelve unit fields solved once (new module `piginot.fem.inertial_loads_3d`; `KinematicTree.link_motion` gives the link's angular velocity, angular acceleration and specific force; TET4 meshes are raised to TET10 by `elevate_to_tet10`). The walk's step gate stands the robot before the part goes over its limit (allowable von Mises over the brief's safety factor). After the walk, a rainflow count on 13 planes with Basquin, Goodman and Miner gives the damage over `service_steps`; the brief's material presets get a median S-N estimate (`FATIGUE_PRESETS`). The verdict is `REFUSED` when the part's first frequency is under five times its load band, when the stress jumps by more than 15 % at the hotspot, or when no step was completed; the stress near the mount and tool faces is reported but left out of the verdict. No energy bound is claimed: the Prager-Synge certificate does not cover body forces. One FEM solve, shown by the dry run. New module `piginot.robotics.part_health`.
- **Workbench.** *Walk a humanoid* on the Robotics page has a part check switch and a card with the verdict, the peak against the limit, the fatigue life, the evidence, whether the gate stopped the walk and the stress at the hotspot over time. See [The part on a walking robot](docs/bring-your-own-robot.md#the-part-on-a-walking-robot).

### Fixed (control timing claims)

- **The README no longer says kHz control across the board.** The sub-millisecond QP and the 1,015 Hz CLIK are timings on the reference plants; the humanoid stand and walk and the filtered MPC on an imported robot are offline simulations, and the README now says so.

### Fixed (the GitHub Release follows PyPI)

- **A tagged release now also creates its GitHub Release.** `release.yml` built, published to PyPI and smoke-tested a `v*` tag, but never made a GitHub Release, so 0.4.0 reached PyPI while the Releases page still showed v0.3.0 as Latest. A new `github-release` job runs after all nine smoke tests pass: it takes the version's section of this changelog as the notes, attaches the wheel and sdist, and marks the release Latest. It leaves an existing release for the tag untouched, and fails if the changelog has no section for the version.

### Security (MCP over HTTP)

- **A web page can no longer drive the MCP HTTP server.** `formamech mcp serve --transport http` had no `Origin` check, no `Host` allowlist and no authentication, and parsed any body as JSON, so a page open in the browser could post `tools/call` to `127.0.0.1:8765/mcp` as a CORS simple request (`text/plain`) and spend the FEM budget, write workspace files and append to the ledger. The server now refuses an unlisted `Origin` or `Host` with `403`, needs `Authorization: Bearer <token>` on `POST /mcp` (`401` otherwise), takes only `application/json` (`415`), and answers `GET`/`DELETE` on `/mcp` with `405`. A token is generated at start-up and printed, or read from `FORMAMECH_MCP_TOKEN`; `--allow-origin` and `--allow-host` add entries; `--no-auth` is refused unless the bind address is loopback. The guards reuse the Workbench API's token helpers (`piginot.workbench_api.security`).

### Changed (MCP protocol 2026-07-28)

- **The MCP server speaks revision 2026-07-28 and negotiates the older ones.** It was fixed at 2024-11-05 while serving Streamable HTTP, which only exists from 2025-03-26. Requests that carry `io.modelcontextprotocol/protocolVersion` in `_meta` are served statelessly with no handshake, results carry `resultType`, the server's name in `_meta` and `ttlMs`/`cacheScope` on lists, `server/discover` lists the supported versions, an unknown version gets `UnsupportedProtocolVersionError` (`-32022`), and over HTTP the `MCP-Protocol-Version`, `Mcp-Method` and `Mcp-Name` headers must match the body (`HeaderMismatch`, `-32020`). `initialize` still works and now answers with the version the client asked for among 2025-11-25, 2025-06-18, 2025-03-26 and 2024-11-05 (2025-11-25 otherwise). Checked against the official MCP Python SDK 2.4.0 in both its modern and legacy modes. See [Connecting an agent](docs/v4-agent-harness.md#connecting-an-agent).

### Added (error bands for 3D surrogate answers)

- **`surrogate.calibrate_bands_3d`: how far a fast 3D answer may be from FEM, over the whole part.** New module `piginot.training.parametric_3d_bands` solves fresh designs inside the envelope with exact FEM and fits split-conformal bands at the asked coverage: an interval for the peak von Mises stress, the largest displacement and the compliance (`Conformal3DCalibrator`, which `predict_parametric_3d` could already use but no caller fed), and one whole-field half-width for von Mises stress and for displacement as a fraction of the predicted peak (`calibrate_functional_band`, scores taken per design, so meshes of different sizes can be pooled). Refused designs are skipped and replaced. Stored as `error_bands.json` beside the bundle, bound by content hash and its own SHA-256; a file that fails a check is ignored. `surrogate.predict_parametric_3d` now returns `error_bands` with every fast or checked answer (and why there are none for a refused, exact or FEM-fallback answer). The Workbench Surrogate page gets an **Error bands** section to calibrate them and shows the bands under each prediction. Fewer designs than the coverage needs is refused with `BANDS_NOT_CALIBRATED`. Numerical agreement with FEM, not experimental validation.

### Fixed (3D deformable contact checked against Hertz)

- **The 3D IPC contact solver no longer misses contact next to large surface triangles.** The broad phase of `piginot.fem.ipc_contact_3d` put any triangle whose box covered more than 512 hash cells into one cell, so a vertex near it was never paired with it: the barrier energy jumped, Newton failed with `line_search_failed`, and the collision filter let a body pass through a large face. Large triangles and edges are now checked against every candidate, and the hash cell is sized to the typical triangle. The line search also no longer stalls when the predicted energy drop is below the rounding error of the energy: inside that floor a step is taken only if it lowers the residual.
- **New Hertz check, `piginot.fem.ipc_hertz_check`.** A near-rigid paraboloid pushed into an elastic block, compared with Hertz's sphere-on-flat force. On five meshes the force is 42 % above Hertz on the coarsest and 12 % on the finest, falling with refinement; the fitted force exponent is 1.496 (Hertz 1.5). `scripts/verify_ipc_hertz.py` reruns the study; results and scope are in `docs/contact-hertz-check.md`. This is a numerical check, not experimental validation, and the solver is still a library function.
### Added (track the loads across a sensor log)

- **The Sensor Twin reads a log as a whole.** `identify.replay_sensor_log_3d` takes `track_loads`: besides each moment on its own, every row of the window (up to 20,000) is read together by a Kalman filter and a Rauch-Tung-Striebel smoother (new module `piginot.identify.tracking`), with the explanation the per-moment twin chose most often. The loads follow a random walk whose rate is fitted to the log (the most likely value on a grid, each moment's term capped so a fault cannot pick it); the part responds quasi-statically, through the same FEM responses, noise, model error and calibration as the per-moment twin.
- **Gauge faults.** Each moment's innovation is tested against the chi-square law at `fault_false_alarm` (0.001 by default). The gauge furthest off is left out when the rest then agree (`TRACKED_WITHOUT`), otherwise the moment is `REFUSED` and the loads carry over. Each gauge left out is reported with when and how often, and as staying off from then on when it does, as a loose gauge does.
- **Noise check.** The share of moments above the 97.5% range of their chi-square law decides `TRACKED` or `INCONSISTENT` (bands too narrow); many below the 2.5% range flag the bands as conservative, and a gauge whose standardized innovations average far from zero is named as offset against the model.
- **Outputs.** A `tracking` section in `sensor_log_replay.json` (status, explanation, rate, noise check, gauges left out, smoothed loads with 90% bands and filtered loads at the replayed moments, peak von Mises stress, reference columns compared with the smoothed loads) and `sensor_log_tracking.csv` with every tracked row. Without `track_loads` the report is unchanged.
- **Workbench.** Validate → Sensor readings of a part → *Have a log over time?*: switch on *track loads*; the result adds the tracked load against the load cells over a strip of verdicts, the gauges left out and the noise check.
- **Refactor.** The Sensor Twin's design matrix, learned-influence rows, model error per reading and reading scale are module functions of `piginot.identify.sensor_twin` (`hypothesis_design`, `learned_rows`, `model_error_fractions`, `reading_scale`), shared by the per-moment twin and the tracker; the per-moment answers are unchanged.
- Scope: numerical inference under the linear-elastic FEM model with a random-walk load model; checked on simulated truth (smoothed loads about 25% more accurate than per-moment reads with honest bands, every 8-sigma gauge fault caught with no false alarm) and on the simulated cantilever log. Not experimental validation. See [Track the loads across the log](docs/identify-from-sensors-and-words.md#track-the-loads-across-the-log).
### Changed (break-even N* counts the queries sent back to FEM)

- **A surrogate's break-even count no longer assumes every prediction is served.** `amortized_break_even_queries` takes `fem_fallback_rate`, the share of queries whose check refuses the prediction so it is solved again with FEM, and computes `N* = (T_train + N_cal * T_FEM) / ((1 - r_f) * T_FEM - T_infer)`. When the fallback rate leaves no saving per query, `breaks_even` is `false` and both counts are `None` instead of a finite number. The summary records `fem_fallback_rate`, `seconds_saved_per_query` and `breaks_even`.
- **External qualification uses its own holdout's fallback rate.** `formamech qualify external` (and `validate.qualify_external_picp`) passes the PI-CP holdout's escalation rate, so the dossier's `N*`, FormaBench's economics axis and the Workbench's *pays off after* line on Validate now agree with the *Sent back to the solver* number shown beside them. When the rate eats the saving, Validate says the surrogate never pays off.
- **Reuse decisions and the archive estimate take the rate too.** `ReuseCosts.fem_fallback_rate` (and `governance.decide_reuse`) charges a FEM solve for each fallback when serving, after a retrain and after a LoRA adaptation that did not roll back; `surrogate.estimate_archive_breakeven` takes `fem_fallback_rate`. The Workbench's revision reuse gate has a *Sent back to FEM (%)* field. The default stays `0`, so existing calls give the same numbers. See [Reuse economics after a revision](docs/qualification.md#reuse-economics-after-a-revision).
### Changed (the docs state what the code does)

- **One capability count, read from the registry.** The README said 84 capabilities in one place and 111 in another, and the architecture page and diagram repeated both. They now say 115, the number `build_default_registry()` registers (built-in only; plugins add their own). New `scripts/sync_doc_facts.py` rewrites the count, the per-domain counts and the list of domain registrars in the README, `docs/architecture.md` and the architecture diagram (`.archify.json`, `.html`, both SVGs), and the release in the user guide and the architecture page, from the code and `pyproject.toml`. `tests/test_doc_facts.py` fails when any of them is out of date, so a new capability cannot leave the docs behind.
- **The user guide and the architecture page name the current release.** They said `0.2.0.dev0`; they now say `0.4.0`. The guide's two section headings that named `0.2.0.dev` now say the features were added in `0.2.0.dev0`.
- **Deformable-to-deformable and self-contact: one status everywhere.** The README called it outside the verified interface while `docs/limitations.md` listed the same IPC module as numerically verified. The limitations table now has its own row for it, *Implemented, not verified (library only)*, with what the tests check (barrier derivatives, CCD tunneling, zero interpenetration and friction on two blocks) and what is missing (no analytical comparison such as Hertz, no capability or Workbench page, no self-contact test of its own). The README says the same. Rigid-to-deformable SDF contact keeps its *Numerically Verified* row.
- **Track IDs mapped to releases.** The README's capability map has a table of which package release first shipped each family of track IDs (`S1`–`S29`, `P1`–`P6`, `Q1`, `J2`, `V3`–`V7`, `P1-A`–`P2-D`, `Phase 0`–`Phase 3`). The V3 and V4 track guides no longer carry `(v0.3)` and `(v0.4)` in their titles, which read as package versions.
- **Release dates.** `0.3.0` was tagged and published on 2026-12-06, not 2026-12-04. `0.4.0` keeps its tag date and notes that it reached PyPI on 2026-12-16.
### Fixed (a checked surrogate answer falls back to FEM)

- **A `certified` 3D answer now falls back to exact FEM on its own error estimate.** `predict_parametric_3d` never passed a tolerance to its DWR estimate and never escalated by default, so a checked answer was served whatever its estimates said. Certified mode now escalates by default when any relative estimate (compliance, strain energy, smoothed peak von Mises, or the one-step displacement change) exceeds the tolerance, when the state is folded or unstable, when a regime guard fails, when the design lies inside a red-team fence, or when the bundle's `red_team.json` cannot be trusted (its fences are then unknown). A fast answer whose regime guard fails is now always refused, since it has no FEM to fall back on. The tolerance defaults to 25 % (`DEFAULT_CERTIFIED_ERROR_TOLERANCE`, the same as qualification and the red team); the harness and the CLI use the bundle's red-team tolerance when there is one (`certified_check_policy`). The report carries `error_tolerance` and `escalation_reason`, the DWR document `worst_relative_estimate` and `worst_quantity`, and the reason names the quantity over tolerance.
- **Receipts no longer claim a DWR bound the checks rejected.** With the fallback switched off (`escalate=False`, `escalate: false`, `--no-escalate`) or a fallback solve that did not converge, the receipt is no longer `DWR_BOUNDED`, and the reason says the answer is unchecked.
- **The strain-energy estimate no longer reads about twice the true error.** Its DWR estimate now includes the second-order term `du^T K du / 2` (the strain energy's Hessian is the tangent), which is as large as the first-order term when the surrogate's error is not a scaling of the field.
- **MCP, CLI and Workbench.** `surrogate.predict_parametric_3d` takes `error_tolerance` and `escalate` (certified only) and returns `error_tolerance_source`; `formamech cad parametric-3d predict` takes `--error-tolerance` and `--no-escalate`. The Workbench shows a certified result's estimates against the tolerance under *Error check*, says why it fell back to FEM, and labels a fallback that did not converge as not verified.

### Changed (faster humanoid stand and walk)

- **The humanoid walk and stand run about three times faster, with the same results.** The kinematics and dynamics of `piginot.robotics.rigid_body` now treat all joints at once: one batched Rodrigues turn for every hinge instead of one per joint, the cross-product matrices from a fixed linear map, the contact and CoM Jacobians of all points in one pass, the composite-rigid-body mass matrix carrying each subtree's forces up together, and the recursive Newton-Euler pass on column vectors. `KinematicTree.body_poses` remembers the poses of the last configuration, so the contact points, CoM and feet of one state walk the tree once (a configuration that needs gradients is always computed afresh). The ADMM solver in `piginot.robotics.dense_qp` solves with the Cholesky factor by triangular solves instead of two dense solves per iteration. On a 4-core machine the 2-step walk on `demo_biped_12dof` went from 73 to 100 s to 27 to 31 s, and `control.humanoid_stand` from about 65 s to 17 s, well inside the 120 s per-call limit. The walk's distance, landings, CoM error, slip, foot tilt and torque use are identical to the reported digits, and the kinematics and dynamics agree with the previous code to 3e-13.

### Added (replay a sensor log over time)

- **Read every moment of a logged run with the Sensor Twin.** New capability `identify.replay_sensor_log_3d` (module `piginot.identify.replay`) takes a log CSV (fibre interrogator, gauge amplifier) and the sensor layout already on the twin, and reads each moment on one FEM factorization with the part's calibration. Each moment is `IDENTIFIED`, `AMBIGUOUS` or `REFUSED`, with the reason; refused moments carry no loads. Outputs `identification/sensor_log_replay.json` (receipt), `sensor_log_replay.csv` (loads over time with 90% bands) and `sensor_log_replay_peak_readings.csv`, the highest-stress moment as a gauge table that `identify.reconstruct_from_sensors_3d` takes as is, and from there the design brief and the certified part check.
- **Workbench.** Validate → Sensor readings of a part → *Have a log over time?*: load over time with its 90% band against the load-cell columns, peak von Mises with its 5–95% band, a verdict strip, refused moments with their reasons, CSV download and *Reconstruct the highest-stress moment*.
- Scope: each moment is read on its own, with no dynamics and no smoothing; load-cell agreement is a check of the twin on that log, not experimental validation. On a simulated cantilever log (ramp to 500 N, one gap, two gauges coming loose) 38 of 41 moments are identified, the loose-gauge moment is refused and the loaded moments read 500 N within 3%. See [Replay a log over time](docs/identify-from-sensors-and-words.md#replay-a-log-over-time).

### Added (your part as a flexible body)

- **`robotics.reduce_flexible_part`: the part as a reduced flexible body.** A Craig-Bampton reduction of the part meshed on the Geometry page (new module `piginot.fem.craig_bampton_3d`): the design brief's held faces are a rigid mount interface and its loaded faces a rigid tool interface, each with six coordinates, plus the normal modes with both held. Modes are added until every natural frequency below `cutoff_hz` with the mount held is within `tolerance` (default 1 %) of the full mesh's own; if `max_modes` is not enough the verdict is `ESCALATED` and the full mesh's frequencies are given instead. Statics are exact (the tool block equals the 6x6 interface stiffness), and the reduced mass carries the part's mass. The result also gives the six frequencies of the six-spring model, so the user sees what the lumped springs miss. Saved as `robots/part_flexible.json`, one FEM solve unit.
- **Flexible part in the robot export.** `export.robot_model` takes `flexible`, which writes the body beside URDF, MJCF and USD (new module `piginot.robotics.flexible_export`): the reduced stiffness and mass as CSV in Simscape Multibody's Reduced Order Flexible Solid order, a MATLAB script with the frame origins and damping for that block, and the body as JSON. A body from another mesh of the part, or one that escalated, is refused. Exports without `flexible` are unchanged.
- **Workbench.** *Robotics > Controllers > Your robot* has a new step 7, *Make your part a flexible body*, with the frequencies against the full mesh and the six-spring model; the export step has the *flexible* switch and points to Simscape, and the Deliver page mentions it. See [The part as a flexible body](docs/robot-exports.md#the-part-as-a-flexible-body).
### Added (your robot's drives)

- **Fit your robot's drives to a logged run.** New capabilities `robotics.design_joint_excitation`, `robotics.simulate_joint_log` and `robotics.identify_joint_drives` (modules `piginot.robotics.drivetrain` and `piginot.identify.joint_drives`). The plan is a multi-sine per joint inside the joint and speed limits, written as a CSV for the robot's own controller; joints in `unload_joints` are centred where gravity hardly loads them, so their gearbox torque crosses zero. The fit takes a CSV of positions, drive torques and, where logged, motor encoders, and finds per joint the rotor inertia, viscous, Coulomb and Stribeck friction (LuGre, with the bristle stiffness where the log resolves it) and the transmission: a linear spring, a two-stage spring or a three-stage harmonic drive, with or without free play and hysteresis. Candidates are compared on held-out fifths of the log; a model the log cannot speak for (a stiffness range it never loads, free play while the torque never changes sign) or one that is not physical is not chosen, and the joint is `AMBIGUOUS` when it would have predicted better. Spreads include a halved-smoothing check and a 1 % error in the robot's masses. The drives of `IDENTIFIED` joints are saved as `robots/<name>.drives.json` and their rotor inertia, viscous and Coulomb friction are written into the robot, so the pose check, MPC and the exports use them; `export.robot_model` notes what rigid joints leave out. The simulation runs the plan with known drives (a drives file or made-up example drives) and sensor noise, so the fit can be checked against a known answer before hardware time. See [Your robot's drives](docs/joint-drive-identification.md).
- **Workbench.** Steps 3 to 5 under *Robotics > Controllers > Your robot* (plan the run, try it in simulation, fit the drives), with the planned motion and the drive torque as charts, a verdict per joint with the reasons, the fit against the known answer and what was written into the robot. The Validate page links to them. The later steps are renumbered (6 to 11).

### Added (contact with a person: an ISO 10218-2 force and pressure pre-check)

- **Which edge of your tool would hurt, at what speed.** New capability `robotics.contact_pressure_check` (module `piginot.robotics.contact_pressure`) takes the contact face of the part (a flat, axis-aligned face; the design brief's loaded face unless named) as a rigid face with the radius of its edges, and presses it into each body region's soft layer on a rigid backing with 3D contact FEM, a quarter by symmetry, meshed finely at the edges. One solve gives force and peak pressure against depth for the face, each pair of edges and the corners. Per region and zone it reports the transient peak force and pressure of a collision at your speed (the two-body model of ISO/TS 15066 Annex A), the pressure when clamping at your clamp force, each against the limits you enter with their source (FormaMech ships no body-region limits), and the highest speed that stays within them. When the force of interest lies beyond the solved range it presses deeper (up to twice) and otherwise says "beyond the solved range" instead of extrapolating. It saves `robots/contact_pressure_check.json` with the measurements that remain. Numerical pre-check only: it does not show that a cell meets ISO 10218-2.
- **The robot's effective mass at the tool.** New capability `robotics.robot_effective_mass` gives the mass the robot presents along a contact direction at a pose (1/(uᵀ J M⁻¹ Jᵀ u), with the mounted part and a payload), from the robot imported with `robotics.import_robot`. The check takes it from the robot when no mass is given.
- **The least change that passes, as STEP.** New capability `robotics.contact_pad_redesign` tries rounder edges, then a compliant pad over the face (thin and stiff first, softer, then thicker), on the worst body region first, and returns the first change that passes every region. A pad is written as `robots/contact_pad.step` (with `formamech[cad-occ]`). With a pad, the pressure is read where the pad meets the body.
- **Long checks stop honestly at the per-call time limit.** A call stops starting new solves when the next would not fit, and a solve under way stops after its current load step and keeps what it solved. The check lists a region it had no time for as unsolved with `out_of_time`; the redesign lists the changes `not_tried` and, run again, goes on from the changes already tried (`start_over` to try them all).
- **Faster 3D SDF contact.** `fem.solve_sdf_contact_3d` assembles the tangent with batched matrix products instead of `einsum` (about 2.3× faster), skips the tangent in the line search, solves the projected Newton system only when the exact Newton step is not accepted, and starts each load step from the last two steps' trend when that is nearer equilibrium; the contact check also uses a softer penalty with augmented-Lagrangian updates, which stops the contact at a tool edge chattering over Newton iterations. A 20 × 10 mm face on a 2 mm layer now solves in about 30 s (40 s with a 3 mm pad) instead of over two minutes, four load steps converge where eight were needed, and the forces and pressures agree with the earlier ones within 1 %. The solver also takes several materials per cell (`extra_materials`, `cell_material_ids`) and an `on_load_step` callback for force-depth curves from one solve.
- **Workbench.** Robotics → Controllers → Your robot has a new section *Contact with a person*: the robot's effective mass at the tool (step 14), the check with a map of the face showing which zone fails (step 15) and the least change that passes with the pad's STEP download (step 16). The Deliver page points to it. See [Contact with a person](docs/contact-pressure-precheck.md).

### Added (a humanoid on a stand)

- **Import a humanoid with a free pelvis.** `robotics.import_robot` takes `fix_floating_base`, which pins a floating (URDF) or free (MJCF) joint on the robot's base where the file puts it, with a warning that the robot cannot fall or walk. Unitree's G1 and H1 from MuJoCo Menagerie now import; a free or floating joint inside the robot is still refused.
- **Hold joints still for a run.** `robotics.robot_pose`, `control.robot_reach_clik` and `control.robot_mpc_track` take `locked_joints` (name to position) and `free_joints` (only these move). Held joints become fixed joints in the run's model (`RobotModel.with_locked_joints`), so kinematics, mass matrix and gravity of the joints that move are unchanged (tested to 1e-12). Results list `joint_names`, `locked_joints` and the saved robot's `robot_file_model_sha256`. One G1 arm with legs and waist held runs MPC with the safety filter at about the cost of the demo arm. See [A humanoid on a stand](docs/bring-your-own-robot.md#a-humanoid-on-a-stand).

- **Self-collision.** The import reads collision shapes (URDF `<collision>`, MJCF geoms with contact) and their STL or OBJ meshes from beside the robot file, inside the project, and covers each with capsules that hold it (new module `piginot.robotics.collision`). `robotics.robot_pose` and `control.robot_reach_clik` report the closest two links; `control.robot_mpc_track` keeps them apart in its safety filter (`self_collision`, on by default) and reports the clearance with and without the filter. A mounted part gets capsules from its own mesh, so a part in a humanoid's hand is kept off its torso. Robots without collision shapes, such as the demo arm, are not checked, and models without them keep their hash. The Workbench shows the clearance on the pose, reach and MPC results and the pairs checked after an import. See [Keeping the robot off itself](docs/bring-your-own-robot.md#keeping-the-robot-off-itself).

- **Check a run in MuJoCo.** `control.robot_mpc_track` takes `mujoco_check`, which replays the torques of both runs open loop in MuJoCo (new optional extra `sim-mujoco`, Apache-2.0; module `piginot.robotics.mujoco_replay`) from the same start and step, with the payload at the tool and contact, limits and friction off as in the FormaMech run, and reports how far the joint and tool paths drift apart. The demo arm with 4 kg agrees to 4e-10 mm and the G1 arm to 6e-9 mm. The MPC result now records `payload_offset_mm`. CI installs the extra, so the existing MuJoCo comparisons of the mass matrix, gravity and exports now run there too. The Workbench shows the replay on the MPC result. See [Checking a run in MuJoCo](docs/bring-your-own-robot.md#checking-a-run-in-mujoco).

- **Check a grip.** New capability `robotics.robot_grasp_check` (module `piginot.robotics.grasp`): two or more contacts on the robot's links, such as two fingertips or a humanoid's two hands, hold an object. It reports the friction used at each contact, the smallest grip force that holds and a recommended one, and the joint torques for the grip against the effort limits. With `tactile`, the worst contact is pressed and sheared as a soft pad with the tactile contact FEM (up to 11 solves), which shows how much of the contact already slips at the load; the pad material can come from the design brief. The Workbench has it as step 7 of **Your robot**, with the contact forces, the joint torques and the pad's shear curves. See [Checking a grip](docs/bring-your-own-robot.md#checking-a-grip).

- **See the robot in 3D and pick its links.** The import saves the robot's shapes for a 3D view (`robots/<name>.visual.json`, new module `piginot.robotics.robot_visual`): primitives in mm and meshes from beside the robot file, thinned to about 60,000 triangles. A mounted part is drawn with its own surface. Robot drawings now carry each link's rotation (`link_rotations`). The Workbench shows the import, pose check and grip check in a 3D view (new `RobotViewer3D`, with the side and top views still a tab away); clicking a link, or picking it from the list, makes it a grip contact or holds the joint that moves it, and the pose, reach, MPC and grip forms take the picks. See [Seeing the robot in 3D and picking links](docs/bring-your-own-robot.md#seeing-the-robot-in-3d-and-picking-links).

- **Stand a humanoid on its own feet.** New capability `control.humanoid_stand` takes a humanoid imported with `fix_floating_base` off its stand: the base gets six degrees of freedom back as virtual joints (new module `piginot.robotics.floating_base`), the feet stand on a compliant floor with Coulomb friction at their collision spheres or boxes, and a whole-body QP (new modules `piginot.robotics.humanoid_balance` and `piginot.robotics.dense_qp`, an OSQP-style ADMM solver with no new dependency) keeps the centre of mass over the feet within the effort limits and friction cones, optionally through a push. It runs beside a stiff-hold baseline and, with `mujoco_check`, with MuJoCo as the plant (`piginot.robotics.humanoid_mujoco`). The G1 with arms and waist held stays up through a 120 N push for 0.1 s while the stiff hold falls, and MuJoCo reaches the same verdict with the pelvis paths within 9 mm. A built-in two-legged robot, `demo_biped_12dof`, ships for trying it. The Workbench has it as step 9 of **Your robot**, with the verdicts, lean, centre-of-mass margin and foot forces over time and the final pose in 3D. `KinematicTree.points_jacobian` is vectorised over the joints (same values, fewer kernel calls). See [Standing a humanoid on its own feet](docs/bring-your-own-robot.md#standing-a-humanoid-on-its-own-feet).

- **Walk a humanoid.** New capability `control.humanoid_walk` (module `piginot.robotics.humanoid_walk`) walks the humanoid of `control.humanoid_stand` a few steps forward: the knees bend first, the footsteps are laid out, and the centre-of-mass path comes from ZMP preview control on the linear inverted pendulum (Riccati equation solved by doubling, no new dependency). The balance QP tracks it with capture-point feedback that keeps the ZMP on the soles, swing feet that rise, travel and come down in turn, and weight that shifts between the feet over each double support. A step gate checks before every lift-off that the stance sole can still steer the capture point; if not, the robot keeps the foot down and stands, and the result says where and why. The walk's native floor solves contact impulses with a friction pyramid as a small QP per step (new module `piginot.robotics.impulse_contact`), and `mujoco_check` walks it again in MuJoCo. `payload` adds a carried mass. The G1 with arms and waist held walks four 60 mm steps, 181.6 mm in all, on both floors, ending 1.2 mm apart. The Workbench has it as step 10 of **Your robot**, with the verdict on each floor, a top view of the footholds and the path of the centre of mass, the sideways sway against the plan, the foot heights and forces, and the pose at each landing in 3D. `control.humanoid_stand` reads the same `MotionReference` the walk uses, so standing is unchanged. See [Walking a humanoid](docs/bring-your-own-robot.md#walking-a-humanoid).

- **Soft soles from FEM.** New capability `robotics.sole_pad` (module `piginot.robotics.soft_sole`, 4 contact-FEM solves) measures how a rubber or foam pad under the feet pushes back: the patch of sole around each contact point is pressed by a rigid flat floor in the tactile pad's finite-strain FEM, and `F = a d + b d^2` is fitted through the forces. The report gives the sink with the whole weight on one foot, the stiffness there and how much stiffer the confined pad is than `E A / h`, and refuses a pad that would compress more than 20%. The law is saved beside the robot (`robots/<name>.sole.json`); `control.humanoid_stand` and `control.humanoid_walk` use it with `soft_soles` (the walk's impulse floor as a soft constraint per point, the stand's spring floor at its standing load). The material can come from the design brief. On an 8 mm foam pad the G1 walks its four steps with every landing within 1.5 mm of its foothold, against 9.7 mm on the bare floor. The Workbench has it as step 8 of **Your robot**, with the FEM cases against the fitted law; the stand and the walk are now steps 9 and 10. See [Soft soles](docs/bring-your-own-robot.md#soft-soles).

- **Soft fingertips hold a twist.** `robotics.robot_grasp_check` takes `object_com_offset_mm`. With two contacts it reports the twist the off-centre load puts about the line through them, which point contacts cannot hold, and with `tactile` what the two fingertip pads hold by friction over their FEM contact patch (from the same press solve, no extra FEM), with the squeeze per pad that would hold it. The Workbench grip result says whether the pinch holds the twist or the object swivels. See [Checking a grip](docs/bring-your-own-robot.md#checking-a-grip).

- **What the robot's own sensors tell it.** `control.humanoid_walk` takes `sensors` (settings in `sensor_settings`): an IMU in the pelvis, the joint encoders and a six-axis force/torque sensor at each ankle read the walk at every control step, with noise, bias and resolution, and an onboard-style estimator (new module `piginot.robotics.state_estimation`: a complementary orientation filter that learns the gyro bias, and a Kalman filter on the accelerometer corrected by leg odometry from the feet the ankle sensors call down) says where the robot thinks it is. The result reports the tilt and heading error, the pelvis position and velocity error, the distance the robot thinks it walked and how often each foot's contact was read right. The readings, the estimate and the truth are saved as a ROS 2 bag, `robots/<name>.walk_bag` (rosbag2 sqlite3, the format of ROS 2 Humble and later; new module `piginot.robotics.ros2_bag`, standard library only), with `sensor_msgs` Imu and JointState, `geometry_msgs` WrenchStamped and `nav_msgs` Odometry topics for `ros2 bag play`, Foxglove or PlotJuggler. On the G1's four steps the tilt estimate stays within 0.33 deg and the pelvis within 6.3 mm of the truth. The estimator observes; the walk's controller still reads the true state. The Workbench shows the errors, the estimate against the truth and where the bag is under the walk result. See [What the robot's own sensors tell it](docs/bring-your-own-robot.md#what-the-robots-own-sensors-tell-it).

### Fixed (a humanoid on a stand)

- **Fixed joints are read without their axis**, so a URDF fixed joint with a zero axis (Unitree H1's `logo_joint`) no longer stops the import. A moving joint with a zero axis is still refused.
- **The MPC safety filter no longer crashes on a robot with many coupled joints.** On the 29-joint G1, `control.robot_mpc_track` stopped with `index -1 is out of bounds`: the hold the filter falls back on capped each joint's gains on its own, but the arm's joints push on each other, so the held robot rang up inside the filter's rollouts until they returned NaN. The hold's gains now follow the mass matrix, so the joints settle together, and a rollout that still diverges counts as unsafe without stopping the others. On the full G1 the filtered arm stays 5 mm above a floor the unfiltered one goes 88 mm through.
- **The stand's spring floor no longer lets a loaded point sink without force or pull on a foot.** Its active set now adds back points that would push and drops points that would pull, in a few rounds, instead of one pass.
- **A diverged filter rollout counts as unsafe.** `RolloutCbfSafetyFilter` treats a non-finite rollout margin as a failure, keeps such candidates out of its interpolation, and falls back to the backup when every candidate diverged, instead of raising.

### Added (a soft finger that notices its own material drift)

- **`control.soft_finger_self_check`: material self-awareness for a soft finger.** A soft finger grasps behind the adaptive conformal safety filter with a passive port-Hamiltonian self-model fitted at commissioning. A CUSUM on the energy-balance residual of that model (`dH/dt - (u y - c y^2)`, split into a stiffness and a damping channel) notices when the material drifts: a jam that leaves Mullins damage, a cut, or ageing. The finger then lets go, measures itself with a bounded excitation that stays below the deflection it has already reached, re-fits its stiffness and damping under passivity bounds and re-calibrates the filter's conformal margin; it grasps again only if that re-qualifies, and the new state is `NOT_VERIFIED`. The same run without self-awareness is shown alongside. The run and the finger's latest self-model are written to `robotics/self_awareness/`. In the Workbench it is the *Material drift* tab under *Robotics > Controllers*. The finger is simulated (with stress relaxation and Ogden-Roxburgh Mullins softening the self-model leaves out). See [A soft finger that notices its own material drift](docs/soft-robot-self-awareness.md).
- **State machine `formamech.robotics.material_self_awareness`** for that lifecycle (commissioning, baselining, monitoring, safe hold, exciting, re-qualified, out of service).

### Added (put a surrogate on a controller)

- **A trained surrogate as heap-free C99 with a measured latency.** New capability `export.c99_edge_runtime` (module `piginot.export.c99_edge_distill`) distils the chosen outputs of a parametric 3D surrogate (peak stress and largest displacement by default) into a small tanh network over its parameter box, using the surrogate's fast path only (no FEM). A simultaneous split-conformal margin is calibrated on separate designs and written into the C as an upper bound; the C refuses inputs outside a region around the designs the surrogate served, and its second-order HOCBF filter keeps the bound on the first output under your limit. It writes the C99 runtime, an eFMI production code container and a hashed manifest, compiles the C with gcc or clang when present, checks parity with the network (about 1e-17 in double; a mismatch refuses the export with `C99_PARITY_FAILED` and removes the C), and times `eval` and `eval` plus the filter with a benchmark compiled with it (0.4 µs and 1.3 µs on the test bundle on x86-64). Designs the surrogate refuses are counted with their reasons, and those the C still admits are a warning. The bundle's claim level is carried over and never raised. The emitter, eFMI export and parity check existed but no capability or page used them.
- **Workbench.** The Deliver page has *Put a surrogate on a controller*: pick the surrogate, the guarded output and its limit, and the control rate; it runs as a job and shows the latency in µs and where it was measured, parity, memory, margins with units, refusals and the guard, the eFMI estimate for the target, and the C calls. See [Put a surrogate on a controller](docs/c99-edge-runtime.md).

### Added (hand your robot and part on: URDF, MJCF, USD, ROS 2)

- **The part's stiffness at its mount.** New capability `robotics.part_interface_stiffness` (module `piginot.fem.interface_stiffness_3d`) computes the 6x6 interface stiffness of the meshed part from linear FEM: the brief's held faces fixed, its loaded faces moved as one rigid interface in six directions, one sparse factorisation. It reports the elastic centre, the six springs there (principal directions of the translational and rotational compliance), how much of the matrix they leave out, and the symmetry error, and saves `robots/part_stiffness.json`. Tested against EA/L (exact), Timoshenko and Saint-Venant. The bushing stiffness solver now shares its elastic operators.
- **Export your robot with the part on it.** New capability `export.robot_model` (module `piginot.robotics.robot_export`) writes URDF (full inertia tensors), MJCF (`fullinertia`, motors with force limits, the part on three slide and three hinge springs at its elastic centre, with a time step sized to the stiffest spring) and OpenUSD (`UsdPhysics` rigid bodies, joints, mass, an articulation root, the part on a six-axis spring drive), plus the part's surface as STL and a hashed manifest. URDF and MJCF are read back and their mass matrix and gravity torques compared with the original (about 1e-14 and 1e-16 on the demo arm); what a format cannot hold is listed. `part_only` exports the part alone on a fixed mount.
- **A ROS 2 safety node as code.** New capability `export.ros2_robot_safety_package` (module `piginot.robotics.ros2_package`) generates a buildable `ament_python` package whose node clamps joint targets to the robot's limits less a margin, limits each step to the velocity limit and holds the last safe target when joint states or commands go stale. Its guard logic is plain Python with its own tests, which run when the package is generated.
- `robotics.mount_part_on_robot` takes `compliant` to record the part's springs for the exports, and takes the density from the design brief's material when none is given.
- **Workbench.** Robotics → Controllers → Your robot has three new steps: measure the part's stiffness (springs, the 6x6 matrix with units), export the robot (files with their read-back check and downloads, the spring time step, what each format leaves out) and generate the ROS 2 package (limits per joint, topics, build commands, files). A compliant mount shows its springs. The Deliver page points to them. See [Hand your robot and part on](docs/robot-exports.md).

### Fixed (long retraining on slower machines)

- **3D training stops before the per-call time limit and continues on the next call.** A like-for-like retrain with 11 counterexamples (19 FEM anchors and 80 epochs) passed the harness's 120 s limit by 0.05 s on a laptop, wrote no bundle and was still charged 19 solves and 80 epochs. `surrogate.train_parametric_3d` now charges each FEM anchor and each epoch as it runs (the whole plan must still fit before it starts), and when the next anchor or epoch would not finish within 85 % of `max_call_wall_time_s` it stops with `TRAINING_STOPPED_AT_TIME_LIMIT`. Its anchors and an epoch checkpoint (weights, optimizer, schedule, random streams, losses; safetensors and JSON only) are kept under `.formamech-agent/training-progress/`, bound to a hash of the run. Calling again with the same arguments solves no anchor twice and gives the same bundle as one uninterrupted run; the kept progress is removed when the bundle is saved. `train_parametric_3d_operator` takes the new `control` (`piginot.training.parametric_3d_progress.TrainingControl`). In the Workbench, a stopped retrain offers **Continue training**.
- **A search's `retrain_arguments` always fit the trainer.** With more than 16 counterexamples, the list passed every one and `surrogate.train_parametric_3d` refused it (at most 16 added designs, the bundle's earlier ones included), so the agent had to trim it by hand. It now takes the worst first, up to what the trainer accepts, the rule the Workbench's retrain button already used, and `retrain_left_out` says how many were left out.
- **The Claude red-team example knows a retrain is pre-approved.** With `--approve-retrain`, its instructions now say so and tell it to continue a training stopped at the time limit, instead of asking the engineer in text and ending the run.
- The red-team card no longer says a search *reserves* its budget: it spends at most that many solves, charged as they run.

### Fixed (long red-team searches on slower machines)

- **A red-team search returns before the per-call time limit instead of being cut off with nothing.** One exact 3D solve can take 40 to 50 s on a laptop, so a `surrogate.red_team_3d` call with a budget of 12 passed the harness's 120 s limit, returned no result and was still charged all 12 solves. The search now stops when the next solve would not finish within 85 % of `max_call_wall_time_s` (the screen may use a third of that time), reports `INCOMPLETE` with `summary.stopped_at_time_limit` and the time per solve, and writes `red_team.json` with what it measured. Only the solves that ran are charged; the whole budget must still fit before the first one (`HarnessContext.require_fem_solves`). The Workbench result says when a search stopped and that running it again continues.
- **Searching again continues where the last search stopped.** The probes of the earlier report of the same bundle are kept (marked `carried`, with `summary.carried_probes`); their designs are not solved again and their errors steer the next search. Worst errors include them; the budget and the verdict count only the new solves.
- **The MCP `inspect_bundle` tool reads parametric 3D bundles.** It refused them with `BUNDLE_MANIFEST_INVALID` while `surrogate.inspect_bundle` accepted the same folder; both now use `inspect_bundle_dir`.
- **The MCP `verify_receipt` tool checks a red-team report.** Given `red_team.json`, it checks the report hash, every counterexample receipt and its fence (`check_red_team_report`) and returns `kind: "red_team_report"`.
- **The `red-team-surrogate` prompt names the right arguments** (`bundle_path` for `surrogate.inspect_bundle`, `bundle_dir` for `surrogate.red_team_3d`) and tells the agent to continue a search stopped at the time limit and to verify `red_team.json`.

### Added (a balanced stress for the 3D energy certificate)

- **The 3D part check can be certified again, and this time the bound is proven.** New module `piginot.certify.equilibrated_stress_3d` builds a stress in exact equilibrium with the loads on `TET4` and `TET10` meshes: a linear-elastic Galerkin solve, element-equilibrated face tractions, a composite equilibrium element in each cell (split at its centroid, degree 1 on `TET4` and 2 on `TET10`), then the complementary energy lowered by conjugate gradients over balanced traction patterns. Its measured residuals are rounding level, so the admissibility audit passes. `certify_3d_elasticity_cre` uses it by default (`equilibrate=True`) and its interval is now `[l(v) - a(v, v)/2, 1/2 |sigma*|^2]`, which holds for any admissible field `v`, including a finite-strain solve or a surrogate's prediction. On the cantilever whose TET10 interval was [30.0, 60.7] mJ before the fix above, a 96-cell TET10 mesh now gives [12.77, 13.14] mJ and a 6 144-cell one [13.05, 13.09] mJ, nested around the converged 13.08 mJ. See [Deterministic certification](docs/deterministic-certification.md#3d-tetrahedral-meshes-certify_3d_elasticity_cre).
- **Where it cannot be built, the report says why.** Curved `TET10` cells (mid-edge nodes moved onto a curved CAD surface), a support that prescribes a non-zero displacement, other cell types and meshes over 60 000 cells fall back to the recovered stress, so the interval stays an estimate and the claim `DISCRETE_FEM_VERIFIED`. The reason is in `Cre3DCertificationResult.dual_stress_note`, the part check's `tier1_25.dual_stress` and its warning, the requirement contract's reason, and the Workbench Tier 1.25 row.
- **Every surface reports it.** `certify.check_part_3d` adds `tier1_25.dual_stress` (method, reason, how the stress was built). `verify_cad_physics` over MCP returns `cre_dual_stress` and `cre_static_admissibility`. The Precision Dial builds it at L0 too (one linear solve; `PrecisionDialConfig(l0_balanced_stress=False)` skips it and leaves the L0 interval an estimate) and its document has `cre_dual_stress`. The Workbench row reads *certified* with "from a stress in exact balance with the loads", or *estimate* with the reason.

### Fixed (the 3D energy certificate)

- **TET10 parts get the energy of the field the solver returned.** The Tier 1.25 bridge (`piginot.certify.hypercircle_3d_bridge`) read only the corner nodes of quadratic cells, so its interval could miss the solve entirely: a TET10 cantilever solved at 12.77 mJ was given [30.0, 60.7] mJ and still labelled certified. Strain and stress now come from the element's own shape functions at a degree-2 rule, and the energy sum is enclosed in ball arithmetic. The same cantilever now reads [12.77, 13.18] mJ, and the finest TET10 solve of it reaches 13.05 mJ.
- **"Certified" now needs a stress that is measured to be in equilibrium.** The bridge passed zero for the equilibrium and traction residuals without measuring them, so every 3D part check read `HYPERCIRCLE_CERTIFIED`. It now takes the loads and supports, measures the divergence in each cell, the traction jump between cells and the mismatch with the applied traction on every face, and passes them to the admissibility audit. The averaged stress it recovers is not in equilibrium (off by about 40 % of the peak stress on free faces in the examples, on TET4 and TET10 alike), so the part check, `verify_cad_physics` and the Precision Dial now report the energy interval as an estimate and the claim as `DISCRETE_FEM_VERIFIED`. The report has `tier1_25.static_admissibility`, a warning says why, and the Workbench row reads *estimate* instead of *certified*. `certify_3d_elasticity_cre` now requires `traction_bcs` (and takes `dirichlet_bcs`); `max_equilibrium_violation` and `max_neumann_violation` are gone because they are measured.

### Added (one project, many clients)

- **An agent's bushing designs show up in the Workbench.** Step 3 of the bushing page lists every hysteresis-to-part search of the project under *Design searches in this project*: who ran it (you, an agent over MCP with the client's name, or the CLI), what it asked for and its receipt. An agent's newest search opens by itself with its loops and verified candidates, and *Make it the project's part* adopts that exact search. The latest calibration, design and adopted part on the page, and the latest solve on Deliver, now come from whichever client ran them last. When an agent or the CLI finishes a call, the Workbench refreshes its project views. See [One project, many clients](docs/architecture_interoperability.md#5-one-project-many-clients).
- **Every successful result is kept.** The harness writes it to `.formamech-agent/results/<sha256>.json` and records that hash on the ledger entry. New Workbench API endpoints `GET /api/v1/runs` and `GET /api/v1/runs/{entry_sha256}` list runs from every client and return a result only while it still matches the ledger.
- **Ledger entries name their client** (`workbench`, `mcp` with the name and version from the MCP `initialize` request, or `cli`; `formamech agent invoke --client`). The Workbench ledger shows calls that did not come from it.
- **`design.bushing_for_hysteresis` keeps each search** in `bushing_design/runs/<receipt>.json` (its `design_path`), besides the latest copy in `design.json`. `design.adopt_bushing_design` takes an optional `design_receipt_sha256` and refuses a file that holds another search; the Workbench passes it, so adopting from an older search no longer takes a candidate of the newest one.

### Fixed (one project, many clients)

- **An MCP server on a Workbench project no longer breaks its ledger.** `formamech mcp serve --workspace <project>` started a second session in the same folder: it overwrote the session state (the last workspace, the last design) and appended entries that restarted the hash chain, so the next Workbench job refused to resume a "tampered" ledger. The server now joins the project's session (`FormaMechAgentHarness.open_project`), and every call holds a cross-process session lock and continues the chain from the ledger's last entry. A call that cannot get the lock is refused with `SESSION_BUSY` without being recorded. A budget grant (`grant_headroom`, the Workbench's start, `--extend-budget`) takes the same lock, and a running MCP server picks it up at its next call.

### Fixed (3D runtime export on PyTorch 2.16)

- **The 3D runtime export works again on PyTorch 2.16**, which removed `torch.jit.trace`. When ONNX is not requested or `onnx`/`onnxruntime` are not installed, `export_surface_3d_runtime` now writes a `torch.export` program (`.pt2`, `format_kind: "torch_export"`, load with `torch.export.load(path).module()`) instead of TorchScript. It keeps a dynamic batch dimension and the same parity check. The report and its document gain `fallback_reason`, which says why ONNX was not written (not requested, wrong suffix, or the missing module), so a missing ONNX runtime is no longer silent.

### Fixed (what the red-team showcase showed)

- **Dry runs give the real FEM cost.** A dry run of `surrogate.red_team_3d` reported 0 FEM solves although the search reserves its whole `fem_budget`, and a FEM-supervised `surrogate.train_parametric_3d` reported 0 although it spent one solve per training design (24 in the showcase). Capabilities whose cost depends on their arguments now estimate it from them (`estimated_fem_solves`, with `estimate_basis: "arguments"`): the red team, qualification, the discretization check, training and certified or exact predictions. `discover.describe` says which ones do (`fem_solves_depend_on_arguments`).
- **Retrain like for like.** `surrogate.train_parametric_3d` takes `base_bundle_dir`: the retrain repeats that bundle's material (an embedded neural material too), mesh, load, network, precision, sampled designs and training mode, epochs and seed, keeps the designs it was already given, and refuses arguments that would make it differ. Before, the harness defaults trained a different surrogate (label free, float32, 10 epochs) than the one being fixed. Bundles now record their training settings (`training`) and where they were retrained from (`retrained_from`); neither enters the bundle hash. `surrogate.red_team_3d` returns `retrain_arguments`, the MCP prompt `red-team-surrogate` uses them, and the Workbench retrain button sends them and shows the FEM solves it will spend.
- **A retrained surrogate is checked where its base failed.** Its red-team search re-checks the base bundle's counterexamples first, then spends up to a third of its budget on designs the base refused and the retrained bundle answers (retraining had widened the out-of-distribution limit from 1.25 to 1.71 in the showcase), and reports both, with the limit change, under `summary.lineage` and on the Surrogate page.
- **Qualification is the same everywhere and says what it gates.** `formamech cad parametric-3d qualify` defaulted to a 35 % mean displacement error where the harness and the Workbench use 25 %; it now uses 25 %. The Gauss-point peak von Mises stress error, always measured, is shown in `surrogate.inspect_bundle` and on the Verification card with whether it decided the pass; `max_peak_stress_rel_error` (CLI `--max-peak-stress-error`, Workbench *Worst peak-stress error*) gates it too.
- **A refused prediction claims nothing.** `surrogate.predict_parametric_3d` returned the bundle's earned claim, and the Surrogate page showed "claim: holdout verified", on a prediction it had refused as out of distribution. Both now say `NOT_VERIFIED`.
- **One peak stress, named.** The prediction card showed the nodal peak von Mises stress while the red team compares the Gauss-point peak, so one design showed two numbers (0.7648 and 0.784 MPa). The card now shows both, labelled, Gauss points first; the red-team card names the Gauss-point peak.
- **A spent session no longer locks the Workbench.** The Workbench resumed an MCP agent's spent session and ignored its own `--max-fem-solves`, so even a fast surrogate prediction was refused. On start it now grants its budget on top of what the session spent when fewer solves are left (written to the ledger, never lowering a limit); `formamech agent invoke --extend-budget` does the same on request. Surrogate calls that need no FEM solve stay open when the budget is spent, and the refusal hint says how to get more.

### Added (requirement contracts)

- **State what the part must achieve, and close the task only when receipts prove it.** New capabilities `cad.set_requirement_contract_3d`, `certify.evaluate_contract_3d` and `certify.close_contract_3d` (module `piginot.certify.requirement_contract`). A contract holds windows on stiffness along the load, largest displacement, peak von Mises stress, safety factor or mass, each with the evidence that must prove it: exact FEM, exact FEM including the held-out loads, or the whole Tier 1.25 certified interval (stiffness only). Satisfaction is a pure function of the contract, the current brief and the saved part check, whose receipt is recomputed first. A certified interval that straddles a limit is `UNPROVEN`, not met. The interval counts only when the certificate's admissibility audit passed and it contains the solve's own strain energy; otherwise the window is unproven, with the measured equilibrium mismatch when the report has it, and the next step is to ask for FEM evidence. Closing refuses with `CONTRACT_NOT_SATISFIED`, naming what is missing and what to call next; when satisfied it writes a hashed `contract_closure.json`. The contract is bound to the load case (supports, loads, material, safety factor target), not the shape, so a redesign keeps it and a lighter load reopens it. Replacing a contract needs a reason and records the one it supersedes. A contract cannot request experimental validation. A harness session that set a contract cannot complete while it is open. `certify.check_part_3d` returns the contract status after a check. See [Requirement contracts](docs/requirement-contracts.md).
- **Requirements from words.** `cad.propose_brief_from_text` also returns `proposed_contract`, read from phrases such as "stiffness 180-220 N/mm", "deflect at most 0.5 mm" or "weigh under 150 g" (module `piginot.identify.requirement_text`); their words are blanked before the load case is read, so a stiffness is not taken for a line load.
- **Workbench.** The Geometry page has a *What must the part achieve?* card under the brief (windows with units, evidence, a reason when replacing). The Certify page has a *Requirements* section: each window against its evidence on a new `WindowBar` kit component, the status and next step, and *Close the task*. Saving a brief read from words also saves its requirements. The project scan lists contracts, and Home points to Certify when a checked part's contract is still open.
- **MCP.** New prompt `requirements-to-closed-task`.

### Added (bring your own robot)

- **Run FormaMech's controllers on your own robot.** Five new capabilities on the Robotics page (**Controllers → Your robot**), the CLI, MCP and the SDK. `robotics.import_robot` reads a URDF or MJCF file (or the built-in six-joint `demo_arm_6dof`) into a hashed project artefact, `robots/<name>.robot.json`; what cannot be modelled faithfully (floating bases, ball joints, includes, entity declarations) is refused with the reason, and what is left out (mimic joints, transmissions, tendons, joint friction) is listed. `robotics.robot_pose` reports the tool pose, joint limits, distance from a singular pose, gravity holding torques against the effort limits and the heaviest payload the arm can hold at that pose. `robotics.mount_part_on_robot` fixes the Geometry page's meshed part to a link with its exact mass, centre of mass and inertia at a stated density, so payload checks and controllers carry it. `control.robot_reach_clik` steers the tool to a target with the CLIK controller and adaptive conformal barrier filter of the tendon arm, inside the joint limits. `control.robot_mpc_track` drives the robot with torque MPC behind the rollout safety filter under an uncertain payload and returns the unfiltered run alongside: on the demo arm with an unexpected 4 kg payload the arm sags 93.7 mm into a table without the filter and stays 5.0 mm above it with the filter. See [Bring your own robot](docs/bring-your-own-robot.md).
- **Rigid-body dynamics in PyTorch** (`piginot.robotics.rigid_body`): forward kinematics, point Jacobians, RNEA, CRBA and Cholesky forward dynamics in spatial algebra, batched in float64, with a payload point mass and a semi-implicit Euler step that integrates joint damping implicitly. Tested against a pendulum, the Lagrangian by autograd, energy conservation and finite differences, and against Pinocchio and MuJoCo where they are installed (about 1e-14); neither is a dependency.
- The Workbench accepts `.urdf` and `.xml` uploads, and the project file picker offers them for `robot_path`.

### Fixed (what an agent is told)

- **Projects with an old forked ledger open again.** Before a project's clients shared one session, a new session (an MCP server starting, the CLI, an agent) started a second hash chain in the same `ledger.jsonl`, and the Workbench then refused the project with "cannot resume session with tampered ledger". The ledger check now accepts such a restart (the genesis hash, where the session changes) and lists it as `chain_restarts` in CLI `verify-ledger` and `session-status`, MCP `session_status`, `governance.verify_session_ledger` and the Workbench ledger panel. Any other break still fails the check. The ledger panel keys its rows by entry hash, since each session numbers its own calls.
- **A refused surrogate prediction says why, and claims nothing.** Over MCP (`predict_verified`) and the harness (`surrogate.predict_verified`) a prediction now returns its `reason_codes`, its own `claim_level` (`NOT_VERIFIED` on any refusal), the bundle's limitation text, and `out_of_envelope`: each input outside the bundle's declared range, with that range. Before, a refusal came back with an empty reason, and its trust receipt still carried the bundle's claim level (for example `HOLDOUT_VERIFIED`); the receipt of a refused request now says `NOT_VERIFIED`. `piginot.bundle.inputs_outside_envelope` gives the same list from Python.
- **The bushing batch check works from the bundled data.** `validate.calibrate_bushing_twin` with `split: "specimen"` calibrates on the named specimen and checks its siblings in the same direction; before, the bundled table only ever loaded one specimen, so the split failed. It reports no split-conformal bound for this split (refits inside one specimen cannot bound the spread between specimens), and the Workbench chart draws one curve per specimen and says which specimen was calibrated and which were checked. A `csv_path` file that does not contain the named specimen is refused instead of calibrating on another one.

### Added (a bushing for a target hysteresis)

- **From the behaviour to the part.** New capability `design.bushing_for_hysteresis` takes a target dynamic stiffness and loss factor at an amplitude and a few frequencies (typed in, or read off a calibrated twin: a bundled Paderborn bushing or the project's own) and a package (inner and outer radius, length, kidney voids, thinnest wall), and finds bushings that have it: Halton screening and refinement over the geometry with every shortlisted rubber compound made harder or softer within a scale range, verification of the best on the design mesh, and a check of the fast solver against a direct factorisation. Each candidate gets `PASS`, `NEAR_MISS` or `FAIL` with reasons, and the verified ones are ranked by rubber strain, rubber volume or closeness. In the example (a part that behaves like bush1 at 0.1 mm and 5, 20 and 60 Hz, with an outer radius of at most 21 mm instead of 23) the three verified parts all meet the targets; the best is within 0.4 % in stiffness and 8.2 % in loss factor. About 6 FEM solve units and 30 to 50 s.
- **Rubber compounds inferred from calibrated twins** (`piginot.elastomer.compound`): the complex shear modulus at the twin's nominal shear strain, with a complex shape factor fitted until a 3D complex-modulus FEM of the reference bushing reproduces the twin (residual about 1e-6). Kept per project in `materials/compounds/`, keyed by a hash of what they depend on.
- **`design.adopt_bushing_design`** makes a verified candidate the project's part: the bushing mesh, a Prony card checked against the targets (it says when a linear viscoelastic card carries the damping only approximately), the rubber body as STEP (with the `cad-gpl` extra), the steady temperature rise, and `materials/bushing_design.json`, which `export.bushing_material` exports and marks as a designed part.
- **Workbench.** The Elastomer bushing page has a step *Or the other way round: design a bushing for a target behaviour*: the target and package form with its cost, the characteristics and loops of the designed part against the target, the verified candidates with a *Make it the project's part* button and its card check, the part away from the design amplitude, and the scope.
- `ComplexRateSolver` in `piginot.fem.bushing_stiffness_3d` solves the complex bushing system by GMRES preconditioned with one real factorisation (agrees with the direct solve to about 1e-10), and the bushing mesh generator orients its elements vectorised (same mesh, about 10 times faster).
- Scope: a numerical design, claim level `numerical-design`; nothing about the designed part is measured. The bundled compounds rest on an assumed geometry, scaling a compound keeps its loss factor, the bulk modulus is assumed, and Mullins softening, friction and temperature are not part of the search. See [Bushing for a target hysteresis](docs/bushing-design-for-hysteresis.md).

### Added (elastomer bushing workflow)

- **Elastomer bushing, from geometry to a solver material, on one Workbench page.** A new **Elastomer bushing** page (rail group *Workflows*, linked from Geometry, Validate and Deliver) runs three new capabilities on the project's 3D workspace. `cad.generate_bushing_3d` meshes a parametric rubber-metal bushing (sleeve radii, length, optional kidney voids; TET10, sleeves tagged, outer sleeve fixed and inner sleeve driven by default), so every 3D analysis runs on it. `validate.calibrate_bushing_twin` fits a component twin (spring, Maxwell arms, slip elements, plus a bounded data correction used only inside the calibrated range) on part of a dynamic test matrix and reports dynamic stiffness and loss factor errors on the runs it did not see, split-conformal bounds with their held-out coverage, measured and predicted hysteresis loops, and an operating point; on the project bushing it derives a Prony card checked with 3D complex-modulus FEM and the steady temperature field (`latest_bushing_self_heating.npz`, shown in the 3D viewer). `export.bushing_material` writes native Abaqus keywords, the same law as a small-strain UMAT with a CalculiX snippet (compiled with gfortran and compared with FormaMech at a material point), and the twin as a force-element card.
- **Bundled Paderborn rubber-metal bushing table** (Schütte and Wohlleben 2025, doi:10.5281/zenodo.14851317, CC BY 4.0; attribution and changes in `piginot/datasets/data/PADERBORN_BUSHINGS_NOTICE.md` and `THIRD_PARTY_LICENSES.md`): first-harmonic stiffness and loss angle of all 2,352 dynamic runs and phase-averaged loops, not the raw signals. `scripts/fetch_paderborn_bushings.py` rebuilds it from the MD5-checked archives; `scripts/benchmark_paderborn_bushings.py` prints the held-out errors per specimen. On held-out amplitudes the twin's dynamic stiffness is within 5 % on every run of all 14 specimen and direction sets; the loss factor is within 10 % on every run in 8 of them. Specimen-to-specimen transfer and extrapolation to the quasi-static loops miss the targets, and the page shows them missing. Claim level: calibrated and held out, not a geometry-plus-coupon prediction and not blind; Mullins softening, housing friction and self-heating cannot be tested with this data. See [Elastomer bushing](docs/elastomer-bushing.md).
- `Workbench3DWorkspace.import_canonical_mesh` persists a mesh built in FormaMech (not read from STEP) with its face tags and seeded boundary conditions, like an imported part.

### Documentation (architecture)

- **Architecture at the top of the README.** A diagram of the whole system (Workbench, CLI, MCP server, Serving REST API and Python SDK, the Agent Harness and its ledger, the capability registry and the engine packages) and a second one of a typical job from geometry to an exported FMU, in light and dark versions that follow the reader's GitHub theme. Interactive, self-contained HTML versions link every box to the source lines it was traced from (`docs/assets/architecture/`), and the same diagrams open `docs/architecture.md`.

### Added (red team for 3D surrogates)

- **Try to break a trained 3D parametric surrogate.** New capability `surrogate.red_team_3d` (module `piginot.training.parametric_3d_red_team`, CLI `formamech cad parametric-3d red-team`) screens the bundle's envelope with the surrogate alone (Sobol points and, up to four parameters, the corners; the out-of-distribution check refuses what it does not know), then spends a fixed budget of exact FEM solves where disagreement is most likely: the design farthest from the training set, a spread over the envelope, then a small Gaussian-process search on the log error, and local refinement around near misses. Designs proposed by a person or an agent are checked first, and proposals outside the envelope are recorded, not solved. A design where the surrogate misses exact FEM beyond tolerance (displacement field, peak von Mises stress, maximum displacement; 25% each by default) is a counterexample with a SHA-256 receipt; it fences a box around itself (±10% of each range), and later probes go elsewhere. Same seed, same report hash. The report is written as `red_team.json` beside the bundle and bound to it by hash; `surrogate.inspect_bundle` reads it, and the reference solves use the project's reference solver. Searching the same bundle again keeps every earlier counterexample and fence and spends its budget outside them, so only retraining lifts a fence. The verdict is `NONE_FOUND` only when every budgeted solve was compared; a failed reference solve (`REFERENCE_FAILED`) or a solve with no finite error (`NOT_COMPARED`) makes the search `INCOMPLETE`, never passing. Designs found while refining near misses are solved only within the DOF count already checked.
- **The claim follows the fences.** Inside a fence a prediction reads `NOT_VERIFIED` whatever the qualification earned: `surrogate.predict_parametric_3d` returns `earned_claim_level` and `red_team_fence`, and an exported 3D FMU embeds `red_team.json`, checks its digest when it loads, and reports `NOT_VERIFIED` with the counterexample's id inside a fence. A search that finds nothing never raises a claim. Because removing or breaking the file could otherwise raise the claim back, it is read fail closed: it carries the hash of its own report, each counterexample the hash of its body and each fence the hash of its counterexample; a file that fails any check (`RED_TEAM_REPORT_INVALID`) makes every prediction of the bundle `NOT_VERIFIED`, refuses another search and refuses the FMU export until it is restored or removed on purpose. This catches corruption and hand edits; it is not a signature.
- **Retrain on the counterexamples.** `surrogate.train_parametric_3d` takes `extra_designs` (up to 16, checked against the envelope before any budget is spent) and records them in the bundle manifest (`extra_designs`, only when there are any), and the red team returns `retrain_designs` to pass to it. The harness suggests qualify and red team after training, and retrain after a red team.
- **Workbench.** The Surrogate page has a **Red team** card under the explorer: the cost before the run, the worst error of each FEM probe against its tolerance, the counterexamples with their receipts and a **Show** button that loads the design into the explorer in Exact mode, the fences, and **Retrain with the counterexamples** (the worst 16 when there are more, plus the designs the bundle was already given, the same number of sampled designs, never the session's active material, into a new folder that never overwrites a bundle). A `red_team.json` that cannot be read is shown as such, never as "not searched". The explorer and the prediction result warn inside a fence. Deliver shows the same card read-only next to the FMU export, and the release readiness list on Certify and Deliver has an optional red-team item.
- **Claude as the red teamer.** The MCP prompt `red-team-surrogate` walks an agent through reading the envelope, proposing suspect designs, searching, reporting and retraining. `examples/claude_red_team` runs it with Claude (Anthropic Python SDK, Messages API) through `formamech mcp serve` over stdio; the key comes from the environment, the server enforces the FEM budget, and the script asks before every retrain.
- Scope: numerical disagreement with discrete FEM on the surrogate's own mesh; fences are declared neighbourhoods, not proven failure regions; finding no counterexample in a few solves is not evidence that none exist; not experimental validation. See [Advanced workflows](docs/advanced-workflows.md).

### Added (loads from sensors, and a brief from words)

- **Sensor twin for instrumented parts.** New capability `identify.reconstruct_from_sensors_3d` reads strain gauges, DIC points or an optical fibre (CSV, or a `formamech.observation-v1` JSON) and finds the loads that explain them, with the full stress field and its spread. Every candidate explanation (support set, one or two loaded faces, a force of any direction or a pressure on each) is fitted to exact linear FEM responses of the part (one factorization, one back-substitution per unit load) with a broad prior, the stated noise and a 2% allowance for the error of the model itself, then scored on readings it did not see (five folds). Explanations the readings cannot pin down are no answer; among those that predict as well as the best, the simplest wins. The verdict is `IDENTIFIED`, `AMBIGUOUS` (with the peak stress of each explanation) or `REFUSED` with the reason: too few readings, a load the sensors cannot see, another explanation that fits as well, a misfit beyond the noise (the worst sensors are named) or a result past the allowable stress or small strain. Loads, peak stress and safety factor come with 90% bands; a field file adds the stress spread and how much the data fix it at each node. Only an identified result becomes the workspace's latest field, and it comes with a proposed design brief, so the certified check can run on the loads the part really saw. Clamped faces and candidate load faces default to the design brief.
- **`identify.simulate_sensor_readings_3d`** places gauges or displacement sensors on the free faces (away from edges, loaded faces and the clamp), each along the direction the briefed load strains it most, and writes noisy readings marked as simulated, so a layout can be tried before anything is bonded.
- **A brief from words.** New capability `cad.propose_brief_from_text` reads a load case such as "S355 bracket, bolted at the left end, 2 kN down at the free end, safety factor 2" against the part's faces into the arguments of `cad.set_design_brief_3d`, with the words behind every value, the assumptions and the questions; status `COMPLETE`, `NEEDS_CONFIRMATION` or `INSUFFICIENT`. Every number with a unit is used or listed as unused. Nothing is applied by reading. A short edit keeps the supports, loads and material it does not mention.
- **Workbench.** Validate has a tab **Sensor readings of a part** (upload readings or simulate them, reconstruct, see the verdict, the bands, each sensor and the fields in 3D, and use the loads as the brief). The brief editor on Geometry has **Describe the load case in words**, which underlines the words that became each value and saves the brief only when asked. MCP clients get the prompts `sensors-to-certified-field` and `statement-to-brief`.
- New package `piginot.identify`: the observation and identification-report contracts, sensor file readers (`piginot.identify.sensors`), the linear response library and sensor operator (`piginot.identify.response`), the sensor twin (`piginot.identify.sensor_twin`) and the statement reader (`piginot.identify.statement`). A 40-statement test set lives in `tests/identify/data/statements_v0.json`.
- **Pins and rollers.** A face of the design brief can be `supported`: it holds only the directions in `fixed` (for example `["y", "z"]`) and lets the part slide along the others. The brief editor has *Support it* with a tick box per direction (it starts with the direction the face looks along), the face shows teal, and the solver gets a Dirichlet condition on those directions only. The sensor twin takes the same supports (`supported_faces: ["face-0051:yz"]`, and `tag:yz` entries in `alternative_supports`) and refuses supports that leave the part free to move as a rigid body. Briefs without supported faces keep their hash. Candidate ranking refuses a brief with a supported face rather than clamp it on the other parts.
- **Calibration from a test under known loads.** New capability `identify.calibrate_sensor_twin_3d` compares readings taken under known loads (a proof-load or lab test with load cells; the brief's loads times `load_scale` by default, or loads and supports per test) with the model and measures one response scale and the model error left after it, overall and per sensor, by maximum likelihood with the sensor noise taken off. Where the test put the loads on one after another, it also learns how each load reaches each sensor (a factor per load and sensor, with its spread), and it sizes how much the whole response may change from one test to the next: measured when two or more tests share the supports (`test` per case), assumed as large as the model error otherwise, and said so. The sensor twin of that part then uses all of it instead of the assumed 2% (`use_calibration`, on by default): readings follow the learned response where every load of an explanation was learned, the bands carry what the test left open and the test-to-test change, and its report and the Workbench say what was measured and what was assumed. Validate → *Sensor readings of a part* can calibrate from one uploaded test.
- **"Up to" loads on faces the answer leaves out.** The sensor twin lists every candidate face its answer leaves unloaded with the most load the readings still allow there (90%), so a small load next to a large one is not reported as a hard zero.
- **A stricter "identified".** The simplest explanation is only `IDENTIFIED` when no other explanation that fits the readings, and is not rejected or cannot be checked with this few readings, moves a load or the peak stress by more than its band; otherwise the verdict is `AMBIGUOUS` and the report lists it under `plausible_alternatives`. The twin also refuses fewer than three readings from two sensors instead of failing.
- **Checked on a real structure: the SUM4Re beam** (`scripts/studies_3d/sum4re_sensor_twin_check.py`, CC-BY-4.0 data). Calibrated on test 1, blind on tests 2 and 3 (60 moments), load cells as the truth. With the supports and jacks in use stated, 45 moments are identified (1 with the wrong jacks), the jack loads are within 0.78 kN RMS of jacks pushing up to about 10 kN, and the 90% bands hold the true jack load 64 times in 72 (89%); before the learned influence and the test-to-test spread the same moments gave 30 identified, 0.93 kN and 26 in 44. Every number comes from test 1, but the method was designed while looking at tests 2 and 3, so this is not a clean blind result; with the method frozen, calibrating on test 2 or on test 3 instead gives bands that hold the truth 31 in 35 and 57 in 57 (the latter wide, with a 35% model error). With only the candidate jacks and supports given, 9 are identified with the right jacks (one with the wrong prop state, its load right) and the rest are ambiguous or refused. Before these changes the twin could only clamp faces and refused every moment of this beam; with pins alone it gave 13 confident wrong answers out of 180.
- Scope: numerical inference under a linear-elastic model, checked on synthetic twins, on one real beam and on statements written by the developers; `experimental_validation` stays false. See [Loads from sensors, and a brief from words](docs/identify-from-sensors-and-words.md).

### Changed (wording of claims)

- **No result is reported as passing a draft standard.** SAE ARP6983 / EUROCAE ED-324 is unpublished (EUROCAE WG-114 lists ED-324 as "Draft", target 31 Dec 2026). The README, docs, `CITATION.cff` and the Workbench showcase panel now report the coverage number of the conservative one-sided conformal bound instead of "draft ARP6983/ED-324 PASS / aligned". Stored schema keys (`as6983_*`, `arp6983_ed324_*`) and study summaries are unchanged, so existing receipts and hashes still verify.
- **The EU AI Act Annex IV export is called a documentation template.** The exported `eu_ai_act_annex_iv.md` gains a status line saying it is not a conformity assessment, certification or authority sign-off. Function and file names are unchanged.
- **Track IDs replace future version numbers.** Tables and headings that said `v0.5`, `v0.6` and `v0.7` (inside a 0.4.0 release) now say `V5`, `V6` and `V7`, matching the module IDs (`V5-1`, `V6-R1`, `V7-R6`). The README explains that track IDs are not package versions.
- **Algorithm provenance.** `THIRD_PARTY_LICENSES.md` states which published ideas `Surface3DEnergyOperator` adopts (Transolver, Transolver++, LinearNO, AB-UPT anchor tokens, LRQ-Solver) and records a code-similarity check against six public reference repositories and their licences: no shared code lines or comments, at most 1.4 % generic token overlap.
- `tests/security/test_standards_terminology.py` fails when a draft standard appears next to "PASS", "aligned", "compliant" or "certified", when the Annex IV export is called a compliance export or certification, or when the README labels a track with a future version.

### Added (cyclic self-heating and energy audit)

- **Cyclic self-heating of a viscoelastic part.** New capability `multiphysics.solve_cyclic_self_heating_3d` (module `piginot.fem.self_heating_3d`) drives a finite-strain generalized-Maxwell part through a cyclic displacement, releases each step's dissipation as heat at the Gauss points, solves transient conduction with convection, and hands the temperature back to the law. It reports the hysteresis loop, dissipation per cycle and per relaxation level, the temperature field, the adiabatic rise per cycle and the entropy production. The budget is charged one solve per load cycle. The Analysis page shows it as **Cyclic self-heating**, with the loop, the temperature history, the energy per cycle and both energy verdicts, and the temperature rise as a field on the part.
- **Energy-balance audit for stateful laws** (`piginot.stateful.energy_audit`, exported from `piginot.stateful`). An `EnergyLedger` records external work (trapezoid and implicit end-point), stored free energy and dissipation per step, and checks the second law, the closure of `W - dPsi - D` (first order in the step, flagged when the step is too coarse) and the non-negative net work of a closed cycle from the virgin state. It carries per-cycle sums and the dissipation of each internal-variable level. `audit_material_path` audits any `ConstitutiveModel` at one material point; `EnergyLedgerBuilder` takes any driver.
- **Temperature-dependent relaxation.** `GeneralizedMaxwellConfig` takes `activation_temperature_k` and `reference_temperature_k` (Arrhenius shift of every relaxation time). The default of zero leaves the law, its tangent and its configuration hash unchanged. `MaterialUpdate` gained the optional `dissipation_by_level`, filled by the Maxwell law for each branch.
- `solve_incremental_fem_3d_trajectory` takes `temperature_provider`, `step_observer` and `record_energy`. Without them the run, its document and its hashes are unchanged.
- The thermal side of the self-heating solver uses a lumped heat capacity and element-wise heat distribution, so the temperature stays within its bounds on coarse `TET4` and `TET10` meshes where the consistent matrix undershoots the ambient temperature.
- Scope: dissipation is the only heat source (no thermoelastic coupling, no thermal expansion); the coupling is lagged by one step; only the Maxwell law depends on temperature; cycles are resolved one by one (12 per call). Numerical verification only. See [Cyclic self-heating](docs/self-heating.md).

### Fixed

- **UMAT export in CalculiX: stress rotated twice.** A one-element test in CalculiX 2.23 gave the right stress without rotation and the wrong stress with a 30-degree rotation (`Sxx` and `Syy` swapped), although the run converged. CalculiX's nonlinear Abaqus adapter (`ABAQUSNL`) hands the routine the corotational Cauchy stress and rotates it back itself, while the export returned the spatial Cauchy stress (the Abaqus convention), so the rotation was applied twice. `export.umat` now has a `target`: `abaqus` (default, the file is unchanged byte for byte) and `calculix`, which returns `RᵀσR` and the tangent rotated the same way, with `R` from `DFGRD1`. The check of the `calculix` target also asks that the corotational stress does not change when the body is rotated. Run in CalculiX 2.21 built from source (C3D8 and C3D10, rotations of 0 to 90 degrees, and a rotated equilibrium run), see `scripts/verify_umat_calculix.py`; not yet run in 2.23 or in Abaqus. The documentation no longer says that one file serves both solvers.
- **Re-running a static stress solve no longer fails on a stiff part.** From the second run on, `fem.solve_3d_solid` warm-starts from the previous result, and that warm-started (SNAP) solve was held to `SnapSolverConfig`'s fixed `1e-9` residual instead of the request's own tolerance, which is scaled with the modulus (`2.1e-7` for steel). A steel part converged on the first run and then stopped with "did not converge" at a residual near `2e-9` on every later run. `TorchFemBackend3D.solve` now always applies the request's `solver_tolerance` to a SNAP config, so the same inputs converge every time, and the warm-started runs are faster than the first. A modulus given in the call (`youngs_modulus_mpa`) scales the tolerance the same way a brief material does.
- **A solve that did not converge saves no fields.** `fem.solve_3d_solid` and `certify.check_part_3d` used to write the zero placeholder arrays of a failed solve to `latest_fem_3d.npz`, where the results viewer, export and the next warm start read them as a result. Now nothing is written (`fields_npz` is `null`) and the last converged result stays in place with its own timestamp. A warm cache of all zeros left by an older failed run is ignored, and a warm-started solve that fails is repeated cold before it is reported, so a stale cache can make a solve faster but never decide whether it converges.
- **Legacy Streamlit job history:** the recorded-job picker keeps the job you chose when a background job finishes and its label changes. A rebuilt picker that briefly reports no choice no longer sends you back to the newest job. The two browser tests that watch job polling now wait for the page to finish its run before they look at it, which removes a flake on slow runners.

### Added (design brief and certified part check)

- **State a real engineering problem on your own 3D part.** The Geometry page shows the part with every face coloured by its role; click a face (or use the table) to clamp it or load it with a force in N or a pressure in MPa, pick a material preset or enter the numbers, set the allowable von Mises stress and the safety factor to reach, and save the brief. Yellow arrows show the direction of each load. New capabilities `cad.list_faces_3d` and `cad.set_design_brief_3d` write `design_brief_3d.json` and set the workspace face assignments, so `fem.solve_3d_solid` solves the same problem (with the brief's material when the call names none; the ledger records it as a resolved argument). A brief naming an unknown face is refused, and a brief written for another geometry, or whose faces were changed elsewhere, is reported as stale or out of date instead of being applied.
- **`certify.check_part_3d` and the Certify page card "Check your part".** Tier 0 admissibility before any solve, an exact nonlinear solve, the Tier 1.25 Prager-Synge certificate, and two held-out solves (load +10%, load direction turned 10 degrees) give PASS, NEAR_MISS, FAIL or REFUSED with the safety factor of each solve, the hotspot face and, when the part does not pass, the free faces whose movement changes the peak stress most, ranked, one extra solve each, skipped rather than faked when the budget is out. The report (`part_check.json`), a credibility passport that `governance.verify_credibility_passport` verifies as it is, and the stress field (also as `latest_fem_3d.npz`, so export and the surrogate capabilities use it without another solve) are written beside the workspace. The receipt is deterministic: the same part under the same brief gets the same receipt, recomputable with `part_check_receipt`. The Home page recommends checking a part once it has a brief; the Analysis page says which supports and loads it solves. The scope statement says what the verdict does not: the energy certificate does not bound the peak stress, and the claim stays experimentally `UNVALIDATED`. See [Design brief and certified part check](docs/design-brief-and-part-check.md).
- The project scan lists `briefs` and `part_checks`. `Workbench3DWorkspace.boundary_conditions()` is the one place the persisted face assignments become solver boundary conditions, and face groups of new previews carry `kind` and `normal_mm`. `fem.solve_3d_solid` scales the Newton residual tolerance with the modulus when it uses a brief material (a 210 GPa steel stalled just above `1e-9` at the default).
- The material law of the MCP oracle `verify_cad_physics` and of the part check is defined once (`neo_hookean_material_spec`).

### Added (candidate ranking against the design brief)

- **Compare candidate parts against one brief and rank them.** `design.rank_candidates_3d` checks the current part, variants drawn from the three built-in parametric families and STEP files of the project against the design brief, each by the same certified check as `certify.check_part_3d`, and ranks PASS before NEAR_MISS before FAIL, then by `lightest` (default), `safety_factor` or `sf_per_volume`. A row reports the safety factor, the lowest held-out safety factor, the peak stress, the mass, the safety factor per cm3, the face count, the share of planar, cylindrical and conical faces, and the receipt of its own check. The Design page has a table for it ("Compare candidates against your brief") with the cost shown before the run, the reason behind every row, a CSV download and earlier rankings from the project.
- **Faces are matched by position, never guessed.** The brief becomes selectors, the side of the bounding box each briefed face lies on. A force keeps its total whatever the loaded area; a pressure follows each face's outward normal. A candidate with no face on a needed side is `UNMATCHED` and not solved, and a brief with a face on a cylinder or a slanted face (or a side only partly covered) is refused before any solve, naming the face.
- **It reports what the run found and what it cost.** The summary gives the passing parts and the exact solves per passing part, the number a cheaper screening step has to beat. The run ends gracefully, with the rest listed as `SKIPPED`, when the solve budget or the per-call time limit is reached; a budget that cannot pay for the first candidate refuses the call. `ranking.json` carries a deterministic receipt (`ranking_receipt`), and warnings say when the held-out loads were not run, when peaks sit on a clamped or loaded face, and that safety factors compare only at the same mesh size.
- **`design.adopt_candidate_3d` takes a ranked candidate into its own workspace with the brief applied** (button "Use this part"), so Analysis, Certify and export work on it; `certify.check_part_3d` there reproduces the ranked safety factor. It refuses a ranking whose receipt no longer matches and a candidate that was not checked.
- The project scan lists `rankings`. The variants a ranking writes under `candidates_3d/steps/` are not listed as project geometry and never make results look stale. `face_outward_normals(mesh)` is the one mesh-level helper for outward face normals. MCP agents reach both capabilities through `invoke_capability`.

### Added (reference solver)

- **Choose the solver a claim is stated against.** The Validate page has a Reference solver card: the built-in FEM (the default) or CalculiX when `ccx` is installed. Solvers that cannot be used are listed with the reason instead of being hidden (not installed, with what to do; or no adapter that could be trusted yet). New capabilities `validate.list_reference_solvers` and `validate.select_reference_solver`, a read-only `GET /api/v1/reference-solvers`, `--reference-solver` on `formamech cad parametric-3d qualify` and `predict`, and the solvers in `formamech doctor` and the Preflight report. `surrogate.qualify_parametric_3d` and exact `surrogate.predict_parametric_3d` take `reference_solver`, defaulting to the project's choice. The executable always comes from the machine (`PATH` or `FORMAMECH_CCX`), never from a request.
- The qualification report, the exact-prediction report and its trust receipt record the solver, its version, whether it is independent of the solver that shaped the surrogate, and that it was not warm-started. The Surrogate page shows "Checked against CalculiX 2.21" beside the claim, and the ledger records the resolved solver of each call (`resolved_arguments`), shown on Certify's audit trail. Reports written before this say they predate it.
- `FemResult3D.reference_solver` (optional, absent for the in-house solvers, so their result hashes do not change) and the `Solver3D` protocol the 3D engine drives.

### Fixed (reference solver)

- **The CalculiX oracle rejected every nonlinear run on the real program.** It treated the words `no convergence` and `divergence` in `ccx` output as failure, but `ccx` prints `no convergence` after every Newton iteration that is not the last and `divergence; the increment size is decreased` when it cuts back and carries on, so any run that needed more than one iteration was reported as failed. It was only ever tested against a stand-in that never prints them. A failure is now an `*ERROR` line (or a non-zero exit), and whether the step reached its end is read from the `.sta` file. Against `ccx` 2.21 the displacement agrees with the built-in solver to about 1.3 % on a neo-Hookean brick.
- The CalculiX result now carries the work of the surface loads (it was always 0, so a compliance read from it was wrong) and the real Newton iteration count from the status file.
- An exact solve by a solver that reports no Gauss-point stress no longer fills the stress hotspot with the surrogate's own value, which would have shown a perfect, false, 0 % stress error in a qualification.

### Added (Workbench v2, in progress)

- **React Workbench foundation** (`frontend/workbench`, served by the new `formamech workbench` command, optional `[workbench]` extra): Linear-based design tokens (dark default, light variant), UI kit, project-centred navigation, command palette (Ctrl/Cmd+K), jobs, preflight page, and a schema-driven form for every harness capability with cost chips and the epistemic scope on each result.
- **Workbench API** (`src/piginot/workbench_api`, FastAPI): capability catalogue and invocation over the same harness as the CLI and MCP server, serial background jobs with live log streaming and cancel, project scan that opens existing 2D/3D workspaces without migration, size-capped uploads, confined artifact downloads, ledger read and verify, and a dependency preflight. Loopback binding, per-session token, Host-header allow-list.
- `tests/workbench_api/test_pages_coverage.py` fails when a registered capability has no Workbench page.
- **Geometry page:** sample gallery (block, L bracket, mounting lug, 2D bracket), STEP/STP upload, and a lazy-loaded three.js viewer reading the mesh preview. Generation runs as a background job so the page never blocks.
- **Analysis page:** pick the physics (structural or multiphysics, with plain names), run it as a job, and see the nodal fields (von Mises, displacement) on the part with a colour legend, wireframe and exaggerated deformation. Results older than the geometry are flagged as stale.
- **Revision reuse gate:** live log-log cost curves (solve with FEM, retrain, LoRA adapt) over expected queries, break-even points, and timings pre-filled from this project's own ledger (marked measured or default). "Record this decision" invokes `governance.decide_reuse`, so the chart and the ledger entry come from the same function.
- Jobs refresh every dependent view on completion; the top bar shows running jobs, stale results and the suggested next step. New API routes: `GET /api/v1/project/measurements`, `GET /api/v1/project/fields`, `POST /api/v1/reuse/curves`.
- **Material page:** shows the active material and its admission state, and runs `identify.amortized_material` from a form. The result shows the admissibility checks (stress-free, frame-indifferent, finite), the uniaxial stress-stretch curve and the UNVALIDATED claim level, with the epistemic note.
- **Surrogate page:** a parametric explorer for trained bundles. Sliders are built from the bundle's own parameter ranges, with Fast, Certified and Exact modes and a trust banner that matches the serving path (surrogate only, checked against FEM, exact, or refused with a distance-to-training gauge). Training runs as a job from the same page. The session's FEM and epoch budgets are visible.
- **Design page:** pick a goal (lighten a part, reshape a part, create an exact CAD part), run it as a job, and see the outcome. Topology results are drawn in 3D with density colours and a convergence curve and say plainly when the FEM certificate was refused (for example "drops loaded boundary DOFs") with what to change; shape results toggle between the initial and optimised shape with a no-inverted-elements check; synthesized STEP parts can be downloaded or meshed straight into the Analysis page. Earlier designs in the project can be reopened.
- **Certify page:** a release-readiness checklist built from the project itself (part, current analysis, audit trail, engineer sign-off), a browsable audit ledger with a live hash-chain check and filters, and a sign-off form. The sign-off is bound to the SHA-256 of the chosen file (computed by the server, never typed), and an approval requires the reviewer's independent hand calculation, exactly as `governance.record_hitl_signoff` demands. Trust receipts on predictions can be verified or downloaded in one click; an edited receipt fails with the reason.
- **Deliver page:** the same readiness check before hand-off, ParaView (.vtu) and glTF (.glb) export of the 3D result with downloads, and FMU export of a trained surrogate (see the verification entry below).
- New API routes: `GET /api/v1/project/sha256`; `GET /api/v1/ledger` gained `tail=true` for the newest entries.
- **Path fields everywhere:** every `*_path` field in a capability form now suggests files already in the project and offers an upload (new `GET /api/v1/project/files`; `.safetensors` uploads are accepted; pickle-based `.pt` and `.pth` files are not).
- **Verified 3D surrogates and FMU export.** The 3D parametric bundle format (`formamech.parametric-3d-bundle-v1`) already existed, hash-verified and with an out-of-range guard; what was missing was a way to earn and carry a claim for it. New harness capability `surrogate.qualify_parametric_3d` (one exact FEM solve per unseen design, plus refusal probes; also `formamech cad parametric-3d qualify`) writes `qualification.json` beside the bundle, bound to it by content hash, so a bundle that still says `NOT_VERIFIED` at training time can show the claim it earned. `surrogate.inspect_bundle` and `export.fmu` (and `formamech export fmu`, with `--require-qualified`) now accept 3D bundle directories. The new `piginot.export.fmu_export_3d` writes an FMI 3.0 Co-Simulation FMU that embeds the bundle and its qualification, takes the design parameters as bounded inputs, and refuses designs outside the training envelope. Its scope stays numerical agreement with the discrete FEM model, never experimental validation, and it runs through Python with FormaMech installed rather than as a native binary. The qualification report now records the error limit it was judged against, and a holdout that could not be evaluated no longer makes the report impossible to hash.
- **Mesh-size check for 3D surrogates.** A trained 3D surrogate was only ever compared with FEM on one mesh, its own. New harness capability `surrogate.check_discretization_3d` (also `formamech cad parametric-3d discretization`) remeshes held-out designs from CAD at several mesh sizes (independent remeshes, not nested), runs exact TET10 FEM and the surrogate on each, and compares them at shared probe points. It reports the surrogate's error against FEM on the same mesh, how far the surrogate moves between meshes, how far the FEM itself moves (so a surrogate problem can be told from an unconverged reference), and any refusals, with a verdict (`MESH_STABLE`, `MESH_SENSITIVE`, `REFERENCE_NOT_CONVERGED`, `INCOMPLETE`) against limits the caller declares. The result is `discretization_check.json` beside the bundle, bound to it by content hash like `qualification.json`; `surrogate.inspect_bundle` reports it, the FMU manifest and archive carry it when present (and are unchanged when not), and the Workbench Surrogate page shows a per-mesh-size table with a form to run it (read-only on the Deliver page). The reference solves use the project's chosen reference solver (`reference_solver` argument, `--reference-solver`, or `validate.select_reference_solver`), the same choice qualification takes, and the report names the solver it was measured against. Solves and DOFs are charged to the harness budget before the first solve. It never changes the claim level and is agreement across the tested mesh sizes only: not a continuum error bound and not experimental validation. `predict_parametric_3d` gained an optional `instance` argument so a prebuilt remesh can be evaluated.
- **FormaBench: optional axis 7, discretization robustness.** `DiscretizationEvidence` (from your own predictions on several meshes via `from_arrays`, or from a `discretization_check.json` via `from_discretization_report`) is reported beside the six trust axes. It is informational: not counted in `axes_passed`/`axes_total`, no effect on ranking, and a leaderboard without it hashes exactly as before.
- **Workbench: verification and FMU.** The Surrogate page shows what a trained surrogate has earned (mean error against its limit, out-of-range refusals, the scope) and runs the qualification as a background job with a chosen number of unseen designs; predictions show the earned claim. The Deliver page exports a trained surrogate as an FMU and shows the claim it carries.
- **Robotics page (first slice).** The contact safety filter runs from a form on two built-in scenarios and draws the filtered run against the same run with the filter off, with the safe limit marked, the applied against the nominal command, and the first-step decision with its receipt. `control.filter_rollout_cbf` gained `compare_unfiltered` (with `simulate_steps`) to return that unfiltered run. Four cards open the soft-robot physics (tendon arm, pneumatic actuator, tactile contact, rate-dependent response) on the Analysis page through `?physics=`. The page says plainly that the controllers (MPC, shape control, tactile slip estimation) are not available from the Workbench yet.
- **Forms:** an optional list with a minimum length (the tendon arm's four tensions, the viscoelastic load history, fleet tasks, material hidden dimensions, scaling node counts) is no longer pre-filled with blank rows that could never validate, which had made those capabilities impossible to submit from a form. Required lists are still pre-filled.
- **Analysis:** a solver that stops without a solution (`converged: false`, which still completes as a job) now says so, a converged one shows its headline numbers, and the pneumatic actuator starts from a pressure and load-step count that converge (at its schema defaults it does not).
- **Validate page.** Four starting points in plain words: physical tests of a part (ground the simulation with calibration tests and judge it on held-back ones, with the error removed, the acceptance limit marked and the uncertainty budget; plus a ranked plan for the next tests), material coupon tests (calibrated parameters with standard errors, and a linear stand-in modulus that opens a 3D analysis already filled in), a surrogate built elsewhere (conformal coverage on a held-back set, checks, and the experimental tier shown as not validated), and an archive of CAE results (what was kept or set aside and why, with the leak-free split). Each tool can load a synthetic example file that shows the layout (`GET /api/v1/examples/{kind}`), clearly labelled as not measured data. Passing is worded as agreement with the tests you held back, within their uncertainty, never as a general claim.
- **Robot controllers from the Workbench.** Three controllers that existed only as library code are now harness capabilities (and so also available from the CLI and MCP server), with a Controllers section on the Robotics page. `control.mpc_track` runs a condensed QP-MPC on the built-in contact scenarios with the rollout safety filter between the controller and the plant, and by default also returns the same run without the filter. The page shows that a controller aiming past the wall goes through it unfiltered and is held at it filtered, with the solve time against the control period. The controller linearises the scenario's own step function with a secant over the control range, because a small step sees no effect of the command inside the stick zone of static friction and the planner never breaks away. `control.steer_tendon_arm_clik` steers the Cosserat tendon arm of `fem.solve_tendon_continuum_3d` to a target tip (or the tip of a reachable pose) with optional sphere obstacle and conformal barrier filter, drawn as before and after views with tip error and tension curves; it reports a target it cannot reach as not reached. `control.tactile_slip_sweep` shears the tactile pad of `fem.solve_sdf_contact_3d` in steps with the contact FEM, reports the shear at which the first taxel reaches the Coulomb limit and a per-taxel map, and spends one solve per step from the budget. Each run can be downloaded as CSV.
- **Simulator hand-off.** `robotics.import_wrench_trace` (CSV or JSON contact log from MuJoCo, Newton, Genesis or ROS 2: peaks, duration, file hash, thinned force and torque curves), `export.mujoco_compliance` (MJCF fragment plus hashed manifest) and `export.ros2_safety_node` (topic and fail-closed interface contract) were library code with no entry point. They are now capabilities, on the Robotics and Deliver pages. File names are restricted to letters, digits, underscore and hyphen. The example route is now `GET /api/v1/examples/{kind}` and also serves a synthetic wrench log.
- **`formamech ui` opens the Workbench.** The classic Streamlit interface moved behind `formamech ui --legacy` (same options as before, default port 8501) and stays for one release, because the 2D study flow (planar STEP/DXF import, boundary picker, compile, qualify, Trust Inspector) and the Showcase & Credibility Explorer have not moved to the Workbench yet. `--bundle` applies to `--legacy` only. `docker/Dockerfile.ui` runs the classic interface. `docs/workbench.md` describes the Workbench first and keeps the classic interface as a section.
- **Workbench polish.** A new project opens with a two-step guided start (add a sample block, then run a stress analysis) whose progress is read from the project itself. Tabs are keyboard-operable (arrow keys, Home and End, one tab stop, panels labelled by their tab), there is a skip-to-content link, each page sets the document title and moves focus to the content on navigation, and animations respect the reduced-motion setting. On narrow screens the navigation becomes one scrollable strip and tables scroll instead of overflowing. The light and dark themes were checked with axe-core on every page and on the Robotics results (WCAG 2 A and AA, best practice): hovered primary buttons, danger and warning text, success badges and the navigation counts were darkened or lightened to reach 4.5:1, and empty-state and card headings follow the page heading order.
- **Validate: results from the example file say so.** A run on a synthetic example file now shows a notice above its result ("not from measurements; whatever tier it shows describes those invented numbers"), so a passing example can never be read as evidence about a real part. The README gained a Workbench section with screenshots, and its install table lists the `[workbench]` extra next to `[ui]`.
- **Fixed:** a background job that finished between two polls of the job list (a short one, such as the sample block) did not refresh the project, so Home and the guided start still showed the old state until a reload. Finished jobs now refresh every derived view as soon as their card sees them finish.
- `formamech workbench` and `formamech ui` now name every missing dependency (the harness needs numpy and torch as well as fastapi and uvicorn) and point at `pip install 'formamech[verify,workbench]'`, instead of stopping on an import error.
- Reuse-gate timings only count fast predictions as inference, so certified and exact runs (which include a FEM solve) no longer skew it.

### Added (Run #4)

- **UMAT export of a neural material.** New harness capability `export.umat` (and `piginot.export.export_pann_umat`) writes a finite-strain hyperelastic neural material (`PolyconvexNeuralMaterial`, both invariant bases, any width and depth) as a free-form Fortran 90 user material for Abaqus 3D solid elements (CalculiX has its own target, see Fixed above), with an input-deck snippet and a JSON report. The weights are embedded as `DATA` statements, and one exact forward-mode pass gives the energy gradient and Hessian in `(I1, I2, J)`, so the Cauchy stress and the Abaqus Jacobian (Jaumann rate of the Kirchhoff stress over `J`, engineering shear columns) are analytic. `J <= 0` and non-finite results request a cutback through `PNEWDT`. When a Fortran compiler is installed the export compiles the file and compares it with the PyTorch material at random finite deformations (stress to `1e-9`, tangent to `1e-6`, both relative; measured about `1e-15` and `2e-10`), and a failed check raises an error. The Deliver page has a "Hand a material to your solver" card and the Material page points to it. CI installs gfortran on Linux so the check runs there. Not run inside Abaqus or CalculiX: the check is a material-point comparison, not an experimental validation. Hyperelastic and stateless only; the stateful viscoelastic neural material has no solver export yet. See `docs/umat-export.md`.

### Added (Run #3)

- **OpenUSD export.** New harness capability `export.usd_3d` (and `piginot.export.export_deformed_usd`) writes the solved 3D result as an ASCII `.usda` layer with the undeformed and deformed shape as two time samples, stress colours as `displayColor`, von Mises and displacement as primvars, and the provenance (FormaMech version, mesh and results hashes, scope statement) in the layer metadata. Written in pure Python, so it needs no USD install; the tests open the layer with `usd-core` when it is present. Units follow the study (`metersPerUnit`) and the up axis is Z. The Deliver page offers it next to ParaView and glTF. Not checked with `usdchecker`, and it carries no materials, only a colour per vertex. Scope: numerical output of the discrete FEM model, not an experimental validation.
- **Newton co-simulation card.** New harness capability `robotics.rollout_newton` presses a sphere into a clamped tetrahedral lattice and compares the one-way case (the tool ignores the object) with the two-way case (the object pushes back) over several push depths at once, with the built-in spring-damper stand-in or with the Newton plugin as the object model. The Robotics page has a "Co-simulate (Newton)" tab with the tool height, the tool shortfall, and the peak reaction force against push depth, with CSV download. `run_batched_newton_rollout(record_traces=True)` returns the curves without changing the receipt. The scene is a built-in test lattice, not the user's part. Limits that were measured, not assumed: on a CPU Newton runs about five environment-steps a second, so the capability caps Newton at batch 16, 120 steps and 240 batch-steps per call; and the Newton object model went unstable when the deepest push reached the node spacing, so `build_push_scenario` refuses that and a run whose objects diverge carries a warning. Asking for `backend: "newton"` without the optional packages returns `BACKEND_UNAVAILABLE` with the install line. The run goes through the job queue in the Workbench.
- **Newton co-simulation with your own part.** `robotics.rollout_newton` takes `scene: "project_part"`: the sphere presses the 3D mesh in the project (`study_3d` or the last meshed study), clamped at its bottom `support_height_fraction` of the height (default 10 %) and pressed from above over the middle of the top surface or a chosen `contact_xy_mm`. Contact acts on the upward-facing surface nodes only (new optional `contact_nodes` on `BatchedNewtonWarpCoupler` and `run_batched_newton_rollout`; left out, behaviour is unchanged). Quadratic tetrahedra are reduced to their corner nodes, a mesh in cm or m is converted to mm, and a hexahedral mesh is refused with the way forward. The mesh does not store the material, so `youngs_modulus_mpa` is required rather than guessed; it also sets the contact stiffness (E times the surface element length) unless `object_stiffness_n_per_mm` is given. Lengths left out follow the surface element length h: sphere radius 2 h, nominal push h/4, start gap h; a push of h or more is refused. The Newton object model blew up on every real-sized part with the lattice's contact damping (0.04 N s/mm, thousands of times what a millimetre-sized node can take once per step), so the part scene defaults to half of node mass over step (`part_contact_damping_n_s_per_mm`, overridable with `contact_damping_n_s_per_mm`); with it a 3 mm-element box stayed stable to a push of 0.75 h in the runs measured (at 0.97 h the objects ended as far apart as the push itself, which the warning flags). Newton integrates explicitly, so a stiff or finely meshed part is refused before it runs, with the substep count it would need and how many environment-steps one call can take (`newton_substeps_per_step` repeats the plugin's stable-step rule and is tested against it). The instability warning now also fires when the mean difference between the one-way and two-way objects exceeds the deepest push. The result records the mesh hash, element length, contact point, clamp height, material and contact settings; the Robotics page names the part and the assumed material. Not validated against a real part; the contact is a penalty force and the Newton solid is linear tetrahedra. Still not run on a GPU.
- **GPU runtime reporting.** `describe_torch_accelerator()` tells NVIDIA CUDA from AMD ROCm (and from a CPU-only or driverless build); `formamech doctor` and the Preflight page show it. CI covers CPU only, so ROCm is reported, not verified. The GPU fingerprint of replay receipts still reads `cuda_version` and shows `unknown` on ROCm; it was left unchanged on purpose because it is part of profile hashes.

### Added (Run #2, continued)

- `AmortizedPannOperator` and `train_amortized_operator`: one forward pass from DIC frames and reactions to an admissible polyconvex material. Reachable as the `identify.amortized_material` harness capability (CLI, MCP, tool export) and as Showcase tab 7; checkpoints use `save_amortized_operator` / `load_amortized_operator` and are `.safetensors` files (tensors plus the configuration in the header; pickle-based `.pt`/`.pth` are refused, and a pickle renamed to `.safetensors` fails the header check). The identified material is written as the standard authenticated neural-material artifact, so it can go straight to material admission. Measured on the EUCLID Isihara dataset (synthetic FEM with DIC noise): blind stress error 4.9% against 27.5% for the untrained template; claims stay `UNVALIDATED`.
- `run_batched_newton_rollout(object_step_fn="newton", object_backend_options=...)` resolves backends from the `formamech.robotics.backends` entry-point group.
- `plugins/formamech-newton`: Newton soft-body `object_step_fn` backend, validated against Timoshenko beam theory (within 12%). FormaMech's TET4 reference runs stiffer than both on the same mesh.

### Added

- **Break-even revision gate:** `ReuseCosts`, `RevisionKind`, `reuse_decision()` in `src/piginot/verification/amortization.py` pick the cheapest of serve, test-time LoRA, retrain, or exact FEM for the expected remaining query count (ties go to FEM). Enforced in `ContinualQualificationLoop` (`BREAK_EVEN_NOT_MET`), `adapt_*_at_test_time(reuse=...)`, and any `TRAINING_JOB` harness capability via an optional `reuse_gate` argument. New capability `governance.decide_reuse` (MCP, CLI, OpenAI/Anthropic/Gemini tool export). Decision is recorded in receipts, the PLM dossier (`DesignPopulationPackage.reuse_decision`) and the qualification report. All additions are opt-in; legacy receipts and dossier hashes are unchanged.
- **Derivative-free rollout safety filter:** `RolloutCbfSafetyFilter` (`src/piginot/robotics/rollout_cbf.py`), a Sim2CBF-style filter that needs only forward rollouts under a backup policy and bounded disturbance samples, verifies the control it emits, and fails closed to the backup action. Returns the standard `CbfFilterResult`. Built-in `block_wall` and `stick_slip_wall` scenarios, capability `control.filter_rollout_cbf`.
- **Workbench:** "Revision Reuse Gate" and "Contact Safety Filter" tabs in the Showcase explorer (`src/piginot/ui/workbench_3d/run2_panels.py`).

## [0.4.0] - 2026-12-06

Tagged 2026-12-06; published to PyPI 2026-12-16.

FormaMech 2.0 architecture release delivering Phases 0–3 across all six layers (`L0–L5`): universal `.fmb` v2.0 proof-carrying containers, whole-field NFCP + 3D CRE, 5-primitive Sensitivity MCP Oracle + Streamable HTTP transport, standalone WebGPU Studio, SE(3)-invariant Canonical Region Graph + CANTO NURBS + Maxwell $H(\mathrm{div})$ stress head, unified `L0/L1/L2` Continuous Precision Dial + HINTS/FPNO + ADR-204 immutable continual loop, zero-FEM EUCLID + Bayesian PANN discovery, heap-free C99 / native FMI 3.0 / eFMI edge export, 1 kHz HOCBF + globally $C^2$ smooth contact, Federated FormaHub CLI, and optional Reduced-Basis IBP/CROWN plugin.

### Added

- **Phase 0 — Architectural Spine (`W0.1–W0.6`):**
  - Universal `.fmb` v2.0 container (`src/piginot/bundle/fmb_v2.py`) with ZIP/directory/OCI layouts, RFC 8785 digests, and lossless v1 readback (`src/piginot/bundle/compat.py`).
  - Unified JSON-LD `CredibilityPassport` (`src/piginot/certify/passport.py`, `formamech-verify passport`) integrating ASME V&V 10/40, EU AI Act Annex IV, and ReqIF 1.2 exports.
  - Pure-MIT/LGPL `[cad-occ]` OpenCASCADE STEP kernel seam (`src/piginot/cad/ocp_kernel.py`), modularized `src/piginot/harness/domains/`, lazy 9-plane `formamech.domains` facade, and `ShowcasePack` dual-purpose open-data runner contract.
- **Phase 1 — Wedge & Viral Proof (`W1.1–W1.4`):**
  - Whole-domain Banach sup-norm Normalized Functional Conformal Prediction (`src/piginot/bounds/nfcp.py`) and 3D Prager–Synge CRE bridge (`src/piginot/certify/hypercircle_3d_bridge.py`).
  - 5-Primitive Sensitivity MCP Oracle (`src/piginot/mcp/oracle_profile.py`, `brep_sensitivity.py`) and stateless Streamable HTTP transport (`src/piginot/mcp/http_transport.py`, `formamech mcp serve --profile oracle --transport http`).
  - WebGPU `.fmb` ONNX exporter (`src/piginot/export/webgpu_export.py`) and zero-install standalone `frontend/webgpu-studio/` SPA (`SubtleCrypto` local SHA-256 verification, ONNX Runtime Web, Three.js WebGPU/WebGL2).
- **Phase 2 — Core Technical Leap (`W2.1–W2.5`):**
  - SE(3)-invariant Canonical Region Graph (`src/piginot/cad/crg.py`, `ocp_nurbs.py`) with co-analytic face merging, stable `CanonicalFaceID` digests, and exact Cox–de Boor NURBS patches.
  - Energy-Form CANTO NURBS operator (`src/piginot/operators/canto_nurbs.py`), identically divergence-free Maxwell $H(\mathrm{div})$ stress head (`src/piginot/operators/dual_stress_head.py`), and FEM-free trainer (`src/piginot/training/canto_engine.py`).
  - Unified `L0/L1/L2` Continuous Precision Dial (`src/piginot/serving/dial.py`), symmetric two-level V-cycle HINTS/FPNO preconditioner (`src/piginot/serving/fpno_hints.py`), and ADR-204 immutable shadow continual buffer (`src/piginot/serving/shadow_buffer.py`).
  - Zero-FEM EUCLID weak-form DIC discovery (`src/piginot/validation/euclid_weak.py`), S25 symbolic distillation (`src/piginot/materials/symbolic_distill.py`), and polyconvex-preserving Bayesian PANN Laplace posterior & next-lab-test recommender (`src/piginot/materials/bayesian_pann.py`).
- **Phase 3 — Ecosystem Standard (`W3.1–W3.5`):**
  - Deterministic heap-free ISO C99 edge runtime emitter (`src/piginot/export/c99_codegen.py`), native FMI 3.0 `.fmu` exporter with Clocks/Event Mode/directional derivatives (`src/piginot/export/fmi3_native.py`), and eFMI MCU container (`src/piginot/export/efmi_export.py`).
  - Relative-degree-2 Conformal HOCBF + `BucklingRegimeGuard` (`src/piginot/robotics/hocbf.py`) and globally $C^2$-smooth separating-hyperplane contact with DLPack export (`src/piginot/fem/smooth_gap_contact.py`).
  - Federated FormaHub catalog, OCI/HF puller, and `formamech hub` CLI (`src/piginot/hub/`, `.github/workflows/formahub-verify.yml`).
  - Isolated optional MIT Reduced-Basis IBP/CROWN verifier plugin (`plugins/formamech-crown/`, ADR-205).
  - Reproducible dual-purpose open-data validation & showcase gates across Phases 0–3 (`benchmarks/phase_suites/phase_{0,1,2,3}/`).

## [0.3.0] - 2026-12-06

Consolidation, licensing compliance, deterministic certification, GPU FEM, and operational hardening release consolidating the `v0.3`–`v0.7` 3D/multiphysics/robotics/agent tracks, Tracks 2–4 real-world validation & stateful/IPC/Warp couplers, and Phase 1–2 strategic upgrades.

### Added

- **Pure-MIT License Firewall & Packaging Consolidation (`P1-A`):**
  - Isolated GPLv2+ Python `gmsh` into an explicit opt-in `[cad-gpl]` extra; added pure-permissive `[all-mit]`, `[verify-lite]`, `[trust-sign]`, and `[gpu-fem]` extras and pinned `scikit-fem>=12.0.2,<13`.
  - Added `CadKernelProtocol` (`src/piginot/cad/kernel_protocol.py`) and MIT-safe external CLI `SubprocessGmshMesher` (`src/piginot/cad/subprocess_gmsh.py`) + `formamech doctor --check-mesher`.
  - Added clean lazy top-level `import formamech` public facade (`src/formamech/api.py`), lightweight `formamech-verify` CLI (`src/formamech/verify_cli.py`), `THIRD_PARTY_LICENSES.md`, CI `license-audit.yml` GPL/AGPL gate, and PyPI OIDC Trusted Publishing + SLSA build provenance workflow (`release.yml`).
- **Multi-Granularity Case-Wise OOF Conformal UQ & Sigstore Provenance (`P1-C`):**
  - Pure-NumPy Laplacian-smoothed `CaseWiseConformalCalibrator` (`oof_casewise_v1` / `split_casewise_v1`) and `EpistemicVarianceDecomposition` (`src/piginot/bounds/multigranular.py`).
  - Adjacent DSSE provenance sidecars (`<bundle>.sigstore.json`) with optional keyless `model-signing>=1.1.1` OIDC and offline HMAC-SHA256 verification (`src/piginot/security/sigstore_provenance.py`, `formamech bundle sign`, and `--signature`/`--identity` gates on `bundle verify` & `predict`).
- **Tier 1.25 Deterministic Prager–Synge Hypercircle Certification (`P2-A`):**
  - Outward-rounded IEEE-754 ball quadrature (`BallScalar`, `BallArray`, Higham summation bounds, optional 256-bit `python-flint`) in `src/piginot/certify/ball_quadrature.py`.
  - `PragerSyngeCertifier`, `EquilibratedFluxReconstructor` (2D/3D scalar & Airy stress potential), `BoundRegime`, and `check_newton_kantorovich_contraction` in `src/piginot/certify/hypercircle.py`, integrated with `VerificationTier.HYPERCIRCLE_CERTIFIED` (bit-identical legacy v1 receipts when omitted), `--certify-hypercircle`, and [Deterministic Certification Guide](docs/deterministic-certification.md).
- **Device-Resident Pure-PyTorch GPU `TET10`/`TET4` Assembly & `torch-sla-3d` (`P2-B`):**
  - `TorchGpuGeometry3D`, `assemble_3d_hyperelastic_torch` (with multiplicative `F = F_m F_th F_ch` thermal + electrochemical swelling kinematics seam), `apply_tangent_matrix_free_3d`, and `TorchGpuFemBackend3D` (`torch-sla-3d` entry point) in `src/piginot/fem/gpu_assembly_3d.py` achieving `<= 1e-12` parity (`2.6e-15` on `TET10`) in `float64`.
  - Upgraded `src/piginot/fem/torch_sparse_solver.py` with `diagnose_torch_sla()`, warm-start `x0` passthrough, and `O(1)`-graph implicit adjoint solves, documented in [GPU FEM Backend](docs/gpu-fem-backend.md).
- **Operational Hardening — SNAP, 3D LoRA & CloakFEM MCP Circuit-Breaker (`P2-C`):**
  - Wall-clock merit-efficiency EMA gating inside `run_snap_solver` (`src/piginot/serving/snap.py`) transitioning cleanly to `SnapSolverState.COOLDOWN_CLASSICAL`.
  - NeuroForge residual-floor & independent higher-order quadrature-aliasing guard + 3D `adapt_surface_operator_3d_at_test_time` with optional Track 3A `PrePinoConfig` Sobolev preconditioning (`src/piginot/serving/test_time_lora.py`).
  - `AgentResourceCircuitBreaker` (`src/piginot/harness/circuit_breaker.py`) enforcing pre-assembly 2D/3D sliver/inversion mesh refusal (`PATHOLOGICAL_MESH_REFUSED`), pre-solve Gershgorin conditioning & projected memory checks, per-call wall-time/RSS ceilings (`CALL_RESOURCE_LIMIT`), and a hard epistemic-elevation firewall (`EPISTEMIC_ELEVATION_FORBIDDEN`) across both `FormaMechAgentHarness` and `FormaMechMcpServer`.
- **Vendor-Neutral `FormaBench` Trust Suite & Elastomer Hypercircle Showcase (`P2-D`):**
  - 6-axis `FormaBenchRunner` / `FormaBenchLeaderboard` (`src/piginot/benchmarks/formabench.py`, `formamech bench trust`) with RFC 8785 tamper-evident JSON/Markdown output.
  - Reproducible Flagship Case Study 1 upgrade (`scripts/validate_elastomer_hypercircle_showcase.py`) combining `PANN` + 8-check `admit()` + Tier 1.25 Prager–Synge hypercircle + multi-granularity OOF conformal bounds + `FormaBench`.
- **Tracks 2–4 Shipped Capabilities:** Real 6-hole rubber FE-DIC (`zenodo.10033038`) & 18-coupon polymer (`zenodo.18617429`) PANN/FEMU validation, model-agnostic `PI-CP` & `formamech qualify external`, Track 3 Pre-PINO Sobolev/L-BFGS & chunked 1M-node surface streaming, Track 4 `STATEFUL_NEURAL` Generalized Standard Materials ($\mathcal{D} \ge 0$), pure-MIT CCD-filtered 3D deformable IPC contact, and zero-copy `BatchedNewtonWarpCoupler`.

### Changed

- **Standards Terminology Alignment (`P1-B`):** Replaced premature `"AS6983"` references with accurate `"draft SAE ARP6983 / EUROCAE ED-324 (non-certified alignment)"` across schemas, docs, UI, and CLI while retaining backward-compatible legacy read-back aliases.
- Synchronized `pyproject.toml`, `CITATION.cff`, `README.md`, and `docs/limitations.md` to `0.3.0`.

### Fixed

- Removed empty `src/piginot/twin/` directory and fixed missing `cad-parametric-v1` entry-point registration in `scripts/release_smoke.py`.

## [0.2.0.dev0] - 2026-10-15 (Historical Pre-0.3 Development Line)

Development line S19–S29 (`STEPS-v2.0.md`, ADR 0105), forked from `v0.1.0`.

### Added

- FormaMech project, package and CLI name, with `formamech` Python imports
  and a retained `piginot` command/import alias for existing users and bundles.

- Optional `plot` extra and runnable prediction examples for displacement,
  first-Piola stress and load-response figures, including a saved-JSON plotter
  for users' own CAD candidates.
- Fixed-profile STEP/DXF import, boundary inspection, explicit material/load
  settings and per-geometry training through `formamech cad` and `formamech compile`.
- CAD local mesh controls, curve approximation checks, bounded pilot refinement
  and same-polygon FEM reference-convergence diagnostics.
- Installed campaign adapters, metadata-only plans, deterministic execution,
  explicit resume and portable candidate bundles with `NOT_VERIFIED` claims.
- Guides for [own CAD](docs/campaigns/own-cad-workflow.md),
  [meshing](docs/campaigns/own-cad-meshing.md),
  [compiler execution](docs/campaigns/s28-compiler-guide.md),
  [custom materials](docs/campaigns/s29-custom-material.md) and
  [bundle prediction](docs/campaigns/s29-fast-demo.md).

- **Anisotropic models with in-plane fibre families** (S26, ADR 0108
  accepted): fibre families in the formula language (full invariants `I4`,
  `I5` per family, `ramp` as the tension-only switch, angles in the new unit
  `deg`); built-in `hgo`, `hgo_single` and `goh`; admission against the
  declared symmetry rotations and an FEM check with fibres in tension; the
  ProblemSpec rule `material-symmetry` for quarter models; the preregistered
  HGO viability run (`artifacts/materials/S26-PROTOCOL.json`,
  `campaigns/dogbone_v1/s26_hgo.py`) and gate G26 (`campaigns/g26_gate.py`).
  The S19 fast goldens are now compared at their recorded thread count
  (`campaigns/fast_goldens.py`).
- **Material registry and admission gate** (S25, ADR 0107 accepted):
  strain-energy formulas as data (`piginot.contracts.energy_formula`, a
  whitelist parser with unit checks); built-in Mooney–Rivlin, Yeoh and Gent
  models; `piginot.materials`, which derives stress, tangent and the
  plane-stress closure of any formula by automatic differentiation; the
  `piginot.physics` functions, the FEM solver and the energy objective accept
  every registered model while the Neo-Hookean path stays bit-identical; the
  admission gate (eight checks, including optimal FEM convergence on a
  manufactured solution); `material.energy` and `material.stretch_range` in
  the ProblemSpec; the preregistered Mooney–Rivlin viability run
  (`artifacts/materials/S25-PROTOCOL.json`,
  `campaigns/dogbone_v1/s25_mooney_rivlin.py`), which passes every frozen
  guardrail at the accuracy of the Neo-Hookean run (P-field L2 0.93%
  against 0.91%), and gate G25 (`campaigns/g25_gate.py`).
- **ProblemSpec and exact liftings from the spec** (S24, ADR 0106 accepted):
  the contract `piginot.contracts.ProblemSpec` (`piginot.problem-spec-v1`, a
  validated JSON problem description with a BLAKE2b identity); the package
  `piginot.lifting` with the quarter lifting (moved without numerical change)
  and an ADF lifting over line segments and circular arcs; `piginot.problem`,
  which builds FEM requests, query frames and liftings from a spec and
  verifies a lifting over the parameter box; an optional `problem_spec_hash`
  in run bindings; the two shipped families as specs under `campaigns/`, which
  reproduce every DEVELOPMENT lifting bit for bit and every S10 FEM request
  byte for byte (`artifacts/problem/S24-REGRESSION.json`); the preregistered
  ADF viability run, which passes every frozen guardrail (P-field L2 2.04%),
  and the 400-step replays, byte-identical to same-CPU runs of the v0.2.0
  base for both families (`artifacts/problem/S24-PROTOCOL.json`, amendment
  `S24-REPLAY-AMENDMENT.json`, `campaigns/dogbone_v1/s24_adf.py`,
  `campaigns/s24_replay.py`) and gate G24 (`campaigns/g24_gate.py`).
- **Calibrated bounds** (S23, ADR 0104 accepted): the runtime package
  `piginot.bounds` (split-conformal bounds, Mahalanobis calibration gate,
  calibration sidecars), `piginot predict --bounds` and
  `serve(..., calibration=...)`; the preregistered protocol and the
  DEVELOPMENT calibration of both bundles (`bundles/calibration/`); the
  single H1 reveal command `campaigns/s23_reveal.py`; gate G23
  (`campaigns/g23_gate.py`). G23 PASS: every gated H1 coverage count passed;
  the reported DogBone displacement bound did not (46 of 63), so `--bounds`
  withholds it (H1 results in `bundles/h1-results/`).
- **Verified serving** (S22): `piginot predict --mode fast|certified|exact`,
  FEM recipe sidecars in `bundles/fem-recipes/`, warm-start FEM solves, the
  `verify` extra (ADR 0103).
- **Per-prediction physics certificate** (S21): `piginot.certify` (ADR 0102).
- **Evaluation harness, fresh sealed holdouts, notched post-mortem** (S20,
  ADR 0101).
- **Fork and baseline lock** (S19): a standalone fork of `v0.1.0` (ADR 0100),
  the fork manifest tool `scripts/verify_fork.py`, gate `G19`
  (`campaigns/g19_gate.py`) and the baseline records in `artifacts/fork/`.

### Changed

- **S22 follow-up**: ADR 0103 accepted; the G21 and G22 tables are in
  `STEPS-v2.0.md`; the user guide explains what the certified and exact modes
  measure and what they do not; `docs/limitations.md` states the limits of
  S20–S22, so the 0.1.0 limitations sign-off must be renewed before the next
  release; `piginot predict` documents `--tolerance` and the other serving
  options, and refuses `--escalate` or `--tolerance` where they would be
  ignored. Native Windows runs of S21–S22 are still to be recorded.

### Fixed

- The notched S13 protocol could not be rebuilt on the 0.2.0 line: its
  request plan bound the live package version (0.2.0.dev0 since the S19
  fork). It now binds the S10 profile the dataset was planned under, so the
  notched trainer, `s13_close` and `s14` start again.
- Gates G24 and G25 ignore each other's gate and suite records, so one
  suite run serves both.
- Full-suite findings of S24 and S25: contracts no longer evaluate
  expressions (the S2 rule; values moved to `piginot.problem.expressions`
  and `piginot.materials.values`); `piginot.problem.fem` renamed
  `piginot.problem.requests` (the S5 module rule); the confidence indicator,
  S14 evaluation code frozen by its protocol, restored unchanged; test
  repositories set their own Git identity.

## [0.1.0] - 2026-10-06

The first public release. It completes the STEPS-v1.0 plan (S0–S18). Read
[the limitations](docs/limitations.md) before using any number below.

### Added

- **Contracts and storage** (S2, S3): typed contracts with units,
  RFC 8785 canonical identity, and a content-addressed store with retention
  tiers and crash visibility.
- **Physics and FEM** (S4, S7, S8): a compressible Neo-Hookean plane-stress
  kernel; a primary P2 finite-element solver; manufactured-solution
  verification and recovery-based error estimators.
- **Geometry and families** (S5, S6): geometry ingestion with semantic
  boundary tags; morph maps (`CircularTransitionMap` for the DogBone, `BlendedNotchMap` for the notched plate) and family
  membership.
- **Evidence roles and datasets** (S9, S10): a preregistered design of
  experiments with a committed HOLDOUT, projection and collocation datasets,
  and normalisation fitted on TRAIN only.
- **Operator and objectives** (S11, S12): the S11 boundary cross-attention
  operator and a nondimensional objective registry with gradient checks. The
  served operator is the energy-form `pi-ginot-energy-parametric-film-v1`,
  with exact Dirichlet lifting and constitutive stress (S13c).
- **Training and selection** (S13): deterministic, resumable training under a
  preregistered protocol, with TRAIN-only selection and frozen candidates.
- **Verification** (S14): per-case error budgets that include the FEM
  reference terms, slice statistics, refusal envelopes, a confidence
  indicator, latency, and a twelve-family reducer. Claim levels stop at
  `HOLDOUT_VERIFIED`.
- **Bundles and command line** (S15): hash-closed bundles, `piginot predict`
  and `piginot inspect`, refusals with reason codes, and limitations on every
  response.
- **Mutation suite** (S16): twenty source-level mutants, each detected by its
  primary gate, with committed fired-gate signatures.
- **Examples, benchmarks and docs** (S17): a fixed-mesh example that runs end
  to end in CI, benchmark tables that reproduce from pinned seeds, a refusal
  suite over two families, and a strict mkdocs site.
- **Release** (S18): the upstream-sources record, claim-ceiling tests, a
  validated `CITATION.cff`, a TestPyPI publish-and-install workflow for Linux,
  macOS and Windows, and the G18 gate.
- **Bundles and user guide**: both trained bundles under `bundles/`, with
  example requests, and a [user guide](docs/user-guide.md) covering
  prediction, the end-to-end example and building a model for a new
  geometry.

### Verification results

| Family | Claim level | HOLDOUT p90 (stress field / peak / displacement) | Decisions |
| --- | --- | --- | --- |
| DogBone (`dogbone-v1`) | `HOLDOUT_VERIFIED` | 2.75% / 4.02% / 0.29% | DEVELOPMENT budget accepted by the decision owner (ADR 0021) |
| Centre-notched plate (`notched-v1`) | `DEVELOPMENT_VERIFIED` | 6.01% / 6.40% / 0.53% (fails the 5% tolerance) | DEVELOPMENT budget accepted (ADR 0030); `G17.non-dogbone` accepted (ADR 0031) |

Gates G0–G17 pass. G14's DogBone budget check, G14's notched budget check and
`G17.non-dogbone` pass through the decision owner's signed acceptances, which
record the computed results alongside.

### Changed

- The S1 spike no longer redistributes the third-party GINOT modules. They
  are pinned in `experiments/spike/upstream_pi_ginot/THIRD_PARTY.json` and
  fetched with `python -m experiments.spike.fetch_upstream`
  ([upstream sources](docs/adr/upstream-sources.md)).
- The Git history is rewritten to remove the same modules from every commit
  after `6f5f0cb`. `artifacts/release/HISTORY-REWRITE.json` maps the original
  commit ids recorded in earlier evidence to the rewritten ones, and
  `campaigns/history.py` resolves them.
- The repository moved to `github.com/BBahtiri/verified-neural-operators`
  with the rewritten history. The project, the package and the command keep
  the name PI-GINOT (`piginot`). The S0–S8 gate records link to CI runs of
  the former repository, `BBahtiri/PI-GINOT-Agentic-Framework`; recorded
  evidence is not edited.
- `uv.lock` is regenerated; it had not been updated for the S15 `runtime`
  extra.
- The sdist holds the package, licence, README, citation, changelog,
  `pyproject.toml` and `uv.lock` only.

### Removed

- The agent prompts (`AGENT-PROMPT-*.md`) and the S1 coding review
  (`S1-iteration8-review.md`) are no longer tracked.

[0.1.0]: https://github.com/BBahtiri/verified-neural-operators/releases/tag/v0.1.0
