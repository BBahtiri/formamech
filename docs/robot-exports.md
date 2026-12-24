# Hand your robot and part on: URDF, MJCF, USD, ROS 2 and C

Once your robot is in the project and your part is mounted on it
([Bring your own robot](bring-your-own-robot.md)), FormaMech can hand both on to the tools you
simulate and run them in: MuJoCo, Isaac Sim or Newton, Simscape Multibody, ROS 2, and the computer
of a humanoid. Five capabilities do it, on the Robotics page (**Controllers → Your robot**, steps 6,
7 and 16 to 18), the CLI, the MCP server and the SDK.

| Capability | What it does |
|---|---|
| `robotics.part_interface_stiffness` | The part's 6x6 stiffness at its mounting interface from linear FEM, and the six springs at its elastic centre that reproduce it. Saved as `robots/part_stiffness.json`. One FEM solve unit, run as a job. |
| `robotics.reduce_flexible_part` | The part as a reduced flexible body (Craig-Bampton): its mount and tool interfaces and the normal modes below a cutoff, each frequency checked against the full mesh. Saved as `robots/part_flexible.json`. One FEM solve unit, run as a job. |
| `export.robot_model` | Writes the robot with its mounted part as URDF, MJCF and OpenUSD, with the part's surface as an STL, reads URDF and MJCF back and checks the dynamics, and writes a hashed manifest. |
| `export.ros2_robot_safety_package` | Generates a ROS 2 (`ament_python`) package whose node runs the safety filter you tested on your robot, with its own tests. |
| `export.humanoid_controller_c99` | Writes the balance or walking controller you tested on your humanoid as C code for the robot's own computer, checks it against the tested run and lets it drive the simulated robot. |

```bash
formamech agent invoke robotics.part_interface_stiffness --workspace ./study
formamech agent invoke robotics.reduce_flexible_part --workspace ./study --args-json '{"cutoff_hz": 1000}'
formamech agent invoke robotics.mount_part_on_robot --workspace ./study --args-json '{"compliant": true}'
formamech agent invoke export.robot_model --workspace ./study
formamech agent invoke export.ros2_robot_safety_package --workspace ./study
```

## The part's stiffness at its mount

`robotics.part_interface_stiffness` takes the meshed part of the Geometry page and its design brief:
the clamped and supported faces are held, and the loaded faces are the interface that moves. It
moves the interface as one rigid body in each of the six directions (three translations, three
rotations about a reference point), solves the linear elastic problem once per direction with one
sparse factorisation, and takes the reaction forces and moments as the columns of the 6x6 stiffness
`K`. Units: N/mm, N/rad and N mm/rad. The material comes from the brief unless you give
`youngs_modulus_mpa` and `poisson_ratio`; the mesh must be in millimetres.

From `K` it finds the elastic centre (the point where a translation produces the least moment, by
least squares on the compliance) and the principal directions of the translational and rotational
compliance there. Those give six springs: three slides and three hinges at the elastic centre. The
result reports how much of `K` the six springs leave out (`spring_model.relative_error`, with the
rotations scaled by the part's length) and how symmetric `K` came out (`symmetry_error_rel`).

The tests check it against beam theory: a bar in tension matches EA/L exactly, a cantilever's tip
compliance is within 2 % of Timoshenko, torsion within 6 % of Saint-Venant (FEM on a coarse mesh is
stiffer), and the elastic centre of a straight bar is at mid-length.

## The part as a flexible body

Six springs say how stiff the part is at its mount, not at what frequency it rings or how its mass
moves when it does. `robotics.reduce_flexible_part` keeps both, in a model small enough for a
multibody simulator. It uses the same mesh, brief and material as the stiffness (and the density of
the brief's material unless you give `density_kg_m3`):

- the held faces are the **mount** interface and the loaded faces the **tool** interface, each
  moving as one rigid body with six coordinates (translations of its centre in m, rotations in rad);
  a supported face that the brief holds in some directions only is held in all six here, and the
  result says so;
- the **constraint modes** are the part's static shapes when one interface coordinate moves by one
  and the others are held (one sparse factorisation);
- the **fixed-interface modes** are its normal modes with both interfaces held, with unit modal
  mass.

The reduced stiffness and mass, `12 + n` square in SI units, are exact in statics: their tool block
with the mount held is the 6x6 stiffness of the section above (tested to 1e-6). With the mount held,
the reduced model's natural frequencies are Rayleigh-Ritz values of the full mesh, so none is below
the full model's. The capability computes the full mesh's own frequencies up to `cutoff_hz` and adds
modes (from 4, doubling, up to `max_modes`) until every reduced frequency below the cutoff is within
`tolerance` (default 1 %) of the full one. If `max_modes` is not enough, the verdict is `ESCALATED`:
the body is not exported, and the full mesh's frequencies are given instead. Set the cutoff above
what your drives and contacts excite.

The result also gives the six frequencies of the six-spring model, the whole part rigid on its
interface stiffness, so you can see what the springs miss. On a uniform aluminium cantilever the
reduced body's first frequency is within 1e-4 of the full mesh and within 0.1 % of Euler-Bernoulli,
and the six-spring model is 1.5 % low, as the rigid bar on the tip stiffness predicts; the springs
have no second bending mode at all. On the TPU finger of the tests, 16 modes carry nine frequencies
below 1 kHz, each within 0.2 % of the full mesh.

`export.robot_model` with `flexible: true` writes the body beside the URDF, MJCF and USD files, for
the robot with the part mounted on it or for the part alone (`part_only`):

| File | Contents |
|---|---|
| `<name>.flexible_part.stiffness.csv`, `.mass.csv` | The reduced matrices in SI, ordered as Simscape Multibody's Reduced Order Flexible Solid expects: per frame `Tx Ty Tz Rx Ry Rz`, mount first, then the tool, then the modal coordinates. |
| `<name>.flexible_part.m` | A MATLAB script that loads them, with the two frame origins in the part's link frame (m) and the damping ratio, into a struct for that block (Number of Frames 2, Uniform Modal damping). Frame 1 connects to the link the part is mounted on. |
| `<name>.flexible_part.json` | The same body with its frequency check, units, material and the mesh hash. |

URDF, MJCF and USD have no flexible bodies, so those files keep the part rigid or on its springs.
A body reduced from another mesh of the part, or one that escalated, is refused.

## Mounting the part with its springs

`robotics.mount_part_on_robot` with `compliant: true` records the six springs with the mounted part.
The density comes from the design brief's material unless you give `density_kg_m3`. The springs are
refused if the stiffness was measured on another mesh. The pose check and the controllers still treat
the part as rigid; only the exports carry the springs.

## The exports

| Format | Written as | Carries |
|---|---|---|
| URDF | `<name>.urdf` | Links with full inertia tensors (`ixx` to `iyz`), joints with limits, effort, velocity and damping, the part as `meshes/formamech_part.stl`. URDF has no joint springs, so a compliant part is written with a fixed joint and a note says so. |
| MJCF | `<name>.xml` | Full inertia (`fullinertia`), joints with damping and armature, one motor per joint with its force limit, and the part on three slide and three hinge joints at the elastic centre with stiffness in SI units and damping at `damping_ratio` of critical. |
| OpenUSD | `<name>.usda` | `UsdPhysics` rigid bodies with mass, centre of mass and principal inertia, revolute and prismatic joints with limits in degrees, an articulation root, and the part on a six-axis joint with drives as springs. Links joined by fixed joints are merged into one rigid body. |

`export.robot_model` re-reads the URDF and MJCF files with FormaMech's own importer and compares the
joint-space mass matrix and the gravity torques with the original model at eight seeded
configurations. On the demo arm they agree to about 1e-14 (URDF) and 1e-16 (MJCF). A model without
moving joints (`part_only: true`, the part alone on a fixed mount) is checked on its link masses and
inertias instead. The USD file is written but not read back by FormaMech.

When the part has springs, the stiffest one sets how fast it rings. The MJCF time step is chosen as
`min(0.002 s, 1/ω_max)`, a factor-two margin on the stability limit of MuJoCo's semi-implicit Euler
integrator, and the result says the highest frequency and the step. If that step is too small for
your simulation, mount the part rigid instead. In MuJoCo, a TPU finger hanging on its springs settles
at the sag the spring model predicts.

The manifest `<name>.export.json` lists every file with its SHA-256, the checks, the notes on what
each format cannot hold, the springs and the `model_sha256` of the robot, so an export can be traced to
the exact model and part.

## The ROS 2 safety package

`export.ros2_robot_safety_package` writes a buildable ROS 2 package. Its node sits between your
controller and the robot driver: it takes target joint positions on `/controller/nominal_cmd` and the
measured ones on `/joint_states`, and publishes targets the robot can be sent on
`/controller/safe_cmd`, the remaining limit margin on `/formamech/limit_margin`, the smallest
clearance of the measured robot on `~/clearance_mm` and what the filter is doing on `~/status`.

**The node runs the filter you tested.** Drive the robot with `control.robot_mpc_track` and
`filter_type: "fast"` first ([how that filter works](bring-your-own-robot.md#the-fast-filter-the-one-that-goes-on-the-robot)).
The run saves the filter as `robots/<name>.guard.json`: the joint chain, the limits, the floor, the
keep-out sphere, the links that must stay apart and, if the run had `part_health`, the stress limit of
the part the robot carries ([how](bring-your-own-robot.md#the-part-on-an-arm)). The package ships that file and the same filter
code, byte for byte, at the rate it was tested at.

```bash
formamech agent invoke control.robot_mpc_track --workspace ./study --args-json '{
  "start_joint_positions": [-60, 45, -100, 0, -35, 0], "target_joint_positions": [60, 45, -100, 0, -35, 0],
  "payload_range_kg": [0, 4], "floor_z_mm": 150, "filter_type": "fast"}'
formamech agent invoke export.ros2_robot_safety_package --workspace ./study
```

- With a part in it, the node publishes the part's stress as a share of its limit on
  `~/part_stress_share`. It is computed from the motion sent and the part's model, not measured: a
  load heavier than the tested range, or a knock from outside, is not in it.
- The export refuses when the robot changed after the test, when it touched something in the test,
  when the part went over its limit in the test, when the part's design brief changed since, or when
  you ask for another rate, margin or limit than the tested one: change it in the run and
  test it again.
- Without such a run, or with `tested_filter: false`, the node knows the joint limits
  (`margin_fraction`, `velocity_limits`, `acceleration_limits`) and the robot's own links, but no floor
  and no sphere, and the result says that no run has tested it.
- Without fresh joint states or commands, with a target that is not a number, or when the robot is
  more than 20 degrees (50 mm) from where it was sent, the node brakes along a stop it has checked,
  and holds.
- A robot whose file has no speed limits (MJCF has none) needs `velocity_limits`.

The filter in `safety_core.py` needs NumPy and nothing of ROS or FormaMech. The package's own tests
drive it with random targets on your robot's own `config/guard.json`. Build it with
`colcon build --packages-select <package>` and start it with
`ros2 launch <package> safety.launch.py`.

## The humanoid's controller as C code

`control.humanoid_stand` and `control.humanoid_walk` run the whole-body controller in Python.
`export.humanoid_controller_c99` writes the same controller as C99, for the computer on the robot.
Every control step it takes the joint positions and speeds and the pose and velocity of the base,
and gives each motor a torque, a velocity and a damping, which is what the usual drive command
(position, velocity, kp, kd, torque) takes with kp = 0. It uses no heap, no files and no library
but the C maths library.

```bash
formamech agent invoke control.humanoid_walk --workspace ./study --args-json '{"steps": 4}'
formamech agent invoke export.humanoid_controller_c99 --workspace ./study --args-json '{"mujoco_check": true}'
```

**You export what you tested.** A stand or walk that got there is kept as
`robots/<name>.controller.json`; one that fell or stopped is not, and leaves the last good one in
place. The export sets that run up again, with its gait, friction, held joints, push and soft soles,
and checks the C code before it writes anything:

1. The run is repeated with the Python controller, and the state and the commands of every step are
   recorded.
2. The C code is compiled and gets the recorded states. Every torque has to be within 0.0001 N m of
   the recorded one.
3. The C code drives the simulated robot itself through the whole run, and with `mujoco_check` once
   more in MuJoCo, on another floor and with another integrator.

The export refuses when the robot changed, the sole pad was measured again or the design brief of the
carried part changed after the test, and when the C code does not do what was tested. It needs `gcc` or `clang` for the check. Without one it
writes the folder, and the result says that the code was not compiled.

| In `exports/controller/<name>/` | |
|---|---|
| `controller/` | The controller, four files. `controller.h` is all you call: `fmc_init` once, then `fmc_step` every control step. |
| `test/` | The recorded run and a program that sends it through the controller. Run it on the robot's computer: it says whether the build there gives the same torques, and how long a step takes. |
| `CMakeLists.txt`, `package.xml` | Builds with CMake, and as a package in a ROS 2 workspace (`colcon build`). |
| `README.md` | How to connect it, the order of the joints with their start positions, and what was tested. |

What the C code does by itself:

- The robot may stand anywhere and face any way: the first step lays the plan under its feet.
- It does not start from a wrong pose. A joint more than 0.05 rad from its start position, a foot
  that is not flat, or a robot that moves gives `FMC_FAULT_START` and no torque.
- The [step gate](bring-your-own-robot.md#walking-a-humanoid) is in it: a foot stays on the floor when
  lifting it would be unsafe.
- If the run had [`part_health`](bring-your-own-robot.md#the-part-on-a-walking-robot), the part you
  mounted stays below its stress limit here too. Every step says how much of the limit the motion
  uses (`part_stress`) and what the controller keeps it below (`part_allowed`), so the robot's
  program can log it or slow down.
- When the robot falls or a state is not a number, it switches the torques off, and the drives only
  damp until you call `fmc_init` again.

On the Unitree G1 with arms and waist held, the C code walks the four steps of 60 mm by itself:
179.7 mm on FormaMech's floor, as the Python controller does, and 178.8 mm in MuJoCo. Its torques
are within 0.00001 N m of Python's. A step takes 0.1 ms on average and 0.4 ms at most on one core of
a 2.8 GHz Xeon, where 2 ms are available, and the controller needs 67 kB of memory. With all 29 joints
of the G1 moving it walks two steps of 60 mm on both floors, in 0.3 ms per control step.

## Scope

- The stiffness is from linear FEM on your mesh, numerically verified against beam theory, not
  measured on the part. Mesh convergence is not checked; refine the mesh to see how much it moves.
- The six springs are a lumped model. They leave out the coupling between translation and rotation
  that `spring_model.relative_error` reports, and the part's own vibration modes.
- The flexible body is checked against the full mesh's frequencies with the mount held, not against
  a test of the part. Its rigid interfaces stiffen the part where the real joint (bolts, a clamp)
  would give, and it is linear: small strains and small rotations of each interface relative to the
  part.
- USD drives act in one frame per joint: the translational springs are taken on the rotational
  principal axes, and the share of cross terms this drops is reported. MJCF keeps both sets of axes.
- The part's mass properties come from its tetrahedral mesh, which is exact for the mesh, not for
  the CAD surface it approximates.
- The filter in the ROS 2 package is tested in simulation; the node around it was not run on ROS
  here, and no real robot has run it. It is not a certified safety function. It sees only what its
  file names, and watches the floor and the sphere at the link origins, not the link shapes.
- The C controller is tested in simulation, not on a robot. There it got the exact pose and velocity
  of the base; on the robot they come from a state estimator that you provide. It keeps the effort
  limits but does not know the joints' position and speed limits, and the walk is part of the code:
  test another one and export it again. The part's stress in it is what the planned motion causes,
  not a measurement: a strain gauge on the part would see the touchdowns too.
- Contact and the robot's own link compliance are not exported. Dry joint friction is, in URDF and
  MJCF.
