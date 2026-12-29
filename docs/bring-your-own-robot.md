# Bring your own robot

FormaMech's controllers (the condensed QP-MPC, the rollout safety filter, closed-loop IK with the
adaptive conformal barrier filter) used to run on built-in plants: a block against a wall, a
tendon-driven continuum arm. With a URDF or MJCF file they now run on your robot, with its own
kinematics, masses and limits, and with the part you designed in FormaMech mounted on it.

## The steps

All of them are harness capabilities, so the Workbench (**Robotics → Controllers → Your robot**), the
CLI (`formamech agent invoke`), the MCP server and the Python SDK run the same code.

| Capability | What it does |
|---|---|
| `robotics.import_robot` | Reads a URDF or MJCF file from the project (or the built-in `demo_arm_6dof` or `demo_biped_12dof`) and saves it as `robots/<name>.robot.json` with a SHA-256 hash. |
| `robotics.robot_status` | Says where the robot stands: what is done, out of date or missing, and what to run next. |
| `robotics.robot_pose` | At given joint positions: tool position and orientation, joint limits, singular values of the position Jacobian, the torque each joint needs to hold the arm and a payload against gravity, and the heaviest payload the arm can hold there. |
| `robotics.mount_part_on_robot` | Takes the tetrahedral mesh of the Geometry page, computes its exact volume, mass, centre of mass and inertia at the density of the design brief's material (or one you give), and fixes it to a link (default: the tool). The robot file is saved again with the part. With `compliant`, the part's springs from `robotics.part_interface_stiffness` are recorded for the exports. |
| `control.robot_reach_clik` | Moves the tool to a target position with damped least-squares CLIK on the robot's exact Jacobian, inside its joint limits, around an optional sphere obstacle. |
| `control.robot_mpc_track` | Torque MPC on the robot's rigid-body dynamics, within the effort limits, with the true payload in the plant and an assumed one in the planner. With `safety_filter` on, each torque passes the rollout safety filter, which keeps the moving links above `floor_z_mm` and outside a keep-out sphere for the lowest, middle and highest payload of `payload_range_kg`. The unfiltered run is returned alongside. `filter_type: "fast"` runs the filter of the generated ROS 2 node instead and saves it for that node ([below](#the-fast-filter-the-one-that-goes-on-the-robot)). With `part_health` it keeps the part you mounted below its stress limit and says how long it lasts. See [The part on an arm](#the-part-on-an-arm). |
| `robotics.robot_grasp_check` | Two or more contacts on the robot's links (two fingertips, or both hands around a box) hold an object: friction at each contact, the smallest squeeze that holds, and the joint torques for that grip. With `tactile`, the worst contact is solved as a soft pad with the contact FEM. See [Checking a grip](#checking-a-grip). |
| `robotics.fingertip_pad` | Measures the part on your Geometry page as the robot's soft fingertip with the contact FEM, and saves the result beside the robot for the grip check (`own_fingertip`). See [Your own fingertip](#your-own-fingertip). |
| `robotics.contact_log_check` | Reads a contact-force log from a test of the robot and says where the contact slipped and where the tool jammed. See [Did the contact slip or jam?](contact-log-check.md). |
| `robotics.part_life` | Walks the humanoid many times, each time with its own payload, steps, pace and push, and says how many steps the part mounted on it lasts, what wears it most and which walk was the hardest. See [Many walks instead of one](#many-walks-instead-of-one). |
| `robotics.part_life_used` | Counts what the real robot, or a simulated run, did to the part: adds a joint log to the part's record and says how much of its life is used, how many hours are left and what to do. See [What the part has been through](#what-the-part-has-been-through). |
| `robotics.working_limits` | Says how heavy and how fast the robot can work and what stops it: for each payload the fastest move of an arm or the fastest walk of a humanoid, against joint speed, torque, motor heat, your part, the grip and balance. See [How heavy and how fast it can work](#how-heavy-and-how-fast-it-can-work). |
| `robotics.run_band` | Says how far the real robot may be off from a planned run, and whether a log of it fits: drives the run with many robots whose friction, masses, payload and position control differ as much as is known, names what is worth finding out, and what explains a log that does not fit. See [How far the real robot may be off](#how-far-the-real-robot-may-be-off). |
| `export.robot_evidence_package` | Collects what the project knows about the robot for the person who judges its safety: your requirements with the checks that answer them, the run behind every number, and first of all what is open or speaks against it, as a page and a ZIP. See [Evidence for a safety engineer](#evidence-for-a-safety-engineer). |
| `robotics.sole_pad` | Measures with the contact FEM how a rubber or foam pad under the feet pushes back, and saves the law beside the robot for the stand and the walk (`soft_soles`). See [Soft soles](#soft-soles). |
| `control.humanoid_stand` | Takes a humanoid off its stand: the floating base moves again, the feet stand on a floor with friction, and a whole-body balance controller keeps it up, optionally through a push, beside a stiff-hold baseline and, with `mujoco_check`, in MuJoCo. With `part_health` it also keeps the part you mounted below its stress limit. See [Standing a humanoid on its own feet](#standing-a-humanoid-on-its-own-feet). |
| `control.humanoid_walk` | Walks the humanoid a few steps forward on its own feet: a footstep plan, a centre-of-mass path from ZMP preview control and the balance controller with capture-point feedback, with a step gate that keeps a foot down and stands when a step would not be safe, on the native floor and, with `mujoco_check`, in MuJoCo. With `sensors`, the robot's IMU, encoders and ankle force/torque sensors read the walk, an estimator says where the robot thinks it is, and a ROS 2 bag is saved. With `part_health`, the walk slows down until the part mounted on the robot stays below its stress limit, the controller keeps its motion from overloading it, and the result says how long the part lasts. See [Walking a humanoid](#walking-a-humanoid), [What the robot's own sensors tell it](#what-the-robots-own-sensors-tell-it) and [The part on a walking robot](#the-part-on-a-walking-robot). |

To hand the robot and the part on to MuJoCo, Isaac Sim, Newton or ROS 2 (URDF, MJCF and USD with
the part's stiffness, and a generated ROS 2 safety node), or to get the humanoid's controller as C
code, see [Hand your robot and part on](robot-exports.md). To give the robot its real drives (friction,
rotor inertia and gearbox stiffness fitted to a logged run), see
[Your robot's drives](joint-drive-identification.md). To see how long the robot can repeat an MPC
run, a stand or a walk before a motor overheats, see [Your robot's motors](motor-heat.md).

The saved robot is what the steps share. Mounting a part or fitting the drives changes that one
file, and everything run before was run on another robot. To see where you stand, look at the robot
card above step 1 in the Workbench, or ask for it:

```bash
formamech agent invoke robotics.robot_status --workspace ./study
```

It lists the steps from the robot file to hardware, for an arm or for a humanoid on its feet:

| State | Meaning |
|---|---|
| `done` | Run on the robot as it is now, with the answer in one line (*holds 2 kg, at most 23.1 kg at this pose*). |
| `check` | Run, and the answer was no: the arm cannot hold the payload, the grip slips, a motor overheats. |
| `out_of_date` | The robot, or a file the step read, has changed since. |
| `to_do` | Not run yet. `missing` names the files it still needs and the capabilities that make them. |

`next_steps` says what to run next and why, and every robotics call returns the same list in
`allowed_next_actions`. Before running several steps, `discover.check_plan` checks that each finds
its files, and that no step repeats a run made before the robot changed. The status is read from
the session ledger, so runs from the Workbench, an agent and the command line all count. It says
what was run and what came out, not that the answers hold on the real robot. If the project has
several robots, `{"robot": "robots/<name>.robot.json", "make_current": true}` picks the one the
steps work on.

Every result carries the `model_sha256` of the robot it ran on, so a pose check or a controller run
can be traced to the exact model, including a mounted part.

```bash
formamech agent invoke robotics.import_robot --workspace ./study --args-json '{"robot_path": "uploads/my_arm.urdf"}'
formamech agent invoke robotics.robot_pose --workspace ./study --args-json '{"joint_positions": [0, 45, -100, 0, -35, 0], "payload_kg": 2}'
formamech agent invoke control.robot_mpc_track --workspace ./study \
  --args-json '{"start_joint_positions": [-60, 45, -100, 0, -35, 0], "target_joint_positions": [60, 45, -100, 0, -35, 0],
                "payload_range_kg": [0, 4], "true_payload_kg": 4, "assumed_payload_kg": 0, "floor_z_mm": 150}'
```

Joint positions are in degrees for hinges and millimetres for sliders, positions in mm, torques in
N m (N for sliders), masses in kg.

## What is imported, and what is not

| | URDF | MJCF |
|---|---|---|
| Joints | revolute, continuous, prismatic, fixed | hinge, slide; several joints in one body become a chain |
| Inertia | `<inertial>` | `<inertial>` (diagonal or full), or computed from primitive geoms at their density |
| Limits | `<limit>` position, effort, velocity | `range` (degrees by default, `autolimits`), effort from `actuatorfrcrange`, actuator `forcerange` or motor `gear × ctrlrange` |
| Damping, friction, armature | `<dynamics damping friction>` | `damping`, `frictionloss`, `armature`, through `<default>` classes and `childclass` |
| Imported with a warning | mimic joints (as independent joints), `<transmission>` | tendons, equality constraints, mesh-only bodies (no mass) |
| Refused, with the reason | floating and planar joints, several root links | free and ball joints, `<include>`, `<frame>` |
| Pinned with `fix_floating_base` | a floating joint on the root link | a free joint on a body directly under `<worldbody>` |

DOCTYPE and entity declarations are refused in both, and files above 5 MB are refused. Mesh
geometry is referenced, not loaded: the pose figures draw the joint tree, not the link shapes.

Fixed links stay in the model as frames (a tool tip, a camera mount) and their mass is lumped onto the
moving body that carries them. A robot whose moving links carry no mass still gets kinematics, reach
and pose checks; torques, payload and MPC report that dynamics are unavailable and name the links.

## A humanoid on a stand

Published humanoids such as Unitree's G1 and H1 (in [unitree_ros](https://github.com/unitreerobotics/unitree_ros)
and [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)) have a free pelvis.
FormaMech's dynamics assume a fixed base, so the import refuses that joint unless you pin it:
`fix_floating_base: true` holds the pelvis where the file puts it, as if the robot were mounted on a
stand, and the import warns that the robot cannot fall or walk. Fixed joints are read without their
axis, so a fixed joint with a zero axis (the H1's `logo_joint`) no longer stops the import.

On a stand you usually want one arm to move and the rest to hold still. `robotics.robot_pose`,
`control.robot_reach_clik` and `control.robot_mpc_track` take two arguments for that:

- `locked_joints`: joints held for this run, by name, at a position in degrees (mm for sliders);
- `free_joints`: only these joints move; every other joint is held at its value in `locked_joints`,
  or at home.

A held joint becomes a fixed joint with its motion folded into its origin, so the links behind it
sit exactly where they would and their mass is lumped onto the body that carries them. Joint
position lists then cover only the joints that still move, in the order the result gives as
`joint_names`. The result lists the held joints with their positions (`locked_joints`) and the hash
of the saved robot file (`robot_file_model_sha256`) beside the hash of the model it ran on. The
robot file itself is not changed.

```bash
formamech agent invoke robotics.import_robot --workspace ./study \
  --args-json '{"robot_path": "uploads/g1.xml", "fix_floating_base": true}'
formamech agent invoke control.robot_mpc_track --workspace ./study --args-json '{
  "free_joints": ["left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
                  "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint"],
  "tool_link": "left_rubber_hand", "start_joint_positions": [0, 30, 0, 60, 0, 0, 0],
  "target_joint_positions": [-60, 30, 0, 30, 0, 0, 0], "payload_range_kg": [0, 2],
  "true_payload_kg": 2, "assumed_payload_kg": 0, "floor_z_mm": -450}'
```

The filter's fallback holds the joints with a stiff spring and damper whose gains follow the robot's
mass matrix, so joints that push on each other, such as a humanoid's arm hanging from its torso,
settle together instead of ringing up. A filter rollout that diverges counts as unsafe. On the full
G1 (29 joints, 2 kg in the left hand, planned for none), the arm goes 88 mm below a floor at -100 mm
without the filter and stays 5.0 mm above it with the filter.

With only one arm free, the G1 costs about what the six-axis demo arm costs: 20 MPC steps with
the safety filter and the unfiltered comparison took 6.2 s on the G1's left arm and 5.2 s on the
demo arm on the same machine (CPU). All 29 joints free, a forward-dynamics call is about five times
slower than on the demo arm.

## Keeping the robot off itself

The import reads the robot's collision shapes: URDF `<collision>` elements, and MJCF geoms that
take part in contact (`contype` or `conaffinity` not 0). Collision meshes are read from STL or OBJ
files next to the robot file, so upload the mesh folder with it (`package://pkg/meshes/a.stl` is
looked for as `meshes/a.stl` and `pkg/meshes/a.stl` beside the file and one folder up, never
outside the project). Each shape is covered by capsules: a primitive by one, a mesh by up to six
fitted around its surface, so a torso is not one big ball. The import result says how many link
pairs are checked and warns about meshes it did not find. Shapes a link is only drawn with are not
used: they are often cut to look right, not to hold the link.

Pairs on the same rigid body, a body and its parent, and pairs that overlap with every joint at home
are left out, as URDF and MJCF tools do. A run also leaves out pairs that overlap where it starts:
the robot is really there, so that overlap is the capsules' overshoot, not contact. Both lists are
in the result.

- `robotics.robot_pose` reports the closest two links and their clearance (`self_collision`).
- `control.robot_reach_clik` reports the closest approach along the path and the first update at
  which two links touch. Reaching does not steer around the robot's own links.
- `control.robot_mpc_track` keeps the links apart in its safety filter (`self_collision`, on by
  default), with the floor and the keep-out sphere or on its own, and reports the clearance over
  time with and without the filter (`self_clearance_mm`, `min_self_clearance_mm`, `self_collided`).

On the G1 (`g1_29dof.urdf` with its STL meshes) with only its left arm free and the other joints
held at home, swinging the arm in towards the torso (shoulder roll from 20 to -80 degrees, 40 steps
of 10 ms, tool `left_rubber_hand`, payload range 0 to 2 kg with 1 kg true and assumed, safety margin
5 mm), the unfiltered run takes the elbow 12.4 mm into the torso's capsules and the filtered one
keeps it 0.10 mm clear (329 link pairs checked, about 11 s for both runs, CPU). The run is
deterministic: the same arguments give the same clearances.

Capsules are convex and hold every vertex of their shape, so a reported clearance is never larger
than the true one between the shapes in the file. It can be much smaller: a capsule round a flat
motor disc sticks out along its axis, and on the G1 an arm hanging straight down already overlaps
the hip motors' capsules. Start from such a pose and the pair is left out (and named); otherwise
the filter keeps the arm a few centimetres further out than the real robot needs.

## Joint friction

A gearbox and its bearings hold a joint still until the torque breaks it loose, and take torque away
while it turns. FormaMech reads this dry (Coulomb) friction from the robot file, or
`robotics.identify_joint_drives` fits it from a log of your drives and writes it into the robot
([Your robot's drives](joint-drive-identification.md)). It then acts in every simulation of your
robot: the MPC run and its safety filter, the humanoid stand and walk, and their MuJoCo checks.

- **It really sticks.** Friction is solved together with the step's velocities (and, on the
  floor, together with the contact forces), so a joint that is held does not creep and does not
  chatter. Module `piginot.robotics.joint_friction`.
- **The controllers push against it.** They add the friction torque in the direction the plan moves
  each joint. `friction_compensation: false` on `control.robot_mpc_track` shows what happens without:
  on the demo arm with friction of 5% of each effort limit, the worst joint stops 2.4 degrees short
  of its target after 3 s, against 0.2 degrees with it. The MPC has no integral term, so a small rest
  error is left.
- **The safety filter does not trust the value.** It rolls each payload out at both ends of
  `friction_range` (shares of the robot's friction, by default 0.7 to 1.3).
- `robotics.robot_pose` reports the torque that starts each joint from rest and the payload the arm
  can start to lift, next to the payload it can hold.

The stand and walk controllers know the friction exactly, which no real controller does. Friction
that rises at standstill or falls with speed (Stribeck) stays in the drives file and does not act
here.

## Checking a run in MuJoCo

`control.robot_mpc_track` takes `mujoco_check: true` to replay both runs in
[MuJoCo](https://github.com/google-deepmind/mujoco) (Apache-2.0), an optional extra:

```bash
pip install 'formamech[sim-mujoco]'
```

The robot the run used (with its held joints) is written as MJCF by the same writer as
`export.robot_model`, with the run's true payload added as a point mass at the tool. The torques
the run applied are replayed open loop in MuJoCo from the same start, at the same time step, with
MuJoCo's semi-implicit Euler, which treats joint damping implicitly as FormaMech does. Contact and
joint limits are switched off in MuJoCo, because the FormaMech run has neither. Dry joint friction
acts in both. The result (`mujoco_replay`) gives, per run, the largest joint difference, the gap between
the two tool paths over time, MuJoCo's joint path, the hash of the MJCF it loaded and MuJoCo's
version, and says whether the tool paths stay within 1 mm.

On the demo arm with an unexpected 4 kg at the tool the two tool paths stay within 4e-10 mm over
40 steps; on the G1 with its left arm free and 2 kg in the hand, within 6e-9 mm over 20 steps.
Change a link's mass in the file MuJoCo reads by a fifth and the paths part by more than half a
degree, so the check notices a robot computed differently. Agreement is numerical evidence that
both compute the robot file's dynamics the same way, not a check against the real robot.

With joint friction the two solve the sticking and sliding in different ways, FormaMech exactly and
MuJoCo as a constraint with its no-slip pass. On the demo arm with friction of 1% to 5% of the effort
limits, joints sticking and sliding, the tool paths stay within 0.001 mm over 300 steps.

## Seeing the robot in 3D and picking links

The import also saves `robots/<name>.visual.json` next to the robot file: each link's drawing
shapes (box, sphere, cylinder, capsule, ellipsoid) in mm, and each mesh read from beside the robot
file, inside the project, thinned by vertex clustering to about 60,000 triangles for the whole
robot (the G1's 383,000 become about 46,000 in under 3 s). A link whose meshes are missing is
drawn with its collision shapes, and the import result lists the missing files. A part mounted from
the Geometry page is drawn with its own surface. The thinned meshes are only for looking; the
clearance checks keep using the collision capsules.

Every result that draws the robot now carries the rotation of each link (`link_rotations` in the
`drawing`), so the Workbench shows the import, the pose check and the grip check in a 3D view you
can turn, next to the side and top views. After an import you can pick a link in the 3D view, or in
the list under it, and

- use it as a grip contact: the grip check's `contacts` are filled in, and
- hold the joint that moves it: the pose check, reach, MPC and grip check get `locked_joints`,
  with the joint held at zero (or the nearest end of its range), and their joint-position lists are
  re-ordered for the joints that still move.

## Checking a grip

`robotics.robot_grasp_check` answers whether the robot, at a pose, holds an object it touches at
two or more points. Each contact is a link and a point in that link's frame (mm): two fingertips,
two points either side of a parallel gripper's tool, or a humanoid's left and right hand. Every
contact squeezes towards the object centre (by default the middle of the contacts) with
`grasp_force_n`, and the contacts share the rest of the load equally: the object's weight, its
acceleration (`object_acceleration_m_s2`, to check a grip while the arm moves) and any part of the
squeeze that does not cancel out. The result gives, per contact, the force it presses with, the
force along the surface and how much of the Coulomb limit `mu * Fn` that uses; the smallest grip
force that holds and a recommended one with `safety_factor`; and the torque at every joint for
that grip at this pose, gravity included, against the effort limits.

A soft pad starts to slip at its edge long before the whole grip lets go. With `tactile: true` the
worst contact is solved with the finite-strain contact FEM of the tactile pad
(`control.tactile_slip_sweep` uses the same model): the pad is pressed to that contact's normal
force with friction on, then sheared until half of its contact is at the friction limit. You get
the tangential force at which that happens, the pad's margin against the force the grip needs, and
the share of the contact already slipping at that load, which is what a grasp controller watches
to tighten in time. The pad material is `pad_youngs_modulus_mpa` and `pad_poisson_ratio`, or with
`pad_from_design_brief` the material of the design brief on the Geometry page, for a fingertip pad
designed in the same project. The pad check spends up to 11 FEM solves and runs as a job.

A pinch between two contacts can also fail by twisting. When the object's centre of mass sits off
its centre (`object_com_offset_mm`), its weight and acceleration put a twist about the line through
the two contacts, and point contacts hold no twist about that line at all: the result says so. Soft
fingertips hold it by friction over their contact patch. With `tactile: true` the same FEM press
gives each pad's twist capacity, `mu` times the pad's taxel forces at their distance from the
centre of pressure (summed over the taxel grid, so at its resolution), scaled to each contact's
normal force as a Hertz contact (capacity growing as `F^(4/3)`). The result compares the twist the
load needs with what the two pads hold, and gives the normal force per pad that would hold it by
the same scaling. On the demo arm's gripper with 20 N per finger and a 2 MPa pad, a 0.5 kg object
whose centre of mass is 30 mm off the line between the fingers needs 147 N mm; the pads, each with
a 3.7 mm patch, hold 69 N mm, so the object swivels unless each pad presses with about 35 N. With
three or more contacts the forces themselves can hold a twist, and the check is not made.

On the G1 with both arms forward around a 2 kg box (contacts on `left_rubber_hand` and
`right_rubber_hand`, 40 N each, `mu` 0.6) each hand uses 41% of its friction limit; the smallest
squeeze that holds is 16.3 N and 24.5 N is recommended. The busiest joint is the waist pitch at 54%
of its effort limit. With a 2 MPa pad and the box's edge taken as a 150 mm radius, half the pad
slips at 14.3 N against the 9.8 N the grip needs, and 11% of the contact already slips at that
load. The whole check takes about 9 s on one CPU.

The load split is the equal-share model, not the solution of a statically indeterminate grasp, so
a real hand that redistributes load between fingers can do better or worse at one contact. The pad
of `tactile` is the built-in 18 x 24 x 4 mm brick pressed by a sphere at fixed depth, and its normal
force falls a little as it is sheared, so its margin is cautious for a hand that keeps its squeeze.
To check with the fingertip you designed, measure it first (next section). These are model numbers
from the robot file and the material you give, not measurements.

## Your own fingertip

A fingertip's shape and thickness decide how much of it touches the object and when it starts to
slip. `robotics.fingertip_pad` (module `piginot.robotics.fingertip`) measures the part you have
meshed on the Geometry page, flat or domed. The faces the design brief holds are bonded to the
finger, the face it loads touches the object, and the brief's material is the rubber; each can be
given instead. A rigid ball of the object's radius (`object_radius_mm`; take a large one for a flat
side) is pressed into the pad at a quarter, half and all of `squeeze_force_n`, then dragged
sideways, held at its depth, until half of the contact is at its friction limit. For each squeeze
you get the depth, the contact patch, the sideways force at which half the contact slips and the
twist the pad holds.

The result is saved beside the robot (`robots/<name>.fingertip.json`). With `own_fingertip: true`,
`robotics.robot_grasp_check` reads it instead of the built-in pad, for every contact and without
another FEM solve. It also reports `pads_hold_from`, the smallest squeeze at which the pads hold the
object without half of a contact slipping or the object swivelling, and recommends that squeeze times
`safety_factor`. Point contacts with friction alone always promise a smaller one.

For example, a domed 20 x 20 x 6 mm pad of 0.8 MPa rubber on the demo arm's gripper, with friction
0.6 and a ball of 30 mm radius (1445 nodes, about 40 s on one CPU):

| Object | Friction alone says | The pads hold from |
|---|---|---|
| 0.5 kg | 4.1 N per finger | 5.9 N per finger |
| 2 kg | 16.3 N per finger | 20.2 N per finger |

A 2 kg object squeezed with 20 N passes the friction check, and half of the pad already slips.

What limits it:

- The numbers hold for the object radius and friction they were measured with, and between the
  smallest and largest measured squeeze. The grip check refuses another friction or radius, and says
  so instead of guessing when a squeeze lies outside.
- The mesh must show where the contact slips. One that is too coarse there is refused, and so is
  one with more than 4000 nodes or one that would not finish within the time of a call.
- The rubber is a compressible neo-Hookean material with a Poisson's ratio up to 0.49. Wear, creep,
  rate dependence and adhesion are left out, and the object is rigid.
- On a flat block the squeeze lies 7 to 16% above Hertz's formula, which assumes a pad without
  edges or a finger behind it, and the slip force within 4% of Mindlin's. That is a numerical
  check. Test the real fingertip before you rely on it.

Once the real fingers have gripped something with a force sensor, `robotics.contact_log_check` with
`own_fingertip` holds the log against the same measurement
([Did the contact slip or jam?](contact-log-check.md)).

The saved fingertip stays in use until you measure again. The status of the robot marks it as out of
date when the robot, the mesh or the brief has changed since, and a grip when the robot or the saved
fingertip has. If the project also holds a part that is mounted on the robot, keep the fingertip in a
3D workspace of its own (`workspace_dir`), so that meshing one does not replace the other.

## Standing a humanoid on its own feet

`control.humanoid_stand` gives the base of a humanoid imported with `fix_floating_base` (or the
built-in `demo_biped_12dof`) its six degrees of freedom back and stands it on the floor
`z = 0`. The base becomes six virtual joints in front of the robot's own (slides along x, y and z,
then yaw, pitch and roll; module `piginot.robotics.floating_base`), so the rigid-body algorithms
run unchanged and the robot's mass is exactly that of the file. Euler angles are singular at a
pitch of 90 degrees; a run stops as a fall long before. The feet touch the floor at the bottoms of
their collision spheres, or the lower corners of their collision boxes (`feet` names them; by
default the two links named like an ankle-roll or foot link). The floor is a spring and damper per
contact point with smoothed Coulomb friction (`friction_mu`), integrated linearly implicitly with
the joint damping, so it is stable at the default 2 ms step and a contact that would pull is
dropped from the step. By default only the legs move: arms, waist and head are held at home, and
`locked_joints` holds more.

The balance controller (module `piginot.robotics.humanoid_balance`) solves one QP per step for
the joint accelerations and the floor forces at the contact points, with a small dense solver
(`piginot.robotics.dense_qp`, see [How it runs in real time](#how-it-runs-in-real-time)). The base
rows of the equations of motion hold exactly, the motor torques stay inside the effort limits and
each floor force inside its friction pyramid. The objective keeps the centre of mass over the middle
of the feet, the pelvis upright, the feet where they stood and the joints near their start. It also
keeps small the part of the floor forces that cancels out between the points, which no other goal
sees: left open, a push from the side makes the load swing from foot to foot. The torques go to the
plant, whose floor makes its own forces, so the QP is checked against the plant at every step; the
drives damp each joint towards the velocity the QP planned. The stiff-hold baseline holds every
joint at its start angle with a stiff PD (300 N m/rad, 10 N m s/rad), the way a robot without a
balance controller stands.

A run reports a fall the moment the pelvis drops below 60% of its height or tilts past 45
degrees, a foot slides more than 50 mm or rolls past 20 degrees onto an edge of its sole. Over
time it records the pelvis position and lean, the centre of mass and how far it is inside the
support polygon (the footprint of every sole that touches the floor; null while none does), the floor force on each foot, slip and
torque use. `push` applies a force (N, world axes) to a link for a time window. With
`mujoco_check` the balance controller runs again with MuJoCo as the plant: the same MJCF as
`export.robot_model` with the base as six joints, a floor plane and a 5 mm sphere at each contact
point, MuJoCo's `implicitfast` integrator and elliptic friction cones. The result says whether both
plants reached the same verdict and how far the pelvis paths drift apart.

On the G1 with arms and waist held (18 coordinates, 35 kg, 8 contact points), the balance
controller holds it for 2 s with a lean of 0.01 degrees and 0.01 mm of foot slip, while the stiff
hold leans 6 degrees in the first second because the centre of mass is not over the feet. Through a
push of 118 N forward for 0.1 s on the pelvis, close to the most it can take, the balance controller
stays up: the lean peaks at 2.2 degrees and is back to 0.01 degrees 2.4 s after the push. The centre
of mass comes within 26 mm of the toes and the soles rock at most 0.9 degrees. The stiff hold rolls a
foot past 20 degrees and falls 0.76 s after the push starts. MuJoCo reaches the same verdict, with
the pelvis paths at most 7.3 mm apart and 0.6 mm apart at the end; its softer floor lets the feet
slide up to 1.9 mm where the native floor allows 0.1 mm.

The QP leaves out the `dJ qd` terms of its tasks, which are small at standing speeds, and it plans
with the floor forces it chooses, not the floor's spring, so the plant's forces can differ from the
planned ones for a step; the run reports what the plant did. Only the contact points touch the
floor, the links do not collide with each other, the native plant does not enforce joint ranges
(MuJoCo does), and the floor is flat. These are numbers from the robot file, not a validation of the real
robot's balance.

## Soft soles

A humanoid's feet rarely meet the floor bare: a pad of rubber or foam a few millimetres thick sits
under the sole. `robotics.sole_pad` (module `piginot.robotics.soft_sole`) measures how hard that pad
pushes back with the finite-strain contact FEM of the tactile pad (`fem.solve_sdf_contact_3d`,
quadratic tetrahedra, compressible neo-Hookean, the pad bonded to the foot). Each sole point carries
an equal patch of the rectangle its foot's points span; a rigid flat floor wider than the patch
presses it at 2, 5, 10 and 20% of the pad's thickness (4 FEM solves), and `F = a d + b d^2` is
fitted through the four forces. How stiff a pad is depends on its shape as much as on its material:
a thin pad of nearly incompressible rubber is held at its faces and cannot bulge, so it is several
times stiffer than `E A / h`, and the report gives that factor. It also gives how far the pad sinks
with the robot's whole weight on one foot, and refuses a pad that would compress more than 20%
there, past what the law is measured to. The damping is `2 zeta sqrt(k m)` for the stated
`damping_ratio`, with `k` the pad's stiffness at that load and `m` the robot's mass shared over the
foot's points. The pad's material can come from the design brief (`pad_from_design_brief`).

The law is saved beside the robot (`robots/<name>.sole.json`), and `control.humanoid_stand` and
`control.humanoid_walk` stand and walk on it with `soft_soles`; a law measured for other feet or
sole points is refused. On the walk's floor each sole point's normal row becomes the pad's force at
its depth, linearised over the step, with its damping, as a soft constraint in the impulse QP; the
result reports how far the floor pressed into the pad at most (`peak_depth_mm`). The stand's spring
floor takes the pad's secant stiffness at the standing load per point. Only the normal direction
is soft: the soles grip with Coulomb friction and no tangential give, and the pad's own mass and rate
dependence are left out. MuJoCo, when it runs, keeps its own contact softness, and its result says so.

On the G1 (35 kg, four points per foot, an 85 x 30 mm patch each), a 6 mm rubber pad at 3 MPa
sinks 0.035 mm with the whole weight on one foot, at 2489 N/mm per point, 1.9 times stiffer than
`E A / h`. An 8 mm foam pad at 0.5 MPa sinks 0.30 mm at 302 N/mm, 1.7 times `E A / h`; the four FEM
solves take about 11 s. On the foam pad the G1 walks the same four 60 mm steps, 179.6 mm, as well as
on the bare floor: every landing is within 0.2 mm of its foothold, the stance feet slide 0.27 mm and
the most loaded joint reaches 63% of its effort limit. The floor presses at most 0.57 mm into the
pad.

## Walking a humanoid

`control.humanoid_walk` walks the same robot as `control.humanoid_stand` (module
`piginot.robotics.humanoid_walk`). It first bends the knees so the pelvis sits `crouch_mm` lower
(default 8% of the hip height) with the soles flat where they stood: on straight knees the stance
leg could not shorten to keep the centre of mass level as it passes over the foot. The robot then
stands for `settle_s` and takes `steps` steps of `step_length_mm`: the first step is one step
length, the middle ones two, and the last brings the feet together, so the robot ends standing
`(steps - 1) x step_length_mm` further on. Each step spends `single_support_s` on one foot, with
`double_support_s` on both feet between steps.

The plan comes first. The zero-moment point (ZMP) reference moves from the middle of the feet to
the stance foot in each double support and stays under it while the other foot swings. The
centre-of-mass path that follows it comes from ZMP preview control on the linear inverted
pendulum (Kajita's cart-table model, looking 1.6 s ahead, with the Riccati equation solved by
doubling, no solver dependency). The result reports how far the plan's own ZMP strays from the
reference (`zmp_plan_max_error_mm`).

The balance QP of `control.humanoid_stand` then tracks the plan with three additions. The centre
of mass is steered by its capture point (divergent component of motion): the controller asks for
the ZMP that brings the measured capture point back onto the planned one, clipped onto the soles
that touch the floor, so the centre of mass is only asked for what the feet can push it to. The
swing foot rises, travels and comes down in overlapping windows of the swing (it moves forward only
once clear of the floor and is over its foothold before it drops), aiming 0.5 mm into the floor
so it lands even if it lags its path, and it is planted where it actually touched. A foot's share
of the weight ramps down over the double support before it lifts and up over the one after it
lands.

Before each lift-off the step gate checks two things: that the stance sole alone could steer the
capture point back onto the plan with the ZMP at most `gate_mm` (default 20 mm) past its edge, and
that the stance foot is flat on the floor. If either fails, the robot does not lift the foot: it
keeps both feet where they are and balances over them for the rest of the run, and the result says
`stopped` with the step and the reason. A run that falls anyway is reported as a fall with the
limits of `control.humanoid_stand`.

The native floor of a walk solves the contact impulses at the sole points as one small convex QP
per step (module `piginot.robotics.impulse_contact`): no point is pulled, every impulse is inside
its friction pyramid, and a point in the floor comes back out at a fifth of its depth per step past
0.2 mm. The spring floor of `control.humanoid_stand` bounces a landing foot; this one does not.
With `mujoco_check` the same plan and controller walk again with MuJoCo as the plant, and the
result says whether both walked the same steps and how far apart the pelvis paths are. `payload`
adds a carried mass (kg) to a link at an offset (mm).

On the built-in `demo_biped_12dof`, two steps of 60 mm walk 59.9 mm on the native floor, with each
foot landing within 0.1 mm of its planned spot and the stance feet sliding 0.04 mm; MuJoCo walks
the same two steps, 0.3 mm less far, with its softer floor letting the stance feet slide 4.1 mm.
On the G1 with arms and waist held, four steps of 60 mm (35 kg, 8 sole points, 63 mm knee bend) walk
179.7 mm on the native floor at 0.06 m/s: the centre of mass stays within 0.8 mm of its plan, the
stance feet slide 0.08 mm, the worst landing is 0.2 mm from its planned spot and the most loaded
joint reaches 63% of its effort limit. MuJoCo walks the same four steps 0.9 mm less far, with the
pelvis paths at most 6.8 mm apart, landings within 0.5 mm and 14 mm of stance-foot slide on its
softer floor. The plan's own ZMP is within 6.6 mm of its reference. A faster gait, six steps of 100
mm with 0.5 s on one foot and 0.15 s on both, walks 498.9 mm at 0.13 m/s on the native floor, with
the centre of mass within 0.9 mm of its plan and the most loaded joint at 77% of its limit.

The plan is fixed before the walk: the footsteps do not move when the robot is pushed, so the gate
stops the walk where a real controller would step to catch itself. The floor is flat and rigid,
only the sole points touch it, the links do not collide with each other, and the native plant does
not enforce joint ranges (MuJoCo does). These are numbers
from the robot file, not a validation of the real robot's gait.

## How it runs in real time

A controller for a real robot has to finish each step before the next one is due. Every run of
`control.humanoid_stand` and `control.humanoid_walk` measures whether it could: `real_time` gives
the simulated time over the computing time (`factor`, 1 is real time), the mean, 99th percentile and
longest step in milliseconds against the step's length, and how many steps took longer than they
simulate (`late_steps`). A step is the robot's state, the balance QP and the simulated floor. The
Workbench shows it as *Speed of the run*.

For steps that stay on time, install the optional compiler [Numba](https://numba.pydata.org)
(BSD-2-Clause):

```bash
pip install 'formamech[realtime]'
```

Nothing else changes: the same code runs compiled and gives the same results. The first run on a
computer takes about half a minute longer while it compiles, and later runs load the outcome from disk
(`warm_up_s` says how long a run took to get ready). Without Numba a step still fits on average, but
not at every foot strike.

On one core of a shared 2.1 GHz Xeon, with the default 2 ms step and the native floor, five runs of
each with Numba, and five without it right after:

| Run | Mean step | Hardest step | Steps over 2 ms per run | Without Numba: hardest step, steps over 2 ms |
|---|---|---|---|---|
| Demo biped, two steps (2,050 control steps) | 0.7 to 0.8 ms | 1.0 ms | 0 to 2 | 2.0 ms, 3 to 25 late |
| G1, legs only, four steps (2,850) | 0.7 to 0.8 ms | 1.1 ms | 0 to 7 | 2.3 ms, 4 to 390 late |
| G1, all 29 joints, four steps (2,850) | 0.8 to 0.9 ms | 1.1 ms | 0 to 19 | 2.3 ms, 11 to 1,660 late |
| G1, legs only, four steps with joint friction (2,850) | 0.8 to 1.0 ms | 1.2 ms | 3 to 17 | 2.5 ms, 12 to 1,012 late |
| G1, legs only, standing through a push (1,000) | 0.6 ms | 1.0 ms | 0 to 3 | 2.1 ms, 3 to 42 late |

*Hardest step* is the control step that took longest in the best of its five runs, which leaves out
what the computer did beside it. It fits every time, so no step is late because of its own work: the
late ones fall on other steps in every run. They are this computer pausing or slowing the program,
which a general-purpose operating system may do at any time. `paused_steps` counts the late steps
whose own computing time did fit (not on Windows, which does not measure it finely enough). So this
is a controller that is fast enough for every step, not a guarantee that a desktop computer lets it
run: a real robot needs a computer with a real-time operating system for that. For the robot itself,
[get the controller as C code](robot-exports.md#the-humanoids-controller-as-c-code): it is the same
controller, and a step of it takes about a tenth of a millisecond.

What makes a step this short:

* **The state in one pass** (`piginot.robotics.tree_state`). The mass matrix, the bias forces, the
  sole points and the centre of mass with their Jacobians and drifts share most of their work and are
  computed together, as a few stacked matrix products. The tests hold them against
  `KinematicTree`, which stays the general, batched and differentiable version.
* **An exact QP that starts from the last step** (`piginot.robotics.dense_qp`). A proximal method of
  multipliers with a semismooth Newton solver and an exact line search, as in QPALM and ProxQP. The
  forces that push at one step are nearly always those of the step before, so one linear solve is
  usually the whole work, and the answer is exact to rounding. The floor's impulses and the joint
  friction are solved the same way.
* **An end to the work.** A foot strike, a push or a slip changes which forces push and needs more
  linear solves, up to 25 in the runs tried. The balance QP stops after 30 and the floor's after 24;
  a step that ends there uses the last answer and is counted (`not_converged_steps`). Stopped after
  only 2, the demo biped still walks and lands in the same places.
* **Compiled inner loops** (`piginot.robotics.compiled`). Python spends about a microsecond on every
  small array operation, and a step has hundreds of them.
* **No pauses of its own.** Everything is compiled and loaded before the first step, the charts are
  drawn up after the last one, and Python's garbage collector stays off in between: a full
  collection takes about 100 ms, 50 steps' worth.

## What the robot's own sensors tell it

A simulation knows exactly where the robot is. The real robot does not: it has an IMU in the
pelvis, an encoder on each joint and, on many humanoids, a six-axis force/torque sensor at each
ankle, and its controller works from what those read. `control.humanoid_walk` with `sensors` on
(noise, bias and resolution in `sensor_settings`) reads them at every control step of the walk
and estimates the robot's state from them alone (module `piginot.robotics.state_estimation`):

* the **IMU** at the base link's origin reads the body angular velocity and the specific force
  `R^T (a - g)`, with white noise and a constant bias of the given size in a random direction
  (`seed`);
* the **encoders** round each joint position to `2 pi / 2^encoder_bits` (prismatic joints to
  `encoder_linear_resolution_um`), and the joint velocity is the low-pass filtered difference of
  two readings;
* the **ankle force/torque sensors** read the floor's push on each foot, summed over its sole
  points, as force and moment about the foot link's origin in the foot frame, with noise.

The estimator is the kind a humanoid runs on board. Its orientation is a complementary filter
(Mahony): the gyro integrated, the tilt pulled toward the gravity the accelerometer reads, and the
gyro bias learnt from that pull. Nothing corrects the heading, so it drifts with the gyro bias
about the vertical. Its position and velocity come from a Kalman filter driven by the
accelerometer and corrected by leg odometry: a foot counts as down when its ankle sensor reads
more than `contact_threshold_fraction` of the robot's weight (default 10%), the filter notes where
a foot lands, and while it stays down the encoders and the estimated orientation say where the
pelvis must be relative to it. The estimate starts at the known start pose, at rest.

The result's `state_estimate` reports the largest and average tilt error, the heading drift, the
pelvis position error at most and at the end, the distance the robot thinks it walked against the
true one, the velocity error, and how often the ankle sensors called each foot's contact right.
The estimator is an observer: the walk's controller reads the true state, so the walk is the same
with sensors on or off. The sensors read the walk on the native floor, not the MuJoCo one. The sensors have no delay, dropouts, temperature drift or dynamics of
their own.

The readings, the estimate and the truth are saved as a ROS 2 bag beside the robot,
`robots/<name>.walk_bag` (rosbag2 sqlite3 storage, metadata version 5, the format ROS 2 Humble
writes and later releases read; module `piginot.robotics.ros2_bag`, standard library only). Its
topics are standard messages, so `ros2 bag play robots/<name>.walk_bag`, Foxglove and PlotJuggler
open it without FormaMech:

| Topic | Type | What it holds |
|---|---|---|
| `/imu/data` | `sensor_msgs/msg/Imu` | gyro and accelerometer in the IMU link's frame, orientation marked unknown (REP 145) |
| `/joint_states` | `sensor_msgs/msg/JointState` | encoder positions and velocities, and the torque the drives applied |
| `/ft/<foot link>` | `geometry_msgs/msg/WrenchStamped` | each ankle force/torque sensor in its foot frame |
| `/odometry/estimate` | `nav_msgs/msg/Odometry` | the estimator's pelvis pose and twist, `odom` to the IMU link |
| `/odometry/ground_truth` | `nav_msgs/msg/Odometry` | the simulation's true pelvis pose and twist |

Time stamps are simulation time from 0. A bag the walk wrote before is replaced; a file of your own
in that directory makes the walk refuse rather than delete it. The Workbench shows the errors, the
estimate against the truth over time and where the bag is under the walk's result.

With the default sensors (gyro noise 0.1 deg/s and bias 0.2 deg/s, accelerometer noise
0.02 m/s^2 and bias 0.05 m/s^2, 14-bit encoders, 1 N of force/torque noise), the demo biped's two
steps keep the tilt estimate within 0.25 deg and the pelvis within 3.8 mm of the truth, and the
ankle sensors call contact right 98.7% of the time; the misses are the few steps around each
touchdown and lift-off where the foot carries less than the threshold. On the G1 with arms and waist
held, the four 60 mm steps keep the tilt within 0.32 deg and the pelvis within 6.0 mm; the robot
thinks its pelvis moved 165.1 mm where it moved 167.9 mm, and its heading drifts 1.1 deg, the gyro
bias about the vertical over the 5.7 s walk. The bag holds 17,100 messages, and an independent
rosbag2 reader (`rosbags`, not a FormaMech dependency) reads every topic back.

## The part on a walking robot

A bracket, a sensor mount or a tool that you designed in FormaMech and mounted with
`robotics.mount_part_on_robot` is shaken by every step the robot takes, and by every push it
catches. With `part_health: true`, `control.humanoid_walk` and `control.humanoid_stand` make the
part's stress limit one of the robot's limits, and answer three questions: did the part stay within
the brief's limit, how fast can the robot walk so that it does, and how long does the part last at
these loads. It spends one FEM solve.

```bash
formamech agent invoke control.humanoid_walk --workspace ./study --args-json '{
  "steps": 6, "part_health": true,
  "payload": {"link": "formamech_part", "mass_kg": 0.5, "offset_mm": [80, 5, 3]}}'
```

What it takes from the project:

- the part's mesh from the Geometry page, which must be the one that was mounted (a remeshed part is
  refused until it is mounted again, since the robot would carry the other part's mass);
- the design brief: the clamped and supported faces are the mount, held rigidly to the link; the
  loaded faces are where a carried mass hangs (the brief's own forces are not applied, the motion
  loads the part); the material and the safety factor give the stress limit, allowable von Mises
  over the safety factor;
- the run's `payload`, when it is on the part (`"link": "formamech_part"`), as a mass spread over
  the loaded faces;
- a fatigue law: for the brief's material presets a median S-N estimate from the tensile strength
  (the uniform material law of Bäumel and Seeger), or your own Basquin coefficients in
  `part_health_settings`.

How it is computed (module `piginot.robotics.part_health`, with `piginot.fem.inertial_loads_3d`):
the load on a rigid body in a moving frame is linear in twelve numbers of its link's motion, the
specific force `a - g` at the link origin and the matrix `S(alpha) + S(omega)^2`
(`piginot.robotics.tree_state.LinkMotion`, from the state the controller already has). The part is solved once for each of the
twelve unit loads with its mount held (a TET4 mesh is raised to quadratic TET10 on the same corners),
so the stress at every control step is a sum of twelve fields.

**The part's own vibration is in the stress.** A foot that lands changes the robot's speed at once,
and the part swings after it. Every load passes one damped oscillator at the frequency that the part
has in the shape this load gives it, with 2% damping. So a landing loads the part by its change of
speed, and the result does not depend on the time step of the simulation. The part hangs still when
the run begins, so it feels the jolt of the start too.

What keeps the part whole, in this order:

1. **The pace.** Landings load a part more than the rest of the walk, and no controller plans them
   away. When the steps you ask for take the part over its limit, the robot takes the same steps more
   slowly, 1.25, 1.5 and then 2 times as long, until the part survives them (`slow_down`, on by
   default). The result says what the part would have seen at the pace you asked for.
2. **The controller** (`piginot.robotics.part_bound`). The stress is linear in the joints'
   accelerations, which the balance controller chooses at every control step. It chooses them so that
   the motion keeps the part below its limit, less 15% for what it cannot plan
   (`controller_margin`). Balance comes first: when the robot can only stay up by loading the part
   more, it does, and the result says in how many steps that happened (`gave_way_share`). With
   `hold_in_controller: false` the part is only watched.
3. **The step gate.** If the part goes over its limit all the same, the robot takes no further step
   and stands (`stop_when_overstressed`, on by default).

No motion takes the weight off the part. Its stress standing still is in the result, and if that
alone is near the limit you are told to carry less or to stiffen the part. When the controller had to
change the motion, the same run is made without the part's limit as well, so you see what it is worth.

After the run, a rainflow count (ASTM E1049) of the normal stress on 13 planes at the most loaded nodes,
with Goodman's mean-stress correction and Miner's rule, gives the damage over `service_steps`
(default 10 million), with the walk repeated as a block. A stand is counted in runs like the one you
made, push and all (`service_runs`, default 1 million).

The verdict is `FAIL` when the peak is over the limit or the damage over `max_damage` (default 0.5),
`REFUSED` when the evidence for the stress is too weak, and `PASS` otherwise. It is refused when:

- the stress hangs on numbers that nobody measured. A real joint gives a little where the model holds
  the part rigidly, and its damping is assumed. So the peak is worked out again with frequencies 10%
  lower and half the damping (`on_a_softer_mount_mpa`). When that changes it by more than 15%, as near
  a resonance, or takes it over the limit, there is no verdict: move more smoothly, stiffen the part,
  or reduce it as a flexible body with `robotics.reduce_flexible_part`;
- the stress at the hotspot jumps by more than 15% between the cells that meet there: the mesh is
  too coarse or the point is a singular corner;
- the walk completed no step, or the robot fell, so the damage cannot be scaled to a service life.

Within one smallest dimension of the part from its mount and tool faces (`interface_band_mm`), the
rigid hold makes the stress depend on the mesh, so those nodes are left out of the verdict and the
result says how high they read: check the real joint, its bolts or its fillet, on its own.

What that is worth, on the demo biped with an 80 x 10 x 6 mm bracket on its pelvis, 0.5 kg on the
bracket's free end and a limit of 7 MPa (`scripts/verify_part_limit_walking.py`). Standing still, the
weight alone takes the bracket to 83% of that limit.

| | Over the limit without it in the controller | With it | Highest peak without | With |
|---|---|---|---|---|
| 20 random walks | 20 | 0 | 111% | 99.8% |
| 20 random pushes while standing | 14 | 14 | 211% | 227% |

- **Walks.** All 20 got to their last step and none fell. The controller alone brought 6 of them below
  the limit, since most of the peak comes from landings. For the other 14 the robot took its steps 1.25
  to 2 times as long. In the C code all 20 give the same joint torques to within 1e-5 N m.
- **Pushes.** A push shakes the part itself, and the controller only reacts to it. It changed the peak by
  between 17% less and 8% more, and by nothing in the middle case. So take a push test as a check of the
  part, and make the part stronger if it fails.

This is a simulation, not a test on a robot.

In the Workbench the card *The part on pelvis* under *Stand a humanoid* and *Walk a humanoid* shows the
peak against the limit, with and without the limit in the controller, the pace that the part survives,
its life, the evidence and the stress at the hotspot over the run. The limit goes with the controller
into [its C code](robot-exports.md#the-humanoids-controller-as-c-code), at the pace that was tested.

### The part on an arm

An arm that swings a gripper finger, a camera arm or a bracket with a load on it bends that part each
time it speeds up and brakes. With `part_health: true` and `filter_type: "fast"`,
`control.robot_mpc_track` makes the part's stress limit one of the robot's limits, next to its joint
limits, the floor and its own links:

```bash
formamech agent invoke control.robot_mpc_track --workspace ./study --args-json '{
  "start_joint_positions": [-60, 45, -100, 0, -35, 0], "target_joint_positions": [60, 45, -100, 0, -35, 0],
  "payload_range_kg": [0, 2], "filter_type": "fast", "part_health": true}'
```

It takes the same things from the project as the walk. The payload hangs on the part, at the middle
of the faces the brief loads, unless you name another `tool_link`.

- **The filter keeps the part below its limit**, at any payload in `payload_range_kg`. The stress is
  linear in the joints' accelerations and in the carried mass, so a small set of nodes, checked for
  the lightest and the heaviest payload, covers what is in between. A command that would overload
  the part is changed as little as needed, and a target is sent only if the robot can still stop
  from it without overloading the part. An emergency stop is as hard as the part takes, not as hard
  as the motors can.
- **The controller plans the fastest straight move that the part survives**
  (`piginot.robotics.part_paced_move`: time-optimal along the line in joint space, by reachability).
  The result says how long it takes, beside the time the joints alone would allow. The fastest move
  changes its push at once, and a part that is pushed at once swings to twice the stress that the
  push adds. So the plan is averaged over one swing of the part, which leaves the part calm and
  makes the move longer by that one swing (33 ms in the example below). If another controller
  commands the filter on the robot, smooth its commands in the same way.
- **The filter leaves 15% of the limit unused** (`filter_margin`), because the robot follows its
  targets with small errors and the part rings a little.
- **The verdict is that of the walk**, with the run there and back as one cycle of `service_cycles`
  (default 10 million). The result also says how much the weight alone loads the part at the start
  and the target: no pace changes that. A part that is over its limit standing still is told so.

On the demo arm with a drive inertia, an 80 x 10 x 6 mm bracket on the tool and 2 kg on the bracket,
80 random moves were run with a limit of 30 MPa (`scripts/verify_part_limit_filter.py`). Without the
filter 57 of them took the bracket over its limit, by up to 80%. With it none did, at 2 kg or empty:
the largest peak was 99.9% of the limit. For one move the verdict was withheld, because a softer mount
than the one computed could take the part over. Every move got to its target, none swung past it by
more than 0.5 degrees, and the moves took 12% longer in the middle case and 70% in the worst. The arm
holds the weight still before each move starts. A filter step took
2.2 ms (median; 7.9 ms at worst, in Python on a shared machine). This is a simulation with a
simulated servo, not a test on a robot.

The saved filter goes into [the ROS 2 node](robot-exports.md#the-ros-2-safety-package) with the
part's limit in it. With `hold_in_filter: false`, or with the rollout filter, the part is only
watched, and the verdict says what the move does to it.

### What the stress is worth

There is no energy bound on this stress. FormaMech's Prager-Synge certificate balances surface
loads only, and the part's inertia is a body force, so the result is a discrete FEM verification:
the peak and the life are values of this model, not bounds. The run's loads come from the rigid-body
run, so a part flexible enough to change the robot's motion is outside it.

### Many walks instead of one

The life above repeats one and the same walk. A robot in use carries more one time and less the
next, takes longer and shorter steps, and gets pushed. `robotics.part_life` walks it many times (24
by default, up to 200) and gives each walk its own

- payload, between the lightest and the heaviest of `payload_kg` (0 to 1 kg). It sits on the part's
  loaded faces when the brief has any, otherwise on the robot's base, or where `payload` says;
- step length (`step_length_mm`, 40 to 80 mm) and time on one foot (`single_support_s`, 0.5 to 0.7 s);
- one horizontal push (`push`: up to 50 N for 0.1 s) from any side and at any time of the walk.

```bash
formamech agent invoke robotics.part_life --workspace ./study --args-json \
  '{"payload_kg": [0, 0.5], "step_length_mm": [40, 80], "push": {"force_n": 50}}'
```

The draws are spread evenly over the ranges (a shifted Halton sequence), and the same `seed` draws
the same walks. The rest of the arguments are those of the walk: feet, soft soles, friction, joints
held still. The part's stress limit is in the balance controller as in a single walk, but the robot
keeps the pace that was drawn, because the pace is one of the things that differ. The stress of the
part is linear in the payload it carries, so one FEM solve covers all walks, and each walk takes about
three seconds.

Fatigue damage adds up only at one place and on one plane. Every place that is the worst in one of
the walks is therefore followed through all of them, and the damage is summed there on each of the
13 planes before the worst is picked. The cycles that run from one walk into the next count as well
(module `piginot.robotics.part_life`). The result says

- **how many steps the part lasts**, with a range that holds for 90% of other sets of walks like
  these (bootstrap over the walks). Lives are counted up to 10^12 steps;
- **what one walk repeated would have said**, for the walk in the middle of all ranges, without a push;
- **what wears the part**: how closely the damage of a step goes with the payload, the step length,
  the pace and the push, and whether that could be chance with so few walks;
- **the hardest walk**, as arguments of `control.humanoid_walk`, to look at it on its own.

It is `FAIL` when one walk takes the part over its stress limit, or the damage over `service_steps`
is above `max_damage`. It is `REFUSED` when the evidence of a walk does not hold (the two reasons
above), when fewer than two thirds of the walks got there, or when the range of the damage lies on
both sides of the budget. In the last case more walks help.

The bracket from above, with 0 to 0.5 kg at its end, lasts more than 10^12 steps in 24 such walks,
and its highest stress is 7.1 MPa, 4% of the limit. The payload decides (rank correlation 0.97), and
one walk with nearly the heaviest payload and a push does 65% of the damage. A step of the varied walks
does 140,000 times the damage of a step of the middle walk, which is why one walk repeated says little
about the life, also when both are far from a crack. A 30 x 12 x 4 mm bracket that holds 1 to 4 kg
reaches 33 MPa, 18% of the limit, and lasts as long.

What it does not cover: stairs, falls, running and other motions, and the scatter of the material,
which alone is a factor of two and more on the life. A smooth metal part far below its limit will
show a life beyond the count. Where there is a weld, a cast skin or a printed layer, give the S-N
curve of that detail, in the design brief or in `part_health_settings`.

In the Workbench this is *Walk many times, never twice the same* on the Robotics page. It draws the
highest stress of every walk against what differed between them, lists the hardest walks, and puts
the hardest one into *Walk a humanoid* with one click. The robot card shows the last life.

### What the part has been through

`robotics.part_life` says before the robot works how long the part should last.
`robotics.part_life_used` keeps count while it works. Give it a joint log of the real robot, or take
the last simulated run, and say how often the robot did that:

```bash
formamech agent invoke robotics.part_life_used --workspace ./study --args-json \
  '{"log_path": "uploads/shift_monday.csv", "times": 40, "payload": {"mass_kg": 3}}'
```

The part then has a record beside its mesh (`part_life_used.json`), and every log adds to it. The
answer is

- **how much of its life the part has used**, where 100% is the start of a crack, and **how many
  hours are left** if the robot goes on like this. Both come with the range that eight of ten such
  parts lie in;
- **what to do**: `fine`; `plan`, replace it at the next service; `replace`, before the robot works
  on; `inspect`, because a run took it over its allowable stress; or `unsure`, when only a better log
  can tell;
- **what makes the range wide, and what would narrow it**, with the numbers of your log;
- **each log's share**, so you see which work wears the part.

#### What to log

A CSV with one row per sample and even time steps:

| Columns | When |
|---|---|
| `time_s`, `q_<joint>_rad` (or `_deg`, `_m`, `_mm`) | Always. Torques and speeds are not needed. |
| `imu_gyro_x_rad_s`, `_y_`, `_z_`, `imu_accel_x_m_s2`, `_y_`, `_z_` | For a robot on legs: nothing else says how its base moved. The accelerometer reads 9.81 upwards at rest. |

By default the IMU is that of the base. If you can, screw one onto the part, or onto the link that
carries it, and name that link (`"imu_link": "formamech_part"`). It feels what the part feels, so the
joint angles, their noise and the play of the gearboxes do not matter.

A log spreads a shock over one sample. A part that swings at *f* Hz then feels up to 2*π f* times the
sample time more than the log shows, and damage rises with a high power of the stress. The result
says how many samples a second are enough (`enough_hz`), and until then the range includes the shocks
that may be missing, unless the log is so smooth that there are none. Cut a long shift into logs of
an hour or so and add each of them.

#### How sure the count is

`scripts/verify_part_life_used.py` lets the demo biped walk with random gaits, with 0.5 kg on a
bracket on its pelvis or its shin, and the demo arm make random moves with one on its tool, 20 runs
each. It writes the logs a real robot would write, with 16-bit encoders and the noise of a small IMU,
and compares the damage they tell with the damage in the simulation. In all 240 logs the true damage
lay within the range that comes from the reading of the log. How wide that range is depends on the
log; this is the most over the least damage, in the middle of the 20 runs:

| Log | Walk, pelvis | Walk, shin | Arm |
|---|---|---|---|
| 500 Hz | 15 | 10 million | 60,000 |
| 250 Hz | 1,500 | 1 billion | 16 million |
| 100 Hz | 10 million | 700 million | 20 billion |
| 500 Hz, IMU on the part | 12 | 10 | 320 |

These numbers look large because the damage of this alloy goes with the 10th to 11th power of the
stress: a factor of 15 in damage is 30% in stress. A part far below its limit is `fine` all the same.
For one that works near its limit, the IMU on the part is what makes the answer useful.

This was a simulation, so it tests the reading of the log and not the strength of the part. For that the
range has the scatter of published fatigue tests: 2.3 between the lives that one and nine of ten
parts reach for a measured S-N curve of aluminium, 14.5 for one that is estimated from the tensile
strength ([Wächter and Esderts 2018](https://doi.org/10.3139/120.111236)), and a scatter
of the damage sum of 0.3. As long as nobody says how rough the surface is, the short end takes that of
an ordinary machined part; `surface_roughness_rz_um` in `part_health_settings` replaces it, and the
part checks above take it too.

#### Keeping the record

- The same log again only changes how often it counts, and what the part carried.
- `{"action": "show"}` reads the record, `{"action": "forget", "entry": 2}` takes a log out.
- When the design brief or the S-N curve changes, all logs are counted again, so keep them in the
  project. Simulated runs are copied beside the part, because the next run writes over them.
- When you move the part to another link or robot, what it did before still counts.
- When you replaced the part, `{"action": "new_part"}` starts at zero and keeps what the old one did.
  A part with another mesh is refused until you say so.
- The record carries a hash over all that is in it, and a changed one is refused.

It counts the damage that starts a crack in a part without a flaw. It does not find a crack: knocks,
corrosion, loose screws and whatever the robot did without a log are not in it, so it goes with an
inspection and does not replace one.

In the Workbench this is *Keep count while the robot works* on the Robotics page, and the robot card
shows the state and the hours left.

## How heavy and how fast it can work

A run says whether the robot can do one move with one payload. `robotics.working_limits` looks for the
edge: how fast it can go with each payload, how heavy the payload can get, and **what stops it**. That
tells you what to change, a stiffer bracket, a stronger motor or a slower cycle, and what would not
help.

```bash
formamech agent invoke robotics.working_limits --workspace ./study --args-json '{}'
```

Without arguments an arm takes its last move of `control.robot_mpc_track`, and a robot with two feet
walks. For the demo arm with a thin aluminium bracket on its flange the answer reads:

| Payload | Fastest move | What stops it | Used of the other limits |
|---|---|---|---|
| none | 1.31 s | the shoulder is at its top speed | torque 23% |
| 7.1 kg | 1.31 s | the shoulder is at its top speed | part 81%, torque 66% |
| 9.1 kg | 1.32 s | the part reaches its stress limit | speed 99%, torque 77% |
| 12.8 kg | 1.78 s | the part reaches its stress limit | torque 100%, speed 74% |
| more | not at all | the shoulder lift runs out of torque | |

A faster shoulder would not help this robot with 10 kg, a stiffer bracket would.

Everything it judges by comes from your project, and what is missing is named with the step that gives
it:

| Limit | From |
|---|---|
| Joint speed, joint torque | the robot file; torques up to 90% (`torque_share`), as the controller needs the rest |
| Joint friction | [your robot's drives](joint-drive-identification.md) if you fitted them, else the robot file |
| Motor heat | [your robot's motors](motor-heat.md): the move there and back for ever, with `rest_s` at the target |
| Your part | the mounted part and its design brief, with its own vibration |
| Grip | the last `robotics.robot_grasp_check`, carried around by the move |
| Balance, reach of the legs | the walk itself |

**An arm.** The move goes straight in joint space and softly, so what each limit allows follows from
formulas. Up to three points of the edge are then driven with position control, torque limits and
friction, and the result says whether they hold.

**A humanoid.** Nobody can say from a formula when a walk ends in a fall. So the robot walks, in longer
and longer steps at the same pace, until something stops it. The fastest walk with each payload is then
repeated on MuJoCo's softer floor, and if the robot falls there, the edge goes back to the longest
steps with which it gets there in both. That needs `pip install 'formamech[sim-mujoco]'`; without it
the result says that this check is missing. It takes one to two minutes.

*Drive this move in the simulation* puts a point of the edge into the arm's or the walk's own step, so
you see it move. The robot card shows the heaviest payload and what stops the robot.

### How much the edge is worth

`scripts/verify_working_limits.py` drives the demo arm in MuJoCo, with drives that rub and a servo that
does not know it: 108 random moves with random payloads, speed limits, motors and stress limits, each
at the edge, 10% slower and 10% faster. How much of the limit that was said to come first was used
there:

| First limit | Moves | 10% slower, median and most | At the edge | 10% faster, median |
|---|---|---|---|---|
| Joint speed | 26 | 91%, 91% | 100%, 100% | 110% |
| Joint torque | 27 | 94%, 106% | 106%, 111% | 111% |
| Motor heat | 40 | 78%, 104% | 100%, 114% | 133% |
| Your part | 15 | 95%, 101% | 100%, 114% | 110% |

The torque is counted against 90% of the joint's limit, so 111% is all that the joint has: at the edge
the controller sometimes needs its whole reserve. **So plan 10% slower than the edge.** There no joint
came to its full limit, and the motors stayed within the 10 K that the check keeps free.

For the demo biped, 12 walks with random pace and payload: FormaMech's simulation alone finds an edge
that MuJoCo walks too in 7 of them. In the other 5, all of them limited by balance, the robot falls
there, and the steps get up to 9% shorter until it holds in both. With 10% shorter steps than that,
all 12 hold in both.

It is an envelope of the models: not the rating on a robot's nameplate and not a safety certificate.
Obstacles, the floor under an arm, its own links and cables are not looked at. For a humanoid, a push, a
slope, stairs or another controller change the answer.

## How far the real robot may be off

A simulation drives one robot, the one in the robot file. The real one has other friction, slightly
other masses and a payload that nobody weighed. `robotics.run_band` drives your planned run with 200
robots that could all be the real one, and says where they end up:

```bash
formamech agent invoke robotics.run_band --workspace ./study --args-json '{}'
```

Without arguments it takes the last run of `control.robot_mpc_track`, with its payload and the part on
the robot. Any other run can be named as `run_path`: a CSV with `time_s` and `q_<joint>_rad` columns, for
example from your robot's own planner. For the demo arm that swings 4 kg on a bracket through 80° in
1.4 s it says:

- The tool leaves its path by at most **1.7 mm in 9 of 10 cases**, and stops at most 1.4 mm off its place.
- None of the 200 robots comes to a torque or speed limit or takes the bracket over its stress limit, so
  at most 1.5% of all such robots do (95% confidence).
- The band is wide because of the joint friction. Knowing it makes the band half as wide. Knowing the
  masses of the links better brings nothing for this run.

So the next step is a [drive test](joint-drive-identification.md), not a set of scales.

What differs from robot to robot comes from your project where it is known. The rest is assumed, stands
in the result, and can be set:

| Not known | Assumed |
|---|---|
| Joint friction | Fitted drives: the spread of the fit, and 5% for temperature and wear. Else the robot file's, give or take 30% (`friction_error`). A joint without friction in the file: anything up to 10% of its effort limit |
| Rotor inertia | Fitted drives: the spread of the fit. Else the robot file's, give or take 10% (`rotor_error`) |
| Masses of the links | 5% (`mass_error`), and each centre of mass 5 mm along each axis (`centre_error_mm`) |
| Payload | 5% less and more than the robot expects, or the range you give (`payload_range_kg`) |
| The robot's own position control | 10 Hz (`servo_frequency_hz`), its stiffness give or take 50% (`servo_error`) |

One half of the robots gives the shape of the band, the other half says how wide it has to be, so that
the whole run of one more such robot stays inside with the chance you asked for (`level`, 0.9 unless you
change it). That holds for any distribution, but only for robots that differ in the ways of this table.

Friction can hold a light joint still although the run moves it, above all where the robot file has no
friction and large effort limits. The result then warns and names the joint. Where every robot of the
first half holds it, its band is drawn around all the simulated robots, does not set the width of the
others, and the stated chance does not cover it. Give the friction or fit the drives to narrow this.

### Does the real robot fit?

Run the same motion on the robot, log each joint's position and torque, and hold the log against the
band:

```bash
formamech agent invoke robotics.run_band --workspace ./study --args-json '{"log_path": "uploads/first_run.csv"}'
```

The columns are `time_s`, `q_<joint>_rad` and `tau_<joint>_nm`, 100 readings per second or more if you can.
The torque that such robots need is computed for the motion that was measured. So the answer does not
hang on how your robot's position control works, and a log of another motion can be checked too.

When the log does not fit, the result names the few causes that explain it, each with what to do: *the
payload is about 1.3 kg heavier than the robot expects*, or *elbow moves about 13 N m harder than
expected*. When no payload, friction or rotor inertia explains it, it says that as well. Then look for a
collision, a cable that pulls, or a torque that is logged with another sign or unit.

In the Workbench this is step 28 on Robotics. From there the log also goes into the
[life of your part](#what-the-part-has-been-through), and the robot card shows whether the robot fits.

### How much the band is worth

`scripts/verify_run_band.py` lets MuJoCo play the real robot. Friction, rotor inertia, masses, payload
and position control are drawn at random and hidden from FormaMech, and the logs have noise. For 40
random moves of the demo arm with 10 such robots each:

| Asked | Result |
|---|---|
| Within the distance from the path that is stated for 90% | 367 of 400 robots (92%) |
| Within the torque band over the whole run | 396 of 400 |
| Logs of such robots that fit | 400 of 400 |
| A payload 0.5 to 2 kg over its range: found, and named first | 78 of 80, the weight 0.1 kg off in the middle case |
| A joint that rubs harder, by 5 to 20% of its effort limit: found, and named first | 63 of 63 |

The last row counts joints that move. Of a joint that stands still, a log does not show the friction.

For 16 more robots the whole way was gone: a band, a drive test of 8 s, the fit, and the band again. The
torque band was then a quarter as wide, 15 of the 16 robots stayed within the distance from the path, and
all their logs fit.

These are simulated robots, and MuJoCo has the same kind of joint friction as FormaMech. A gearbox that
gives way, play, a cable or a soft floor is in none of them. So the band says how far robots like these
are off, and only a log of your robot says whether it is one of them. It is for robots on a fixed base,
not for a humanoid on its feet.

**On a real robot the band did not hold.** It was compared with 7 motions recorded on a real SO-101 arm
([SAGE](https://github.com/isaac-sim2real/sage), Apache-2.0), with the robot file of
[SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100), 200 robots and the settings of the table above.
For each joint, the measured position minus the command was held against the band. No motion stayed inside.

| Joint | Time outside the band, mean of the 7 motions | In the worst motion |
|---|---|---|
| `wrist_roll` | 40% | 68% |
| `shoulder_pan` | 23% | 100% |
| `gripper` | 11% | 31% |
| `elbow_flex` | 6% | 22% |
| `shoulder_lift` | 3% | 12% |
| `wrist_flex` | 0% | 0% |

In a fast sweep the joints were up to 15 degrees off their command, where the band of the shoulder pan is
5 degrees wide. A servo that is slower or later than the simulated one, or a gearbox with play, is not in
the band. The recordings have no signed torques, so the check of a log against the band could not run on
them. An eighth motion gets no band, because a step of the simulation does not settle.

## Evidence for a safety engineer

Somebody has to judge whether the robot is safe where it will work, and asks of every number where it
comes from, what was assumed, and what nobody looked at. Your project knows all that, one run at a time.
`export.robot_evidence_package` puts it on one page and into one ZIP:

```bash
formamech agent invoke export.robot_evidence_package --workspace ./study --args-json '{
  "intended_use": "Moves castings of 4 kg between two tables. People walk by.",
  "requirements": [
    {"text": "Stays within 5 mm of its path with the casting", "shown_by": ["robotics.run_band"]},
    {"text": "The bracket does not break", "shown_by": ["certify.check_part_3d", "control.robot_mpc_track"]},
    {"text": "Does not hurt a person who touches it", "shown_by": ["robotics.contact_pressure_check"]},
    {"text": "An operator can stop it"}
  ]
}'
```

In the Workbench it is the last step on Robotics, where you type the requirements and tick the checks.
The next call keeps them, so `{}` is enough to bring the package up to date. Nothing is computed again.

The page starts with the **open points**, the worst first:

- checks whose answer was no, and requirements of the [part's contract](requirement-contracts.md) that it does not meet;
- requirements that no check answers, or whose check is missing or out of date;
- results that no longer hold because the robot, the part or a file has changed;
- steps that were not made, and what a check says it does not cover;
- **earlier runs on the same robot that did not hold**, when a newer one does. If four logs of the robot did not fit
  the plan and the fifth does, the page says so.

Then come the requirements, every check with its answer, the arguments it was run with, the model it holds for and the
ledger entry of its run, the [credibility table](design-brief-and-part-check.md#how-credible-the-result-is) of the
part, and what was made to run on the robot.

| State | Meaning |
|---|---|
| holds, does not hold | The check gives a yes or a no. |
| for you to judge | The check gives a number and no verdict, such as the payload and speed limits. |
| not shown | The check was made and could not say, for example without your motors' datasheet values. |
| out of date, not made | Nothing in the project says it of the robot as it is now. |

A requirement never gets more than *its checks hold*. You say which check answers it, and whether that is enough is
for a person to compare: *holds 4 kg, at most 13.3 kg at this pose* does not answer what happens at another pose. For
each answer the page says whether it was computed or rests on a log given as the real robot's. A file cannot prove
where it was recorded.

| File beside the robot | What it is |
|---|---|
| `robots/<name>.evidence.html` | The page. It needs no network, runs no script and prints. |
| `robots/<name>.evidence.json` | The same for a program, with its own hash. |
| `robots/<name>.evidence.zip` | Both, the result of every check, the files the checks read, their ledger entries, the part's credibility passport, and `SHA256SUMS`. Files that changed since, or over 25 MB, are named with their hash and left out. |

`sha256sum -c SHA256SUMS` in the unpacked folder checks all files, and each ledger entry names the hash of its result.
That shows a later change. It does not show who made a run. The same project gives the same package, byte by
byte. The robot card says when a newer run is not in it yet.

The package is no risk assessment, no certificate and no statement of conformity. It names no clause of a standard:
which hazards there are and how much evidence is enough is for the person who assesses the robot.

## How it is computed

`piginot.robotics.rigid_body.KinematicTree` implements forward kinematics, point Jacobians, the
recursive Newton-Euler algorithm, the composite rigid-body algorithm and forward dynamics by Cholesky
factorisation in spatial algebra, batched in PyTorch (float64). A payload is a point mass at an
offset in a link frame. The integrator is semi-implicit Euler with joint damping integrated
implicitly, so light wrist links stay stable at control-rate time steps.

The tests check it against first principles on every run (a pendulum's torque, inverse dynamics
against the Lagrangian differentiated by autograd, forward dynamics inverting inverse dynamics,
energy conservation of a free swing, Jacobians against finite differences, a tetrahedral box against
the textbook box inertia). Where [Pinocchio](https://github.com/stack-of-tasks/pinocchio) or
[MuJoCo](https://github.com/google-deepmind/mujoco) happen to be installed, the same quantities are
compared with them; on the demo arm and on a branching URDF with a prismatic joint, a lumped fixed
bracket and an oblique axis they agree to about 1e-14. Neither is a FormaMech dependency.

## The MPC and its filter on a robot

The planner linearises the robot about its current state each control step, around gravity
compensation for the payload it assumes. The rollout filter knows only the payload range. Its backup
holds the joints at a hold point, with gravity compensation for the middle of the range and gains
that follow the mass matrix. The hold point is where the joints can stop from the last step that
needed no change, and it moves only when a rollout has shown that holding there is safe: a command
passes only with a checked way out. Rollouts last 25 steps (`filter_horizon`), and longer when the
joints need longer to brake. Candidate torques are searched between the requested torque and the
backup, plus a band sized by each joint's inertia, and the change is weighed by what it does to the
motion, so a light wrist is not kicked to spare the shoulder.

On the demo arm swinging over a table at 150 mm with an unexpected 4 kg at the tool (planned for 0 kg,
filter range 0 to 4 kg), the arm without the filter sags 93.7 mm into the table; with the filter its
closest approach is 5.0 mm above it. Over 23 random swings like it (4 kg at the tool, planned for 0 to
0.6 kg, table 145 to 165 mm high) that all cross the table without the filter, the filter kept the full
5 mm margin in every one. The filter rolls the dynamics forward for every candidate torque, so in this
Python implementation one filtered step takes 0.1 to 0.3 s: the run is an offline simulation and the
Workbench runs it as a background job, and the result says that it is slower than the control period.

### The fast filter: the one that goes on the robot

With `filter_type: "fast"` the run is built the way a real robot is driven. The MPC plans joint
targets, the filter changes them where it must, and a joint servo (feed-forward for the middle of the
payload range, plus position and speed feedback) follows them. The filter works on the targets, not
on the torques, so it needs no mass or payload at run time (`piginot.robotics.command_guard`):

1. The target follows the controller within each joint's position, speed and acceleration limits. The
   acceleration limits come from the robot's effort limits with the heaviest payload; the speed
   limits are 95% of the robot file's, because a robot that catches up is a little faster than its
   target. Both can be given (`velocity_limits`, `acceleration_limits`).
2. For the floor, the keep-out sphere and the links that can touch, a second-order control barrier
   function (`h'' + 16 h' + 64 h >= 0`, with `h` the clearance less the margin) bounds the
   acceleration, and the smallest change that meets every bound is taken.
3. That target is sent only if the robot could still stop from it, all joints together, clear of
   everything and inside its limits. If not, it brakes along the stop checked the step before.
4. If the robot carries a part whose stress limit it knows, steps 2 and 3 hold for that part too
   ([The part on an arm](#the-part-on-an-arm)).

What the measured robot has less than its target (sag, lag) is added to the margin. The run is
repeated with the lightest and the heaviest payload of the range (`payload_checks`), and the filter
is saved as `robots/<name>.guard.json`, which
[`export.ros2_robot_safety_package`](robot-exports.md#the-ros-2-safety-package) puts in the node.

On the demo arm with an unexpected 4 kg at the tool, 48 random swings over a table, half of them with
an object on it: 14 hit the table or the object without the filter and none with it, at any payload
checked; the smallest clearance was 4.6 mm with a 5 mm margin, because the robot itself lags its
target. A step took 2 ms (median; 8 ms at worst, on a shared machine running Python). In 2 of the
swings the arm stopped in front of the object: the filter keeps clear, it does not plan a way round.

| | `rollout` (default) | `fast` |
|---|---|---|
| Acts on | torques | joint targets for the robot's own servo |
| Knows about payload and friction | rolls the dynamics out for samples of both | through the acceleration limits and the measured lag |
| Time per step | 0.1 to 0.3 s: simulation only | about 2 ms |
| Goes on the robot | no | yes, as the ROS 2 node |

## Scope

- Results come from the masses, inertias and limits in the robot file, which FormaMech does not check
  against the real robot.
- Reach is kinematic: joints move as commanded, without speed limits or torques.
- Clearance (reach and MPC) is measured on the link origins and the lines between them, not on the
  link shapes.
- The rollout filter's guarantee holds for the payload and friction samples it rolls out, not for
  every value in the range. The fast filter bounds where the joints are sent; how closely a robot
  follows depends on its servo, which here is a simulated one.
- No contact in the MPC run; a mounted part is rigid.
- The part check is linear-elastic FEM of the part held rigidly at its mount, with its vibration as
  one oscillator for each load and an assumed damping, and a median S-N estimate unless you give
  measured fatigue data; it is not a test of the real part.
