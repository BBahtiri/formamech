# Hand your robot and part on: URDF, MJCF, USD and ROS 2

Once your robot is in the project and your part is mounted on it
([Bring your own robot](bring-your-own-robot.md)), FormaMech can hand both on to the tools you
simulate and run them in: MuJoCo, Isaac Sim or Newton, and ROS 2. Three capabilities do it, on the
Robotics page (**Controllers → Your robot**, steps 6, 11 and 12), the CLI, the MCP server and the SDK.

| Capability | What it does |
|---|---|
| `robotics.part_interface_stiffness` | The part's 6x6 stiffness at its mounting interface from linear FEM, and the six springs at its elastic centre that reproduce it. Saved as `robots/part_stiffness.json`. One FEM solve unit, run as a job. |
| `export.robot_model` | Writes the robot with its mounted part as URDF, MJCF and OpenUSD, with the part's surface as an STL, reads URDF and MJCF back and checks the dynamics, and writes a hashed manifest. |
| `export.ros2_robot_safety_package` | Generates a ROS 2 (`ament_python`) package with a safety node that enforces the robot's joint limits, with its own tests. |

```bash
formamech agent invoke robotics.part_interface_stiffness --workspace ./study
formamech agent invoke robotics.mount_part_on_robot --workspace ./study --args-json '{"compliant": true}'
formamech agent invoke export.robot_model --workspace ./study
formamech agent invoke export.ros2_robot_safety_package --workspace ./study --args-json '{"control_rate_hz": 250}'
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

`export.ros2_robot_safety_package` writes a buildable ROS 2 package, not a specification. Its node
listens to target joint positions on `/controller/nominal_cmd` and to `/joint_states`, and publishes
safe targets on `/controller/safe_cmd` and the remaining limit margin on `/formamech/limit_margin`.
Each tick it clamps every joint to its limits less a margin (`margin_fraction` of the range) and
limits each joint's step to its velocity limit times the control period. Without fresh joint states
or commands (watchdog timeouts) it holds the last safe target.

The guard logic lives in `safety_core.py`, plain Python with no ROS import, and the package's own
`test/test_safety_core.py` tests it; FormaMech runs those tests when it generates the package. The
node in `safety_node.py` wraps it with `rclpy`. Build it with `colcon build --packages-select
<package>` and start it with `ros2 launch <package> safety.launch.py`. A robot whose moving joints
have no velocity limit is refused, because the node could not bound its steps.

## Scope

- The stiffness is from linear FEM on your mesh, numerically verified against beam theory, not
  measured on the part. Mesh convergence is not checked; refine the mesh to see how much it moves.
- The six springs are a lumped model. They leave out the coupling between translation and rotation
  that `spring_model.relative_error` reports, and the part's own vibration modes.
- USD drives act in one frame per joint: the translational springs are taken on the rotational
  principal axes, and the share of cross terms this drops is reported. MJCF keeps both sets of axes.
- The part's mass properties come from its tetrahedral mesh, which is exact for the mesh, not for
  the CAD surface it approximates.
- The ROS 2 package's guard logic is tested; the node itself was not run on ROS here. It is not a
  certified safety function.
- Joint friction, contact and the robot's own link compliance are not exported.
